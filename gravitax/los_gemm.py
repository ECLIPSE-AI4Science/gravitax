"""Line-of-sight transfer as matrix products.

Same mathematics as the standard ``assembly._los_transfer_vmap_scan``: for every multipole l and
fine-k mode, Delta(l, k) = sum_j w_j * kernel(l, k chi_j) * S(k, tau_j), with the exact non-uniform
Simpson weights w_j (extracted from ``_simpson_integrate(eye)``), the same Bessel evaluator (default
Hermite tables), the same derivative identities for j_l' and j_l'', and the same masks. Only the order
of the sum changes: the projection kernels (w_j folded in) are built per chunk of fine k and contracted
with the sources as products, instead of a scan over tau.

Batched form (the point of it): when every cosmology in a batch shares chi_j = tau0_c - tau_c,j
(per-cosmology save times on ONE chi grid), the kernels are cosmology-independent and the contraction
over tau is a product (B x n_tau) @ (n_tau x n_l) per fine k: ``los_transfer_gemm_batched``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from gravitax.assembly import _simpson_integrate


def _multipole_rows(ells):
    """Positions 0 .. n_ell - 1 of the sampled multipoles, used to index the Bessel tables."""
    return jnp.arange(ells.shape[0])


def _kernels(k_chunk, chi, w, ells, il_all, bessel_eval):
    """(J, J', J'', J/x^2) * w for one fine-k chunk: each (n_l, m, n_tau)."""
    x = k_chunk[:, None] * chi[None, :]

    def per_ell(il):
        ell = ells[il]
        ef = ell * (ell + 1.0)
        jl, jl_next = bessel_eval(x, il)
        inv_x = jnp.where(x > 1e-30, 1.0 / x, 0.0)
        jd = jnp.where(x > 1e-30, ell * inv_x * jl - jl_next, 0.0)
        jdd = jnp.where(x > 1e-30, -2.0 * inv_x * jd + (ef * inv_x * inv_x - 1.0) * jl, 0.0)
        jx2 = jnp.where(x > 1e-10, jl / (x * x), 0.0)
        return jl * w, jd * w, jdd * w, jx2 * w

    return jax.vmap(per_ell)(il_all)


def _chunked(k_fine, srcs, k_chunk):
    n_k = k_fine.shape[0]
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    sp = [jnp.concatenate([s, jnp.zeros(s.shape[:-2] + (n_pad, s.shape[-1]), s.dtype)], axis=-2) for s in srcs]
    nc = kp.shape[0] // k_chunk
    kc = kp.reshape(nc, k_chunk)
    sc = [s.reshape(s.shape[:-2] + (nc, k_chunk, s.shape[-1])) for s in sp]
    return kc, sc, n_k


def los_transfer_gemm(src_j0, src_j1, src_j2, src_E, src_lens, k_fine, tau_out, tau0, ells_compute,
                      bessel_eval, k_chunk=500):
    """Drop-in for ``_los_transfer_vmap_scan`` (one cosmology). Returns Delta_T, Delta_E, Delta_phi (n_l, n_k)."""
    n_tau = tau_out.shape[0]
    dt = k_fine.dtype
    w = _simpson_integrate(jnp.eye(n_tau, dtype=dt), tau_out, axis=1)
    chi = tau0 - tau_out
    il_all = _multipole_rows(ells_compute)
    kc, (s0, s1, s2, sE, sl), n_k = _chunked(k_fine, (src_j0, src_j1, src_j2, src_E, src_lens), k_chunk)

    def one(args):
        k, a0, a1, a2, aE, aL = args
        J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
        T = (jnp.einsum('lmt,mt->lm', J, a0) + jnp.einsum('lmt,mt->lm', Jd, a1)
             + jnp.einsum('lmt,mt->lm', Jdd, a2))
        return T, jnp.einsum('lmt,mt->lm', Jx2, aE), jnp.einsum('lmt,mt->lm', J, aL)

    T, E, P = jax.lax.map(one, (kc, s0, s1, s2, sE, sl))          # (nc, n_l, m)
    unchunk = lambda A: jnp.moveaxis(A, 0, 1).reshape(A.shape[1], -1)[:, :n_k]
    return unchunk(T), unchunk(E), unchunk(P)


def los_transfer_gemm_batched(src_j0, src_j1, src_j2, src_E, src_lens, k_fine, chi, w, ells_compute,
                              bessel_eval, k_chunk=500):
    """Batch of B cosmologies on ONE shared chi grid: sources (B, n_k, n_tau) with tau_c,j = tau0_c - chi_j,
    w the Simpson weights of that tau grid (identical for every c), lensing weight already applied per
    cosmology in src_lens. Kernels are built once per chunk and shared by the batch.
    Returns Delta_T, Delta_E, Delta_phi, each (B, n_l, n_k)."""
    il_all = _multipole_rows(ells_compute)
    kc, (s0, s1, s2, sE, sl), n_k = _chunked(k_fine, (src_j0, src_j1, src_j2, src_E, src_lens), k_chunk)
    mv = lambda A: jnp.moveaxis(A, -3, 0)                         # (B, nc, m, t) -> (nc, B, m, t)

    def one(args):
        k, a0, a1, a2, aE, aL = args
        J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
        T = (jnp.einsum('lmt,bmt->blm', J, a0) + jnp.einsum('lmt,bmt->blm', Jd, a1)
             + jnp.einsum('lmt,bmt->blm', Jdd, a2))
        return T, jnp.einsum('lmt,bmt->blm', Jx2, aE), jnp.einsum('lmt,bmt->blm', J, aL)

    T, E, P = jax.lax.map(one, (kc, mv(s0), mv(s1), mv(s2), mv(sE), mv(sl)))   # (nc, B, n_l, m)
    unchunk = lambda A: jnp.moveaxis(A, 0, 2).reshape(A.shape[1], A.shape[2], -1)[:, :, :n_k]
    return unchunk(T), unchunk(E), unchunk(P)


def chi_grid_envelope(bg_thermo_list, *, N_ref=2000, k_max=0.5, tau_min=1.0, n_eval=40000):
    """ONE chi grid (descending, so tau_c = tau0_c - chi is ascending) that samples every cosmology at
    least as densely as its own default tau grid, everywhere.

    For each cosmology c, the default grid ``grids.place_tau_nodes(n_nodes=N_ref, k_top=k_max, bg=bg, thermo=thermo,
    tau_range=(1, tau0_c - 1))`` gives a local point density n_c = 1/dtau; mapped to chi = tau0_c - tau, the
    envelope n(chi) = max_c n_c(chi) is integrated (N = ceil of its integral) and inverted (inverse CDF).
    Range: chi_min = 1 (tau_max = tau0_c - 1 for every c, as default) to chi_max = max_c tau0_c - tau_min,
    so EVERY cosmology's full default span [tau_min, tau0_c - 1] is covered. For a cosmology with a
    smaller tau0, the chi points beyond tau0_c - tau_min fall before tau_min: ``save_times_on_chi`` clips
    them to tau_min and marks them dead, and their sources are set to zero (the integrand there is zero to
    float: exp(-kappa) underflows long before tau = 1 Mpc).
    Returns (chi (N,), info dict)."""
    import numpy as np
    from gravitax.grids import place_tau_nodes
    tau0s = [float(bg['tau0']) for bg, _ in bg_thermo_list]
    tgs = [np.asarray(place_tau_nodes(n_nodes=N_ref, k_top=k_max, bg=bg, thermo=th, tau_range=(tau_min, t0c - 1.0)))
           for (bg, th), t0c in zip(bg_thermo_list, tau0s)]
    return chi_grid_from_tau_grids(tau0s, tgs, tau_min=tau_min, n_eval=n_eval)


def chi_grid_from_tau_grids(tau0s, tau_grids, *, tau_min=1.0, n_eval=40000, margin=0.0):
    """chi_grid_envelope from precomputed default tau grids (one per cosmology, each on [tau_min, tau0_c - 1]).

    ``margin`` (Mpc, default 0 = exact envelope of the given cosmologies) covers cosmologies NOT in the list
    whose tau0 lies within ``margin`` of the listed ones: chi_max grows by ``margin`` and the density envelope
    is replaced by its rolling maximum over +-margin in chi (a cosmology's whole density profile moves in chi
    with its tau0)."""
    import numpy as np
    tau0s = np.asarray(tau0s, dtype=float)
    chi_min, chi_max = 1.0, float(tau0s.max()) - tau_min + float(margin)
    chi_ax = np.linspace(chi_min, chi_max, n_eval)
    env = np.zeros(n_eval)
    for tg, t0c in zip(tau_grids, tau0s):
        tg = np.asarray(tg)
        mid = 0.5 * (tg[1:] + tg[:-1]); dens = 1.0 / np.diff(tg)
        tau_c = t0c - chi_ax
        env = np.maximum(env, np.where(tau_c >= tg[0], np.interp(tau_c, mid, dens), 0.0))
    if margin > 0:
        from scipy.ndimage import maximum_filter1d
        width = 2 * int(np.ceil(margin / (chi_ax[1] - chi_ax[0]))) + 1
        env = maximum_filter1d(env, size=width, mode='nearest')
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (env[1:] + env[:-1]) * np.diff(chi_ax))])
    N = int(np.ceil(cdf[-1])) + 1
    chi = np.interp(np.linspace(0.0, cdf[-1], N), cdf, chi_ax)[::-1].copy()
    chi[0], chi[-1] = chi_max, chi_min
    info = dict(N=N, tau0_min=float(tau0s.min()), tau0_max=float(tau0s.max()), chi_min=chi_min, chi_max=chi_max,
                dead_span_max=float(tau0s.max() - tau0s.min()) + float(margin), margin=float(margin))
    return chi, info


def save_times_on_chi(tau0_c, chi, tau_min=1.0):
    """Cosmology c's save times on the shared chi grid: (tau (N,) = max(tau0_c - chi, tau_min) ascending, live
    (N,) bool = tau0_c - chi >= tau_min). Dead points repeat tau_min; their sources must be zeroed."""
    import numpy as np
    tau = np.asarray(tau0_c - np.asarray(chi), dtype=float)
    live = tau >= tau_min
    return np.maximum(tau, tau_min), live


# ----------------------------------------------------------------------------------------------
# Shared-chi line of sight for the batched path (opt-in `los_chi=` of compute_cls / compute_cls_e2e).
# Each cosmology saves its sources at tau_c,j = tau0_c - chi_j on ONE chi grid (dead points, tau0_c - chi_j <
# tau_min, are moved to strictly increasing early times by `chi_save_times` and their sources zeroed). The
# kernels below depend only on shared inputs (fine k, chi, Simpson weights in chi, Bessel tables), so under
# jax.vmap over cosmologies they stay unbatched and every contraction becomes one batched matrix product.
# The k interpolation (ODE nodes -> fine k) is applied per chunk as a matrix, so the fine-k sources of the
# whole batch never exist at once.
# ----------------------------------------------------------------------------------------------

def k_interp_matrix(lnk_fine, lnk_ode, k_interp='cheb'):
    """(n_kf, n_k_ode): the standard k interpolation as a matrix (it is linear in the node values)."""
    from gravitax.assembly import _k_interp_col
    eye = jnp.eye(lnk_ode.shape[0], dtype=lnk_fine.dtype)
    f = lambda col: _k_interp_col(k_interp, lnk_fine, lnk_ode, col)
    return jax.vmap(f, in_axes=1, out_axes=1)(eye)


def chi_simpson_weights(chi):
    """Simpson weights of the standard _simpson_integrate on the save grid tau = tau0 - chi (ascending): depend
    only on the spacing, so they are the same for every cosmology."""
    x = -jnp.asarray(chi)
    return _simpson_integrate(jnp.eye(x.shape[0], dtype=x.dtype), x, axis=1)


def chi_save_times(tau0, chi, tau_min=1.0, scale=300.0):
    """Traceable per-cosmology save times on the shared chi grid and the live mask.
    Live points: tau = tau0 - chi >= tau_min. Dead points are mapped to tau_min * exp((u - tau_min) / scale),
    u = tau0 - chi: strictly increasing, in (tau_min/e, tau_min) for spans up to `scale` Mpc and above every
    mode's start time (<= 0.1) for spans up to scale * ln(10 tau_min) (690 Mpc at the defaults)."""
    u = tau0 - jnp.asarray(chi)
    live = u >= tau_min
    return jnp.where(live, u, tau_min * jnp.exp((u - tau_min) / scale)), live


def _proj_precision(name):
    """einsum precision for the opt-in float32 projection: None (JAX default; on NVIDIA GPUs a float32
    product may run in TF32), 'highest' (true float32 products), 'tf32x3' (three TF32 passes, near-float32
    accuracy on tensor cores), 'bf16x3' (three bfloat16 products with float32 accumulation; opt-in)."""
    if name is None:
        return None
    if name == 'highest':
        return jax.lax.Precision.HIGHEST
    if name == 'tf32x3':
        return jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3
    if name == 'bf16x3':
        return jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3
    raise ValueError(f"proj_precision={name!r} not in None / 'highest' / 'tf32x3' / 'bf16x3'")


# ---- bf16x3 and matrix-vector products --------------------------------------------------------------
# The chi sum einsum('lmt,mt->lm', J, a) of ONE cosmology is, per fine k, a matrix-vector product.
# With proj_precision 'bf16x3' the chi-sum contractions use bf16x3 when their vmap batch is >= 2 and tf32x3 otherwise
# (the k interpolation 'mk,ckt->cmt' is a matrix-matrix product at every batch and keeps bf16x3). Every other
# proj_precision is untouched. check_bf16x3_chi_sum() checks the optimised HLO on the GPU; e2e_kernel calls it at startup.
CHI_SUM_BF16X3_MIN_BATCH = 2
RULE_LOG = None      # set to a list to record (vmap size, precision name) at every trace of the rule

def chi_sum_precision_name(batch):
    """Precision name the chi-sum contractions use under proj_precision='bf16x3' for a vmap batch of size batch."""
    return 'bf16x3' if int(batch) >= CHI_SUM_BF16X3_MIN_BATCH else 'tf32x3'


def _chi_sum_with(name, J, a):
    prec = _proj_precision(name)
    return jnp.einsum('lmt,mt->lm', J, a, precision=prec)


@jax.custom_batching.custom_vmap
def _chi_sum_bf16x3(J, a):
    """einsum('lmt,mt->lm', J, a) of one cosmology; called outside jax.vmap it is the batch-1 case: tf32x3. Under vmap
    the rule below sees the batch size and picks bf16x3 for b >= 2. Supports jit, lax.map / lax.scan, nested vmap (the
    rule acts at each vmap level, with that level's size: an inner level of size 1 gives tf32x3) and differentiation."""
    return _chi_sum_with('tf32x3', J, a)


@_chi_sum_bf16x3.def_vmap
def _chi_sum_bf16x3_vmap(axis_size, in_batched, J, a):
    name = chi_sum_precision_name(axis_size)
    if RULE_LOG is not None:
        RULE_LOG.append((int(axis_size), name))
    out = jax.vmap(lambda J_, a_: _chi_sum_with(name, J_, a_),
                   in_axes=tuple(0 if b else None for b in in_batched))(J, a)
    return out, True


# _chi_sum_rule wraps the rule in a custom derivative rule with symbolic zeros: the derivative is _chi_sum_bf16x3(J, a_dot)
# (+ _chi_sum_bf16x3(J_dot, a) only when J has a nonzero derivative), each a custom_vmap that the vmap levels resolve as
# before. Exact (the chi sum is bilinear). Programs without derivatives are unchanged by it.
@jax.custom_jvp
def _chi_sum_rule(J, a):
    return _chi_sum_bf16x3(J, a)


def _chi_sum_rule_jvp(primals, tangents):
    J, a = primals
    Jd, ad = tangents
    zero = lambda x: isinstance(x, jax.custom_derivatives.SymbolicZero)  # noqa: E731
    out = _chi_sum_bf16x3(J, a)
    parts = ([] if zero(ad) else [_chi_sum_bf16x3(J, ad)]) + ([] if zero(Jd) else [_chi_sum_bf16x3(Jd, a)])
    t = parts[0] if parts else jnp.zeros_like(out)
    for p in parts[1:]:
        t = t + p
    return out, t


_chi_sum_rule.defjvp(_chi_sum_rule_jvp, symbolic_zeros=True)


def _chi_contraction(es, proj_precision):
    """The callable used for every chi-sum contraction es('lmt,mt->lm', J, a): es itself, except under 'bf16x3'
    (see the note above)."""
    if proj_precision != 'bf16x3':
        return es

    def ces(spec, J, a):
        if not (spec == 'lmt,mt->lm'):
            raise AssertionError(spec)
        return _chi_sum_rule(J, a)
    return ces


def bf16x3_hlo_ok(text, operand_dtypes=("f32", "bf16", None)):
    """(ok, reason) for the optimised HLO text of a program whose chi-sum contractions must be bf16x3. Instruction level
    (gravitax.hlo_check.check_bf16x3): every dot, including those inside fused (GPU GEMM) computations, must carry
    algorithm=dot_bf16_bf16_f32_x3; fusion call lines and gemm custom-call wrappers are not dots; a reduce fed by
    bf16 converts (the strength-reduced form) fails. operand_dtypes limits which dots are asked for the algorithm (the
    float64 dots of a full post are not)."""
    from gravitax.hlo_check import check_bf16x3
    ok, why, _ = check_bf16x3(text, operand_dtypes)
    return ok, why


def chi_sum_hlo_text(batch, shape=(25, 500, 2115), kind='rule'):
    """Optimised HLO text (compile().as_text()) of the vmapped chi-sum contraction at vmap batch `batch`; compile only, nothing
    is allocated. kind: 'rule' (the bf16x3 per-contraction rule), 'naive_bf16x3' (a plain einsum at bf16x3, no rule: the strength-reduced form
    at batch 1), 'naive_tf32x3' (plain einsum at tf32x3). Requires a GPU."""
    rows, m, t = shape
    if kind == 'rule':
        fn = _chi_sum_bf16x3
    elif kind in ('naive_bf16x3', 'naive_tf32x3'):
        fn = lambda J, a: _chi_sum_with(kind.split('_')[1], J, a)
    else:
        raise ValueError(kind)
    f = jax.jit(jax.vmap(fn, in_axes=(None, 0)))
    return f.lower(jax.ShapeDtypeStruct((rows, m, t), jnp.float32),
                   jax.ShapeDtypeStruct((int(batch), m, t), jnp.float32)).compile().as_text()


def check_bf16x3_chi_sum(batches=(2,), shape=(25, 500, 2115), backend=None):
    """Lower and compile the chi-sum contraction under jax.vmap at each batch and raise RuntimeError unless every
    batch that uses bf16x3 (b >= 2) has all its dots with algorithm=dot_bf16_bf16_f32_x3 in the optimised HLO (instruction
    level, see bf16x3_hlo_ok). shape = (rows, k_chunk, n_chi), the default shapes. Compile only: nothing is allocated.
    Off the GPU it returns {'skipped': True}; otherwise
    {batch: reason}."""
    be = backend or jax.default_backend()
    if be not in ('gpu', 'cuda', 'rocm'):
        msg = f"check_bf16x3_chi_sum SKIPPED: backend {be!r} is not a GPU"
        print(msg, flush=True)
        return {'skipped': True, 'reason': msg}
    out, failed = {}, []
    for b in sorted({int(x) for x in batches}):
        if chi_sum_precision_name(b) != 'bf16x3':
            out[b] = "batch 1 uses tf32x3: nothing to check"
            continue
        ok, why = bf16x3_hlo_ok(chi_sum_hlo_text(b, shape))
        out[b] = why
        if not ok:
            failed.append(f"b={b}: {why}")
    if failed:
        raise RuntimeError("bf16x3 chi-sum check not satisfied: " + "; ".join(failed))
    print(f"check_bf16x3_chi_sum OK (shape {shape}): {out}", flush=True)
    return out


# ---- the same rule inside the line-of-sight derivative of the derivative path ------------------------------------
# The derivative path forms the line-of-sight derivative as jit(vmap over directions (S unbatched, S-dot batched) of
# pre_tangents.post_jvp_lensed's jit(vmap over cosmologies of jax.jvp(post_one))). custom_vmap under jax.jvp becomes a
# custom_vmap of the jvp'd call whose rule is the jvp of the rule, so the vmap over cosmologies (the inner level, which
# batches every chi sum's operand) picks the precision of BOTH the primal and the tangent chi sums: bf16x3 for a slice of
# >= 2 cosmologies, tf32x3 for one. The outer vmap over directions then only adds a batch axis to dots already chosen.
def chi_sum_jvp_program(n_dirs=3):
    """Build f(J, a, a_dot) -> (primal, tangent) for the chi sum, nested as the derivative path nests it: an
    outer vmap over directions (only a_dot carries that axis), around a vmap over cosmologies (a and a_dot
    carry it), around jax.jvp taken in a. Shapes: a (b, m, t), a_dot (n_dirs, b, m, t). n_dirs merely records
    the expected number of directions; the returned function accepts any."""
    def prim_and_tan(J, a, ad):
        def at_a(x):
            return _chi_sum_rule(J, x)
        return jax.jvp(at_a, (a,), (ad,))
    cos = jax.vmap(prim_and_tan, in_axes=(None, 0, 0))
    return jax.vmap(cos, in_axes=(None, None, 0), out_axes=(None, 0))


def chi_sum_jvp_hlo_text(batch, n_dirs=3, shape=(25, 500, 2115)):
    """Optimised HLO text of chi_sum_jvp_program at batch cosmologies and n_dirs directions; compile only (GPU)."""
    rows, m, t = shape
    f = jax.jit(chi_sum_jvp_program(n_dirs))
    return f.lower(jax.ShapeDtypeStruct((rows, m, t), jnp.float32), jax.ShapeDtypeStruct((int(batch), m, t), jnp.float32),
                   jax.ShapeDtypeStruct((int(n_dirs), int(batch), m, t), jnp.float32)).compile().as_text()


def check_bf16x3_chi_sum_jvp(batches=(2,), n_dirs=3, shape=(25, 500, 2115), backend=None):
    """check_bf16x3_chi_sum for the derivative path's nesting (chi_sum_jvp_program): at every batch >= 2 the primal and
    tangent chi sums must all be dots with algorithm=dot_bf16_bf16_f32_x3 in the optimised HLO (instruction level), else
    RuntimeError. Batch 1 is tf32x3 by design (not checked). SKIPPED off the GPU, as check_bf16x3_chi_sum."""
    be = backend or jax.default_backend()
    if be not in ('gpu', 'cuda', 'rocm'):
        msg = f"check_bf16x3_chi_sum_jvp SKIPPED: backend {be!r} is not a GPU"
        print(msg, flush=True)
        return {'skipped': True, 'reason': msg}
    out, failed = {}, []
    for b in sorted({int(x) for x in batches}):
        if chi_sum_precision_name(b) != 'bf16x3':
            out[b] = "batch 1 uses tf32x3: nothing to check"
            continue
        ok, why = bf16x3_hlo_ok(chi_sum_jvp_hlo_text(b, n_dirs, shape))
        out[b] = why
        if not ok:
            failed.append(f"b={b}: {why}")
    if failed:
        raise RuntimeError("bf16x3 chi-sum check (line-of-sight derivative) not satisfied: " + "; ".join(failed))
    print(f"check_bf16x3_chi_sum_jvp OK (shape {shape}, {n_dirs} directions): {out}", flush=True)
    return out


def los_kernel_tables(k_fine, chi, w, ells_compute, bessel_eval, k_chunk=250, dtype=None):
    """The projection kernels (J, J', J'', J/x^2) * w of every fine-k chunk, built once: (nc, 4, n_l, k_chunk, n_chi)
    in `dtype` (default float64). For grids fixed for a run (shared chi and fine k from the prior box), they are
    per-run constants like the Bessel tables, so they can be hoisted out of every batch's line of sight. Built in float64 and cast per chunk."""
    il_all = _multipole_rows(ells_compute)
    n_k = k_fine.shape[0]
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    kc = kp.reshape(kp.shape[0] // k_chunk, k_chunk)
    dt = k_fine.dtype if dtype is None else dtype
    return jax.lax.map(lambda k: jnp.stack(_kernels(k, chi, w, ells_compute, il_all, bessel_eval)).astype(dt), kc)


def _late_mask(a, k, late_k0, late_keep, late_k1=None, late_pp=False):
    """The late taper of the k-interpolated sources a (a (5, m, n_chi) array or a list of five (m, n_chi) arrays) of a fine-k chunk
    with wave numbers k (m,): the T and E sources (the first four) of the modes are multiplied by 1 + s(k) (late_keep - 1), with
    late_keep (n_chi,) = 1 at the kept saves (early times) and 0 at the dropped ones (late times; per cosmology under vmap) and the
    smooth step s(k) = sin^2 of a quarter period across [late_k0, late_k1] (late_k1 default 2 late_k0): modes below late_k0 are
    untouched, those above late_k1 lose their late sources entirely. The fifth source (the lensing potential's) is tapered only with
    late_pp=True (needed when the late columns of the fully tapered chunks are cut: KernelGroups built with t_max_chunks)."""
    k1 = 2.0 * late_k0 if late_k1 is None else late_k1
    s = jnp.sin(0.5 * jnp.pi * jnp.clip((k - late_k0) / (k1 - late_k0), 0.0, 1.0)) ** 2             # (m,)
    mk = 1.0 + s[:, None] * (late_keep[None, :] - 1.0)                                                # (m, n_chi)
    mk = mk.astype(a[0].dtype if isinstance(a, (list, tuple)) else a.dtype)
    if isinstance(a, (list, tuple)):
        return [x * mk for x in a] if late_pp else [x * mk for x in a[:4]] + list(a[4:])
    return a * jnp.stack([mk, mk, mk, mk, mk if late_pp else jnp.ones_like(mk)])


# E2E_LOS_ZERO_CUT=NB:G (opt-in; None: unchanged): the per-call kernels are not built where they are exactly zero. Below each
# multipole's first non-zero Bessel table entry the Hermite lookup reads only zeros, so J, J', J'', J/x^2 are exactly zero there.
# The plan (zero_cut_plan) is set by e2e_kernel at statics time from the fixed fine-k and chi grids and the tables;
# los_transfer_chi_nodes then builds and contracts each multipole group of a band of fine-k chunks only on the chi columns where
# a kernel of the group can be non-zero for the band's largest k. The sums lose exact-zero terms only: results change at round-off.
_ZERO_CUT = None


def zero_cut_plan(k_fine, chi, n_l, k_chunk, first_nonzero, x0, inv_dx, n_bands, n_groups):
    """Static plan for _ZERO_CUT. first_nonzero (n_l,): per table row, the first index where any of the four Bessel tables (j_l,
    j_{l+1} and their derivatives) is non-zero. The fine-k chunks (padded as los_transfer_chi_nodes pads) are split into n_bands
    contiguous bands and the multipole rows into n_groups contiguous groups; a chi column is kept for (band, group) when the lookup
    cell of x = k_max chi (k_max the band's largest k) reaches the group's first non-zero entry. numpy, static.
    Returns dict(sig=(n_k, n_l, n_chi, k_chunk), bands=((c0, c1, ((r0, r1, t0, t1), ...)), ...)): chunks c0:c1, rows r0:r1,
    columns t0:t1."""
    import numpy as np
    kf, ch = np.asarray(k_fine, dtype=np.float64), np.asarray(chi, dtype=np.float64)
    s = np.asarray(first_nonzero, dtype=np.int64)
    n_k, m = kf.shape[0], int(k_chunk)
    kp = np.concatenate([kf, np.full((-n_k) % m, kf[-1])]).reshape(-1, m)
    nc = kp.shape[0]
    bands = []
    for cb in np.array_split(np.arange(nc), min(int(n_bands), nc)):
        cell = np.clip(np.floor((float(kp[cb].max()) * ch - x0) * inv_dx), 0, None)     # the lookup cell of the band's largest x
        groups = []
        for rb in np.array_split(np.arange(int(n_l)), min(int(n_groups), int(n_l))):
            live = np.nonzero(cell + 1 >= s[rb].min())[0]      # the cell's upper node reaches a non-zero entry of some row
            t0, t1 = (int(live[0]), int(live[-1]) + 1) if live.size else (0, 0)
            groups.append((int(rb[0]), int(rb[-1]) + 1, t0, t1))
        bands.append((int(cb[0]), int(cb[-1]) + 1, tuple(groups)))
    return dict(sig=(int(n_k), int(n_l), int(ch.shape[0]), m), bands=tuple(bands))


def los_transfer_chi_nodes(s_nodes, Wk, k_fine, chi, w, ells_compute, bessel_eval, k_chunk=250,
                           proj_dtype=None, proj_precision=None, kernel_tables=None, late_k0=None, late_keep=None, late_k1=None, late_pp=False):
    """One cosmology on the shared chi grid. s_nodes (5, n_k_ode, n_chi) = (j0, j1, j2, E, lens) at the ODE k
    nodes with dead points zeroed and the lensing weight applied; Wk (n_kf, n_k_ode) from k_interp_matrix.
    Returns Delta_T, Delta_E, Delta_phi, each (n_l, n_kf). Under vmap over cosmologies only s_nodes is
    batched and the einsums below become batched matrix products.

    proj_dtype (default None = float64 path): e.g. jnp.float32 runs the two contractions
    (k interpolation and the chi sum) in that dtype. The Bessel arguments x = k chi, the table lookup and
    the kernels are still built in float64 and cast afterwards (x is formed in float64); the outputs are cast back to s_nodes.dtype, so the k integral
    of Delta^2 stays float64. proj_precision: see _proj_precision (used only with proj_dtype).
    kernel_tables (default None: kernels built inside every call): los_kernel_tables(...) with the same k_chunk,
    in proj_dtype (or float64 without it).
    late_k0 / late_keep / late_k1 / late_pp (default None / False, opt-in): the late taper. The T and E sources of the fine modes
    above late_k0 are multiplied by late_keep (n_chi,), 1 at the saves that are kept (early times) and 0 at the dropped ones (late
    times; per cosmology under vmap), through a smooth step in k from late_k0 to late_k1 (default 2 late_k0), after the k
    interpolation (_late_mask); the lensing source too with late_pp=True."""
    il_all = _multipole_rows(ells_compute)
    n_k = k_fine.shape[0]
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    Wp = jnp.concatenate([Wk, jnp.zeros((n_pad, Wk.shape[1]), Wk.dtype)])
    nc = kp.shape[0] // k_chunk
    kc, Wc = kp.reshape(nc, k_chunk), Wp.reshape(nc, k_chunk, Wk.shape[1])
    if proj_dtype is None:
        es, src = jnp.einsum, s_nodes
        ces = es
    else:
        _prec = _proj_precision(proj_precision)
        es = lambda *a: jnp.einsum(*a, precision=_prec)
        ces = _chi_contraction(es, proj_precision)
        src, Wc = s_nodes.astype(proj_dtype), Wc.astype(proj_dtype)

    def one(args):
        if kernel_tables is None:
            k, W = args
            J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
        else:
            k, W, Kt = args
            J, Jd, Jdd, Jx2 = Kt[0], Kt[1], Kt[2], Kt[3]
        if proj_dtype is not None:
            J, Jd, Jdd, Jx2 = (q.astype(proj_dtype) for q in (J, Jd, Jdd, Jx2))
        a = es('mk,ckt->cmt', W, src)                                # (5, m, n_chi)
        if late_keep is not None:
            a = _late_mask(a, k, late_k0, late_keep, late_k1, late_pp)
        T = (ces('lmt,mt->lm', J, a[0]) + ces('lmt,mt->lm', Jd, a[1])
             + ces('lmt,mt->lm', Jdd, a[2]))
        return T, ces('lmt,mt->lm', Jx2, a[3]), ces('lmt,mt->lm', J, a[4])

    if kernel_tables is not None and kernel_tables.shape[:2] != (nc, 4):
        raise ValueError(f"kernel_tables shape {kernel_tables.shape} does not match {nc} chunks of {k_chunk}")
    zc = _ZERO_CUT
    if kernel_tables is None and zc is not None and zc["sig"] == (n_k, int(il_all.shape[0]), int(chi.shape[0]), int(k_chunk)):
        def band_one(groups):      # E2E_LOS_ZERO_CUT: one chunk of a band, each multipole group on its kept chi columns
            def one_z(args):
                k, W = args
                a = es('mk,ckt->cmt', W, src)                            # (5, m, n_chi)
                if late_keep is not None:
                    a = _late_mask(a, k, late_k0, late_keep, late_k1, late_pp)
                Ts, Es, Ps = [], [], []
                for r0, r1, t0, t1 in groups:
                    if t1 <= t0:                                         # every kernel of the group is zero on the band
                        z = jnp.zeros((r1 - r0, k.shape[0]), a.dtype)
                        Ts.append(z); Es.append(z); Ps.append(z)
                        continue
                    J, Jd, Jdd, Jx2 = _kernels(k, chi[t0:t1], w[t0:t1], ells_compute, il_all[r0:r1], bessel_eval)
                    if proj_dtype is not None:
                        J, Jd, Jdd, Jx2 = (q.astype(proj_dtype) for q in (J, Jd, Jdd, Jx2))
                    at = a[:, :, t0:t1]
                    Ts.append(ces('lmt,mt->lm', J, at[0]) + ces('lmt,mt->lm', Jd, at[1]) + ces('lmt,mt->lm', Jdd, at[2]))
                    Es.append(ces('lmt,mt->lm', Jx2, at[3]))
                    Ps.append(ces('lmt,mt->lm', J, at[4]))
                return jnp.concatenate(Ts), jnp.concatenate(Es), jnp.concatenate(Ps)
            return one_z
        parts = [jax.lax.map(band_one(g), (kc[c0:c1], Wc[c0:c1])) for c0, c1, g in zc["bands"]]
        T, E, P = (jnp.concatenate([p[i] for p in parts]) for i in range(3))                       # (nc, n_l, m)
    else:
        T, E, P = jax.lax.map(one, (kc, Wc) if kernel_tables is None else (kc, Wc, kernel_tables))   # (nc, n_l, m)
    unchunk = lambda A: jnp.moveaxis(A, 0, 1).reshape(A.shape[1], -1)[:, :n_k]
    if proj_dtype is None:
        return unchunk(T), unchunk(E), unchunk(P)
    return tuple(unchunk(A).astype(s_nodes.dtype) for A in (T, E, P))


def k_simpson_weights(lnk):
    """Simpson weights of assembly._simpson_integrate on the fine ln k grid: _simpson_integrate(y, lnk) equals
    sum_k weights_k y_k up to the order of the additions (the same construction as chi_simpson_weights)."""
    x = jnp.asarray(lnk)
    return _simpson_integrate(jnp.eye(x.shape[0], dtype=x.dtype), x, axis=1)


@jax.tree_util.register_pytree_node_class
class KernelGroups:
    """Precomputed projection kernels cut to their non-negligible blocks (opt-in).

    For fine-k chunk c and a contiguous group g of multipole rows [l_lo, l_hi), the kernels are kept only on the chi
    columns [t_lo, t_hi) where at least one of them is non-negligible (los_kernel_groups): blocks[c][g] is
    (4, l_hi - l_lo, k_chunk, t_hi - t_lo); meta[c][g] = (l_lo, l_hi, t_lo, t_hi) is static (a group with an empty range
    has no block and contributes zeros). A pytree: the blocks are its leaves, meta its static structure.

    pblocks / pmeta (default None; los_kernel_groups(..., phi_full=True) with t_max_chunks): for the chunks whose T/E blocks
    are column-cut, the lensing-potential projection (kernel 0 only) on its own row groups and chi columns, never cut: pblocks[c][g] is
    (l_hi - l_lo, k_chunk, t_hi - t_lo), pmeta[c][g] = (l_lo, l_hi, t_lo, t_hi); pmeta[c] is None for a chunk whose blocks are not cut
    (its lensing projection then uses the shared blocks as before). In a cut chunk the shared blocks serve T and E only."""

    def __init__(self, blocks, meta, n_l, k_ranges=None, pblocks=None, pmeta=None):
        self.blocks, self.meta, self.n_l, self.k_ranges = blocks, meta, n_l, k_ranges
        self.pblocks, self.pmeta = pblocks, pmeta

    def tree_flatten(self):
        return (self.blocks, self.pblocks), (self.meta, self.n_l, self.k_ranges, self.pmeta)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(children[0], aux[0], aux[1], aux[2], children[1], aux[3])

    def with_k_ranges(self, Wk, k_chunk):
        """The same blocks with, per fine-k chunk, the ODE-node columns [lo, hi) outside which the chunk's rows of the
        k-interpolation matrix Wk (n_kf, n_k_ode) are exactly zero ('cheb_panels': a fine k uses only its panel's
        nodes). The chunk's k interpolation then contracts over those nodes only: the same nonzero products."""
        import numpy as np
        W = np.asarray(Wk)
        rng = []
        for c in range(len(self.meta)):
            nz = np.nonzero(np.any(W[c * k_chunk:(c + 1) * k_chunk] != 0, axis=0))[0]
            rng.append((int(nz[0]), int(nz[-1]) + 1) if nz.size else (0, 1))
        return KernelGroups(self.blocks, self.meta, self.n_l, tuple(rng), self.pblocks, self.pmeta)

    @property
    def shape(self):    # (n chunks, 4): the same leading shape check as a dense kernel_tables array
        return (len(self.meta), 4)

    def col_limit(self, c):
        """The last chi column + 1 that any block of fine-k chunk c reads (0 when all its blocks are empty): the k interpolation of that
        chunk needs the sources on the columns [0, col_limit) only."""
        return max([m[3] for m in self.meta[c] if m[3] > m[2]] or [0])

    def phi_cut(self, c):
        """True when fine-k chunk c has its own (uncut) lensing-potential blocks (phi_full): its shared blocks then serve T and E only."""
        return self.pmeta is not None and self.pmeta[c] is not None

    def phi_col_limit(self, c):
        """The last chi column + 1 that the lensing-potential blocks of chunk c read (phi_cut(c) only)."""
        return max([m[3] for m in self.pmeta[c] if m[3] > m[2]] or [0])

    def kept_fraction(self, n_chi):
        """Fraction of the dense table's elements kept (the separate lensing blocks count as a quarter: one kernel of four)."""
        k = sum((m[1] - m[0]) * (m[3] - m[2]) for c in self.meta for m in c)
        if self.pmeta is not None:
            k += 0.25 * sum((m[1] - m[0]) * (m[3] - m[2]) for c in self.pmeta if c is not None for m in c)
        return k / (len(self.meta) * self.n_l * n_chi)


def _group_rows(t_lo, t_hi, n_groups):
    """Contiguous row groups minimising sum over groups of rows x (union of their [t_lo, t_hi) column ranges), by
    dynamic programming. Rows with an empty range (t_hi <= t_lo) cost nothing. Returns [(l_lo, l_hi, t_lo, t_hi)]."""
    import numpy as np
    n = len(t_lo)
    INF = float("inf")
    best = np.full((n_groups + 1, n + 1), INF); best[0, 0] = 0.0
    arg = np.zeros((n_groups + 1, n + 1), dtype=int)
    for g in range(1, n_groups + 1):
        for j in range(1, n + 1):
            lo, hi = 10**9, -1
            for i in range(j - 1, -1, -1):
                if t_hi[i] > t_lo[i]:
                    lo, hi = min(lo, t_lo[i]), max(hi, t_hi[i])
                v = best[g - 1, i] + (j - i) * max(hi - lo, 0)
                if v < best[g, j]:
                    best[g, j], arg[g, j] = v, i
    g = int(np.argmin(best[1:, n])) + 1
    out, j = [], n
    while g > 0:
        i = arg[g, j]
        rng = [r for r in range(i, j) if t_hi[r] > t_lo[r]]
        out.append((int(i), int(j), int(min(t_lo[r] for r in rng)), int(max(t_hi[r] for r in rng))) if rng
                   else (int(i), int(j), 0, 0))
        j = i
        g -= 1
    return out[::-1]


def _col_groups(keep, n_chi, n_groups, min_cols):
    """Row groups [(l_lo, l_hi, t_lo, t_hi)] of a boolean (n_l, n_chi) keep map: each row spans its first to last kept column, rows grouped by
    _group_rows, every non-empty block at least min_cols columns wide."""
    import numpy as np
    any_ = keep.any(axis=1)
    t_lo = np.where(any_, keep.argmax(axis=1), 0)
    t_hi = np.where(any_, n_chi - keep[:, ::-1].argmax(axis=1), 0)
    groups = _group_rows(t_lo, t_hi, n_groups)
    # at least min_cols chi columns per non-empty block (kept columns beyond the cut are exact table values): a
    # one-column block would make a K = 1 product
    return [(a, b, max(0, min(lo, n_chi - min_cols)), min(n_chi, max(hi, lo + min_cols))) if hi > lo else (a, b, lo, hi)
            for (a, b, lo, hi) in groups]


# Rows per slice of los_kernel_groups' keep map: the float64 magnitudes of one slice of rows exist at a time (about 1 GiB at the
# balanced / accurate grids, 4 x 32 x 500 x 2115 values), instead of the float64 copy of a whole chunk (about 10 GiB, plus its
# absolute value). The keep map is the same, bitwise: the same float64 operations on every element, row by row.
_KEEP_ROWS = 32


@jax.jit
def _keep_rows(Ks, eps):
    """For a slice of rows Ks (4, n, k_chunk, n_chi): (any kernel non-negligible per (row, column): (n, n_chi), the same for kernel 0
    alone: (n, n_chi)); negligible = |K| <= eps * the row's maximum of |K| over (k, chi), in float64."""
    A = jnp.abs(Ks.astype(jnp.float64))
    row = jnp.max(A, axis=(2, 3), keepdims=True)                           # (4, n, 1, 1)
    big = A > eps * row
    return jnp.any(big, axis=(0, 2)), jnp.any(big[0], axis=1)


def los_kernel_groups(kernel_tables, n_groups=4, eps=1e-12, min_cols=64, n_chunks=None, t_max_chunks=None, phi_full=False):
    """KernelGroups from dense los_kernel_tables (nc, 4, n_l, k_chunk, n_chi). An element of kernel q in row l is
    negligible when |K_q[l, m, t]| <= eps * max over (m, t) of |K_q[l]|; a chi column t is kept for row l when any kernel
    is non-negligible there for any k of the chunk, and each row keeps the span from its first to its last kept column.
    The cut changes a transfer function by at most about eps x (row maximum) x (sum of |source| over the dropped columns):
    round-off size at eps = 1e-12.
    kernel_tables may also be a function c -> chunk c's (4, n_l, k_chunk, n_chi) tables, with n_chunks: the dense
    tables then never exist at once (peak memory one chunk plus the kept blocks instead of the whole table).
    t_max_chunks (default None): per chunk, the last chi column + 1 that may be kept (n_chi for no cap): the columns
    beyond are dropped from that chunk's blocks whatever the kernels say. Used with the late taper: a chunk whose modes all lie above
    the taper's k1 has sources only on the early saves, so its later columns multiply zeros.
    phi_full (default False; needs t_max_chunks): the column cut applies to the T and E kernels only. For each chunk that is cut
    (t_max_chunks[c] < n_chi) the lensing-potential projection (kernel 0 on the lensing source) gets its own row groups and chi columns from
    kernel 0 alone, never cut (KernelGroups.pblocks / pmeta); the shared blocks then serve T and E there. Valid with the late taper acting
    on T and E only (late_pp=False): the lensing source keeps its late saves."""
    import numpy as np
    if callable(kernel_tables):
        nc, get = int(n_chunks), kernel_tables
    else:
        nc, get = kernel_tables.shape[0], (lambda c: kernel_tables[c])
    blocks, meta, pblocks, pmeta = [], [], [], []
    for c in range(nc):
        K = get(c)
        n_l, n_chi = K.shape[1], K.shape[3]
        keep, keep0 = np.zeros((n_l, n_chi), bool), np.zeros((n_l, n_chi), bool)
        for l0 in range(0, n_l, _KEEP_ROWS):                               # (n_l, n_chi): per slice of rows (memory)
            k_, k0_ = _keep_rows(K[:, l0:l0 + _KEEP_ROWS], eps)
            keep[l0:l0 + _KEEP_ROWS], keep0[l0:l0 + _KEEP_ROWS] = np.asarray(k_), np.asarray(k0_)
        if t_max_chunks is not None:
            keep = keep.copy()
            keep[:, int(t_max_chunks[c]):] = False
        groups = _col_groups(keep, n_chi, n_groups, min_cols)
        blocks.append(tuple(jax.block_until_ready(K[:, a:b, :, lo:hi]) for (a, b, lo, hi) in groups if hi > lo))
        meta.append(tuple(groups))
        if phi_full:
            if t_max_chunks is None:
                raise ValueError("phi_full needs t_max_chunks")
            if int(t_max_chunks[c]) < n_chi:     # a cut chunk: the lensing kernel on all its non-negligible columns, on its own groups
                kp = keep0                                                     # (n_l, n_chi), kernel 0 alone
                pg = _col_groups(kp, n_chi, n_groups, min_cols)
                pblocks.append(tuple(jax.block_until_ready(K[0, a:b, :, lo:hi]) for (a, b, lo, hi) in pg if hi > lo))
                pmeta.append(tuple(pg))
            else:
                pblocks.append(()); pmeta.append(None)
        del K
    if phi_full:
        return KernelGroups(tuple(blocks), tuple(meta), n_l, None, tuple(pblocks), tuple(pmeta))
    return KernelGroups(tuple(blocks), tuple(meta), n_l)


_K_SPLIT = False   # los_cl_chi_nodes' k_split default (e2e_kernel E2E_LOS_KSPLIT=1 sets it)
# E2E_LOS_LATE_FOLD=1 (opt-in; None: unchanged): the per-chunk kinds of the late taper on the dense-table route
# with k_split, set by e2e_kernel at statics time from the fixed fine-k grid (late_fold_kinds). A chunk whose modes all have s(k) = 1
# ('full') takes its tapered sources as W @ (S keep) (the keep mask applied to the node sources once per call), so the elementwise
# pass over its interpolated sources disappears; a chunk with s = 0 ('none') skips the mask (it is 1 there); a 'mixed' chunk is
# unchanged. Equal to the masked route bitwise: s is exactly 0 or 1 there and keep is 0 or 1.
_LATE_FOLD = None


def late_fold_kinds(k_fine, k_chunk, late_k0, late_k1=None):
    """Per fine-k chunk (padded as los_cl_chi_nodes pads): 'none' (s(k) = 0 for every mode), 'full' (s = 1) or 'mixed', with
    _late_mask's step s(k). numpy, static."""
    import numpy as np
    kf = np.asarray(k_fine, dtype=np.float64)
    n_pad = (-kf.shape[0]) % int(k_chunk)
    kp = np.concatenate([kf, np.full(n_pad, kf[-1])]).reshape(-1, int(k_chunk))
    k1 = 2.0 * late_k0 if late_k1 is None else late_k1
    s = np.sin(0.5 * np.pi * np.clip((kp - late_k0) / (k1 - late_k0), 0.0, 1.0)) ** 2
    return tuple("none" if np.all(r == 0.0) else "full" if np.all(r == 1.0) else "mixed" for r in s)


def los_cl_chi_nodes(s_nodes, Wk, k_fine, chi, w, ells_compute, bessel_eval, wkPk, k_chunk=250,
                     proj_dtype=None, proj_precision=None, kernel_tables=None, k_split=None, late_k0=None, late_keep=None, late_k1=None, late_pp=False):
    """los_transfer_chi_nodes followed by the k integrals of the C_l, chunk by chunk (opt-in).

    Returns (I_TT, I_EE, I_TE, I_pp), each (n_l,): sum over fine k of wkPk(k) times Delta_T^2, Delta_E^2,
    Delta_T Delta_E and Delta_phi^2, where wkPk = (Simpson weights in ln k, k_simpson_weights) x P(k). These equal
    assembly's _simpson_integrate(P Delta^2, ln k) to round-off (the same weights; the additions are grouped by fine-k
    chunk). The (n_l, n_kf) transfer functions are never formed: each chunk's (n_l, k_chunk) block is squared and summed
    as soon as it exists, so a batch's line of sight needs memory for one chunk, not for all fine k.

    With kernel_tables (los_kernel_tables, in proj_dtype) the chunk loop is unrolled in Python, so each chunk's tables are
    a static slice of the hoisted array (no per-call copy of the 4 n_l k_chunk n_chi block); without them the kernels are
    built per chunk inside a jax.lax.scan, as los_transfer_chi_nodes does. kernel_tables may also be a KernelGroups
    (los_kernel_groups): each chunk's kernels only on their non-negligible (multipole rows x chi columns) blocks.
    k_split (default None = the module switch _K_SPLIT, False): the k interpolation of each chunk as five products, one per source, instead of one product
    whose (5, k_chunk, n_chi) result is then sliced per source.
    late_k0 / late_keep / late_k1 / late_pp (default None / False): the late taper of los_transfer_chi_nodes, applied to every
    chunk's k-interpolated sources. With KernelGroups built with t_max_chunks (los_kernel_groups) the chunks above late_k1 read only the
    columns [0, col_limit): the k interpolation and the blocks skip the dropped late saves (needs late_pp=True, and the mask must be zero
    there for the chunk's modes, which holds by construction for those chunks).
    Other arguments as los_transfer_chi_nodes."""
    il_all = _multipole_rows(ells_compute)
    n_k, n_chi = k_fine.shape[0], chi.shape[0]
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    Wp = jnp.concatenate([Wk, jnp.zeros((n_pad, Wk.shape[1]), Wk.dtype)])
    qp = jnp.concatenate([wkPk, jnp.zeros((n_pad,), wkPk.dtype)])          # padded points carry zero weight
    nc = kp.shape[0] // k_chunk
    kc, Wc, qc = kp.reshape(nc, k_chunk), Wp.reshape(nc, k_chunk, Wk.shape[1]), qp.reshape(nc, k_chunk)
    if proj_dtype is None:
        es, src = jnp.einsum, s_nodes
        ces = es
    else:
        _prec = _proj_precision(proj_precision)
        es = lambda *a: jnp.einsum(*a, precision=_prec)
        ces = _chi_contraction(es, proj_precision)
        src, Wc = s_nodes.astype(proj_dtype), Wc.astype(proj_dtype)
    out_dt = s_nodes.dtype

    def sums(a, q, J, Jd, Jdd, Jx2):
        if proj_dtype is not None:
            J, Jd, Jdd, Jx2 = (x.astype(proj_dtype) for x in (J, Jd, Jdd, Jx2))
        T = (ces('lmt,mt->lm', J, a[0]) + ces('lmt,mt->lm', Jd, a[1])
             + ces('lmt,mt->lm', Jdd, a[2])).astype(out_dt)
        E = ces('lmt,mt->lm', Jx2, a[3]).astype(out_dt)
        P = ces('lmt,mt->lm', J, a[4]).astype(out_dt)
        # reductions, not dot products
        return jnp.stack([jnp.sum(T * T * q, axis=-1), jnp.sum(E * E * q, axis=-1), jnp.sum(T * E * q, axis=-1),
                          jnp.sum(P * P * q, axis=-1)])   # (4, rows)

    def sums_te(a, q, J, Jd, Jdd, Jx2):
        # sums without the lensing channel (a column-cut chunk whose lensing projection has its own blocks): rows TT, EE, TE
        if proj_dtype is not None:
            J, Jd, Jdd, Jx2 = (x.astype(proj_dtype) for x in (J, Jd, Jdd, Jx2))
        T = (ces('lmt,mt->lm', J, a[0]) + ces('lmt,mt->lm', Jd, a[1])
             + ces('lmt,mt->lm', Jdd, a[2])).astype(out_dt)
        E = ces('lmt,mt->lm', Jx2, a[3]).astype(out_dt)
        return jnp.stack([jnp.sum(T * T * q, axis=-1), jnp.sum(E * E * q, axis=-1), jnp.sum(T * E * q, axis=-1)])   # (3, rows)

    def sums_p(a4, q, J):
        if proj_dtype is not None:
            J = J.astype(proj_dtype)
        P = ces('lmt,mt->lm', J, a4).astype(out_dt)
        return jnp.sum(P * P * q, axis=-1)                                          # (rows,)

    k_split = _K_SPLIT if k_split is None else k_split
    if k_split:
        srcs = [src[i] for i in range(5)]                             # sliced once per call, not per chunk

    def kint(W, sc=None):
        if k_split and sc is None:
            return [es('mk,kt->mt', W, x) for x in srcs]
        return es('mk,ckt->cmt', W, src if sc is None else sc)       # (5, m, n_chi)

    def one(W, q, J, Jd, Jdd, Jx2, k=None):
        a = kint(W)
        if late_keep is not None:
            a = _late_mask(a, k, late_k0, late_keep, late_k1, late_pp)
        return sums(a, q, J, Jd, Jdd, Jx2)

    def _after(x, dep):
        """x, made to wait for dep (jax.lax.optimization_barrier): the unrolled chunks then run one after another, so
        only one chunk's k-interpolated sources (B x 5 x k_chunk x n_chi) exist at a time; without it the compiler may
        compute every chunk's k interpolation first."""
        return jax.lax.optimization_barrier((x, dep))[0]

    if isinstance(kernel_tables, KernelGroups):
        if len(kernel_tables.meta) != nc or kernel_tables.n_l != ells_compute.shape[0]:
            raise ValueError(f"KernelGroups of {len(kernel_tables.meta)} chunks / {kernel_tables.n_l} rows do not match "
                             f"{nc} chunks of {k_chunk} / {ells_compute.shape[0]} multipoles")
        acc = None
        for c in range(nc):
            sc = src if acc is None else _after(src, acc)
            hi = kernel_tables.col_limit(c) if late_keep is not None else n_chi   # the chunk's blocks read the columns [0, hi) only
            pcut = kernel_tables.phi_cut(c)                              # lensing projection on its own blocks (T and E only here)
            if pcut:
                if late_keep is None or late_pp:
                    raise ValueError("KernelGroups with separate lensing blocks need the late taper with late_pp=False")
                sc4, sc = sc[4], sc[:4]
            if hi < n_chi:                                               # (with the late taper: the interpolation skips the rest)
                sc = sc[:, :, :hi]
            if k_split:
                Wd = Wc[c] if acc is None else _after(Wc[c], acc)
                a = ([es('mk,kt->mt', Wd, x[:, :hi]) for x in (srcs[:4] if pcut else srcs)] if hi < n_chi else
                     ([es('mk,kt->mt', Wd, x) for x in srcs[:4]] if pcut else kint(Wd)))
            elif kernel_tables.k_ranges is None:
                a = es('mk,ckt->cmt', Wc[c], sc)
            else:
                k0, k1 = kernel_tables.k_ranges[c]
                a = es('mk,ckt->cmt', Wc[c][:, k0:k1], sc[:, k0:k1])
            if pcut and not k_split:
                a = list(a)
            if late_keep is not None:
                a = _late_mask(a, kc[c], late_k0, late_keep[:hi] if hi < n_chi else late_keep, late_k1, late_pp)
            parts, bi = [], 0
            if pcut:
                # column-cut chunk with the lensing source untapered (phi_full): T and E from the cut blocks, the lensing potential from its own
                # uncut blocks; the lensing source is interpolated on its own columns [0, hip)
                hip = kernel_tables.phi_col_limit(c)
                if k_split:
                    a4 = es('mk,kt->mt', Wd, srcs[4][:, :hip])
                elif kernel_tables.k_ranges is None:
                    a4 = es('mk,kt->mt', Wc[c], sc4[:, :hip])
                else:
                    a4 = es('mk,kt->mt', Wc[c][:, k0:k1], sc4[k0:k1, :hip])
            for (l0, l1, t0, t1) in kernel_tables.meta[c]:
                if t1 <= t0:
                    parts.append(jnp.zeros((3 if pcut else 4, l1 - l0), out_dt))   # a cut chunk's T/E parts have 3 channel rows (pp comes after)
                    continue
                Kb = kernel_tables.blocks[c][bi]; bi += 1
                # the chi slice is materialised before the products (optimization_barrier), so that it is not fused into the GEMM
                if pcut:
                    ab = [jax.lax.optimization_barrier(x[:, t0:t1]) for x in a] if (t0, t1) != (0, hi) else list(a)
                    parts.append(sums_te(ab, qc[c], Kb[0], Kb[1], Kb[2], Kb[3]))
                    continue
                if (t0, t1) == (0, n_chi):
                    ab = a
                elif k_split:
                    ab = [jax.lax.optimization_barrier(x[:, t0:t1]) for x in a]
                else:
                    ab = jax.lax.optimization_barrier(a[:, :, t0:t1])
                parts.append(sums(ab, qc[c], Kb[0], Kb[1], Kb[2], Kb[3]))
            r = jnp.concatenate(parts, axis=1)
            if pcut:
                pp, pi = [], 0
                for (l0, l1, t0, t1) in kernel_tables.pmeta[c]:
                    if t1 <= t0:
                        pp.append(jnp.zeros((l1 - l0,), out_dt))
                        continue
                    Jp = kernel_tables.pblocks[c][pi]; pi += 1
                    ab4 = jax.lax.optimization_barrier(a4[:, t0:t1]) if (t0, t1) != (0, hip) else a4
                    pp.append(sums_p(ab4, qc[c], Jp))
                r = jnp.concatenate([r, jnp.concatenate(pp)[None, :]], axis=0)     # (4, n_l): rows TT, EE, TE from the cut blocks, pp from its own
            acc = r if acc is None else acc + r
    elif kernel_tables is not None:
        if kernel_tables.shape[:2] != (nc, 4):
            raise ValueError(f"kernel_tables shape {kernel_tables.shape} does not match {nc} chunks of {k_chunk}")
        fold = _LATE_FOLD if (late_keep is not None and k_split) else None      # E2E_LOS_LATE_FOLD (opt-in)
        if fold is not None:
            if len(fold) != nc:
                raise ValueError(f"E2E_LOS_LATE_FOLD: {len(fold)} chunk kinds for {nc} chunks of {k_chunk}")
            kf_ = late_keep.astype(srcs[0].dtype)
            srcs_keep = [srcs[i] * kf_ for i in range(4)] + [srcs[4] * kf_ if late_pp else srcs[4]]   # once per call
        acc = None
        for c in range(nc):
            kind = None if fold is None else fold[c]
            if k_split:
                Wd = Wc[c] if acc is None else _after(Wc[c], acc)
                a = [es('mk,kt->mt', Wd, x) for x in srcs_keep] if kind == "full" else kint(Wd)
            else:
                a = kint(Wc[c], src if acc is None else _after(src, acc))
            if late_keep is not None and kind not in ("full", "none"):
                a = _late_mask(a, kc[c], late_k0, late_keep, late_k1, late_pp)
            r = sums(a, qc[c], kernel_tables[c, 0], kernel_tables[c, 1], kernel_tables[c, 2], kernel_tables[c, 3])
            acc = r if acc is None else acc + r
    else:
        def body(acc, xs):
            k, W, q = xs
            J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
            return acc + one(W, q, J, Jd, Jdd, Jx2, k), None
        acc, _ = jax.lax.scan(body, jnp.zeros((4, ells_compute.shape[0]), out_dt), (kc, Wc, qc))
    return acc[0], acc[1], acc[2], acc[3]


def attach_chi_static(static_args, chi, *, k_interp='cheb', k_chunk=250):
    """Add the shared-chi line-of-sight inputs to compute_cls_e2e's static_args (in place, returned):
    los_chi, its Simpson weights, the k-interpolation matrix from the shared ODE nodes to the shared fine k,
    the k chunk. Checks that the Bessel table bound covers k_fine[-1] * chi.max()."""
    import numpy as np
    chi = np.asarray(chi, dtype=float)
    if not (chi.ndim == 1 and np.all(np.diff(chi) < 0)):
        raise AssertionError("chi must be strictly descending (tau ascending)")
    kf = jnp.asarray(static_args['k_fine_shared']); ka = jnp.asarray(static_args['k_arr_shared'])
    xneed = float(kf[-1]) * float(chi.max()) + 2.0
    xmax = static_args.get('bessel_xmax_shared')
    if xmax is not None and float(xmax) < xneed:
        raise ValueError(f"Bessel table bound {float(xmax):.1f} < k_fine[-1] * chi_max + 2 = {xneed:.1f}")
    static_args['los_chi'] = chi
    static_args['los_chi_w'] = np.asarray(chi_simpson_weights(chi))
    static_args['los_Wk'] = np.asarray(k_interp_matrix(jnp.log(kf), jnp.log(ka), k_interp))
    static_args['los_k_chunk'] = int(k_chunk)
    return static_args
