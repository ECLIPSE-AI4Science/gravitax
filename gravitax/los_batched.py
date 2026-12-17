"""Line-of-sight tangents as extra columns of one projection (opt-in).

The shared-chi line of sight (los_gemm.los_cl_chi_nodes) is LINEAR in the sources s (the ODE-node sources on the chi grid):
Delta(l, k) = sum_t K(l, k, t) sum_j Wk(k, j) s(j, t), with K, Wk and the chi weights independent of the cosmology and of
the parameters. The C_l is quadratic in Delta and linear in q = wk P_R(A_s, n_s): I = sum_k q Delta^2. So along a direction d

    dI = sum_k [ dq Delta^2 + 2 q Delta dDelta ],   dDelta = projection of ds (the SAME linear map).

Differentiating through the projection computes the primal and every tangent as separate contractions. Here the primal sources and the n_t tangent sources of every cosmology are stacked as columns of one batch,
B (1 + n_t) columns, and every kernel is contracted with all of them in ONE matrix-matrix product per chunk of fine k.
The result equals the derivative of the same pipeline by automatic differentiation.

los_cl_chi_nodes_jvp is the projection step (sources and their tangents in, C_l k-integrals and their tangents out).
The parts of the post that are NOT linear in the sources (the nonlinear-lensing table, the Limber C_L^pp tail, the
interpolation to every multipole) stay under automatic differentiation: pre_tangents.post_jvp_batched wires the three steps.

Precision: proj_dtype / proj_precision as in los_gemm.los_transfer_chi_nodes, plus 'bf16x3' (three bfloat16 products with
float32 accumulation, opt-in, needs proj_dtype float32). Every chi sum here has at least 2 columns (the primal and one tangent).
"""
import jax
import jax.numpy as jnp

from gravitax.los_gemm import _kernels


def simpson_weights(x):
    """Weights w (n,) with sum_j w_j y_j = assembly._simpson_integrate(y, x) (same panels, trapezoid on the last panel for
    even n), built in O(n) (los_gemm.k_simpson_weights forms an n x n identity)."""
    n = x.shape[0]
    n_pairs = (n - 1) // 2
    i0 = jnp.arange(n_pairs) * 2
    h1 = x[i0 + 1] - x[i0]
    h2 = x[i0 + 2] - x[i0 + 1]
    w0 = (h1 + h2) / 6.0 * (2.0 - h2 / h1)
    w1 = (h1 + h2) / 6.0 * (h1 + h2) ** 2 / (h1 * h2)
    w2 = (h1 + h2) / 6.0 * (2.0 - h1 / h2)
    w = jnp.zeros(n, x.dtype).at[i0].add(w0).at[i0 + 1].add(w1).at[i0 + 2].add(w2)
    if n % 2 == 0:
        h = x[-1] - x[-2]
        w = w.at[-2].add(0.5 * h).at[-1].add(0.5 * h)
    return w


def precision_of(name):
    """Dot precision of the projection: None (JAX default), 'highest', 'tf32x3', 'bf16x3'."""
    if name is None:
        return None
    if name == "highest":
        return jax.lax.Precision.HIGHEST
    if name == "tf32x3":
        return jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3
    if name == "bf16x3":
        return jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3
    raise ValueError(f"proj_precision={name!r} not in None / 'highest' / 'tf32x3' / 'bf16x3'")


def compare_jvp(U, Ud, U0, Ud0, rtol=1e-10, floor=1e-6):
    """Compare the batched route with the automatic derivative of the post (values and derivatives of the unlensed spectra).
    Derivatives Ud, Ud0 (n_dir, B, 4, n_l): over every entry whose reference exceeds floor times the maximum of its row (one
    direction, cosmology and spectrum along l), the relative difference |Ud - Ud0| / |Ud0|; values U, U0 (B, 4, n_l): the
    difference over the row maximum. ok = every one within rtol. Host arrays (numpy); returns a dict of floats."""
    import numpy as np
    U, Ud, U0, Ud0 = (np.asarray(x) for x in (U, Ud, U0, Ud0))
    rowmax = np.max(np.abs(Ud0), axis=-1, keepdims=True)
    sel = np.abs(Ud0) > floor * rowmax
    rel = np.where(sel, np.abs(Ud - Ud0) / np.where(sel, np.abs(Ud0), 1.0), 0.0)
    vrel = np.abs(U - U0) / np.max(np.abs(U0), axis=-1, keepdims=True)
    worst = np.unravel_index(int(np.argmax(rel)), rel.shape)
    return dict(ok=bool(np.all(np.isfinite(Ud)) and rel.max() <= rtol and vrel.max() <= rtol), rtol=rtol, floor=floor,
                entries=int(sel.sum()), entries_total=int(sel.size), max_rel_derivative=float(rel.max()),
                worst_entry=[int(i) for i in worst], median_rel_derivative=float(np.median(rel[sel])) if sel.any() else 0.0,
                max_rel_value=float(vrel.max()), finite=bool(np.all(np.isfinite(Ud)) and np.all(np.isfinite(U))))


def los_cl_chi_nodes_jvp(s_nodes, ds_nodes, Wk, k_fine, chi, w, ells_compute, bessel_eval, q, dq, k_chunk=250,
                         proj_dtype=None, proj_precision=None, kernel_tables=None, late=None, keep=None, stretch=None):
    """C_l k-integrals of B cosmologies and their derivatives in n_d directions, from one batched projection.

    s_nodes   (B, 5, n_ode, n_chi)       sources at the ODE nodes on the chi grid, channels (j0, lens, j1, j2, E): dead points
                                         zeroed and the lensing weight applied (the order differs from los_gemm's, which is
                                         (j0, j1, j2, E, lens): the two channels that use the J kernel sit side by side)
    ds_nodes  (B, n_t, 5, n_ode, n_chi)  their tangents in the FIRST n_t directions (n_t may be 0)
    q         (B, n_kf)                  wk P_R(k): Simpson weights in ln k times the primordial spectrum
    dq        (B, n_d, n_kf)             its tangents in all n_d >= n_t directions. Directions n_t .. n_d - 1 have a zero
                                         source tangent: the caller supplies zero source tangents there; they cost no projection
    Wk, k_fine, chi, w, ells_compute, bessel_eval, k_chunk, proj_dtype, proj_precision, kernel_tables: as
    los_gemm.los_cl_chi_nodes (kernel_tables: the dense hoisted array).
    late = (late_k0, late_k1 or None, late_pp) and keep (B, n_chi) (default None = unchanged): the late taper of los_gemm._late_mask on the
    k-interpolated sources of the primal and of every tangent column (the mask is constant, so the tangent columns carry it too): T and E channels times
    1 + s(k) (keep - 1), the lensing channel only with late_pp.
    stretch = dict(s=(B,), ds=(B, n_t), interp=f) (default None = unchanged; E2E_CHI_STRETCH): cosmology b interpolates its ODE-node
    sources to the physical wave numbers k / s_b with its own matrix W_b = f(ln k - ln s_b) (m, n_ode) instead of the shared Wk (not read then), and the
    tangent of the k-interpolated source in direction d is W_b dsrc_d + ds[b, d] (dW_b/ds) src_b: s_nodes (and ds_nodes) must already carry the factor s
    (post_jvp_batched's prep does it).
    Returns I (B, 4, n_l) = sum_k q Delta^2 for (TT, EE, TE, pp), and dI (B, n_d, 4, n_l): the same sums, and the derivatives
    of those sums, which the unlensed C_l are linear in (norm factors, the interpolation to every l).
    """
    B, _, n_ode, n_chi = s_nodes.shape
    n_t = ds_nodes.shape[1]
    n_d = dq.shape[1]
    if not (n_t <= n_d and ds_nodes.shape[:1] == (B,)):
        raise AssertionError((ds_nodes.shape, dq.shape))
    n_l, n_k = ells_compute.shape[0], k_fine.shape[0]
    il_all = jnp.arange(n_l)
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    Wp = jnp.concatenate([Wk, jnp.zeros((n_pad, n_ode), Wk.dtype)])
    qp = jnp.concatenate([q, jnp.zeros((B, n_pad), q.dtype)], axis=1)                    # padded points carry zero weight
    dqp = jnp.concatenate([dq, jnp.zeros((B, n_d, n_pad), dq.dtype)], axis=2)
    nc = kp.shape[0] // k_chunk
    kc, Wc = kp.reshape(nc, k_chunk), Wp.reshape(nc, k_chunk, n_ode)
    qc = jnp.moveaxis(qp.reshape(B, nc, k_chunk), 1, 0)                                  # (nc, B, m)
    dqc = jnp.moveaxis(dqp.reshape(B, n_d, nc, k_chunk), 2, 0)                           # (nc, B, n_d, m)
    cols = 1 + n_t
    src = jnp.concatenate([s_nodes[:, None], ds_nodes], axis=1).reshape(B * cols, 5, n_ode, n_chi)
    if proj_dtype is None:
        es = jnp.einsum
    else:
        _prec = precision_of(proj_precision)
        es = lambda *a: jnp.einsum(*a, precision=_prec)
        src, Wc = src.astype(proj_dtype), Wc.astype(proj_dtype)
    out_dt = s_nodes.dtype
    if proj_dtype is None and proj_precision is not None:
        raise ValueError("proj_precision needs proj_dtype")
    if proj_precision == "bf16x3" and B * cols < 2:
        raise ValueError("bf16x3 needs at least 2 columns (B (1 + n_t) >= 2)")
    if kernel_tables is not None and hasattr(kernel_tables, "blocks"):   # KernelGroups also has a .shape
        raise NotImplementedError("This configuration is not available in this release.")
    if kernel_tables is not None and kernel_tables.shape[:2] != (nc, 4):
        raise ValueError(f"kernel_tables shape {kernel_tables.shape} does not match {nc} chunks of {k_chunk}")

    def moments(x, y, dx, dy, qk, dqk):
        """sum_m q x y (B, l) and its derivatives (B, n_d, l); x, y (B, l, m), dx, dy (B, n_t, l, m). Reductions, not dot
        products."""
        xy = x * y
        prim = jnp.sum(xy * qk[:, None, :], axis=-1)
        tan = jnp.sum(xy[:, None] * dqk[:, :, None, :], axis=-1)
        if n_t:
            t = dx * y[:, None] + x[:, None] * dy
            tan = tan.at[:, :n_t].add(jnp.sum(t * qk[:, None, None, :], axis=-1))
        return prim, tan

    def body(acc, xs):
        if kernel_tables is None:
            k, W, qk, dqk = xs
            J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
        else:
            k, W, qk, dqk, Kt = xs
            J, Jd, Jdd, Jx2 = Kt[0], Kt[1], Kt[2], Kt[3]
        if proj_dtype is not None:
            J, Jd, Jdd, Jx2 = (x.astype(proj_dtype) for x in (J, Jd, Jdd, Jx2))
        if stretch is None:
            a = es("mk,xckt->xcmt", W, src)                                # (B cols, 5, m, n_chi), channels (j0, lens, j1, j2, E)
        else:
            lnk = jnp.log(k)
            Wb = jax.vmap(lambda s_: stretch["interp"](lnk - jnp.log(s_)))(stretch["s"])                                   # (B, m, n_ode)
            dWb = jax.vmap(lambda s_: jax.jvp(lambda u: stretch["interp"](lnk - jnp.log(u)), (s_,), (1.0,))[1])(stretch["s"])
            if proj_dtype is not None:
                Wb, dWb = Wb.astype(proj_dtype), dWb.astype(proj_dtype)
            src5 = src.reshape(B, cols, 5, n_ode, n_chi)
            a5 = es("bmk,bcxkt->bcxmt", Wb, src5)
            if n_t:
                extra = es("bmk,bxkt->bxmt", dWb, src5[:, 0])
                a5 = a5.at[:, 1:].add(stretch["ds"].astype(a5.dtype)[:, :, None, None, None] * extra[:, None])
            a = a5.reshape(B * cols, 5, k_chunk, n_chi)
        if late is not None:
            k0, k1, pp = late
            k1 = 2.0 * k0 if k1 is None else k1
            sk = jnp.sin(0.5 * jnp.pi * jnp.clip((k - k0) / (k1 - k0), 0.0, 1.0)) ** 2                                    # (m,)
            mk = 1.0 + sk[None, :, None] * (keep[:, None, :] - 1.0)                                                         # (B, m, n_chi)
            ones = jnp.ones_like(mk)
            fac = jnp.stack([mk, mk if pp else ones, mk, mk, mk], axis=1).astype(a.dtype)                                  # channels (j0, lens, j1, j2, E)
            a = (a.reshape(B, cols, 5, k_chunk, n_chi) * fac[:, None]).reshape(B * cols, 5, k_chunk, n_chi)
        JP = es("lmt,xcmt->xclm", J, a[:, 0:2])                           # J kernel on j0 and on the lensing source
        T = JP[:, 0] + es("lmt,xmt->xlm", Jd, a[:, 2]) + es("lmt,xmt->xlm", Jdd, a[:, 3])
        Em = es("lmt,xmt->xlm", Jx2, a[:, 4])
        T, Em, P = (x.astype(out_dt).reshape(B, cols, n_l, k_chunk) for x in (T, Em, JP[:, 1]))
        T0, E0, P0 = T[:, 0], Em[:, 0], P[:, 0]
        dT, dE, dP = T[:, 1:], Em[:, 1:], P[:, 1:]
        parts = (moments(T0, T0, dT, dT, qk, dqk), moments(E0, E0, dE, dE, qk, dqk), moments(T0, E0, dT, dE, qk, dqk),
                 moments(P0, P0, dP, dP, qk, dqk))
        I = jnp.stack([p[0] for p in parts], axis=1)                       # (B, 4, l)
        dI = jnp.stack([p[1] for p in parts], axis=2)                      # (B, n_d, 4, l)
        return (acc[0] + I, acc[1] + dI), None

    xs = (kc, Wc, qc, dqc) if kernel_tables is None else (kc, Wc, qc, dqc, kernel_tables)
    acc0 = (jnp.zeros((B, 4, n_l), out_dt), jnp.zeros((B, n_d, 4, n_l), out_dt))
    (I, dI), _ = jax.lax.scan(body, acc0, xs)
    return I, dI
