"""The four lensing correlation sums of compute_lensed_cls_batch as one Pallas kernel (opt-in).

Why: the sums xi(theta, b) = sum_l fac(l, b) M(l, theta, b) have per-element kernels X000 = exp(-l(l+1) sigma^2(theta, b)/4)
and the products with twelve Wigner tables. Each program owns a (theta block x
cosmology block) tile, keeps the four accumulators in registers, and walks l once, reading one row of each table per l.

Same expressions as lensing.compute_lensed_cls_batch; the sums over l are taken in order of l (agrees to round-off).
xi_pallas(..., interpret=True) runs the same kernel on the CPU (tests)."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

REC_BLOCK = 8   # xi_pallas(rec=True): multipoles per exact restart of the exp recurrence
_NAMES = ('P', 'd11', 'dm11', 'd22', 'd2m2', 'd20', 'd13', 'd1m3', 'd3m3', 'd04', 'd2m4', 'd4m4')


def stack_tables(tables):
    """(lmax + 1, 12, ntheta) float64: the twelve Wigner tables of lensing_tables, row l contiguous (hoist it)."""
    return jnp.stack([tables[k] for k in _NAMES], axis=1)


def _per_l(ll1):
    """(lmax + 1, 8) per-multipole constants: l(l+1), the three root factors, l root factor, keep (l >= 2), 8/l(l+1),
    1/sqrt(l(l+1)) (with compute_lensed_cls's l(l+1) -> 1 guard at l = 0)."""
    L = jnp.arange(ll1.shape[0], dtype=jnp.float64)
    s = jnp.where(ll1 > 0, ll1, 1.0)
    return jnp.stack([ll1, jnp.sqrt(jnp.maximum(ll1 - 2.0, 0.0)), jnp.sqrt(jnp.maximum(ll1 - 6.0, 0.0)),
                      jnp.sqrt(jnp.maximum(ll1 - 12.0, 0.0)), jnp.sqrt(jnp.maximum(ll1 * (ll1 - 2.0), 0.0)),
                      jnp.where(L >= 2.0, 1.0, 0.0), 8.0 / s, 1.0 / jnp.sqrt(s)], axis=1)


def _kernel(tab_ref, fac_ref, lc_ref, sig_ref, cg_ref, out_ref, *, n_l, TB, BB, rec):
    j = pl.program_id(0)
    i = pl.program_id(1)
    t0, b0 = i * TB, j * BB
    s, c = sig_ref[...], cg_ref[...]
    W = _powers(s)                                   # the l-independent exponentials, once per tile

    def step(l, acc, E=None):
        consts = tuple(lc_ref[l, q] for q in range(8))
        T = [tab_ref[l, q, pl.ds(t0, TB)][:, None] for q in range(12)]
        f = [fac_ref[l, q, pl.ds(b0, BB)][None, :] for q in range(3)]
        M = _terms(s, c, *consts, T, E=E, W=W)
        fk = (f[0], f[1], f[1], f[2])                # TT: f_TT; QpU, QmU: f_EE; TE: f_TE
        return tuple(acc[k] + fk[k] * M[k] for k in range(4))

    acc = (jnp.zeros((TB, BB), jnp.float64),) * 4
    if not rec:
        acc = jax.lax.fori_loop(0, n_l, lambda l, a: step(l, a), acc)
    else:
        neg_s = -s
        u = jnp.exp(neg_s)
        nblk = n_l // REC_BLOCK

        def block(bk, a):                            # exact exp at the start of each block of REC_BLOCK multipoles
            l0 = bk * REC_BLOCK
            lf = l0.astype(jnp.float64)
            E = jnp.exp(-0.5 * lf * (lf + 1.0) * s)  # exp(-L s/2) at l0
            v = jnp.exp(-(lf + 1.0) * s)             # E(l + 1) / E(l) at l0
            for q in range(REC_BLOCK):
                a = step(l0 + q, a, E)
                E = E * v
                v = v * u
            return a
        acc = jax.lax.fori_loop(0, nblk, block, acc)
        acc = jax.lax.fori_loop(nblk * REC_BLOCK, n_l, lambda l, a: step(l, a), acc)
    for q in range(4):
        out_ref[q, :, :] = acc[q]


def _launch(kernel, n_out, tab_stack, fac_list, ll1, sig_list, TB, BB, num_warps, interpret):
    """Shared pallas_call of the primal and tangent kernels. fac_list: (lmax + 1, B) arrays in groups of three (one group
    for the sums, two for sums and tangents), sig_list: (ntheta, B) arrays; B is padded to a multiple of BB with zeros."""
    nl, B = fac_list[0].shape
    nt = sig_list[0].shape[0]
    if nt % TB:
        raise ValueError(f"ntheta = {nt} must be a multiple of TB = {TB}")
    Bp = -(-B // BB) * BB
    pad = lambda a: jnp.pad(a, ((0, 0), (0, Bp - B)))
    facs = [jnp.stack([pad(f) for f in fac_list[g:g + 3]], axis=1) for g in range(0, len(fac_list), 3)]
    sigs = [pad(a) for a in sig_list]
    lc = _per_l(ll1)
    full3 = pl.BlockSpec(tab_stack.shape, lambda j, i: (0, 0, 0))
    fac_spec = pl.BlockSpec(facs[0].shape, lambda j, i: (0, 0, 0))
    tile = pl.BlockSpec((TB, BB), lambda j, i: (i, j))
    in_specs = [full3] + [fac_spec] * len(facs) + [pl.BlockSpec(lc.shape, lambda j, i: (0, 0))] + [tile] * len(sigs)
    cp = None
    if not interpret:
        from jax.experimental.pallas import triton as plgpu
        cp = plgpu.CompilerParams(num_warps=num_warps)
    call = pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct((n_out, nt, Bp), jnp.float64), grid=(Bp // BB, nt // TB),
        in_specs=in_specs, out_specs=pl.BlockSpec((n_out, TB, BB), lambda j, i: (0, i, j)),
        interpret=interpret, compiler_params=cp)
    return call(tab_stack, *facs, lc, *sigs)[:, :, :B]


@functools.partial(jax.jit, static_argnames=("TB", "BB", "num_warps", "interpret", "rec"))
def xi_pallas(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tab_stack, TB=32, BB=8, num_warps=4, interpret=False, rec=False):
    """(xi_TT, xi_QpU, xi_QmU, xi_TE), each (ntheta, B), as lensing._xi_fused, by one Pallas kernel.
    fac_* (lmax + 1, B); sigma2, Cg2 (ntheta, B); ll1 (lmax + 1,); tab_stack = stack_tables(tables) (lmax + 1, 12,
    ntheta). ntheta must be a multiple of TB; B is padded to a multiple of BB (zero factors; padded columns dropped).

    The sums are the lensed-minus-unlensed correlation functions (the form of lensing_corr.corr_functions 'dxi'), with
    exp(-l(l+1) sigma^2/2) from one expm1 per multipole (the l-independent exponentials once per tile).
    rec=True: that exponential by a two-multiply recurrence in l instead of one expm1 per l, restarted exactly every
    REC_BLOCK multipoles (so the error does not grow with l).
    The l = 0, 1 rows: the kernel's brackets are not masked there; fac is zero at l = 0, 1 (no input there), so
    they contribute nothing."""
    kern = functools.partial(_kernel, n_l=fac_tt.shape[0], TB=TB, BB=BB, rec=rec)
    out = _launch(kern, 4, tab_stack, [fac_tt, fac_ee, fac_te], ll1, [sigma2, Cg2], TB, BB, num_warps, interpret)
    return out[0], out[1], out[2], out[3]


# ------------------------------------------------------------------------------------------------- tangent (jvp)
# Derivative of the four sums, so that the Pallas
# lensing is differentiable. xi_k(theta, b) = sum_l f_k(l, b) M_k(l; s, c) with s = sigma^2(theta, b),
# c = C_gl,2(theta, b). Its tangent: sum_l [ fdot_k M_k + f_k (dM_k/ds sdot + dM_k/dc cdot) ]. The l-sum structure is
# written out here; the per-element derivative of M_k (an elementwise expression in s and c) is jax.jvp of _terms inside
# the kernel body, which traces to elementwise primitives only. Tangents with respect to the tables and l(l+1) are not
# formed (they are constants of the call).

def _powers(s):
    """The l-independent factors of the kernels, from sigma^2 (a tile): w^j = exp(j s/3) for j = 2, 3, 4, 5, 6, 7, 9, 10, 15
    (the exponents k s/2 of the rows are k = 2j/3), then expm1(2 s), expm1(s) (k = 4 and k = 2), as a tuple."""
    s_third = s / 3.0
    w = jnp.exp(s_third)
    w2 = w * w
    w3 = w2 * w
    w4 = w2 * w2
    w5 = w4 * w
    w6 = w3 * w3
    w7 = w6 * w
    w9 = w6 * w3
    w10 = w5 * w5
    w15 = w10 * w5
    return (w2, w3, w4, w5, w6, w7, w9, w10, w15, jnp.expm1(2.0 * s), jnp.expm1(s))


def _terms(s, c, l1, r1, r2, r3, lr, z, inv8, isq, T, E=None, W=None):
    """(M_TT, M_QpU, M_QmU, M_TE) at one l: the brackets of _kernel's four sums (same expressions).

    The lensed-minus-unlensed correlation functions of Challinor and Lewis 2005, regrouped per multipole:
    xi_k = sum_l f_k(l) M_k, with f_TT = (2l+1)/(4 pi) C_l^TT, f_QpU = f_QmU = (2l+1)/(4 pi) C_l^EE, f_TE likewise, and
    with E = exp(-l(l+1) s/2), c = C_gl,2, L = l(l+1):  every row is  a(L) c^p T(l) exp(k s/2) E  (p = 1, 2), and the p = 0
    row is  T(l) expm1((k - L) s/2)  (the unlensed part is subtracted).  T = the twelve table values at l, in the order
    of _NAMES, broadcastable against s.  Optional E (exp(-L s/2)) and W (_powers(s)) are the values the caller already
    holds; without them they are formed here.  l1 .. isq are one row of _per_l (z and inv8 are not needed)."""
    if W is None:
        W = _powers(s)
    w2, w3, w4, w5, w6, w7, w9, w10, w15, x4, x2 = W
    if E is None:
        x0 = jnp.expm1(-0.5 * l1 * s)
        E = x0 + 1.0
    else:
        x0 = E - 1.0
    P, d11, dm11, d22, d2m2, d20, d13, d1m3, d3m3, d04, d2m4, d4m4 = T
    c2 = c * c
    g4 = x0 + x4 * E                      # expm1((4 - L) s/2)
    g2 = x0 + x2 * E                      # expm1((2 - L) s/2)
    rr = lr * r2 * r3                     # sqrt(L (L-2) (L-6) (L-12))
    m_tt = P * x0 + E * (c * (0.5 * l1) * dm11 + c2 * ((l1 * l1 / 16.0) * P + (l1 * (l1 - 2.0) / 16.0) * w3 * d2m2))
    m_p = d22 * g4 + E * (c * (0.5 * r1 * r2) * w7 * d13
                          + c2 * (((l1 - 4.0) ** 2 / 16.0) * w6 * d22 + (rr / 16.0) * w9 * d04))
    m_m = d2m2 * g4 + E * (c * (((l1 - 2.0) / 4.0) * w4 * dm11 + ((l1 - 6.0) / 4.0) * w10 * d3m3)
                           + c2 * (((l1 - 4.0) ** 2 / 16.0) * w6 * d2m2 + (l1 * (l1 - 2.0) / 32.0) * w3 * P
                                   + ((l1 - 6.0) * (l1 - 12.0) / 32.0) * w15 * d4m4))
    m_x = d20 * g2 + E * (c * ((0.25 * lr) * w2 * d11 + (0.25 * l1 * isq * r2) * w5 * d1m3)
                          + c2 * ((l1 * (l1 - 4.0) / 16.0 + l1 * (l1 - 2.0) / 32.0) * w3 * d20 + (rr / 32.0) * w9 * d2m4))
    return m_tt, m_p, m_m, m_x


def _kernel_jvp(tab_ref, fac_ref, facd_ref, lc_ref, sig_ref, cg_ref, sigd_ref, cgd_ref, out_ref, *, n_l, TB, BB):
    j = pl.program_id(0)
    i = pl.program_id(1)
    t0, b0 = i * TB, j * BB
    s, c, sd, cd = sig_ref[...], cg_ref[...], sigd_ref[...], cgd_ref[...]

    def body(l, acc):
        consts = tuple(lc_ref[l, q] for q in range(8))
        T = [tab_ref[l, q, pl.ds(t0, TB)][:, None] for q in range(12)]
        f = [fac_ref[l, q, pl.ds(b0, BB)][None, :] for q in range(3)]
        fd = [facd_ref[l, q, pl.ds(b0, BB)][None, :] for q in range(3)]
        M, Md = jax.jvp(lambda s_, c_: _terms(s_, c_, *consts, T), (s, c), (sd, cd))
        fk, fdk = (f[0], f[1], f[1], f[2]), (fd[0], fd[1], fd[1], fd[2])     # TT: f_TT; QpU, QmU: f_EE; TE: f_TE
        a = tuple(acc[k] + fk[k] * M[k] for k in range(4))
        ad = tuple(acc[4 + k] + fdk[k] * M[k] + fk[k] * Md[k] for k in range(4))
        return a + ad

    zero = jnp.zeros((TB, BB), jnp.float64)
    a = jax.lax.fori_loop(0, n_l, body, (zero,) * 8)
    for q in range(8):
        out_ref[q, :, :] = a[q]


@functools.partial(jax.jit, static_argnames=("TB", "BB", "num_warps", "interpret"))
def xi_pallas_jvp(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tab_stack, dfac_tt, dfac_ee, dfac_te, dsigma2, dCg2,
                  TB=32, BB=8, num_warps=4, interpret=False):
    """((xi_TT, xi_QpU, xi_QmU, xi_TE), their tangents) by one Pallas kernel: xi_pallas's sums and their jvp along the
    tangents of fac_*, sigma2 and Cg2 (the tables and ll1 held fixed). Shapes and padding as xi_pallas."""
    kern = functools.partial(_kernel_jvp, n_l=fac_tt.shape[0], TB=TB, BB=BB)
    out = _launch(kern, 8, tab_stack, [fac_tt, fac_ee, fac_te, dfac_tt, dfac_ee, dfac_te], ll1,
                  [sigma2, Cg2, dsigma2, dCg2], TB, BB, num_warps, interpret)
    return (out[0], out[1], out[2], out[3]), (out[4], out[5], out[6], out[7])


@functools.partial(jax.custom_jvp, nondiff_argnums=(7,))
def xi_diff(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tab_stack, opts):
    """xi_pallas with a jvp rule (xi_pallas_jvp). opts: a tuple of (name, value) pairs of xi_pallas's static
    options (TB, BB, num_warps, interpret, rec). Tangents with respect to ll1 and tab_stack are ignored (constants)."""
    static_kw = dict(opts)
    return xi_pallas(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tab_stack, **static_kw)


@xi_diff.defjvp
def _xi_diff_jvp(opts, primals, tangents):
    fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tab_stack = primals
    dfac_tt, dfac_ee, dfac_te, dsigma2, dCg2 = tangents[:5]       # the tangents of ll1 and tab_stack are dropped
    kw = {k: v for k, v in dict(opts).items() if k != "rec"}      # the tangent kernel forms exp(-L s/2) per multipole
    return xi_pallas_jvp(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tab_stack, dfac_tt, dfac_ee, dfac_te, dsigma2, dCg2, **kw)