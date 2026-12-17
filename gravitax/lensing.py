"""CMB lensing: lensed power spectra from unlensed spectra + lensing potential.

Implements the curved-sky correlation function method
from Lewis (2005), including:
- Full Wigner d-function computation for spin-0, spin-2 correlations
- Non-perturbative deflection kernels (X000, X022, X220, X121, X132, X242)
- Second-order gradient (Cg2) corrections for all spectra
- Proper E-to-B mixing via spin-weighted correlation functions

Uses Gauss-Legendre quadrature and numerically stable three-term recursion
for all Wigner d-functions. All operations use JAX for differentiability.
"""

import jax
import jax.numpy as jnp
import numpy as np

from gravitax.utils import leggauss_cached


def _wigner_d_recursion(cos_theta, lmax, m, mp):
    """Compute d^l_{m,m'}(theta) for l=0..lmax using three-term recursion in l.

    Uses the numerically stable recursion starting from the analytic seed
    at l = lmin = max(|m|, |m'|):
      a_{l+1} * d^{l+1} = b_l * d^l - a_l * d^{l-1}
    where:
      a_l = sqrt((l^2 - m^2)(l^2 - m'^2)) / l
      b_l = (2l+1) * (cos_theta - m*m'/(l(l+1)))

    Parameters
    ----------
    cos_theta : array of shape (npoints,)
    lmax : int
    m, mp : int (can be negative)

    Returns
    -------
    d_table : array of shape (lmax+1, npoints)
    """
    npts = cos_theta.shape[0]
    x = cos_theta
    lmin = max(abs(m), abs(mp))

    if lmin > lmax:
        return jnp.zeros((lmax + 1, npts), dtype=jnp.float64)

    # Half-angle cosine and sine
    c = jnp.sqrt(jnp.maximum((1.0 + x) / 2.0, 0.0))  # cos(theta/2)
    s = jnp.sqrt(jnp.maximum((1.0 - x) / 2.0, 0.0))  # sin(theta/2)

    # Seed value at l = lmin, computed from the general Wigner formula:
    # d^l_{m,m'} = prefactor * sum_k [(-1)^{m-m'+k} * c^{2l+m'-m-2k} * s^{m-m'+2k}]
    #              / [(l+m'-k)! * k! * (m-m'+k)! * (l-m-k)!]
    # where prefactor = sqrt((l+m)!(l-m)!(l+m')!(l-m')!)
    # and the sum runs over k where all factorial args are >= 0
    d_lmin = _wigner_d_seed(c, s, lmin, m, mp, npts)

    # Constants of the recursion in l (float64 copies of the integer orders)
    m_times_mp = m * mp
    mm_prod = jnp.float64(m_times_mp)
    m2 = jnp.float64(m**2)
    mp2 = jnp.float64(mp**2)

    def _step(carry, l_val):
        d_prev, d_curr = carry
        l_f = jnp.float64(l_val)
        l_next = l_f + 1.0

        a_next = jnp.sqrt(jnp.maximum((l_next**2 - m2) * (l_next**2 - mp2), 0.0)) / l_next
        a_curr = jnp.where(l_f > 0,
                           jnp.sqrt(jnp.maximum((l_f**2 - m2) * (l_f**2 - mp2), 0.0)) / l_f,
                           0.0)
        ll1_local = l_f * (l_f + 1.0)
        ll1_safe = jnp.where(ll1_local > 0, ll1_local, 1.0)
        b_curr = (2.0 * l_f + 1.0) * (x - mm_prod / ll1_safe)

        a_next_safe = jnp.where(a_next > 0, a_next, 1.0)
        d_next = (b_curr * d_curr - a_curr * d_prev) / a_next_safe

        return (d_curr, d_next), d_next

    d_prev_init = jnp.zeros(npts, dtype=jnp.float64)

    if lmin + 1 <= lmax:
        _, d_rest = jax.lax.scan(
            _step,
            (d_prev_init, d_lmin),
            jnp.arange(lmin, lmax)
        )
        pre = jnp.zeros((lmin, npts), dtype=jnp.float64)
        result = jnp.concatenate([pre, d_lmin[None], d_rest], axis=0)
    else:
        pre = jnp.zeros((lmin, npts), dtype=jnp.float64)
        result = jnp.concatenate([pre, d_lmin[None]], axis=0)
        if result.shape[0] < lmax + 1:
            pad = jnp.zeros((lmax + 1 - result.shape[0], npts), dtype=jnp.float64)
            result = jnp.concatenate([result, pad], axis=0)

    return result[:lmax + 1]


def _wigner_d_seed(c, s, l, m, mp, npts):
    """Compute d^l_{m,m'}(theta) seed value using the Wigner formula.

    Parameters: c=cos(theta/2), s=sin(theta/2), l=lmin, m, mp.
    """
    from math import factorial, sqrt as msqrt

    prefactor = msqrt(factorial(l + m) * factorial(l - m) *
                      factorial(l + mp) * factorial(l - mp))

    result = jnp.zeros(npts, dtype=jnp.float64)
    for k in range(l + abs(m) + abs(mp) + 1):
        args = [l + mp - k, k, m - mp + k, l - m - k]
        if any(a < 0 for a in args):
            continue
        denom = 1
        for a in args:
            denom *= factorial(a)
        sign = (-1) ** (m - mp + k)
        c_exp = 2 * l + mp - m - 2 * k
        s_exp = m - mp + 2 * k
        coeff = prefactor * sign / denom
        result = result + coeff * c**c_exp * s**s_exp

    return result


def default_ntheta(lmax):
    """Gauss-Legendre points for the correlation-function lensing at input range lmax.

    ntheta is chosen from lmax: 4096 up to lmax 3000, 8192 up to 6000, 16384 above.
    """
    lmax = int(lmax)
    return 4096 if lmax <= 3000 else (8192 if lmax <= 6000 else 16384)


def taper_window(beta, beta_max, fraction=0.4, kind="hann"):
    """Window of the reduced-angle lensing sums: 1 for beta <= (1 - fraction) beta_max, falling smoothly to 0 at beta_max.
    kind 'hann' (cos^2 ramp, the default) or 'cubic' (smootherstep). The ramp covers the outer 0.3-0.4 of the range."""
    beta = np.asarray(beta, dtype=np.float64)
    b1 = (1.0 - float(fraction)) * float(beta_max)
    x = np.clip((beta - b1) / (float(beta_max) - b1), 0.0, 1.0)
    if kind == "hann":
        return np.where(x >= 1.0, 0.0, np.cos(0.5 * np.pi * x) ** 2)
    if kind == "cubic":
        return 1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)
    raise ValueError(f"unknown taper {kind!r}")


def lensing_tables(lmax, ntheta=None, beta_max=None, taper=0.4, taper_kind="hann", pad_to=32):
    """The cosmology-independent part of compute_lensed_cls: Gauss-Legendre nodes and weights and the twelve
    Wigner d-function tables (each (lmax+1, ntheta)), built as compute_lensed_cls builds them inline.
    For a batched caller that hoists them out of the per-cosmology work;
    pass the result as compute_lensed_cls(..., tables=...). ntheta None: default_ntheta(lmax).

    beta_max (default None = every node): keep only the nodes of the full Gauss-Legendre rule with angle
    beta <= beta_max [rad], their weights multiplied by taper_window(beta, beta_max, taper, taper_kind) (so the sum is cut off
    smoothly, not abruptly), and the tables built on those nodes alone. This is valid for the lensed-minus-unlensed
    correlation functions the sums form (lensing_corr 'dxi', lensing_pallas): they decay with the angle, the unlensed part
    being transformed back exactly. The kept count is rounded up to a multiple of pad_to (the Pallas kernel's theta tile) with the
    next nodes, which carry zero weight. beta_max applies to TT, EE and TE."""
    if ntheta is None:
        ntheta = default_ntheta(lmax)
    cos_theta_np, weights_np = leggauss_cached(ntheta)          # = np.polynomial.legendre.leggauss(ntheta), cached on disk
    if beta_max is not None:
        beta = np.arccos(cos_theta_np)                           # leggauss ascends in cos(beta): beta descends
        n_keep = int(np.sum(beta <= float(beta_max)))
        n_keep = min(ntheta, -(-max(n_keep, 1) // int(pad_to)) * int(pad_to))
        cos_theta_np, weights_np, beta = cos_theta_np[-n_keep:], weights_np[-n_keep:], beta[-n_keep:]
        weights_np = weights_np * taper_window(beta, beta_max, taper, taper_kind)
    cos_theta = jnp.asarray(cos_theta_np, dtype=jnp.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)
    d = {name: _wigner_d_recursion(cos_theta, lmax, m, mp) for name, (m, mp) in _WIGNER_SET.items()}
    return dict(cos_theta=cos_theta, weights=weights, **d)


_WIGNER_SET = {'P': (0, 0), 'd11': (1, 1), 'dm11': (-1, 1), 'd22': (2, 2), 'd2m2': (2, -2), 'd20': (2, 0),
               'd13': (1, 3), 'd1m3': (1, -3), 'd3m3': (3, -3), 'd04': (0, 4), 'd2m4': (2, -4), 'd4m4': (4, -4)}


# Adapter between this module's tables ((lmax + 1, ntheta), names of _WIGNER_SET) and lensing_corr's ((ntheta, lmax + 1),
# names of lensing_corr.PAIRS). The pairs are the same; the two d_{1,-1} tables agree because d^l_{m m'} = (-1)^(m-m')
# d^l_{m' m} and m - m' is even for every pair.
_CORR_NAME = {'d00': 'P', 'd11': 'd11', 'd1m1': 'dm11', 'd22': 'd22', 'd2m2': 'd2m2', 'd20': 'd20', 'd13': 'd13',
              'd1m3': 'd1m3', 'd3m3': 'd3m3', 'd04': 'd04', 'd2m4': 'd2m4', 'd4m4': 'd4m4'}


def _corr_view(tables):
    """The arrays of lensing_tables that the corr route reads (a pytree for jit; no copy is made here)."""
    return {**{k: tables[v] for k, v in _CORR_NAME.items()}, 'weights': tables['weights']}


def _ells_index(ells, lmax):
    """(integer multipole indices, lmax). Concrete ells: numpy integers. ells traced inside jax.jit
    (the GPU route passes them as a jit argument): a jnp integer array, used by the same
    jnp scatter (_embed) and gather (pick) operations; lmax must then be given."""
    try:
        idx = np.asarray(ells).astype(int)
    except jax.errors.TracerArrayConversionError:
        if lmax is None:
            raise ValueError("lensing: lmax must be given when ells is a traced array (inside jax.jit)") from None
        return jnp.asarray(ells).astype(int), int(lmax)
    return idx, (int(idx.max()) if lmax is None else lmax)


def _embed(ells_np, lmax, a):
    """a (..., n) on ells_np -> zeros (..., lmax + 1) with a placed at the multipoles (those above lmax are dropped)."""
    a = jnp.asarray(a, dtype=jnp.float64)
    return jnp.zeros(a.shape[:-1] + (lmax + 1,), dtype=jnp.float64).at[..., ells_np].set(a)


@jax.jit
def _lensed_dl_full(view, dl_tt, dl_ee, dl_te, dl_pp, dl_bb):
    """Lensed D_l on l = 0..lmax by lensing_corr (single cosmology); view = _corr_view(tables). The transposes of the
    tables sit inside the jit."""
    from gravitax import lensing_corr as lc
    tabs = {k: v.T for k, v in view.items() if k != 'weights'}
    return lc.lensed_dl_from_tables(tabs, view['weights'], dl_tt, dl_ee, dl_te, dl_pp, dl_bb)


def compute_lensed_cls(ells, dl_tt, dl_ee, dl_te, dl_pp, lmax=None, ntheta=None,
                       dl_bb=0.0, tables=None):
    """Compute lensed CMB power spectra using the curved-sky correlation function method.

    Implements the full-sky correlation function approach from Lewis (2005)
    in its full-sky form. Computes deflection statistics (sigma^2, Cg2)
    from the lensing potential, non-perturbative damping kernels, and Wigner
    d-function weighted correlation functions for TT, EE, BB, and TE.
    The lensed C_l are obtained by inverse Legendre/Wigner transforms using
    Gauss-Legendre quadrature.

    Parameters
    ----------
    ells : array
        Multipole values (2..ell_max).
    dl_tt, dl_ee, dl_te : arrays
        Unlensed D_ell spectra in muK^2.
    dl_pp : array
        Lensing potential [L(L+1)]^2 C_L^{pp}/(2pi).
    lmax : int, optional
        Maximum multipole (default: max of ells). It truncates the unlensed input and
        sets the lensed-output extent. The lensed spectra near the largest multipole need unlensed power above it:
        for lensed spectra up to l_max, pass unlensed spectra up to l_max + 1000 and keep the output up to l_max
        (get_results does this).
    ntheta : int, optional
        Number of Gauss-Legendre quadrature points. Default None: ``default_ntheta(lmax)`` (4096 up to lmax 3000,
        8192 up to 6000, 16384 above).
    tables : dict, optional
        Precomputed lensing_tables(lmax, ntheta) (same lmax and ntheta). Default None builds them here.

    Returns
    -------
    dict with 'Dl_TT_lensed', 'Dl_EE_lensed', 'Dl_BB_lensed', 'Dl_TE_lensed'
    """
    from gravitax import lensing_corr as lc
    ells_np, lmax = _ells_index(ells, lmax)
    if tables is None:
        tables = lensing_tables(lmax, ntheta)
    embed = lambda a: _embed(ells_np, lmax, a)
    has_bb = not (np.ndim(dl_bb) == 0 and float(dl_bb) == 0.0)
    out = _lensed_dl_full(_corr_view(tables), embed(dl_tt), embed(dl_ee), embed(dl_te), embed(dl_pp),
                          embed(dl_bb) if has_bb else None)
    return {'Dl_TT_lensed': out['tt'][ells_np], 'Dl_EE_lensed': out['ee'][ells_np],
            'Dl_BB_lensed': out['bb'][ells_np], 'Dl_TE_lensed': out['te'][ells_np]}



_TAB_KEYS = tuple(_WIGNER_SET)          # the order of lensing_pallas._NAMES: P, d11, dm11, d22, d2m2, d20, d13, d1m3, d3m3, d04, d2m4, d4m4


def _consts(lmax):
    """l, l(l+1), (2l+1)/(4 pi) and the l >= 2 mask, numpy float64, l = 0..lmax."""
    l = np.arange(lmax + 1, dtype=np.float64)
    return l, l * (l + 1.0), (2.0 * l + 1.0) / (4.0 * np.pi), (l >= 2)


def _batch_in(ells_np, lmax, dl_tt, dl_ee, dl_te, dl_pp):
    """(fac_tt, fac_ee, fac_te, cl_psi), each (lmax + 1, B), from the (B, n) inputs on ells_np: fac = (2l+1)/(4 pi) C_l
    (zero below l = 2), cl_psi = C_l^{psi psi}. The multipole axis comes first and the cosmology axis last."""
    _, Lm, pre, ok = _consts(lmax)
    Ls = np.where(ok, Lm, 1.0)
    to_fac = jnp.asarray(np.where(ok, pre * 2.0 * np.pi / Ls, 0.0))[:, None]        # D_l -> (2l+1)/(4 pi) C_l
    to_psi = jnp.asarray(np.where(ok, 2.0 * np.pi / Ls ** 2, 0.0))[:, None]         # [L(L+1)]^2 C/(2 pi) -> C
    emb = lambda a: _embed(ells_np, lmax, a).T
    return to_fac * emb(dl_tt), to_fac * emb(dl_ee), to_fac * emb(dl_te), to_psi * emb(dl_pp)


def _batch_out(tables, lmax, ells_np, xi, dl_tt, dl_ee, dl_te):
    """Lensed D_l (B, n) in the four output keys: unlensed + L/(2 pi) times the inverse transforms of the four sums
    (each (nt, B)) by the Gauss-Legendre weights and the tables (matrix products with B columns)."""
    tp = 2.0 * np.pi
    wt = tables['weights'][:, None]
    d_tt = tp * (tables['P'] @ (wt * xi[0]))
    d_p = tp * (tables['d22'] @ (wt * xi[1]))
    d_m = tp * (tables['d2m2'] @ (wt * xi[2]))
    d_te = tp * (tables['d20'] @ (wt * xi[3]))
    _, Lm, _, ok = _consts(lmax)
    fac = jnp.asarray(np.where(ok, Lm / tp, 0.0))[:, None]
    keep = jnp.asarray(ok.astype(np.float64))[:, None]
    emb = lambda a: _embed(ells_np, lmax, a).T * keep
    pick = lambda a: a[ells_np].T
    return {'Dl_TT_lensed': pick(emb(dl_tt) + fac * d_tt), 'Dl_EE_lensed': pick(emb(dl_ee) + fac * 0.5 * (d_p + d_m)),
            'Dl_BB_lensed': pick(fac * 0.5 * (d_p - d_m)), 'Dl_TE_lensed': pick(emb(dl_te) + fac * d_te)}


def _deflection(tables, cl_psi, lmax):
    """sigma^2(theta, b) and C_gl,2(theta, b), each (ntheta, B), from C_l^{psi psi} (lmax + 1, B): matrix products."""
    _, Lm, pre, _ = _consts(lmax)
    w = jnp.asarray(pre * Lm)[:, None] * cl_psi
    sigma2 = jnp.sum(w, axis=0)[None, :] - tables['d11'].T @ w
    Cg2 = tables['dm11'].T @ w
    return sigma2, Cg2


def _terms_arrays(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tabs, sl=slice(None)):
    """The four products f_k(l, b) M_k(l, theta, b) as lazy (n_l, nt, B) arrays, on the multipoles sl."""
    from gravitax.lensing_pallas import _per_l, _terms, _NAMES
    lc_ = _per_l(ll1)[sl]
    consts = tuple(lc_[:, q][:, None, None] for q in range(8))
    T = [tabs[k][sl][:, :, None] for k in _NAMES]
    M = _terms(sigma2[None], Cg2[None], *consts, T)
    f = (fac_tt[sl][:, None, :], fac_ee[sl][:, None, :], fac_ee[sl][:, None, :], fac_te[sl][:, None, :])
    return tuple(f[k] * M[k] for k in range(4))


def _xi_dense(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tabs):
    """The four sums as four separate reductions over l of elementwise products (each (nt, B))."""
    return tuple(jnp.sum(p, axis=0) for p in _terms_arrays(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tabs))


@jax.custom_jvp
def _vsum(xs):
    """Sum over axis 0 of each of the arrays of the tuple xs, as ONE variadic reduction (the compiler then reads each
    operand's producer once). It is linear."""
    z = jnp.zeros((), xs[0].dtype)
    return tuple(jax.lax.reduce(tuple(xs), (z,) * len(xs), lambda a, b: tuple(p + q for p, q in zip(a, b)), (0,)))


@_vsum.defjvp
def _vsum_jvp(primals, tangents):
    (xs,), (dxs,) = primals, tangents
    return _vsum(xs), tuple(jnp.sum(d, axis=0) for d in dxs)


def compute_lensed_cls_batch(ells, dl_tt, dl_ee, dl_te, dl_pp, tables, lmax=None):
    """compute_lensed_cls for a batch of B cosmologies at once, with the cosmology axis LAST (opt-in).

    Same mathematics and the same expressions as ``compute_lensed_cls`` (scalar lensing, unlensed BB = 0), on precomputed
    ``lensing_tables``. Inputs dl_* are (B, n) on ``ells`` (n,); outputs are (B, n) in the same dict keys.

    The arrays are (lmax+1, ntheta, B): the sums over l are written as reductions of elementwise products, and each table
    element serves the B cosmologies next to each other in memory. The sums for sigma^2, C_gl,2 and the inverse
    transforms are matrix products with B columns.

    Implementation: the per-multipole brackets are lensing_pallas._terms, which holds the
    expressions of lensing_corr's row table regrouped per multipole."""
    ells_np, lmax = _ells_index(ells, lmax)
    fac_tt, fac_ee, fac_te, cl_psi = _batch_in(ells_np, lmax, dl_tt, dl_ee, dl_te, dl_pp)
    ll1 = jnp.asarray(_consts(lmax)[1])
    sigma2, Cg2 = _deflection(tables, cl_psi, lmax)
    xi = _xi_dense(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tables)
    return _batch_out(tables, lmax, ells_np, xi, dl_tt, dl_ee, dl_te)


def _xi_fused(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tabs):
    """The four lensing correlation sums of compute_lensed_cls_batch (xi_TT, xi_QpU, xi_QmU, xi_TE), each (nt, B), as ONE
    variadic reduction over l. Inputs: fac_* (lmax + 1, B), sigma2 and Cg2 (nt, B), ll1 (lmax + 1,), tabs the twelve
    Wigner tables restricted to the same nt angles, each (lmax + 1, nt). The (l, theta, B) kernels X000 ... X242 are
    the same expressions as compute_lensed_cls_batch's, but they are only ever operands of this one reduction, so the
    compiler can evaluate them inside it instead of writing (lmax + 1) x nt x B arrays to memory.
    The four sums are the lensed-minus-unlensed correlation functions (lensing_pallas._terms: one bracket per l)."""
    return _vsum(_terms_arrays(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tabs))


def _xi_lloop(fac_tt, fac_ee, fac_te, sigma2, Cg2, ll1, tabs, unroll):
    """The four sums of _xi_fused as a loop over l in blocks of `unroll` multipoles (jax.lax.fori_loop), accumulating
    (nt, B) arrays: each block reads `unroll` rows of the twelve tables and of fac_*, and the compiler can evaluate the
    block's kernels X000 ... X242 and its additions in one elementwise pass over the (nt, B) accumulators. Nothing of size
    (lmax + 1) x nt x B exists. Same expressions as compute_lensed_cls_batch; the sums over l are taken in order of l."""
    from gravitax.lensing_pallas import _per_l, _terms, _NAMES
    nl = fac_tt.shape[0]
    nt, B = sigma2.shape
    lc_ = _per_l(ll1)

    def block(sl_start, size, acc):
        cut = lambda a, ax: jax.lax.dynamic_slice_in_dim(a, sl_start, size, axis=ax)
        consts = tuple(cut(lc_, 0)[:, q][:, None, None] for q in range(8))
        T = [cut(tabs[k], 0)[:, :, None] for k in _NAMES]
        M = _terms(sigma2[None], Cg2[None], *consts, T)
        f = (cut(fac_tt, 0)[:, None, :], cut(fac_ee, 0)[:, None, :], cut(fac_ee, 0)[:, None, :], cut(fac_te, 0)[:, None, :])
        return tuple(acc[k] + jnp.sum(f[k] * M[k], axis=0) for k in range(4))

    zero = jnp.zeros((nt, B), jnp.float64)
    acc = (zero,) * 4
    nfull = nl // unroll
    if nfull:
        acc = jax.lax.fori_loop(0, nfull, lambda i, a: block(i * unroll, unroll, a), acc)
    if nl % unroll:                                      # the remaining multipoles, one static-size block
        acc = block(nfull * unroll, nl - nfull * unroll, acc)
    return acc


def compute_lensed_cls_batch_fused(ells, dl_tt, dl_ee, dl_te, dl_pp, tables, lmax=None, theta_tile=None, l_unroll=None):
    """compute_lensed_cls_batch with the four correlation sums as one variadic reduction over l (opt-in).
    Same expressions as compute_lensed_cls_batch.

    theta_tile (default None = all angles at once): the sums run in passes over blocks of that many Gauss-Legendre
    angles (jax.lax.map), which bounds any (lmax + 1) x theta_tile x B intermediate the compiler may still materialise.
    ntheta must be a multiple of theta_tile. l_unroll (default None): the sums as a loop over l instead (_xi_lloop,
    blocks of l_unroll multipoles), which keeps memory bounded.
    l_unroll="pallas" or {"pallas": True, "TB": .., "BB": .., "num_warps": .., "interpret": ..}: the sums by the Pallas
    kernel of lensing_pallas (tables["_stack"] = lensing_pallas.stack_tables(tables) if precomputed). Inputs dl_* (B, n) on ells (n,); outputs (B, n), compute_lensed_cls's keys."""
    pal = l_unroll == 'pallas' or isinstance(l_unroll, dict)
    ells_np, lmax = _ells_index(ells, lmax)
    fac_tt, fac_ee, fac_te, cl_psi = _batch_in(ells_np, lmax, dl_tt, dl_ee, dl_te, dl_pp)
    ll1 = jnp.asarray(_consts(lmax)[1])
    sigma2, Cg2 = _deflection(tables, cl_psi, lmax)
    nt = sigma2.shape[0]
    if pal:
        from gravitax.lensing_pallas import stack_tables, xi_diff
        opts = () if l_unroll == 'pallas' else tuple(sorted((k, v) for k, v in l_unroll.items() if k != 'pallas'))
        operand = tables['_stack'] if '_stack' in tables else stack_tables(tables)
        axis = 2
    else:
        operand = {k: tables[k] for k in _TAB_KEYS}
        axis = 1

    def sums(sig, cg, tab):
        if pal:
            return xi_diff(fac_tt, fac_ee, fac_te, sig, cg, ll1, tab, opts)
        if l_unroll:
            return _xi_lloop(fac_tt, fac_ee, fac_te, sig, cg, ll1, tab, int(l_unroll))
        return _xi_fused(fac_tt, fac_ee, fac_te, sig, cg, ll1, tab)

    if theta_tile is None or theta_tile >= nt:
        xi = sums(sigma2, Cg2, operand)
    else:
        if nt % theta_tile:
            raise ValueError(f"ntheta = {nt} must be a multiple of theta_tile = {theta_tile}")
        cut = lambda a, i, ax: jax.lax.dynamic_slice_in_dim(a, i * theta_tile, theta_tile, axis=ax)

        def one_tile(i):
            tab = jax.tree_util.tree_map(lambda a: cut(a, i, axis), operand)
            return sums(cut(sigma2, i, 0), cut(Cg2, i, 0), tab)
        xi = tuple(x.reshape(nt, -1) for x in jax.lax.map(one_tile, jnp.arange(nt // theta_tile)))
    return _batch_out(tables, lmax, ells_np, xi, dl_tt, dl_ee, dl_te)


def compute_lensed_cls_batch_chunked(ells, dl_tt, dl_ee, dl_te, dl_pp, tables, lmax, chunk, fused=False, theta_tile=None,
                                     l_unroll=None):
    """compute_lensed_cls_batch over B cosmologies in passes of ``chunk`` (jax.lax.map; the last pass padded by repeating
    the last cosmology, whose extra results are dropped). Inputs (B, n); returns (TT, EE, TE, BB) lensed, each (B, n).
    fused=True (opt-in): compute_lensed_cls_batch_fused(..., theta_tile, l_unroll) in each pass instead."""
    B, n = dl_tt.shape
    chunk = min(chunk, B)          # a batch smaller than the pass is one pass of B
    nc = -(-B // chunk); pad = nc * chunk - B
    x = jnp.stack([dl_tt, dl_ee, dl_te, dl_pp])
    if pad:
        x = jnp.concatenate([x, jnp.repeat(x[:, -1:], pad, axis=1)], axis=1)
    x = x.reshape(4, nc, chunk, n).transpose(1, 0, 2, 3)

    def one_pass(s):
        r = (compute_lensed_cls_batch_fused(ells, s[0], s[1], s[2], s[3], tables, lmax=lmax, theta_tile=theta_tile,
                                            l_unroll=l_unroll)
             if fused else compute_lensed_cls_batch(ells, s[0], s[1], s[2], s[3], tables, lmax=lmax))
        return jnp.stack([r['Dl_TT_lensed'], r['Dl_EE_lensed'], r['Dl_TE_lensed'], r['Dl_BB_lensed']])
    y = jax.lax.map(one_pass, x).transpose(1, 0, 2, 3).reshape(4, nc * chunk, n)[:, :B]
    return y[0], y[1], y[2], y[3]