"""Lensed CMB correlation functions on the full sky.

Method: the curved-sky correlation-function method of

* A. Challinor and A. Lewis 2005, "Lensed CMB power spectra from all-sky correlation
  functions", Phys. Rev. D 71, 103010 (astro-ph/0502425), called CL05 below, with its
  formulas (35)-(40), (54)-(60) and Appendix B;
* A. Lewis and A. Challinor 2006, Phys. Rep. 429, 1 (astro-ph/0601594), LC06, for
  the inverse transforms (9.19)-(9.22) and the flat-sky consistency;
* W. Hu 2000, Phys. Rev. D 62, 043007 (astro-ph/0001303), used only as a first-order
  cross-check in the tests.

The formulas follow the papers above; the table of kernels and the closed forms below are derived from them.

Pieces
------
(a) wigner_d_table / wigner_tables: reduced Wigner functions d^l_{mm'}(beta), by the
    three-term recurrence in l at fixed (m, m') (e.g. Varshalovich, Moskalev and
    Khersonskii 1988, "Quantum Theory of Angular Momentum", Ch. 4; Edmonds 1957),
    started from the explicit finite sum of Wigner (Sakurai, "Modern Quantum
    Mechanics", the d^j_{m'm} sum) at l0 = max(|m|, |m'|) and l0 + 1.
    Condon-Shortley convention d^l_{mn} = <l m| exp(-i beta L_y) |l n>.
    The upward recurrence is stable: in the non-oscillatory region d grows with l.
(b) deflection_stats: sigma^2(beta) and C_gl,2(beta).
(c) The X kernels in closed form are never formed one by one: the code
    regroups every product of two kernels into pre_l C_l a(l) c^p exp(-(L-k) s/2)
    d^l(beta); the table of rows is built in _row_plan.
(d) corr_functions: the four lensed correlation functions (T, +, -, X), returning the
    full functions and the lensed-minus-unlensed parts (stable form).
(e) inverse_transform: Gauss-Legendre quadrature to the lensed C_l.
(f) lensed_dl: user entry point (D_ell in, D_ell out).

Options
-------
exponents='exact' (default) or 'x000': the exponents of the kernels X_121, X_132,
    X_220, X_242 replaced by that of X_000 (CL05 after (60)).
lmax_psi: truncate C^psi at a multipole below lmax (default: no truncation).
beta_max: Delta-xi only on beta < beta_max (default None: all of [0, pi], needed
    for BB); with beta_max the quadrature is Gauss-Legendre on [cos(beta_max), 1].
Both the full and the lensed-minus-unlensed functions are returned by corr_functions.
cgl='drop' (default, CL05 main text) or 'first_order': adds the first-order terms in
    C_gl(beta) (equal to the harmonic first-order result of Hu00); this needs the
    extra table d_33 (get_tables(..., with_cgl=True)).
The input starts at l = 2 (C_1^psi = 0), every l is used, and the input normalisation is
fixed by the interface.

Units: the input spectra are D_l = l(l+1) C_l / (2 pi) for TT, EE, TE (and optional BB)
and dl_pp = [l(l+1)]^2 C_l^{psi psi} / (2 pi), with C^{psi psi} the lensing-potential
spectrum (the interface's C_L^{phi phi}); the output is lensed D_l.

All functions are pure JAX (float64 required), jit, vmap and autodiff friendly;
the constants (a(l), guards) are numpy float64 and never take the square root of a
traced value or of a negative number.
"""
import functools
import math

import numpy as np
import jax
import jax.numpy as jnp

from gravitax.utils import leggauss_cached

__all__ = [
    "PAIRS", "gauss_legendre_nodes", "wigner_d_table", "wigner_tables",
    "deflection_stats", "corr_functions", "inverse_transform",
    "get_tables", "lensed_dl_from_tables", "lensed_dl",
]

# The twelve (m, m') pairs of the interface and the names of their tables.
PAIRS = {
    "d00": (0, 0), "d11": (1, 1), "d1m1": (1, -1), "d22": (2, 2), "d2m2": (2, -2),
    "d20": (2, 0), "d13": (1, 3), "d1m3": (1, -3), "d3m3": (3, -3), "d04": (0, 4),
    "d2m4": (2, -4), "d4m4": (4, -4),
}


def _require_x64():
    if not jax.config.jax_enable_x64:
        raise RuntimeError("gravitax.lensing_corr needs float64: "
                           "jax.config.update('jax_enable_x64', True)")


# --------------------------------------------------------------------------------------
# (a) Wigner d functions
# --------------------------------------------------------------------------------------
def _wigner_d_explicit(j, mp, m, x):
    """d^j_{mp,m}(beta), x = cos(beta), by the explicit finite sum (small j only)."""
    x = np.asarray(x, dtype=np.float64)
    if abs(mp) > j or abs(m) > j:
        return np.zeros_like(x)
    cb = np.sqrt(0.5 * (1.0 + x))      # cos(beta/2)
    sb = np.sqrt(0.5 * (1.0 - x))      # sin(beta/2)
    f = math.factorial
    pref = math.sqrt(f(j + mp) * f(j - mp) * f(j + m) * f(j - m))
    out = np.zeros_like(x)
    for k in range(0, 2 * j + 2):
        a, b, c_, d_ = j + m - k, k, j - k - mp, k - m + mp
        if min(a, b, c_, d_) < 0:
            continue
        sign = -1.0 if (k - m + mp) % 2 else 1.0
        out += sign * cb ** (2 * j - 2 * k + m - mp) * sb ** (2 * k - m + mp) / (
            f(a) * f(b) * f(c_) * f(d_))
    return pref * out


def wigner_d_table(m, n, lmax, x):
    """d^l_{m n}(beta_i) for l = 0..lmax, x_i = cos(beta_i). Shape (len(x), lmax + 1).

    Recurrence in l (fixed m, n), valid for l >= 1:
      l sqrt((l+1)^2-m^2) sqrt((l+1)^2-n^2) d^{l+1} = (2l+1) [l(l+1) x - m n] d^l
                                                     - (l+1) sqrt(l^2-m^2) sqrt(l^2-n^2) d^{l-1}
    """
    x = np.asarray(x, dtype=np.float64)
    l0 = max(abs(m), abs(n))
    out = np.zeros((lmax + 1, x.size))
    if l0 > lmax:
        return np.ascontiguousarray(out.T)
    out[l0] = _wigner_d_explicit(l0, m, n, x)
    if lmax > l0:
        out[l0 + 1] = _wigner_d_explicit(l0 + 1, m, n, x)
    for l in range(l0 + 1, lmax):
        den = l * math.sqrt((l + 1.0) ** 2 - m * m) * math.sqrt((l + 1.0) ** 2 - n * n)
        c1 = (2.0 * l + 1.0)
        c2 = (l + 1.0) * math.sqrt(float(l * l - m * m)) * math.sqrt(float(l * l - n * n))
        out[l + 1] = (c1 * (l * (l + 1.0) * x - m * n) * out[l] - c2 * out[l - 1]) / den
    return np.ascontiguousarray(out.T)


def wigner_tables(lmax, x, with_cgl=False):
    """The twelve tables as a dict name -> jnp array (len(x), lmax + 1); with_cgl adds d33
    (needed only by the optional first-order C_gl terms)."""
    _require_x64()
    pairs = dict(PAIRS)
    if with_cgl:
        pairs["d33"] = (3, 3)
    return {k: jnp.asarray(wigner_d_table(m, n, lmax, x)) for k, (m, n) in pairs.items()}


def gauss_legendre_nodes(n, xmin=-1.0):
    """Gauss-Legendre nodes (ascending) and weights on [xmin, 1], Newton-polished."""
    x, w = leggauss_cached(n)                # = np.polynomial.legendre.leggauss(n), cached on disk
    for _ in range(3):                       # polish with the Legendre recurrence
        p0, p1 = np.ones_like(x), x.copy()
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        x = x - p1 / dp
    p0, p1 = np.ones_like(x), x.copy()
    for k in range(2, n + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    dp = n * (x * p1 - p0) / (x * x - 1.0)
    w = 2.0 / ((1.0 - x * x) * dp * dp)
    h = n // 2                               # enforce exact symmetry
    x[:h] = -x[::-1][:h]
    w[:h] = w[::-1][:h]
    if xmin != -1.0:
        half = 0.5 * (1.0 - xmin)
        x = 0.5 * (1.0 + xmin) + half * x
        w = half * w
    return x, w


# --------------------------------------------------------------------------------------
# constants: ell-only coefficients
# --------------------------------------------------------------------------------------
def _ell_consts(lmax):
    l = np.arange(lmax + 1, dtype=np.float64)
    L = l * (l + 1.0)
    pre = (2.0 * l + 1.0) / (4.0 * np.pi)
    return l, L, pre


def _sq(v):
    return np.sqrt(np.maximum(v, 0.0))


# (func, table, p, k_exact, k_x000, spectrum, a(L), l_min, unlensed_row)
# the kernel table; spectra: 'tt', 'p' = EE+BB, 'm' = EE-BB, 'te'. For exponents='x000' the exponent
# of every kernel except X_000 and X_022 is replaced by that of X_000.
_ROWS = (
    ("tt", "d00", 0, 0, 0, "tt", lambda L: 1.0 + 0 * L, 0, True),
    ("tt", "d1m1", 1, 0, 0, "tt", lambda L: L / 2, 1, False),
    ("tt", "d00", 2, 0, 0, "tt", lambda L: L ** 2 / 16, 0, False),
    ("tt", "d2m2", 2, 2, 0, "tt", lambda L: L * (L - 2) / 16, 2, False),
    ("plus", "d22", 0, 4, 4, "p", lambda L: 1.0 + 0 * L, 2, True),
    ("plus", "d13", 1, 14 / 3, 0, "p", lambda L: 0.5 * _sq((L - 2) * (L - 6)), 3, False),
    ("plus", "d22", 2, 4, 4, "p", lambda L: (L - 4) ** 2 / 16, 2, False),
    ("plus", "d04", 2, 6, 0, "p", lambda L: _sq(L * (L - 2) * (L - 6) * (L - 12)) / 16, 4, False),
    ("minus", "d2m2", 0, 4, 4, "m", lambda L: 1.0 + 0 * L, 2, True),
    ("minus", "d1m1", 1, 8 / 3, 0, "m", lambda L: (L - 2) / 4, 2, False),
    ("minus", "d3m3", 1, 20 / 3, 0, "m", lambda L: (L - 6) / 4, 3, False),
    ("minus", "d2m2", 2, 4, 4, "m", lambda L: (L - 4) ** 2 / 16, 2, False),
    ("minus", "d00", 2, 2, 0, "m", lambda L: L * (L - 2) / 32, 2, False),
    ("minus", "d4m4", 2, 10, 0, "m", lambda L: (L - 6) * (L - 12) / 32, 4, False),
    ("x", "d20", 0, 2, 2, "te", lambda L: 1.0 + 0 * L, 2, True),
    ("x", "d11", 1, 4 / 3, 0, "te", lambda L: 0.25 * _sq(L * (L - 2)), 2, False),
    ("x", "d1m3", 1, 10 / 3, 0, "te", lambda L: 0.25 * _sq(L * (L - 6)), 3, False),
    # the row L(3L-10)/32 of the kernel table is the sum of X_022' X_000' (exponent k = 2) ...
    ("x", "d20", 2, 2, 2, "te", lambda L: L * (L - 4) / 16, 2, False),
    # ... and (1/2) X_220^2 (k = 2, or 0 for exponents='x000')
    ("x", "d20", 2, 2, 0, "te", lambda L: L * (L - 2) / 32, 2, False),
    ("x", "d2m4", 2, 6, 0, "te", lambda L: _sq(L * (L - 2) * (L - 6) * (L - 12)) / 32, 4, False),
)
_SPEC_INDEX = {"tt": 0, "p": 1, "m": 2, "te": 3}
_FUNCS = ("tt", "plus", "minus", "x")


@functools.lru_cache(maxsize=8)
def _row_plan(lmax, exponents):
    """Per table: static coefficient matrix A (rows, nl) = pre_l a(l) guard, and metadata."""
    if exponents not in ("exact", "x000"):
        raise ValueError("exponents must be 'exact' or 'x000'")
    l, L, pre = _ell_consts(lmax)
    plan = {}
    for func, tab, p, kx, k0, spec, afun, lmin, unl in _ROWS:
        a = np.asarray(afun(L), dtype=np.float64) * (l >= lmin)
        k = kx if exponents == "exact" else k0
        ent = plan.setdefault(tab, {"A": [], "spec": [], "meta": []})
        ent["A"].append(pre * a)
        ent["spec"].append(_SPEC_INDEX[spec])
        ent["meta"].append((func, p, float(k), unl))
    return {t: (np.stack(e["A"]), np.asarray(e["spec"]), tuple(e["meta"]))
            for t, e in plan.items()}


# --------------------------------------------------------------------------------------
# (b) deflection statistics
# --------------------------------------------------------------------------------------
def deflection_stats(tables, cl_psi):
    """sigma^2(beta), C_gl,2(beta) from C_l^psi (l = 0..lmax).

    w_l = (2l+1)/(4 pi) l(l+1) C_l^psi ;  sigma^2 = sum w_l (1 - d11) ; C_gl2 = sum w_l d_{1,-1}.
    """
    lmax = cl_psi.shape[-1] - 1
    _, L, pre = _ell_consts(lmax)
    w = jnp.asarray(pre * L) * cl_psi
    s = jnp.sum(w) - tables["d11"] @ w
    c = tables["d1m1"] @ w
    return s, c


# --------------------------------------------------------------------------------------
# (d) lensed correlation functions
# --------------------------------------------------------------------------------------
def _cgl_first_order(tables, specs, g, lmax):
    """First-order terms in g = C_gl(beta) that the main text of CL05 drops."""
    l, L, pre = _ell_consts(lmax)
    m2, m3 = (l >= 2).astype(float), (l >= 3).astype(float)
    sq = _sq
    terms = (
        ("tt", "d11", L / 2, 0), ("tt", "d00", -L / 2, 0),
        ("plus", "d22", -(L - 4) / 2 * m2, 1), ("plus", "d33", (L - 6) / 4 * m3, 1),
        ("plus", "d11", (L - 2) / 4 * m2, 1),
        ("minus", "d2m2", -(L - 4) / 2 * m2, 2), ("minus", "d1m3", 0.5 * sq((L - 2) * (L - 6)) * m3, 2),
        ("x", "d20", -(L - 2) / 2 * m2, 3), ("x", "d1m1", 0.25 * sq(L * (L - 2)) * m2, 3),
        ("x", "d13", 0.25 * sq(L * (L - 6)) * m3, 3),
    )
    out = {f: jnp.zeros_like(g) for f in _FUNCS}
    for func, tab, coef, si in terms:
        out[func] = out[func] + g * (tables[tab] @ (jnp.asarray(pre * coef) * specs[si]))
    return out


def _corr_block(tables, specs, s, c, plan, lmax, g=None):
    _, L, _ = _ell_consts(lmax)
    L = jnp.asarray(L)
    E1 = jnp.expm1(-0.5 * L[None, :] * s[:, None])       # exp(-L s / 2) - 1, stable at small s
    dxi = {f: jnp.zeros_like(s) for f in _FUNCS}
    unl = {}
    for tab, (A, spec_idx, meta) in plan.items():
        d = tables[tab]
        coefs = jnp.asarray(A) * specs[jnp.asarray(spec_idx)]      # (rows, nl)
        U = d @ coefs.T                                            # unlensed-type sums
        S = (E1 * d) @ coefs.T                                     # sum_l coef (E_l - 1) d
        for r, (func, p, k, is_unl) in enumerate(meta):
            if p == 0:
                dxi[func] = dxi[func] + jnp.exp(0.5 * k * s) * S[:, r] + jnp.expm1(0.5 * k * s) * U[:, r]
                if is_unl:
                    unl[func] = U[:, r]
            else:
                dxi[func] = dxi[func] + c ** p * jnp.exp(0.5 * k * s) * (S[:, r] + U[:, r])
    if g is not None:
        extra = _cgl_first_order(tables, specs, g, lmax)
        dxi = {f: dxi[f] + extra[f] for f in _FUNCS}
    return dxi, unl


def corr_functions(tables, cl_tt, cl_ee, cl_te, s, c, cl_bb=None, *, exponents="exact",
                   beta_block=None, g=None):
    """Lensed correlation functions xi~ (T), xi~_+, xi~_-, xi~_X on the nodes of the tables.

    cl_* are C_l (not D_l) on l = 0..lmax; s, c = sigma^2(beta), C_gl,2(beta).
    Returns a dict with 'xi' (unlensed), 'dxi' (lensed minus unlensed) and 'xi_lensed' (the
    sum), each a dict over 'tt', 'plus', 'minus', 'x'.  dxi is formed without cancellation.  beta_block: process the nodes in blocks of this size (lax.map) to bound the
    (nodes x l) temporaries; the number of nodes must be a multiple of it.
    g: optional C_gl(beta) = C_gl(0) - sigma^2; if given, the first-order C_gl terms
    are added (needs tables['d33']); default None = the CL05 main-text form (cgl='drop').
    """
    lmax = cl_tt.shape[-1] - 1
    if cl_bb is None:
        cl_bb = jnp.zeros_like(cl_tt)
    specs = jnp.stack([cl_tt, cl_ee + cl_bb, cl_ee - cl_bb, cl_te])
    plan = _row_plan(lmax, exponents)
    nb = s.shape[0]
    if beta_block is None or beta_block >= nb:
        dxi, unl = _corr_block(tables, specs, s, c, plan, lmax, g)
    else:
        if nb % beta_block:
            raise ValueError("number of nodes must be a multiple of beta_block")
        nchunk = nb // beta_block
        tab_c = {k: v.reshape(nchunk, beta_block, -1) for k, v in tables.items()}

        gg = jnp.zeros_like(s) if g is None else g

        def f(args):
            tc, sc, cc, gc = args
            return _corr_block(tc, specs, sc, cc, plan, lmax, None if g is None else gc)

        dxi, unl = jax.lax.map(f, (tab_c, s.reshape(nchunk, -1), c.reshape(nchunk, -1),
                                   gg.reshape(nchunk, -1)))
        dxi = {k: v.reshape(nb) for k, v in dxi.items()}
        unl = {k: v.reshape(nb) for k, v in unl.items()}
    return {"xi": unl, "dxi": dxi, "xi_lensed": {k: unl[k] + dxi[k] for k in _FUNCS}}


# --------------------------------------------------------------------------------------
# (e) inverse transform
# --------------------------------------------------------------------------------------
def inverse_transform(tables, weights, dxi):
    """Delta C_l from Delta xi: C~ = 2 pi int xi~ d dcos(beta) by quadrature.

    Returns dict of lensed-minus-unlensed C_l for 'tt', 'ee', 'bb', 'te'  (l = 0..lmax):
    Delta(EE+BB) from d22, Delta(EE-BB) from d_{2,-2}.
    """
    tp = 2.0 * jnp.pi
    d_tt = tp * ((weights * dxi["tt"]) @ tables["d00"])
    d_p = tp * ((weights * dxi["plus"]) @ tables["d22"])
    d_m = tp * ((weights * dxi["minus"]) @ tables["d2m2"])
    d_te = tp * ((weights * dxi["x"]) @ tables["d20"])
    return {"tt": d_tt, "ee": 0.5 * (d_p + d_m), "bb": 0.5 * (d_p - d_m), "te": d_te}


# --------------------------------------------------------------------------------------
# (f) entry points
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=2)
def _tables_np(lmax, ntheta, beta_max):
    xmin = -1.0 if beta_max is None else math.cos(beta_max)
    x, w = gauss_legendre_nodes(ntheta, xmin)
    return x, w


_TABLE_CACHE = {}


def get_tables(lmax, ntheta=None, beta_max=None, with_cgl=False):
    """(weights, tables) for Gauss-Legendre nodes; cached by (lmax, ntheta, beta_max, with_cgl)."""
    _require_x64()
    if ntheta is None:
        ntheta = int(2 ** math.ceil(math.log2(1.6 * lmax)))
    key = (int(lmax), int(ntheta), beta_max, bool(with_cgl))
    if key not in _TABLE_CACHE:
        if len(_TABLE_CACHE) >= 2:
            _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
        x, w = _tables_np(*key[:3])
        _TABLE_CACHE[key] = (jnp.asarray(w), wigner_tables(key[0], x, key[3]))
    return _TABLE_CACHE[key]


@functools.partial(jax.jit, static_argnames=("exponents", "beta_block", "lmax_psi", "cgl"))
def lensed_dl_from_tables(tables, weights, dl_tt, dl_ee, dl_te, dl_pp, dl_bb=None, *,
                          exponents="exact", beta_block=None, lmax_psi=None, cgl="drop"):
    """Lensed D_l on l = 0..lmax from unlensed D_l on l = 0..lmax (arrays of length lmax+1;
    entries l < 2 are ignored). Pure function of its array arguments: vmap over the dl_*."""
    lmax = dl_tt.shape[-1] - 1
    _, L, _ = _ell_consts(lmax)
    ok = L > 2.5                                          # l >= 2
    Lsafe = np.where(ok, L, 1.0)
    to_c = jnp.asarray(np.where(ok, 2.0 * np.pi / Lsafe, 0.0))
    to_p = jnp.asarray(np.where(ok, 2.0 * np.pi / Lsafe ** 2, 0.0))
    if lmax_psi is not None:
        to_p = to_p * jnp.asarray(np.arange(lmax + 1) <= lmax_psi)
    cl_tt, cl_ee, cl_te = dl_tt * to_c, dl_ee * to_c, dl_te * to_c
    cl_bb = jnp.zeros_like(cl_tt) if dl_bb is None else dl_bb * to_c
    cl_psi = dl_pp * to_p
    s, c = deflection_stats(tables, cl_psi)
    if cgl not in ("drop", "first_order"):
        raise ValueError("cgl must be 'drop' or 'first_order'")
    g = None
    if cgl == "first_order":                    # C_gl(beta) = C_gl(0) - sigma^2
        _, Lg, preg = _ell_consts(lmax)
        g = jnp.sum(jnp.asarray(preg * Lg) * cl_psi) - s
    out = corr_functions(tables, cl_tt, cl_ee, cl_te, s, c, cl_bb, exponents=exponents,
                         beta_block=beta_block, g=g)
    dC = inverse_transform(tables, weights, out["dxi"])
    fac = jnp.asarray(np.where(ok, L / (2.0 * np.pi), 0.0))
    return {"tt": dl_tt * jnp.asarray(ok) + fac * dC["tt"],
            "ee": dl_ee * jnp.asarray(ok) + fac * dC["ee"],
            "te": dl_te * jnp.asarray(ok) + fac * dC["te"],
            "bb": (0.0 if dl_bb is None else dl_bb * jnp.asarray(ok)) + fac * dC["bb"]}


def lensed_dl(ells, dl_tt, dl_ee, dl_te, dl_pp, lmax=None, ntheta=None, dl_bb=0.0,
                     tables=None, *, exponents="exact", lmax_psi=None, beta_max=None,
                     beta_block=None, cgl="drop"):
    """Lensed D_ell (muK^2) for tt, ee, te, bb on ells, from unlensed D_ell on ells = 2..ell_max.

    dl_pp = [L(L+1)]^2 C_L^{pp} / (2 pi). ells must be concrete (not traced).
    lmax: highest multipole of the sums (default ells[-1]); ntheta: number of Gauss-Legendre
    nodes. tables: optional (weights, tables) from get_tables. Differentiable in dl_*.
    Returns a dict with keys 'Dl_TT_lensed', 'Dl_EE_lensed',
    'Dl_BB_lensed', 'Dl_TE_lensed', each an array over ells.
    """
    _require_x64()
    ells_np = np.asarray(ells).astype(int)
    if lmax is None:
        lmax = int(ells_np.max())
    if ells_np.max() > lmax:
        raise ValueError("ells exceed lmax")
    if tables is None:
        tables = get_tables(lmax, ntheta, beta_max, with_cgl=(cgl == "first_order"))
    weights, tabs = tables

    def embed(a):
        a = jnp.asarray(a, dtype=jnp.float64)
        return jnp.zeros(lmax + 1).at[ells_np].set(a)

    kw = dict(exponents=exponents, beta_block=beta_block, lmax_psi=lmax_psi, cgl=cgl)
    dl_bb_full = None if (np.ndim(dl_bb) == 0 and float(dl_bb) == 0.0) else embed(dl_bb)
    out = lensed_dl_from_tables(tabs, weights, embed(dl_tt), embed(dl_ee), embed(dl_te),
                                embed(dl_pp), dl_bb_full, **kw)
    names = {"tt": "Dl_TT_lensed", "ee": "Dl_EE_lensed", "bb": "Dl_BB_lensed", "te": "Dl_TE_lensed"}
    return {names[k]: out[k][ells_np] for k in ("tt", "ee", "bb", "te")}