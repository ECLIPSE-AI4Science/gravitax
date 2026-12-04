# Written from Mead et al. 2015 (MNRAS 454, 1958) and Mead et al. 2016 (MNRAS 459, 1468).
"""HMcode-2016 nonlinear matter power spectrum, tabulated-input path, in JAX.

Halo model of Mead et al. 2015 (MNRAS 454, 1958; "M15") with the 2016 fitted parameters of Mead et al. 2016
(MNRAS 459, 1468; "M16", Table 1). The linear spectrum enters as a table P_lin(k, z); the halo model supplies
the ratio Delta^2_HM / Delta^2_lin, which multiplies the input spectrum. Every loop has a fixed trip count, so
the whole calculation composes with jit and differentiation.

Units inside the block: k in h/Mpc, radii in Mpc/h, masses in Msun/h, Delta^2(k) = k^3 P(k) / (2 pi^2).
The linear-table spline is a not-a-knot cubic in ln k.
Requires jax_enable_x64.
"""
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax


def _sp(v):
    """Double nearest to the single-precision rounding of v."""
    return float(np.float32(v))


# ---------------------------------------------------------------------------------------------------------------
# constants

_TWO_PI2 = 2.0 * math.pi ** 2

# linear table: 512 nodes uniform in ln k over [1e-3, 1e2] h/Mpc
_NLIN = 512
_U_LO = math.log(1e-3)
_U_HI = math.log(1e2)
_U_NODES = _U_LO + (_U_HI - _U_LO) * np.arange(_NLIN) / (_NLIN - 1)

# sigma(R) table: 64 nodes uniform in ln R over [1e-4, 1e3] Mpc/h
_NSIG = 64
_LNR_LO = math.log(_sp(1e-4))
_LNR_HI = math.log(1e3)
_LNR_NODES = _LNR_LO + (_LNR_HI - _LNR_LO) * np.arange(_NSIG) / (_NSIG - 1)

# growth table
_NGRO = 64
_A_TAB0 = _sp(1e-3)
_A_INIT = _sp(1e-4)
_RK_SUB = 8

# halo masses: 256 nodes uniform in ln M over [1, 1e18] Msun/h
_NMASS = 256
_LNM_HI = math.log(_sp(1e18))
_THIRD_SP = _sp(1.0 / 3.0)
_FRAC_F_CBRT = 0.01 ** (1.0 / 3.0)       # formation mass fraction f = 0.01 [M15 eq 15], as a radius ratio

# Simpson ladder
_NQ_LEVELS = 16
_NQ = 2 ** (_NQ_LEVELS - 1) + 1
_ADAPT_TOL = _sp(1e-4)

# Sheth & Tormen (1999) mass function, M16 eq 11
_ST_Q = _sp(0.707)
_ST_P = _sp(0.3)
_ST_A = _sp(0.21616)

# M16 Table 1
_DC0, _DC1, _DC2 = _sp(1.59), _sp(0.0314), _sp(0.0123)
_ETA1 = _sp(0.3)
_KSTAR0 = _sp(0.584)
_FD0, _FD1 = _sp(0.0095), _sp(1.37)
_AL0, _AL1 = _sp(3.24), _sp(1.85)

_RHO_CRIT = 2.775e11                      # critical density, h^2 Msun / Mpc^3

_EULER_GAMMA = 0.577215664901532861


# ---------------------------------------------------------------------------------------------------------------
# sine and cosine integrals: rational approximations of Rowe et al. 2015 (Astron. Comput. 10, 121), appendix

_SI_NUM = (1.0, -4.54393409816329991e-2, 1.15457225751016682e-3, -1.41018536821330254e-5,
           9.43280809438713025e-8, -3.53201978997168357e-10, 7.08240282274875911e-13, -6.05338212010422477e-16)
_SI_DEN = (1.0, 1.01162145739225565e-2, 4.99175116169755106e-5, 1.55654986308745614e-7,
           3.28067571055789734e-10, 4.5049097575386581e-13, 3.21107051193712168e-16)
_CI_NUM = (-0.25, 7.51851524438898291e-3, -1.27528342240267686e-4, 1.05297363846239184e-6,
           -4.68889508144848019e-9, 1.06480802891189243e-11, -9.93728488857585407e-15)
_CI_DEN = (1.0, 1.1592605689110735e-2, 6.72126800814254432e-5, 2.55533277086129636e-7,
           6.97071295760958946e-10, 1.38536352772778619e-12, 1.89106054713059759e-15, 1.39759616731376855e-18)
_FA_NUM = (1.0, 7.44437068161936700618e2, 1.96396372895146869801e5, 2.37750310125431834034e7,
           1.43073403821274636888e9, 4.33736238870432522765e10, 6.40533830574022022911e11,
           4.20968180571076940208e12, 1.00795182980368574617e13, 4.94816688199951963482e12,
           -4.94701168645415959931e11)
_FA_DEN = (1.0, 7.46437068161927678031e2, 1.97865247031583951450e5, 2.41535670165126845144e7,
           1.47478952192985464958e9, 4.58595115847765779830e10, 7.08501308149515401563e11,
           5.06084464593475076774e12, 1.43468549171581016479e13, 1.11535493509914254097e13)
_GA_NUM = (1.0, 8.1359520115168615e2, 2.35239181626478200e5, 3.12557570795778731e7,
           2.06297595146763354e9, 6.83052205423625007e10, 1.09049528450362786e12,
           7.57664583257834349e12, 1.81004487464664575e13, 6.43291613143049485e12,
           -1.36517137670871689e12)
_GA_DEN = (1.0, 8.19595201151451564e2, 2.40036752835578777e5, 3.26026661647090822e7,
           2.23355543278099360e9, 7.87465017341829930e10, 1.39866710696414565e12,
           1.17164723371736605e13, 4.01839087307656620e13, 3.99653257887490811e13)


def _horner(coeffs, s):
    """sum_n coeffs[n] s^n by Horner's rule."""
    acc = coeffs[-1]
    for c in coeffs[-2::-1]:
        acc = acc * s + c
    return acc


def sici(x):
    """(Si(x), Ci(x)) for x > 0 (Rowe et al. 2015: Pade forms for x <= 4, auxiliary f, g for x > 4)."""
    x = jnp.asarray(x)
    near = x <= 4.0
    xn = jnp.where(near, x, 1.0)
    xf = jnp.where(near, 5.0, x)
    # x <= 4
    s = xn * xn
    si_n = xn * (_horner(_SI_NUM, s) / _horner(_SI_DEN, s))
    ci_n = _EULER_GAMMA + jnp.log(xn) + s * (_horner(_CI_NUM, s) / _horner(_CI_DEN, s))
    # x > 4: f(x) ~ 1/x, g(x) ~ 1/x^2 as Chebyshev-Pade forms in 1/x^2
    u = 1.0 / (xf * xf)
    fa = (_horner(_FA_NUM, u) / _horner(_FA_DEN, u)) / xf
    ga = u * (_horner(_GA_NUM, u) / _horner(_GA_DEN, u))
    cf, sf = jnp.cos(xf), jnp.sin(xf)
    si_f = 0.5 * math.pi - fa * cf - ga * sf
    ci_f = fa * sf - ga * cf
    return jnp.where(near, si_n, si_f), jnp.where(near, ci_n, ci_f)


# ---------------------------------------------------------------------------------------------------------------
# windows

def tophat_window(x):
    """Fourier transform of the spherical top hat, T(x) = 3 (sin x - x cos x) / x^3 (series below x = 1e-3)."""
    x = jnp.asarray(x)
    far = x >= 1e-3
    xs = jnp.where(far, x, 1.0)
    closed = 3.0 * (jnp.sin(xs) - xs * jnp.cos(xs)) / xs ** 3
    series = 1.0 - x ** 2 / 10.0
    return jnp.where(far, closed, series)


def tophat_window_deriv(x):
    """dT/dx = 3 [(x^2 - 3) sin x + 3 x cos x] / x^4 (series below x = 1e-3)."""
    x = jnp.asarray(x)
    far = x >= 1e-3
    xs = jnp.where(far, x, 1.0)
    closed = (3.0 / xs ** 4) * ((xs ** 2 - 3.0) * jnp.sin(xs) + 3.0 * xs * jnp.cos(xs))
    series = -x / 5.0 + x ** 3 / 70.0
    return jnp.where(far, closed, series)


def _nfw_norms(c):
    """1/m(c) with m(c) = ln(1+c) - c/(1+c), and the second moment Q(c) = int_0^c x^3/(1+x)^2 dx."""
    opc = 1.0 + c
    lg = jnp.log(opc)
    cr = c / opc
    inv_m = 1.0 / (lg - cr)
    q2 = c ** 2 / 2.0 - 2.0 * c + 3.0 * lg - cr
    return inv_m, q2


def _nfw_from_norms(y, c, inv_m, q2):
    """Normalised Fourier transform of a truncated NFW profile (M15 App. A), y = k r_s; clipped to [0, 1]."""
    cy = c * y
    small = cy < 0.2
    ys = jnp.where(small, 1.0, y)
    yc = (1.0 + c) * ys
    si1, ci1 = sici(yc)
    si0, ci0 = sici(ys)
    full = inv_m * (jnp.cos(ys) * (ci1 - ci0) + jnp.sin(ys) * (si1 - si0) - jnp.sin(c * ys) / yc)
    series = 1.0 - y ** 2 * q2 * inv_m / 6.0
    return jnp.clip(jnp.where(small, series, full), 0.0, 1.0)


def nfw_window(k, r_s, c):
    """NFW window W(k, M) for scale radius r_s and concentration c (k is the already-bloated wavenumber)."""
    k, r_s, c = jnp.asarray(k), jnp.asarray(r_s), jnp.asarray(c)
    inv_m, q2 = _nfw_norms(c)
    return _nfw_from_norms(k * r_s, c, inv_m, q2)


# ---------------------------------------------------------------------------------------------------------------
# quadrature: Simpson values from a trapezoid ladder on 2^15 + 1 points

def _simpson_ladder(fv, span):
    """Simpson estimates S_1..S_16 from samples fv[..., 0:_NQ] on a uniform grid of length span."""
    traps = []
    for j in range(1, _NQ_LEVELS + 1):
        sub = fv[..., ::2 ** (_NQ_LEVELS - j)]
        npt = sub.shape[-1]
        inner = jnp.sum(sub[..., 1:-1], axis=-1)
        traps.append(span / (npt - 1) * (inner + (sub[..., 0] + sub[..., -1]) / 2.0))
    simp = [traps[0]] + [(4.0 * traps[j] - traps[j - 1]) / 3.0 for j in range(1, _NQ_LEVELS)]
    return simp


def _simpson_finest(fv, span):
    sub = fv[..., ::2]
    t_c = span / (sub.shape[-1] - 1) * (jnp.sum(sub[..., 1:-1], axis=-1) + (sub[..., 0] + sub[..., -1]) / 2.0)
    t_f = span / (fv.shape[-1] - 1) * (jnp.sum(fv[..., 1:-1], axis=-1) + (fv[..., 0] + fv[..., -1]) / 2.0)
    return (4.0 * t_f - t_c) / 3.0


def _quad(fv, span, adaptive):
    """Integral and the Simpson level used. adaptive: first level j >= 5 with |S_j/S_(j-1) - 1| < tol."""
    if not adaptive:
        val = _simpson_finest(fv, span)
        return val, jnp.full(val.shape, _NQ_LEVELS, dtype=jnp.int32)
    simp = _simpson_ladder(fv, span)
    val = simp[-1]
    lev = jnp.full(val.shape, _NQ_LEVELS, dtype=jnp.int32)
    for j in range(_NQ_LEVELS, 4, -1):        # descending, so the lowest converged level wins
        prev, cur = simp[j - 2], simp[j - 1]
        ok = (jnp.abs(cur / prev - 1.0) < _ADAPT_TOL) & (prev != 0.0)
        val = jnp.where(ok, cur, val)
        lev = jnp.where(ok, j, lev)
    return val, lev


def simpson(f, a, b, adaptive):
    """Integral of f over [a, b] with the Simpson ladder; returns (value, level)."""
    m = jnp.arange(_NQ, dtype=jnp.float64)
    x = a + (b - a) * m / (_NQ - 1)
    return _quad(f(x), b - a, bool(adaptive))


# t grid for the maps k R = (1/t - 1)^alpha of (0, inf) onto (0, 1); end points carry zero integrand
_T_IN = np.arange(1, _NQ - 1, dtype=np.float64) / (_NQ - 1)


def _pad_ends(f):
    z = jnp.zeros(f.shape[:-1] + (1,), f.dtype)
    return jnp.concatenate([z, f, z], axis=-1)


# ---------------------------------------------------------------------------------------------------------------
# interpolation

def _lagrange4(x, xs, ys):
    """Cubic through four nodes (xs[0..3], ys[0..3]) in Lagrange form, at x."""
    out = 0.0
    for m in range(4):
        basis = 1.0
        for l in range(4):
            if l != m:
                basis = basis * ((x - xs[l]) / (xs[m] - xs[l]))
        out = out + ys[m] * basis
    return out


def _cubic_on_interval(x, i, xt, yt):
    """Cubic Lagrange interpolation with interval index i; linear through the end pairs off the table."""
    n = xt.shape[0]
    s = jnp.clip(i - 1, 0, n - 4)
    xs = [xt[s + m] for m in range(4)]
    ys = [yt[s + m] for m in range(4)]
    inside = _lagrange4(x, xs, ys)
    lo = yt[0] + (yt[1] - yt[0]) * (x - xt[0]) / (xt[1] - xt[0])
    hi = yt[n - 1] + (yt[n - 1] - yt[n - 2]) * (x - xt[n - 1]) / (xt[n - 1] - xt[n - 2])
    return jnp.where(x < xt[0], lo, jnp.where(x > xt[n - 1], hi, inside))


def cubic_interp_uniform(x, x_table, y_table):
    """Cubic interpolation on an equally spaced table (index from the spacing)."""
    x, xt, yt = jnp.asarray(x), jnp.asarray(x_table), jnp.asarray(y_table)
    n = xt.shape[0]
    i = jnp.floor((n - 1) * (x - xt[0]) / (xt[n - 1] - xt[0]))
    i = jnp.clip(i, 0, n - 2).astype(jnp.int32)
    return _cubic_on_interval(x, i, xt, yt)


def cubic_interp_sorted(x, x_table, y_table):
    """Cubic interpolation on an increasing table (index by search)."""
    x, xt, yt = jnp.asarray(x), jnp.asarray(x_table), jnp.asarray(y_table)
    n = xt.shape[0]
    i = jnp.searchsorted(xt, x, side="right") - 1
    i = jnp.clip(i, 0, n - 2).astype(jnp.int32)
    return _cubic_on_interval(x, i, xt, yt)


# ---------------------------------------------------------------------------------------------------------------
# linear table

def _thomas_solve(sub, diag, sup, rhs):
    """Tridiagonal elimination without pivoting: sub[i] x_(i-1) + diag[i] x_i + sup[i] x_(i+1) = rhs[i].

    sub[0] and sup[n-1] are not used.
    """
    def down(carry, row):
        c_prev, r_prev = carry
        a_i, b_i, c_i, r_i = row
        piv = b_i - a_i * c_prev
        c_new = c_i / piv
        r_new = (r_i - a_i * r_prev) / piv
        return (c_new, r_new), (c_new, r_new)

    zero = jnp.zeros((), rhs.dtype)
    _, (c_mod, r_mod) = lax.scan(down, (zero, zero), (sub, diag, sup, rhs))

    def up(x_next, row):
        c_i, r_i = row
        x_i = r_i - c_i * x_next
        return x_i, x_i

    _, sol = lax.scan(up, zero, (c_mod, r_mod), reverse=True)
    return sol


@jax.custom_jvp
def _tridiag(sub, diag, sup, rhs):
    return _thomas_solve(sub, diag, sup, rhs)


@_tridiag.defjvp
def _tridiag_jvp(primals, tangents):
    # derivative of the linear system A x = r:  A dx = dr - dA x
    sub, diag, sup, rhs = primals
    dsub, ddiag, dsup, drhs = tangents
    x = _thomas_solve(sub, diag, sup, rhs)
    pad = jnp.zeros((1,), x.dtype)
    x_left = jnp.concatenate([pad, x[:-1]])
    x_right = jnp.concatenate([x[1:], pad])
    d_lhs = dsub * x_left + ddiag * x
    d_lhs = d_lhs + dsup * x_right
    return x, _thomas_solve(sub, diag, sup, drhs - d_lhs)


def _not_a_knot_slopes(x, y):
    """Slopes s_i of the C2 cubic spline through (x_i, y_i) with not-a-knot end conditions.

    With spacings h_i and secants d_i = (y_(i+1) - y_i)(1/h_i), continuity of the second derivative at the interior
    knots gives h_i s_(i-1) + 2 (h_(i-1) + h_i) s_i + h_(i-1) s_(i+1) = 3 (h_i d_(i-1) + h_(i-1) d_i); the end rows impose
    a continuous third derivative at x_1 and at x_(n-2).
    """
    n = x.shape[0]
    h = x[1:] - x[:-1]
    sec = (y[1:] - y[:-1]) * (1.0 / h)
    span_lo = x[2] - x[0]
    span_hi = x[n - 1] - x[n - 3]
    first = (((h[0] + 2.0 * span_lo) * h[1] * sec[0] + h[0] ** 2 * sec[1]) / span_lo)
    last = ((h[n - 2] ** 2 * sec[n - 3] + (2.0 * span_hi + h[n - 2]) * h[n - 3] * sec[n - 2]) / span_hi)
    inner = 3.0 * (h[1:] * sec[:-1] + h[:-1] * sec[1:])
    rhs = jnp.concatenate([first[None], inner, last[None]])
    diag = jnp.concatenate([h[1:2], 2.0 * (h[:-1] + h[1:]), h[n - 3:n - 2]])
    sup = jnp.concatenate([span_lo[None], h[:-1], jnp.zeros((1,), h.dtype)])
    sub = jnp.concatenate([jnp.zeros((1,), h.dtype), h[1:], span_hi[None]])
    return _tridiag(sub, diag, sup, rhs)


def _spline_eval(x, y, s, u):
    """Cubic Hermite interpolant of (x, y, slopes s) at u, in tau = (u - x_i)(1/h_i); defined on [x_0, x_last]."""
    n = x.shape[0]
    i = jnp.clip(jnp.searchsorted(x, u, side="right") - 1, 0, n - 2)
    h = x[i + 1] - x[i]
    tau = (u - x[i]) * (1.0 / h)
    rest = 1.0 - tau
    # Hermite basis on [0, 1]
    b_v0 = (1.0 + 2.0 * tau) * rest * rest
    b_v1 = tau * tau * (3.0 - 2.0 * tau)
    b_s0 = tau * rest * rest
    b_s1 = -tau * tau * rest
    val = (y[i] * b_v0 + y[i + 1] * b_v1) + h * (s[i] * b_s0 + s[i + 1] * b_s1)
    return jnp.where((u >= x[0]) & (u <= x[n - 1]), val, jnp.nan)


def linear_table(kh, Ph):
    """ln Delta^2_lin on the 512 table nodes: not-a-knot cubic spline in ln k (cubic2)."""
    import interpax
    kh, Ph = jnp.asarray(kh), jnp.asarray(Ph)
    x = jnp.log(kh)
    y = jnp.log(kh ** 3 * Ph / _TWO_PI2)
    return interpax.interp1d(jnp.asarray(_U_NODES), x, y, method="cubic2", extrap=False)


def _ln_d2(L, u):
    """Piecewise-linear read-out of ln Delta^2 at ln k = u, extrapolated from the end intervals.

    For u with leading axes (several radii), the table is gathered row by row from a broadcast copy and the rows are
    then summed by a reduction.
    """
    i = jnp.floor((_NLIN - 1) * (u - _U_LO) / (_U_HI - _U_LO))
    i = jnp.clip(i, 0, _NLIN - 2).astype(jnp.int32)
    un = jnp.asarray(_U_NODES)
    ua, ub = un[i], un[i + 1]
    if u.ndim > 1:
        Lr = jnp.broadcast_to(L, u.shape[:-1] + L.shape)
        La = jnp.take_along_axis(Lr, i, axis=-1)
        Lb = jnp.take_along_axis(Lr, i + 1, axis=-1)
    else:
        La, Lb = L[i], L[i + 1]
    return La + (Lb - La) * (u - ua) / (ub - ua)


def _d2(L, k):
    ln_k = jnp.log(k)
    return jnp.exp(_ln_d2(L, ln_k))


# ---------------------------------------------------------------------------------------------------------------
# variance integrals (M16 eqs 3-5; t map of M15 App. A)

def _t_grid(alpha):
    t = lax.optimization_barrier(jnp.asarray(_T_IN))
    kap = (1.0 / t - 1.0) ** alpha
    jac = t * (1.0 - t)
    return t, kap, jac


def _window_once(fn, x):
    """fn(x) evaluated once and materialised, so every use (values and derivatives) sees the same numbers."""
    return lax.optimization_barrier(fn(x))


def _sigma2(L, R, adaptive):
    """sigma^2(R) for an array of radii R (Mpc/h): int Delta^2(k) T(kR)^2 dln k, kR = (1/t - 1)^3."""
    _, kap, jac = _t_grid(3)
    tw = _window_once(tophat_window, kap)
    d2 = _d2(L, kap[None, :] / R[:, None])
    f = d2 * tw ** 2 * 3.0 / jac
    return _quad(_pad_ends(f), 1.0, adaptive)


def _sigma_v2(L, R, adaptive):
    """sigma_d^2(R) = (1/3) int Delta^2(k)/k^2 T(kR)^2 dln k; R = 0 means no window (M16 eq 4)."""
    _, kap, jac = _t_grid(3)
    if R == 0.0:
        k = kap
        f = _d2(L, k) / k ** 2 * 3.0 / jac
    else:
        k = kap / R
        f = _d2(L, k) / k ** 2 * _window_once(tophat_window, k * R) ** 2 * 3.0 / jac
    val, lev = _quad(_pad_ends(f), 1.0, adaptive)
    return val / 3.0, lev


def _slope_integral(L, R, adaptive):
    """I_n(R) = int Delta^2(k) T(kR) T'(kR) kR dln k, kR = (1/t - 1)^2, so that dsigma^2/dlnR = 2 I_n."""
    _, kap, jac = _t_grid(2)
    tw = _window_once(tophat_window, kap)
    dtw = _window_once(tophat_window_deriv, kap)
    f = _d2(L, kap / R) * tw * dtw * kap * 2.0 / jac
    return _quad(_pad_ends(f), 1.0, adaptive)


def _lnsigma_levels(L, adaptive):
    s2, lev = _sigma2(L, jnp.exp(jnp.asarray(_LNR_NODES)), adaptive)
    return 0.5 * jnp.log(s2), lev


def lnsigma_table(L, reference_quadrature):
    """ln sigma evaluated on the 64 radii of the sigma table."""
    return _lnsigma_jit(jnp.asarray(L), bool(reference_quadrature))


@jax.jit
def _lnsigma_jit_impl(L):
    return _lnsigma_levels(L, False)[0]


@jax.jit
def _lnsigma_jit_impl_adaptive(L):
    return _lnsigma_levels(L, True)[0]


def _lnsigma_jit(L, adaptive):
    return _lnsigma_jit_impl_adaptive(L) if adaptive else _lnsigma_jit_impl(L)


# ---------------------------------------------------------------------------------------------------------------
# background and linear growth

def _de_factor(a, w, wa):
    """rho_de(a)/rho_de(1) for w(a) = w + (1 - a) w_a."""
    return a ** (-3.0 * (1.0 + w + wa)) * jnp.exp(-3.0 * wa * (1.0 - a))


def _growth_rhs(a, dl, vl, Om, Ov, Ok, w, wa):
    am3 = a ** -3
    X = _de_factor(a, w, wa)
    H2 = Om * am3 + Ov * X + Ok * a ** -2
    om_a = Om * am3 / H2
    acc = -(Om * am3 + Ov * (1.0 + 3.0 * (w + (1.0 - a) * wa)) * X) / 2.0
    return vl, 1.5 * om_a * dl / a ** 2 - (2.0 + acc / H2) * vl / a


def _growth_solve(Om, Ov, w, wa):
    """Linear growth on the 64-node a table by RK4, 8 equal steps per interval (from a = 1e-4)."""
    Ok = 1.0 - Om - Ov
    nodes = _A_TAB0 + (1.0 - _A_TAB0) * jnp.arange(_NGRO, dtype=jnp.float64) / (_NGRO - 1)
    starts = jnp.concatenate([jnp.asarray([_A_INIT]), nodes[:-1]])

    a_i = _A_INIT
    H2i = Om * a_i ** -3 + Ov * _de_factor(a_i, w, wa) + Ok * a_i ** -2
    f_i = 1.0 - Om * a_i ** -3 / H2i
    p = 1.0 - 3.0 * f_i / 5.0
    y0 = (a_i ** p, p * a_i ** (-3.0 * f_i / 5.0))

    rhs = lambda a, d, v: _growth_rhs(a, d, v, Om, Ov, Ok, w, wa)

    def interval(y, ends):
        a_lo, a_hi = ends
        a_span = a_hi - a_lo
        da = a_span / _RK_SUB

        def step(_, st):
            a_cur, d_cur, v_cur = st
            half = da / 2.0
            sixth = da / 6.0
            s1d, s1v = rhs(a_cur, d_cur, v_cur)
            s2d, s2v = rhs(a_cur + half, d_cur + half * s1d, v_cur + half * s1v)
            s3d, s3v = rhs(a_cur + half, d_cur + half * s2d, v_cur + half * s2v)
            s4d, s4v = rhs(a_cur + da, d_cur + da * s3d, v_cur + da * s3v)
            d_new = d_cur + sixth * (s1d + 2.0 * s2d + 2.0 * s3d + s4d)
            v_new = v_cur + sixth * (s1v + 2.0 * s2v + 2.0 * s3v + s4v)
            return a_cur + da, d_new, v_new

        _, d_end, v_end = lax.fori_loop(0, _RK_SUB, step, (a_lo, y[0], y[1]))
        return (d_end, v_end), d_end

    _, dlt = lax.scan(interval, y0, (starts, nodes))
    return nodes, dlt


def growth_table(Omega_m, Omega_v, w, w_a):
    """(a nodes, g = delta/delta(a=1), delta(a=1)) of the linear growth equation."""
    nodes, dlt = _growth_solve(jnp.asarray(Omega_m), jnp.asarray(Omega_v), jnp.asarray(w), jnp.asarray(w_a))
    return nodes, dlt / dlt[-1], dlt[-1]


def _lcdm_growth_index_integral(Om, adaptive):
    """ln g(a=1/11) for flat LCDM of the same Omega_m from Omega_m(a)^0.55 (Linder 2005), relative to a = 1."""
    lo = 1.0 / 11.0
    m = jnp.arange(_NQ, dtype=jnp.float64)
    a = lo + (1.0 - lo) * m / (_NQ - 1)
    f = -(Om * a ** -3 / (Om * a ** -3 + 1.0 - Om)) ** 0.55 / a
    return _quad(f, 1.0 - lo, adaptive)


# ---------------------------------------------------------------------------------------------------------------
# per-cosmology constants

def _check_massless(params):
    if "mnu" in params:
        mnu = params["mnu"]
        if isinstance(mnu, jax.core.Tracer):
            raise ValueError("This configuration is not available in this release.")
        if float(mnu) != 0.0:
            raise ValueError("This configuration is not available in this release.")


def _hm16_cosmo(params, c_min, eta_0, reference_quadrature=False):
    """Constants of one cosmology for the per-redshift halo-model function."""
    _check_massless(params)
    h = jnp.asarray(params["h"], dtype=jnp.float64)
    wb = jnp.asarray(params["omega_b_h2"], dtype=jnp.float64)
    wc = jnp.asarray(params["omega_c_h2"], dtype=jnp.float64)
    T = jnp.asarray(params.get("T_cmb", 2.7255), dtype=jnp.float64)
    Neff = jnp.asarray(params.get("N_eff", 3.044), dtype=jnp.float64)
    w = jnp.asarray(params.get("w0", -1.0), dtype=jnp.float64)
    wa = jnp.asarray(params.get("wa", 0.0), dtype=jnp.float64)
    Om = (wb + wc) / h ** 2
    Orad = 4.48162687719e-7 * T ** 4 * (1.0 + 0.2271078 * Neff) / h ** 2
    Ov = 1.0 - Om - Orad
    Ok = 1.0 - Om - Ov
    adaptive = bool(reference_quadrature)
    a_tab, dlt = _growth_solve(Om, Ov, w, wa)
    g_tab = dlt / dlt[-1]
    g_inf = cubic_interp_uniform(jnp.asarray(1.0 / 11.0), a_tab, g_tab)
    ln_gl, lev_gl = _lcdm_growth_index_integral(Om, adaptive)
    return {
        "h": h, "Om": Om, "Ov": Ov, "Ok": Ok, "w": w, "wa": wa,
        "n_s": jnp.asarray(params["n_s"], dtype=jnp.float64),
        "rho_bar": _RHO_CRIT * Om,
        "amp_c": jnp.asarray(c_min, dtype=jnp.float64),
        "eta_0": jnp.asarray(eta_0, dtype=jnp.float64),
        "a_tab": a_tab, "g_tab": g_tab,
        "g_inf": g_inf, "ln_gl": ln_gl, "lev_gl": lev_gl,
        "reference_quadrature": adaptive,
    }


# ---------------------------------------------------------------------------------------------------------------
# one redshift

def _trap_rule_weights(grid):
    """Quadrature weights of the trapezoid rule on an increasing grid, such that sum_i w_i F(x_i) approximates int F dx."""
    spacing = grid[1:] - grid[:-1]
    right = jnp.pad(spacing, (0, 1))
    left = jnp.pad(spacing, (1, 0))
    return 0.5 * (right + left)


def _st_multiplicity(nu):
    """Sheth & Tormen (1999) multiplicity f(nu) in the form of M16 eq 11."""
    q = _ST_Q * nu ** 2
    return _ST_A * (1.0 + q ** (-_ST_P)) * jnp.exp(-q / 2.0)


_LN_MASSES = _LNM_HI * np.arange(_NMASS) / (_NMASS - 1)


def _state_at(z, cosmo):
    """Linear growth g(z) (normalised to 1 today) and Omega_m(z)."""
    opz = 1.0 + z
    a = 1.0 / opz
    growth = cubic_interp_uniform(a, cosmo["a_tab"], cosmo["g_tab"])
    matter = cosmo["Om"] * opz ** 3
    e2 = matter + cosmo["Ov"] * _de_factor(a, cosmo["w"], cosmo["wa"]) + cosmo["Ok"] * opz ** 2
    return growth, matter / e2


def _row_variances(table, adaptive):
    """sigma table, sigma_8, sigma_d and sigma_d,100 of one linear table."""
    lnsig, levels = _lnsigma_levels(table, adaptive)
    s2_8, _ = _sigma2(table, jnp.asarray([8.0]), adaptive)
    sd2, _ = _sigma_v2(table, 0.0, adaptive)
    sd2_100, _ = _sigma_v2(table, 100.0, adaptive)
    return {"lnsig": lnsig, "levels": levels, "sigma8": jnp.sqrt(s2_8[0]),
            "sd": jnp.sqrt(sd2), "sd100": jnp.sqrt(sd2_100)}


def _collapse_thresholds(sigma8, omz):
    """delta_c (M16 eq 8) and Delta_v (M16 Table 1)."""
    delta_c = (_DC0 + _DC1 * jnp.log(sigma8)) * (1.0 + _DC2 * jnp.log10(omz))
    return delta_c, 418.0 * omz ** (-0.352)


def _sigma_of_radius(r, lnsig):
    ln_r = jnp.log(r)
    nodes = jnp.asarray(_LNR_NODES)
    return jnp.exp(cubic_interp_uniform(ln_r, nodes, lnsig))


def _formation_redshift(z, growth_z, delta_c, sigma_f, cosmo):
    """Bullock et al. (2001) collapse redshift: g(z_f) = delta_c g(z) / sigma(f^(1/3) r), f = 0.01; z_f >= z."""
    target = delta_c * growth_z / sigma_f
    a_f = cubic_interp_sorted(target, cosmo["g_tab"], cosmo["a_tab"])
    return jnp.where(target > growth_z, z, 1.0 / a_f - 1.0)


def _dark_energy_factor(z, cosmo):
    """Dolag et al. (2004) factor [g(1/11) / g_LCDM(1/11)]^1.5 below z = 10."""
    return jnp.where(z < 10.0, (cosmo["g_inf"] / jnp.exp(cosmo["ln_gl"])) ** 1.5, 1.0)


def _nonlinear_radius(nu, r):
    """Radius where nu = 1, from the sorted table of ln r against ln nu."""
    ln_r = cubic_interp_sorted(jnp.asarray(0.0), jnp.log(nu), jnp.log(r))
    return jnp.where(nu[0] > 1.0, r[0], jnp.exp(ln_r))


def _effective_index(table, radius, n_s, adaptive):
    """n_eff = -3 - dln sigma^2/dln R at the given radius (M16 eq 16), clipped to [n_s - 4, n_s]."""
    s2, levels = _sigma2(table, radius[None], adaptive)
    slope, _ = _slope_integral(table, radius, adaptive)
    return jnp.clip(-3.0 - 2.0 * slope / s2[0], n_s - 4.0, n_s), levels[0]


def _one_halo(kh, nu, eta, r_s, conc, weight, rho_bar, kstar):
    """One-halo Delta^2 (M16 eq 6) with bloated NFW windows and the large-scale damping of M16 eq 17."""
    inv_m, q2 = _nfw_norms(conc)
    y = (kh[:, None] * nu[None, :] ** eta) * r_s[None, :]
    window = _nfw_from_norms(y, conc[None, :], inv_m[None, :], q2[None, :])
    halos = (window * window) @ weight
    s = (kh / kstar) ** 2
    step = 0.5 * (1.0 + jnp.tanh((7.0 - s) / 0.02))
    return kh ** 3 / (_TWO_PI2 * rho_bar) * halos * (1.0 - jnp.exp(-s) * step)


def _two_halo(d2_tab, kh, sd, fdamp):
    """Two-halo Delta^2 (M16 eq 14); the damping is off at the lower clip of f."""
    damped = d2_tab * (1.0 - fdamp * jnp.tanh(kh * sd / jnp.sqrt(fdamp)) ** 2)
    return jnp.maximum(jnp.where(fdamp > 1e-3, damped, d2_tab), 0.0)


def _hm16_ratio(kh, Ph, z, cosmo):
    """Ratio Delta^2_HM / Delta^2_tab at kh (h/Mpc) for one redshift z, and the diagnostics of that row."""
    adaptive = bool(cosmo["reference_quadrature"])
    kh = jnp.asarray(kh)
    z = jnp.asarray(z, dtype=jnp.float64)
    table = linear_table(kh, Ph)
    growth_z, omz = _state_at(z, cosmo)
    var = _row_variances(table, adaptive)
    delta_c, delta_v = _collapse_thresholds(var["sigma8"], omz)

    # halo population: Lagrangian radii, peak heights, trapezoid weights of int M f(nu) dnu
    masses = jnp.exp(jnp.asarray(_LN_MASSES))
    r_lag = (3.0 * masses / (4.0 * math.pi * cosmo["rho_bar"])) ** _THIRD_SP
    nu = delta_c / _sigma_of_radius(r_lag, var["lnsig"])
    weight = _trap_rule_weights(nu) * masses * _st_multiplicity(nu)

    # concentrations and scale radii (r_v = r Delta_v^(-1/3), M16 eq 10)
    z_f = _formation_redshift(z, growth_z, delta_c, _sigma_of_radius(r_lag * _FRAC_F_CBRT, var["lnsig"]), cosmo)
    f_de = _dark_energy_factor(z, cosmo)
    conc = cosmo["amp_c"] * f_de * (1.0 + z_f) / (1.0 + z)
    r_s = r_lag * delta_v ** (-1.0 / 3.0) / conc

    # nonlinear scale and the fitted parameters of M16 Table 1
    rnl = _nonlinear_radius(nu, r_lag)
    neff, level_nl = _effective_index(table, rnl, cosmo["n_s"], adaptive)
    eta = cosmo["eta_0"] - _ETA1 * var["sigma8"]
    kstar = _KSTAR0 / var["sd"]
    fdamp = jnp.clip(_FD0 * var["sd100"] ** _FD1, 1e-3, 0.99)
    alpha = jnp.clip(_AL0 * _AL1 ** neff, 0.5, 2.0)

    d2_tab = jnp.exp(_ln_d2(table, jnp.log(kh)))
    one = _one_halo(kh, nu, eta, r_s, conc, weight, cosmo["rho_bar"], kstar)
    two = _two_halo(d2_tab, kh, var["sd"], fdamp)
    ratio = (two ** alpha + one ** alpha) ** (1.0 / alpha) / d2_tab   # M16 eq 15

    diagnostics = dict(
        dc=delta_c, Dv=delta_v, sig8z=var["sigma8"], sigv=var["sd"], sigv100=var["sd100"],
        nu_min=nu[0], nu_max=nu[-1], c_max=conc[0], c_min=conc[-1], dolag=f_de,
        rnl=rnl, neff=neff, eta=eta, kstar=kstar, fdamp=fdamp, alpha=alpha,
        sigtab=var["levels"], sig_rnl=level_nl, growint=cosmo["lev_gl"],
    )
    return ratio, diagnostics


# ---------------------------------------------------------------------------------------------------------------
# entry point

def hmcode2016_table(k, z, P_lin, params, c_min=3.13, eta_0=0.603, return_info=False, reference_quadrature=False):
    """HMcode-2016 nonlinear P(k, z) (Mpc^3) from a linear table P_lin (Nz, Nk) at k (1/Mpc) and z.

    params: omega_b_h2, omega_c_h2, h, n_s; optional T_cmb, N_eff, w0, wa; massless neutrinos.
    c_min: concentration amplitude A; eta_0: bloating constant (eta = eta_0 - 0.3 sigma_8(z)).
    """
    cp = _hm16_cosmo(params, c_min, eta_0, reference_quadrature)
    h = cp["h"]
    k = jnp.asarray(k)
    z = jnp.asarray(z, dtype=jnp.float64)
    P_lin = jnp.asarray(P_lin)
    kh = k / h

    def per_row(args):
        z_row, p_row = args
        return _hm16_ratio(kh, p_row * h ** 3, z_row, cp)

    ratio, info = lax.map(per_row, (z, P_lin))
    P_nl = P_lin * ratio
    if return_info:
        return P_nl, info
    return P_nl
