"""Nonlinear matter power spectrum from a halo-model fitting function, in JAX.

The nonlinear dimensionless spectrum is the sum of a quasi-linear (two-halo) term and a one-halo term,

    Delta^2(k) = Delta^2_Q(k) + Delta^2_H(k),    Delta^2(k) = k^3 P(k) / (2 pi^2),

with the functional form of Smith et al. (2003, MNRAS 341, 1311, arXiv:astro-ph/0207664, Appendix C), the
coefficients of Takahashi et al. (2012, ApJ 761, 152, arXiv:1208.2701, Appendix A) and the massive-neutrino
corrections of Bird, Viel & Haehnelt (2012, MNRAS 420, 2551, arXiv:1109.4416, Appendix A).

All arithmetic is float64 jax.numpy. Every iteration has a fixed trip count and there is no data-dependent
Python control flow, so the function composes with jax.jit, jax.vmap and automatic differentiation.
Requires jax_enable_x64.
"""
import math

import jax
import jax.numpy as jnp
from jax import lax

_TWO_PI2 = 2.0 * math.pi ** 2
_NU_MASS_DEN = 93.14        # omega_nu = sum m_nu / 93.14 eV (Bird et al. 2012, eq. 1)

# Fixed iteration counts of the root finder for the nonlinear scale.
_N_BISECT = 40
_N_NEWTON = 3
_LNR_SPAN = (math.log(1e-2), math.log(1e2))   # bracket in ln R, in units of 1/k_max and 1/k_min


def _param(params, key, default):
    return jnp.asarray(params.get(key, default), dtype=jnp.float64)


def _densities(params):
    """Density parameters from the parameter dictionary (flat; neutrinos counted as matter)."""
    h = _param(params, "h", None)
    wb = _param(params, "omega_b_h2", None)
    wc = _param(params, "omega_c_h2", None)
    wnu = _param(params, "mnu", 0.0) / _NU_MASS_DEN
    wm = wb + wc + wnu
    return dict(h=h, Om=wm / h ** 2, f_nu=wnu / wm,
                w0=_param(params, "w0", -1.0), wa=_param(params, "wa", 0.0))


def _omega_m_and_w(Om, a, w0, wa):
    """Omega_m(a) of a flat universe without radiation, and the dark-energy equation of state w(a)."""
    de = a ** (-3.0 * (1.0 + w0 + wa)) * jnp.exp(-3.0 * wa * (1.0 - a))   # rho_de(a) / rho_de(1)
    m = Om * a ** -3
    return m / (m + (1.0 - Om) * de), w0 + wa * (1.0 - a)


# ---------------------------------------------------------------------------------------------------------------
# Gaussian-filtered variance and its logarithmic derivatives

def _log_trapezoid_weights(k):
    """Trapezoid weights for an integral over ln k on the (possibly non-uniform) grid k."""
    d = jnp.diff(jnp.log(k))
    zero = jnp.zeros(1, dtype=d.dtype)
    return 0.5 * (jnp.concatenate([d, zero]) + jnp.concatenate([zero, d]))


def _sigma2(lnR, k, delta2, wq):
    """sigma^2(R) = int dln k Delta^2_L(k) exp(-k^2 R^2), trapezoid rule in ln k."""
    u = (k * jnp.exp(lnR)) ** 2
    return jnp.sum(wq * delta2 * jnp.exp(-u))


def _moments(lnR, k, delta2, wq):
    """sigma^2, d ln sigma^2 / d ln R and d^2 ln sigma^2 / d (ln R)^2 at ln R."""
    u = (k * jnp.exp(lnR)) ** 2
    e = wq * delta2 * jnp.exp(-u)
    s0, s1, s2 = jnp.sum(e), jnp.sum(e * u), jnp.sum(e * u * u)
    dlns = -2.0 * s1 / s0
    d2lns = 4.0 * (s2 - s1) / s0 - dlns ** 2
    return s0, dlns, d2lns


def _solve_lnR(k, delta2, wq):
    """ln R_sigma with sigma^2(R_sigma) = 1: fixed-count bisection, then fixed-count Newton steps in ln R.

    The bisection runs on stopped gradients and only supplies the starting point. The Newton steps carry the
    derivatives; started at the converged root, they return the implicit-function derivative of the root.
    """
    k = lax.stop_gradient(k)
    d2s = lax.stop_gradient(delta2)
    lo0 = jnp.log(1.0 / k[-1]) + _LNR_SPAN[0]
    hi0 = jnp.log(1.0 / k[0]) + _LNR_SPAN[1]

    def bisect(_, lohi):
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        above = _sigma2(mid, k, d2s, wq) > 1.0          # sigma^2 falls with R: the root lies at larger R
        return jnp.where(above, mid, lo), jnp.where(above, hi, mid)

    lo, hi = lax.fori_loop(0, _N_BISECT, bisect, (lo0, hi0))
    x = lax.stop_gradient(0.5 * (lo + hi))
    for _ in range(_N_NEWTON):
        s0, dlns, _d2 = _moments(x, k, delta2, wq)
        x = x - jnp.log(s0) / dlns
    return x


# ---------------------------------------------------------------------------------------------------------------
# Fitting function

def _coefficients(n, C, Om_z, w_z, gamma_extra):
    """Takahashi et al. (2012) A6-A14. Returns a, b, c, gamma, alpha, beta, mu, nu, f1, f2, f3."""
    dew = (1.0 - Om_z) * (1.0 + w_z)
    log_a = (1.5222 + 2.8553 * n + 2.3706 * n ** 2 + 0.9903 * n ** 3 + 0.2250 * n ** 4 - 0.6038 * C
             + 0.1749 * dew)
    log_b = -0.5642 + 0.5864 * n + 0.5716 * n ** 2 - 1.5474 * C + 0.2279 * dew
    log_c = 0.3698 + 2.0404 * n + 0.8161 * n ** 2 + 0.5869 * C
    gamma = 0.1971 - 0.0843 * n + 0.8460 * C + gamma_extra
    alpha = jnp.abs(6.0835 + 1.3373 * n - 0.1959 * n ** 2 - 5.5274 * C)
    beta = 2.0379 - 0.7354 * n + 0.3157 * n ** 2 + 1.2490 * n ** 3 + 0.3980 * n ** 4 - 0.1682 * C
    mu = jnp.zeros_like(n)
    log_nu = 5.2105 + 3.6902 * n
    return (10.0 ** log_a, 10.0 ** log_b, 10.0 ** log_c, gamma, alpha, beta, mu, 10.0 ** log_nu,
            Om_z ** -0.0307, Om_z ** -0.0585, Om_z ** 0.0743)


def _row(z, P_row, k, wq, kh, dens, bird_gamma, w_mode):
    """Nonlinear power spectrum [Mpc^3] at one redshift."""
    a = 1.0 / (1.0 + z)
    Om0, f_nu = dens["Om"], dens["f_nu"]
    Om_z, w_z = _omega_m_and_w(Om0, a, dens["w0"], dens["wa"])
    if w_mode == "w0":
        w_z = dens["w0"]

    delta2 = k ** 3 * P_row / _TWO_PI2
    lnR = _solve_lnR(k, delta2, wq)
    _, dlns, d2lns = _moments(lnR, k, delta2, wq)
    n_eff, C = -dlns - 3.0, -d2lns
    y = k * jnp.exp(lnR)                                   # k / k_sigma

    gamma_extra = (0.316 - 0.0765 * n_eff - 0.835 * C) if bird_gamma else 0.0
    a_n, b_n, c_n, gam, alpha, beta, mu, nu, f1, f2, f3 = _coefficients(n_eff, C, Om_z, w_z, gamma_extra)

    # two-halo term with the neutrino-modified arguments (Bird et al. A8-A10)
    d2_tilde = delta2 * (1.0 + 26.3 * f_nu * kh ** 2 / (1.0 + 1.5 * kh ** 2))
    beta_tilde = beta + f_nu * (-6.49 + 1.44 * n_eff ** 2)
    f_y = y / 4.0 + y ** 2 / 8.0
    d2_q = delta2 * (1.0 + d2_tilde) ** beta_tilde / (1.0 + alpha * d2_tilde) * jnp.exp(-f_y)

    # one-halo term with the neutrino factor (Bird et al. A6, A7)
    d2_h_prime = a_n * y ** (3.0 * f1) / (1.0 + b_n * y ** f2 + (c_n * f3 * y) ** (3.0 - gam))
    q_nu = f_nu * (2.080 - 12.4 * (Om0 - 0.3)) / (1.0 + 1.20e-3 * y ** 3)
    d2_h = d2_h_prime / (1.0 + mu / y + nu / y ** 2) * (1.0 + q_nu)

    return _TWO_PI2 * (d2_q + d2_h) / k ** 3


def halofit_table(k, z, P_lin, params, bird_gamma=False, w_mode="local"):
    """Nonlinear matter power spectrum P(k, z) in Mpc^3 from the linear table P_lin.

    Evaluates the halo-model fitting function of Smith et al. (2003) with the recalibrated coefficients of
    Takahashi et al. (2012) and the massive-neutrino corrections of Bird et al. (2012).

    Parameters
    ----------
    k : array (nk,)
        Wavenumbers in 1/Mpc, increasing, covering the scales that contribute to the variance at the
        nonlinear scale.
    z : array (nz,)
        Redshifts.
    P_lin : array (nz, nk)
        Linear total-matter power spectrum in Mpc^3.
    params : dict
        Cosmological parameters: h, omega_b_h2, omega_c_h2, mnu (sum of neutrino masses in eV), w0, wa.
        The universe is flat; the neutrino fraction is f_nu = omega_nu / omega_m with
        omega_nu = mnu / 93.14 eV.
    bird_gamma : bool
        Also apply the small-scale shift of the exponent gamma of Bird et al. (2012, eqs. A4 and A5).
    w_mode : str
        "local" evaluates the dark-energy equation of state in the Takahashi et al. (2012) dark-energy terms at
        each redshift, w(z) = w0 + wa z / (1 + z); "w0" uses w0 at all redshifts.

    Returns
    -------
    array (nz, nk)
        P_nl(k, z) = 2 pi^2 [Delta^2_Q + Delta^2_H] / k^3 in Mpc^3.

    References
    ----------
    Smith R. E. et al., 2003, MNRAS 341, 1311 (arXiv:astro-ph/0207664).
    Takahashi R. et al., 2012, ApJ 761, 152 (arXiv:1208.2701).
    Bird S., Viel M., Haehnelt M. G., 2012, MNRAS 420, 2551 (arXiv:1109.4416).
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("halofit_table needs jax_enable_x64")
    if w_mode not in ("local", "w0"):
        raise ValueError("w_mode must be 'local' or 'w0'")
    dens = _densities(params)
    k = jnp.asarray(k, dtype=jnp.float64)
    z = jnp.asarray(z, dtype=jnp.float64)
    P_lin = jnp.asarray(P_lin, dtype=jnp.float64)
    wq = _log_trapezoid_weights(k)
    kh = k / dens["h"]                                    # k in h/Mpc for the neutrino term (Bird et al. A9)
    row = lambda zi, Pi: _row(zi, Pi, k, wq, kh, dens, bird_gamma, w_mode)
    return jax.vmap(row)(z, P_lin)
