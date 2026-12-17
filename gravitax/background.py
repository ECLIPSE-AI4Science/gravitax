"""Background cosmology of a flat universe: expansion rate, conformal time, sound horizon, age.

The Friedmann equation is written through a single quantity, grhoa2 = 8 pi G rho_tot a^4, assembled from
coefficients grho_i that each multiply a power of the scale factor. From it the module builds H(a), the
conformal time eta(a), the comoving distance chi(z), the sound horizon and the cosmic age.

Units: distances and times in Mpc (c = 1), H and k in Mpc^-1.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
from gravitax._nu_quadrature import neutrino_momentum_bins

from gravitax.constants import (
    c_km_s, sigma_T, G, Mpc_in_m, sigma_SB, m_H, not4, c_SI, SECONDS_PER_GYR,
)
from gravitax.spline import CubicSpline
from gravitax.utils import gauss_legendre_quad


# Kelvin per electron-volt; (m_nu in eV) * _EV_IN_KELVIN / T_cmb is the dimensionless amnu.
_EV_IN_KELVIN = 1.62581581e4


def get_neutrino_momentum_bins(nqmax=3):
    """Momentum quadrature for the massive-neutrino perturbations: (q, w) for nqmax = 3, 4 or 5.

    q: comoving momenta in units of k_B T_nu0 / c (the published nodes); w: weights normalised by the
    Fermi-Dirac constant 7 pi^4 / 120. See ``gravitax/_nu_quadrature.py``.
    """
    return neutrino_momentum_bins(nqmax)


def nu_background(a, amnu, nq=3):
    """Compute massive neutrino BACKGROUND density and pressure in units of one massless species.

    This is the background integrator used by compute_background.
    The 3-5 node quadrature from get_neutrino_momentum_bins is intended for
    perturbation moment integration (F_l, theta_nu, shear_nu).

    The background uses 128-point Gauss-Legendre quadrature of the Fermi-Dirac integrand
    for the background, regardless of nq (which still controls perturbations).
    For amnu=0, rhonu=1 and pnu=1/3 exactly (ultra-relativistic limit).

    Parameters
    ----------
    a : float
        Scale factor.
    amnu : float
        m_nu * c^2 / (k_B * T_cmb) -- standard convention (uses T_cmb not T_nu).
    nq : int
        Perturbation bin count (kept for interface consistency; it has no effect on this
        function).

    Returns
    -------
    rhonu, pnu : floats
        Density and pressure ratios to one massless neutrino species.
    """
    # High-precision Gauss-Legendre quadrature of the Fermi-Dirac integral:
    #   rho_nu(amnu, a) / rho_nu(0) = (1 / (7*pi^4/120)) * int_0^inf dq q^3 f_0(q) * sqrt(1 + (a*amnu/q)^2)
    #   p_nu(amnu, a)   / rho_nu(0) = (1 / (3 * 7*pi^4/120)) * int_0^inf dq q^3 f_0(q) / sqrt(1 + (a*amnu/q)^2)
    # where f_0(q) = 1 / (e^q + 1) is the Fermi-Dirac distribution and 7*pi^4/120
    # is the normalization so that the massless limit gives rho_nu/rho_nu(0) = 1 exactly.
    #
    # We substitute q = Q_MAX * (u + 1) / 2 so that u in [-1, 1] maps to q in [0, Q_MAX].
    # Q_MAX = 30 cuts the integral at q = 30. The tail beyond the cut has a relative size of about 5e-10 of the
    # massless integral (7 pi^4 / 120; e^-30 ≈ 9e-14 is only the Fermi-Dirac factor at the cut, and the q^3 weight
    # raises the tail integral to about 2.8e-9). For the massive integrands it stays below 4e-9 up to a * amnu = 100.
    from gravitax.utils import gl128
    GL_NODES_128, GL_WEIGHTS_128 = gl128()
    Q_MAX = 30.0
    fermi_dirac_const = 5.682196976983475  # 7*pi^4/120
    u = GL_NODES_128
    q = 0.5 * Q_MAX * (u + 1.0)
    dq_du = 0.5 * Q_MAX
    f0 = 1.0 / (jnp.exp(q) + 1.0)
    # v = 1/gamma_nu (ultra-rel limit: v -> 1 as amnu -> 0)
    v = 1.0 / jnp.sqrt(1.0 + (a * amnu / q) ** 2)
    # rho integrand: q^3 * f_0 / v   (=> q^3 f_0 * gamma_nu = q^2 * E(q)/T * f_0)
    rho_integrand = q ** 3 * f0 / v
    # pressure integrand: q^3 * f_0 * v / 3
    p_integrand = q ** 3 * f0 * v / 3.0
    rhonu = dq_du * jnp.dot(GL_WEIGHTS_128, rho_integrand) / fermi_dirac_const
    pnu = dq_du * jnp.dot(GL_WEIGHTS_128, p_integrand) / fermi_dirac_const
    return rhonu, pnu


def tabulate_background(params):
    """Turn one parameter dict into the background coefficients used by every later stage.

    Every species is stored as a constant grho_i; multiplied by the power of a that matches its
    equation of state, it contributes to grhoa2(a), which is 8 pi G times the total density times a^4.
    The expansion rate and the conformal-time derivative are both one square root of grhoa2 away
    (see hubble and dtauda below).

    Massive neutrinos are handled by dividing the N_eff budget into a massless and a massive part. The
    massive part's density and pressure are tabulated on a ln(a) grid and interpolated with CubicSpline.
    """
    hubble_h = params['h']
    ob_h2, oc_h2, y_he = params['omega_b_h2'], params['omega_c_h2'], params['Y_He']
    h0_mpc = 100 * hubble_h / c_km_s                  # Hubble rate today, natural units (inverse Mpc)
    inv_c_100 = 100.0 / c_km_s                        # inverse Hubble length for h = 1
    crit_coef = 3 * inv_c_100**2                      # converts an omega_i h^2 into a grho_i coefficient

    # Curvature and dark-energy switches are read first; they are plain parameter look-ups.
    omega_k = params.get('omk', 0.0)
    w0_de = params.get('w0', -1.0)
    wa_de = params.get('wa', 0.0)
    cs2_de = params.get('cs2_fld', 1.0)

    # The CMB temperature fixes the photon share: its black-body energy density, read as a mass density in SI
    # units and divided by the h = 1 critical density, gives omega_gamma h^2.
    t_cmb = params['T_cmb']
    phot_mass_dens = 4 * sigma_SB / c_SI**3 * t_cmb**4
    h100_si = 100 * 1e3 / Mpc_in_m                    # 100 km/s/Mpc in s^-1
    eight_pi_g = 8 * jnp.pi * G
    crit_dens_h1 = 3 * h100_si**2 / eight_pi_g        # critical mass density for h = 1 (kg m^-3)
    omega_phot_h2 = phot_mass_dens / crit_dens_h1
    grho_phot = crit_coef * omega_phot_h2             # radiation-like: contributes a^0 to grhoa2

    # Massless-species coefficient: 8 pi G rho a^4 of one neutrino species at the instantaneous-decoupling temperature
    grho_per_nu = grho_phot * 7 / 8 * (4 / 11) ** (4 / 3)

    # The N_eff budget is always divided into a massless and a massive part, also at mnu = 0. At mnu = 0 the
    # dimensionless mass amnu vanishes and nu_background() returns the ultra-relativistic limit (rhonu close to 1),
    # so the massive part then behaves exactly like one more massless species. Keeping a single code path lets
    # jax.vmap run over cosmologies with different mnu.
    mnu_sum = params.get('mnu', 0.0)
    n_massive = params.get('num_massive_nu', 1)

    # Neutrinos are slightly hotter than the instantaneous-decoupling value because decoupling was not
    # instantaneous: for N_eff > 3 the temperature carries the factor (N_eff / 3)^(1/4), and the density of one species
    # the fourth power of it. The total radiation stays at N_eff * grho_per_nu, with the massless part taking
    # the remainder, so the mnu = 0 total is unchanged. The factor gives omega_nu, and its derivative with respect
    # to mnu, the (N_eff/3)^(3/4) scaling.
    heat_boost = (params['N_eff'] / 3.0) ** 0.25
    mass_each = mnu_sum / n_massive                   # zero when mnu = 0
    amnu_dimless = mass_each * _EV_IN_KELVIN / t_cmb / heat_boost  # zero when mnu = 0

    grho_massive_nu = grho_per_nu * n_massive * heat_boost ** 4
    grho_massless_nu = grho_per_nu * (params['N_eff'] - n_massive * heat_boost ** 4)
    grho_cdm = crit_coef * oc_h2                      # pressureless: contributes a^1 to grhoa2
    grho_bar = crit_coef * ob_h2                      # pressureless as well

    # Scattering rate per unit conformal time today, per free electron per hydrogen nucleus; the thermal history
    # multiplies it by the ionisation fraction and by a^-2.
    baryon_dens_si = ob_h2 * crit_dens_h1
    n_h_per_mpc3 = (1 - y_he) * baryon_dens_si / m_H * Mpc_in_m**3
    sigma_T_mpc2 = sigma_T / Mpc_in_m**2              # Thomson cross section in Mpc^2
    thomson_coef = sigma_T_mpc2 * n_h_per_mpc3

    # Helium nuclei per hydrogen nucleus, from the helium mass fraction and the atomic mass ratio.
    he_to_h = y_he / (not4 * (1 - y_he))

    # Massive-neutrino density and pressure on a ln(a) grid. The tables are built in every case, mnu = 0 included,
    # where ln(rhonu) is about 0: the splines stay well defined and no Python-level None test is needed that would
    # break jax.vmap over mnu.
    a_grid = jnp.logspace(-9, jnp.log10(1.1), 512)
    if params.get('_pk_lean_nu0', False):
        # Lean P(k) set-up (key set only by the P(k) driver, and only with m_nu = 0 held fixed): at amnu = 0
        # nu_background no longer depends on a, so one evaluation broadcast over the grid equals the vmapped table.
        rho_at_start, p_at_start = nu_background(a_grid[0], amnu_dimless)
        rho_tab = jnp.full_like(a_grid, rho_at_start)
        p_tab = jnp.full_like(a_grid, p_at_start)
    else:
        rho_tab = jax.vmap(lambda aa: nu_background(aa, amnu_dimless)[0])(a_grid)
        p_tab = jax.vmap(lambda aa: nu_background(aa, amnu_dimless)[1])(a_grid)
    ln_rho_spline = CubicSpline(jnp.log(a_grid), jnp.log(rho_tab))
    ln_p_spline = CubicSpline(jnp.log(a_grid),
                              jnp.log(jnp.maximum(p_tab, 1e-30)))

    # Closure of the flat universe: the dark-energy density today is what remains after matter, radiation, massive
    # neutrinos and curvature. grho_lambda is the coefficient 8 pi G rho_de0; the closure is the same
    # for a cosmological constant and for the CPL form, whose factor equals 1 at a = 1.
    # With omk = 0 the curvature term drops out and the result is unchanged.
    rho_nu_now = jnp.exp(ln_rho_spline.evaluate(0.0))
    omega_massive_nu = grho_massive_nu * rho_nu_now / (crit_coef * hubble_h ** 2)
    omega_matter = (oc_h2 + ob_h2) / hubble_h**2
    omega_rad = (grho_phot + grho_massless_nu) / (crit_coef * hubble_h**2)
    grho_lambda = crit_coef * (1 - omega_matter - omega_rad - omega_massive_nu - omega_k) * hubble_h**2

    # Spatial curvature: K = -omk H0^2 (Mpc^-2), so omk > 0 is open (K < 0) and omk < 0 is closed (K > 0). The
    # curvature enters grhoa2 as a pseudo-fluid with rho_k ~ a^-2 and coefficient grho_curv = -3 K. The Python flag
    # `curved` is static: a concrete omk = 0 takes the flat path, which leaves the result unchanged; a concrete nonzero omk
    # or a traced omk takes the curved path, so derivatives at omk = 0 are available.
    k_is_concrete = not isinstance(omega_k, jax.core.Tracer)
    is_curved = not (k_is_concrete and float(omega_k) == 0.0)
    grho_curv = crit_coef * omega_k * hubble_h**2
    curv_K = -omega_k * h0_mpc**2

    # Dark energy w(a) = w0 + wa (1 - a). The branch is chosen statically from concrete w0 and wa: at (-1, 0) the fluid
    # term is skipped altogether and the result is the same as for a cosmological constant; traced w0 or wa
    # select the dynamical branch.
    w_is_concrete = not (isinstance(w0_de, jax.core.Tracer) or isinstance(wa_de, jax.core.Tracer))
    dyn_de = not (w_is_concrete and float(w0_de) == -1.0 and float(wa_de) == 0.0)

    return {
        'H0': h0_mpc,
        'h': hubble_h,
        'grhog': grho_phot,
        'grhornomass': grho_massless_nu,
        'grhoc': grho_cdm,
        'grhob': grho_bar,
        'grhov': grho_lambda,
        'w0': w0_de,
        'wa': wa_de,
        'cs2_fld': cs2_de,
        'de_dynamical': dyn_de,
        'grhok': grho_curv,
        'curved': is_curved,
        'omk': omega_k,
        'K': curv_K,
        'akthom': thomson_coef,
        'f_He': he_to_h,
        'Y_He': y_he,
        'T_cmb': t_cmb,
        # massive-neutrino quantities
        'amnu': amnu_dimless,
        'N_massive': n_massive,
        'grho_mnu': grho_massive_nu,
        'logrhonu_spline': ln_rho_spline,
        'logpnu_spline': ln_p_spline,
    }


def de_density_factor(a, w0, wa):
    """CPL dark-energy density factor f(a) such that 8piG*rho_de(a)*a^4 = grhov*f(a).

     rho_de(a)/rho_de0 = a^{-3(1+w0+wa)} * exp(-3 wa (1-a)); times a^4 (the grhoa2
    convention) gives f(a) = a^{1-3(w0+wa)} * exp(-3 wa (1-a)). Neutral (w0=-1,wa=0):
    f = a^4. Shared by grhoa2 (background) and the perturbation RHS so the two paths
    cannot drift. AD-clean (pure power/exp; no extra ODE).
    """
    return a ** (1.0 - 3.0 * (w0 + wa)) * jnp.exp(-3.0 * wa * (1.0 - a))


def grhoa2(a, bg):
    """Sum over species of 8 pi G rho_i a^4 at scale factor a; H and d(eta)/da both follow from it.

    The massive-neutrino part comes from the stored ln(rho_nu) spline, which is built for every
    cosmology, mnu = 0 included.
    """
    result = bg['grhog'] + bg['grhornomass'] + (bg['grhoc'] + bg['grhob']) * a
    if bg.get('de_dynamical', False):
        result = result + bg['grhov'] * de_density_factor(a, bg['w0'], bg['wa'])
    else:
        result = result + bg['grhov'] * a**4   # constant Lambda
    # Spatial curvature pseudo-fluid: 8piG*rho_k*a^4 = grhok*a^2 (rho_k ~
    # a^-2). Static `curved` switch -> concrete omk=0 skips this entirely.
    if bg.get('curved', False):
        result = result + bg['grhok'] * a**2
    # Massive neutrinos: grho_mnu * rhonu(a), where rhonu is in units of
    # one massless neutrino species (so rhonu->1 as a->0).
    rhonu = jnp.exp(bg['logrhonu_spline'].evaluate(
        jnp.log(jnp.maximum(a, 1e-30))))
    result = result + bg['grho_mnu'] * rhonu
    return result


def dtauda(a, bg):
    """Conformal time per unit scale factor (Mpc); the reciprocal of a^2 H, written through grhoa2."""
    inv_h2a4 = 3.0 / grhoa2(a, bg)
    return jnp.sqrt(inv_h2a4)


def hubble(a, bg):
    """H at scale factor a, in inverse Mpc with c = 1: a^2 H is sqrt(grhoa2 / 3)."""
    third = grhoa2(a, bg) / 3.0
    root = jnp.sqrt(third)           # equals a^2 H
    a_sq = a**2
    return root / a_sq


def aH_of_lna(lna, bg):
    """Conformal expansion rate aH in Mpc^-1, as a closed-form function of lna = ln(a).

    aH = sqrt(grhoa2 / 3) / a. It involves no table look-up, so an integration in lna needs no
    searchsorted step to find the background at each stage.
    """
    scale = jnp.exp(lna)
    third = grhoa2(scale, bg) / 3.0
    root = jnp.sqrt(third)           # equals a^2 H
    return root / scale


def dtau_dlna(lna, bg):
    """d(eta)/d(ln a) = 1 / (aH), in Mpc.

    Chain-rule factor that turns a right-hand side in conformal time into one in ln a:
    dy/dlna = (dy/deta) * dtau_dlna.
    """
    return 1.0 / aH_of_lna(lna, bg)


# Panelled quadrature for integrals that start at a = 0 (conformal time, sound horizon, proper time).
# The 128-point Gauss-Legendre rule is applied on five panels with edges at
# [0, 1e-4, 1e-3, 1e-2, 1e-1, 1] x a; this reproduces a high-precision integral to 1e-10.
_QUAD_PANELS = os.environ.get("GX_BG_QUAD_PANELS", "1") != "0"
_PANEL_FRACTIONS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _integrate_from_zero(f, a):
    """Integral of f from 0 to a: one 128-point Gauss-Legendre panel, or five panels."""
    if not _QUAD_PANELS:
        return gauss_legendre_quad(f, 0.0, a)
    edges = _PANEL_FRACTIONS
    return sum(gauss_legendre_quad(f, a * left, a * right) for left, right in zip(edges[:-1], edges[1:]))


def conformal_time(a, bg):
    """Conformal time eta(a) = int_0^a da' / (a'^2 H), in Mpc.

    Uses the panelled 128-point Gauss-Legendre rule of _integrate_from_zero. A scalar a can be traced
    directly; an array a is mapped entry by entry with jax.vmap.
    """
    def eta_at(a_i):
        return _integrate_from_zero(lambda ap: dtauda(ap, bg), a_i)
    scale = jnp.atleast_1d(jnp.asarray(a, dtype=jnp.float64))
    return jnp.squeeze(jax.vmap(eta_at)(scale))


_GL8_X_NP, _GL8_W_NP = np.polynomial.legendre.leggauss(8)      # numpy at import; JAX arrays on first use (utils.jax_constant)


def conformal_time_cumulative(a, bg):
    """eta at every entry of an ASCENDING array a, at a fraction of the per-point cost.

    The first entry comes from the panelled integral from 0 (as in conformal_time). Each later entry adds
    an 8-point Gauss-Legendre integral over the interval to its predecessor, accumulated with a cumulative
    sum. The integrand sqrt(3 / grhoa2) is smooth, so the result matches the per-point 128-point rule to
    round-off (<= 1e-12 relative, measured on the thermodynamics grid) with 16 times fewer integrand calls.
    """
    def deta_da(ap):
        return dtauda(ap, bg)
    a = jnp.asarray(a, dtype=jnp.float64)
    eta_first = _integrate_from_zero(deta_da, a[0])
    left, right = a[:-1], a[1:]
    centre, halfwidth = 0.5 * (right + left), 0.5 * (right - left)
    from gravitax.utils import jax_constant
    _GL8_X, _GL8_W = jax_constant("gl8_x", _GL8_X_NP), jax_constant("gl8_w", _GL8_W_NP)
    abscissae = centre[:, None] + halfwidth[:, None] * _GL8_X[None, :]
    increments = halfwidth * (deta_da(abscissae.reshape(-1)).reshape(abscissae.shape) @ _GL8_W)
    return jnp.concatenate([eta_first[None], eta_first + jnp.cumsum(increments)])


def _sound_integrand(ap, bg):
    """c_s / (a^2 H) at scale factor ap, i.e. 1 / sqrt(grhoa2 (1 + R)) with the baryon loading R."""
    grhob, grhog = bg['grhob'], bg['grhog']
    baryon_part = 0.75 * grhob
    loading = baryon_part * ap       # R = 3 rho_b / (4 rho_gamma), before dividing by the photon term
    loading = loading / grhog
    total = grhoa2(ap, bg)
    total = total * (1.0 + loading)
    return 1.0 / jnp.sqrt(total)


def sound_horizon(a, bg):
    """Distance a sound wave in the photon-baryon fluid travels from a = 0 up to a (comoving Mpc)."""
    return _integrate_from_zero(lambda ap: _sound_integrand(ap, bg), a)


def proper_time(a, bg):
    """Proper (cosmic) time t(a) = int_0^a da'/(a' H) in Mpc (c=1).

    dt = a*d(eta) and d(eta)/da = 1/(a^2 H), so dt/da = 1/(a H). The radiation-era
    integrand 1/(a H) ~ a -> 0 as a -> 0, so the integral converges to a=0 and the
    128-point Gauss-Legendre quadrature on [0, a] (which places no node at exactly 0)
    integrates it. Pure jnp/spline
    composition: differentiable (no implicit solve, no argmax).
    """
    def dt_da(ap):
        return 1.0 / (ap * hubble(ap, bg))
    return _integrate_from_zero(dt_da, a)


def age_Gyr(bg_or_params):
    """Cosmic age t_0 = int_0^1 dt in Gyr.

    Accepts either a background dict (from tabulate_background / compute_background) or a
    cosmological params dict (in which case the background is built first). Differentiable.
    """
    bg = bg_or_params if 'grhog' in bg_or_params else tabulate_background(bg_or_params)
    age_Mpc = proper_time(1.0, bg)
    return age_Mpc * Mpc_in_m / c_SI / SECONDS_PER_GYR


def compute_background(params) -> dict:
    """Background dictionary of tabulate_background, extended by the conformal age, the cosmic age and the equality time."""
    bg_out = tabulate_background(params)
    # Modified-gravity tail (gravitax/modified_gravity.py): with params['modified_gravity'] present and active,
    # the vector is stored under 'mg_vec'. Absent, or concrete mu = Sigma = 1, there is no tail and the
    # graph is the standard one.
    if 'modified_gravity' in params:
        from gravitax.modified_gravity import build_mg_vec, active
        if active(params):
            bg_out['mg_vec'] = build_mg_vec(params['modified_gravity'], bg_out)
        else:
            build_mg_vec(params['modified_gravity'], bg_out)       # validates keys and shapes
    tau0 = conformal_time(1.0, bg_out)
    bg_out['tau0'] = tau0
    if bool(params.get('_pk_lean', False)):
        # Lean P(k) set-up: neither the age nor the equality time is read on that route.
        return bg_out
    bg_out['age_Gyr'] = age_Gyr(bg_out)
    # Matter-radiation equality: massive neutrinos are still relativistic then (rhonu -> 1 as a -> 0), so
    # their coefficient grho_mnu counts as radiation.
    rad_early = bg_out['grhog'] + bg_out['grhornomass'] + bg_out['grho_mnu']
    a_eq = rad_early / (bg_out['grhoc'] + bg_out['grhob'])
    tau_eq = conformal_time(a_eq, bg_out)
    bg_out['tau_eq'] = tau_eq
    return bg_out
