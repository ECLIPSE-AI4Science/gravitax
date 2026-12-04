"""Differentiable inversion of the acoustic-scale parameter theta_s for the Hubble parameter h.

Parameter inference usually samples the acoustic angle 100*theta_s = 100 * r_s(z*) / D_A(z*) (with the
Hu & Sugiyama fitting formula for z*) instead of h. This module finds the h that reproduces a given
theta_s. The search is a cheap one-dimensional root find on the background alone: no perturbation
solve and no recombination solve are involved. Custom derivative rules implement the full
multivariate implicit-function theorem for the root of

    F(h, p) = theta_s(h, p) - theta_target = 0:
    dh/dp_j = -(d theta_s / d p_j) / (d theta_s / d h)   for every parameter p_j,
    dh/dtheta_target = +1 / (d theta_s / d h).

Every entry of the gradient is filled in, including the cross-derivatives with respect to omega_b and
omega_c.

Forward map
-----------
The map uses the closed-form Hu & Sugiyama z* and the sound-horizon integrand with
R = 3e4 * a * omega_b_h2, the conventional definition of theta_s.
The angular-diameter distance is chi(z*) = tau0 - tau(a*) (flat universe).
"""

import jax
import jax.numpy as jnp

from gravitax.background import tabulate_background, dtauda, conformal_time
from gravitax.constants import c_km_s
from gravitax.utils import gauss_legendre_quad


# ----------------------------------------------------------------------------
# Hu & Sugiyama z* fitting formula.
# ----------------------------------------------------------------------------

def hu_sugiyama_zstar(omega_b_h2, omdm_h2):
    """Hu & Sugiyama fitting formula for the redshift z* of last scattering.

    ``omdm_h2 = omega_c_h2 + omega_nu_h2``. The formula is closed-form, smooth and differentiable, so no
    argmax and no recombination solve are needed. It is the z* of the conventional theta_s definition.
    """
    g1 = 0.0783 * omega_b_h2 ** (-0.238) / (1.0 + 39.5 * omega_b_h2 ** 0.763)
    g2 = 0.560 / (1.0 + 21.1 * omega_b_h2 ** 1.81)
    zstar = 1048.0 * (1.0 + 0.00124 * omega_b_h2 ** (-0.738)) \
        * (1.0 + g1 * (omdm_h2 + omega_b_h2) ** g2)
    return zstar


def _theta_s_scalars(h, omega_b_h2, omega_c_h2, omega_nu_h2,
                     T_cmb, N_eff, num_massive_nu, mnu, Y_He):
    """100*theta_s from explicit scalar inputs (the map described in the module docstring).

    The cosmological inputs are explicit positional arguments so that the custom differentiation rules
    see every dependence. The background is rebuilt at the given h, so the dark-energy closure and H(a)
    follow h (and omega_c, omega_b through the densities).
    """
    bg = tabulate_background({
        'h': h,
        'omega_b_h2': omega_b_h2,
        'omega_c_h2': omega_c_h2,
        'T_cmb': T_cmb,
        'N_eff': N_eff,
        'num_massive_nu': num_massive_nu,
        'mnu': mnu,
        'Y_He': Y_He,
    })

    zstar = hu_sugiyama_zstar(omega_b_h2, omega_c_h2 + omega_nu_h2)
    astar = 1.0 / (1.0 + zstar)

    # Sound horizon r_s(a*) with the baryon loading R = 3e4 * a * omega_b_h2.
    def sound_integrand(ap):
        loading = 3.0e4 * ap * omega_b_h2
        sound_speed = 1.0 / jnp.sqrt(3.0 * (1.0 + loading))
        return dtauda(ap, bg) * sound_speed
    r_sound = gauss_legendre_quad(sound_integrand, 0.0, astar)

    # Comoving distance to z*: chi = tau0 - tau(a*) in a flat universe.
    tau_now = conformal_time(1.0, bg)
    tau_at_star = conformal_time(astar, bg)
    chi = tau_now - tau_at_star

    return 100.0 * r_sound / chi


# ----------------------------------------------------------------------------
# Newton shoot for h and the implicit-function-theorem differentiation rule.
# ----------------------------------------------------------------------------

_NEWTON_ITERATIONS = 30  # fixed count, so the loop is a lax.fori_loop (friendly to accelerators)


@jax.custom_jvp
def _shoot_h(theta_target, omega_b_h2, omega_c_h2, omega_nu_h2,
             T_cmb, N_eff, num_massive_nu, mnu, Y_He):
    """Hubble parameter h with 100*theta_s(h, p) = theta_target, by undamped Newton iteration.

    The start value is a quadratic fit in 100*theta. The slope d theta_s / d h comes from automatic differentiation, so no
    finite differences are needed. z* is smooth, so Newton needs no damping against 2-cycles.
    """
    h_start = 3.54 * theta_target ** 2 - 5.455 * theta_target + 2.548
    fixed = (omega_b_h2, omega_c_h2, omega_nu_h2, T_cmb, N_eff, num_massive_nu, mnu, Y_He)

    def theta_of_h(h_trial):
        return _theta_s_scalars(h_trial, *fixed)

    def newton_update(_, h_trial):
        theta_here = theta_of_h(h_trial)
        slope = jax.grad(theta_of_h)(h_trial)
        return h_trial - (theta_here - theta_target) / slope

    return jax.lax.fori_loop(0, _NEWTON_ITERATIONS, newton_update, h_start)


@_shoot_h.defjvp
def _shoot_h_jvp(primals, tangents):
    """Derivative rule from the implicit-function theorem.

    With F = theta_s - theta_target the root moves by dh = (dtheta_target - d theta_s/d p . dp) / (d theta_s/d h).
    """
    h_root = _shoot_h(*primals)
    fixed, d_fixed = primals[1:], tangents[1:]
    d_target = tangents[0]

    # Denominator: slope of theta_s in h at the root.
    slope = jax.grad(lambda h_trial: _theta_s_scalars(h_trial, *fixed))(h_root)

    # Change of theta_s caused by the parameters, with the root h held fixed.
    _, d_theta_from_params = jax.jvp(lambda *p: _theta_s_scalars(h_root, *p), fixed, d_fixed)

    return h_root, (d_target - d_theta_from_params) / slope


# One custom derivative rule serves the derivatives. It is LINEAR in the tangents,
# h_dot = (d_target - <d theta_s/dp, dp>) / (d theta_s/dh), with both derivatives frozen at the root;
# it carries the dependence on every parameter.


# ----------------------------------------------------------------------------
# Public surface.
# ----------------------------------------------------------------------------

def _extract_scalars(params):
    """Pull the theta_s-relevant scalars from a cosmology dict (with defaults)."""
    omega_b_h2 = params['omega_b_h2']
    omega_c_h2 = params['omega_c_h2']
    T_cmb = params.get('T_cmb', 2.7255)
    N_eff = params.get('N_eff', 3.044)
    num_massive_nu = params.get('num_massive_nu', 1)
    mnu = params.get('mnu', 0.0)
    Y_He = params.get('Y_He', 0.245)

    # omega_nu_h2 (massive-nu physical density today): enters the Hu & Sugiyama z*
    # via omdm_h2 = omega_c_h2 + omega_nu_h2. When mnu=0 there is no massive species
    # -> omega_nu_h2 = 0 exactly (the species is counted as massless radiation, not
    # in omdm). Otherwise derive grho_mnu*rhonu(a=1)/grhocrit_h2 from the background.
    if 'omega_nu_h2' in params:
        omega_nu_h2 = params['omega_nu_h2']
    else:
        try:
            mnu_is_zero = (float(mnu) == 0.0)
        except TypeError:  # traced mnu -> can't branch on value; derive it (works at 0 too)
            mnu_is_zero = False
        omega_nu_h2 = 0.0 if mnu_is_zero else _omega_nu_h2_from_params(params)

    return (omega_b_h2, omega_c_h2, omega_nu_h2,
            T_cmb, N_eff, num_massive_nu, mnu, Y_He)


def _omega_nu_h2_from_params(params):
    """Physical massive-neutrino density today, omega_nu * h^2.

    grho_mnu * rhonu(a=1) is 8piG*rho_nu0*a^4 (a=1), and grhocrit_h2 = 3*(100/c)^2,
    so omega_nu_h2 = grho_mnu * rhonu_today / grhocrit_h2. Independent of h.
    """
    bg = tabulate_background({**params, 'h': params.get('h', 0.6736)})
    grhocrit_h2 = 3.0 * (100.0 / c_km_s) ** 2
    rhonu_today = jnp.exp(bg['logrhonu_spline'].evaluate(0.0))
    return bg['grho_mnu'] * rhonu_today / grhocrit_h2


def cosmomc_theta(params):
    """Forward map: 100 * theta_s for a cosmology dictionary, with the Hu & Sugiyama z*.

    ``params`` must hold at least ``h``, ``omega_b_h2`` and ``omega_c_h2``; ``T_cmb``, ``N_eff``, ``mnu``
    and the like are optional. Returns the acoustic-scale value 100*theta_s, differentiable.
    """
    return _theta_s_scalars(params['h'], *_extract_scalars(params))


def shoot_h_from_theta_s(theta_s_target, other_params):
    """Hubble parameter h that reproduces ``100*theta_s = theta_s_target``.

    ``other_params`` is a cosmology dictionary; an ``h`` in it is ignored because h is the unknown.
    The result is differentiable with respect to ``theta_s_target`` and to every entry of ``other_params``
    that enters theta_s (omega_b_h2, omega_c_h2, omega_nu_h2, ...), through the full multivariate
    implicit-function theorem.
    """
    return _shoot_h(theta_s_target, *_extract_scalars(other_params))


def shoot_H0_from_theta_s(theta_s_target, other_params):
    """As ``shoot_h_from_theta_s`` but returns ``H0 = 100*h`` (km/s/Mpc)."""
    return 100.0 * shoot_h_from_theta_s(theta_s_target, other_params)
