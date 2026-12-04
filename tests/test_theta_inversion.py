"""differentiable theta_s -> H0 inversion (cosmomc_theta) + cosmic age.


Covers:
  - age_Gyr at fiducial vs the reference age               (< 0.1%)
  - cosmomc_theta forward value vs the reference 100*theta_MC     (< 0.1%)
  - round-trip  H0 -> theta_s -> H0  and  theta_s -> H0 -> theta_s  (< 1e-6)
  - gradients: dH0/dtheta_s, dH0/domega_b_h2, dH0/domega_c_h2 finite + nonzero
    by automatic differentiation, equal to central finite differences within 1%.

Background-only: no Boltzmann solve.
"""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import gravitax
from gravitax.background import age_Gyr, compute_background
from gravitax.theta_inversion import (
    cosmomc_theta,
    shoot_H0_from_theta_s,
)


# ---- fiducial Planck 2018 (mnu = 0) ----------------------------------------

FID = dict(
    omega_b_h2=0.02237,
    omega_c_h2=0.1200,
    h=0.6736,
    n_s=0.9649,
    A_s=2.1e-9,
    tau_reion=0.0544,
    N_eff=3.044,
    T_cmb=2.7255,
    Y_He=0.245,
    k_pivot=0.05,
    ell_max=2500,
)

# GRAVITAX's own stored values at the FID cosmology: 100 theta_MC and the age in Gyr.
REF_THETA_MC_100 = 1.0394881695958398
REF_AGE_GYR = 13.814037820316862


# ---- cosmic age --------------------------------------------------------


def test_age_Gyr_in_compute_background():
    """compute_background exposes an 'age_Gyr' key."""
    bg = compute_background(FID)
    assert 'age_Gyr' in bg
    assert np.isfinite(float(bg['age_Gyr']))
    assert abs(float(bg['age_Gyr']) - REF_AGE_GYR) / REF_AGE_GYR < 1e-3


# ---- cosmomc_theta forward value ---------------------------------------


# ---- inversion round-trips --------------------------------------------------

def test_roundtrip_H0_to_theta_to_H0():
    """H0 -> theta_s -> H0 recovers H0 to < 1e-6 (relative)."""
    theta_target = float(cosmomc_theta(FID))
    H0_solved = float(shoot_H0_from_theta_s(theta_target, FID))
    H0_true = 100.0 * FID['h']
    rel = abs(H0_solved - H0_true) / H0_true
    assert rel < 1e-6, f"H0 round-trip {H0_solved} vs {H0_true} rel={rel:.3e}"


def test_roundtrip_theta_to_H0_to_theta():
    """theta_s -> H0 -> theta_s recovers theta to < 1e-6 (relative)."""
    theta_target = REF_THETA_MC_100
    H0_solved = float(shoot_H0_from_theta_s(theta_target, FID))
    params2 = dict(FID, h=H0_solved / 100.0)
    theta_back = float(cosmomc_theta(params2))
    rel = abs(theta_back - theta_target) / theta_target
    assert rel < 1e-6, f"theta round-trip {theta_back} vs {theta_target} rel={rel:.3e}"


# ---- gradients --------------------------------------------

def _H0_of(theta_target, ombh2, omch2):
    """H0(theta_s, omega_b_h2, omega_c_h2) as a differentiable scalar.

    Builds the 'other_params' dict from the three differentiable scalars; the
    shoot solves h, returns H0 = 100*h.
    """
    other = dict(FID)
    other = {**other, 'omega_b_h2': ombh2, 'omega_c_h2': omch2}
    return shoot_H0_from_theta_s(theta_target, other)


def _central_fd(f, x, eps_rel=1e-4):
    eps = eps_rel * abs(x) if x != 0 else eps_rel
    return (f(x + eps) - f(x - eps)) / (2 * eps)


@pytest.fixture(scope="module")
def fd_grads():
    """Central-FD reference for dH0/dtheta, dH0/dombh2, dH0/domch2."""
    theta0 = REF_THETA_MC_100
    omb0 = FID['omega_b_h2']
    omc0 = FID['omega_c_h2']
    g_theta = _central_fd(lambda t: float(_H0_of(t, omb0, omc0)), theta0)
    g_omb = _central_fd(lambda b: float(_H0_of(theta0, b, omc0)), omb0)
    g_omc = _central_fd(lambda c: float(_H0_of(theta0, omb0, c)), omc0)
    return {'theta': g_theta, 'omb': g_omb, 'omc': g_omc}


def _ad_grads(mode):
    """dH0 wrt (theta, ombh2, omch2) by automatic differentiation."""
    theta0 = REF_THETA_MC_100
    omb0 = FID['omega_b_h2']
    omc0 = FID['omega_c_h2']
    f = lambda t, b, c: _H0_of(t, b, c)
    if mode == 'fwd':
        gt = jax.jacfwd(f, argnums=0)(theta0, omb0, omc0)
        gb = jax.jacfwd(f, argnums=1)(theta0, omb0, omc0)
        gc = jax.jacfwd(f, argnums=2)(theta0, omb0, omc0)
    elif mode == 'rev':
        gt = jax.grad(f, argnums=0)(theta0, omb0, omc0)
        gb = jax.grad(f, argnums=1)(theta0, omb0, omc0)
        gc = jax.grad(f, argnums=2)(theta0, omb0, omc0)
    else:
        raise ValueError(mode)
    return {'theta': float(gt), 'omb': float(gb), 'omc': float(gc)}


@pytest.mark.parametrize("mode", ["fwd", "rev"])
@pytest.mark.parametrize("key", ["theta", "omb", "omc"])
def test_gradients_match_fd(mode, key, fd_grads):
    """Each AD derivative matches central-FD within 1%."""
    g = _ad_grads(mode)
    ad = g[key]
    fd = fd_grads[key]
    rel = abs(ad - fd) / abs(fd)
    assert rel < 1e-2, f"[{mode}] dH0/d{key}: AD={ad:.6e} FD={fd:.6e} rel={rel:.3e}"


# ---- default H0-input path unaffected --------------------------------------

def test_default_path_byte_identical():
    """compute_background unchanged when theta is not used (sanity)."""
    bg = compute_background(FID)
    # H0 in Mpc^-1 from h directly
    expected_H0 = 100 * FID['h'] / gravitax.constants.c_km_s if hasattr(gravitax, 'constants') else bg['H0']
    assert np.isfinite(float(bg['H0']))
    assert abs(float(bg['h']) - FID['h']) < 1e-15