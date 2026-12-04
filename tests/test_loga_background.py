"""Analytic background accessors in lna (log a), tested against the tau-path background.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from gravitax.background import (
    compute_background, hubble, dtauda, aH_of_lna, dtau_dlna,
)
from tests._params import PARAMS


def test_aH_of_lna_matches_a_times_hubble():
    """Conformal Hubble aH(lna) must equal a*H(a) from the existing Friedmann path."""
    bg = compute_background(PARAMS)
    lna = jnp.linspace(-15.0, 0.0, 400)          # a from ~3e-7 to 1
    a = jnp.exp(lna)
    ref = a * hubble(a, bg)                       # conformal Hubble aH in Mpc^-1
    got = aH_of_lna(lna, bg)
    assert np.allclose(np.asarray(got), np.asarray(ref), rtol=1e-10, atol=0.0)


def test_dtau_dlna_is_inverse_aH():
    """dtau/dlna = dtauda(a)*a = 1/(aH). The RHS chain-rule factor."""
    bg = compute_background(PARAMS)
    lna = jnp.linspace(-15.0, 0.0, 400)
    a = jnp.exp(lna)
    ref = dtauda(a, bg) * a
    got = dtau_dlna(lna, bg)
    assert np.allclose(np.asarray(got), np.asarray(ref), rtol=1e-10, atol=0.0)


def test_loga_accessors_jacfwd_finite():
    """The lna accessors must be differentiable and finite."""
    bg = compute_background(PARAMS)
    g = jax.jacfwd(lambda l: aH_of_lna(l, bg))(jnp.array(-7.0))
    assert np.isfinite(float(g))
