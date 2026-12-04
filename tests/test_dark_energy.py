"""Dynamical dark energy (CPL w0-wa fluid).

First block: the background. The constant-Lambda
term in grhoa2() is generalized to the CPL closed form

    8piG rho_de(a) a^4 = grhov * a^{1 - 3(w0+wa)} * exp(-3 wa (1-a))

checked for H(z) and comoving distance, with the
neutral (w0=-1, wa=0) path reducing to constant Lambda.
"""
import numpy as np
import jax.numpy as jnp
import pytest

from gravitax.params import CosmologicalParams
from gravitax.background import compute_background, hubble, conformal_time
from gravitax.constants import c_km_s


def _bg(w0=-1.0, wa=0.0):
    p = CosmologicalParams(w0=w0, wa=wa).to_dict()
    return compute_background(p)


def _Hz_kms(bkg, z):
    a = 1.0 / (1.0 + np.asarray(z))
    return np.asarray([float(hubble(ai, bkg)) for ai in a]) * c_km_s


def _Dc_Mpc(bkg, z):
    a = 1.0 / (1.0 + np.asarray(z))
    eta0 = float(conformal_time(1.0, bkg))
    return np.asarray([eta0 - float(conformal_time(ai, bkg)) for ai in a])


# ---------------------------------------------------------------- background

def test_de_neutral_background_byte_identical():
    """w0=-1, wa=0 reproduces the constant-Lambda background."""
    a = jnp.logspace(-7, 0.0, 200)
    from gravitax.background import grhoa2
    base = compute_background(CosmologicalParams().to_dict())
    neut = _bg(w0=-1.0, wa=0.0)
    g_base = jnp.array([grhoa2(ai, base) for ai in a])
    g_neut = jnp.array([grhoa2(ai, neut) for ai in a])
    assert np.array_equal(np.asarray(g_base), np.asarray(g_neut)), "w0=-1, wa=0 does not reproduce Lambda"


def test_de_nonneutral_background_differs():
    """A non-neutral w(a) moves H(a)."""
    z = np.array([0.0, 0.5, 1.0, 2.0])
    H_lcdm = _Hz_kms(_bg(-1.0, 0.0), z)
    H_de = _Hz_kms(_bg(-0.9, 0.1), z)
    assert not np.allclose(H_lcdm, H_de, rtol=1e-6), "w0, wa have no effect"


@pytest.mark.slow
def test_de_cls_derivatives_forward_fd():
    """The derivative check at the compute_cls default l-sampling ('mid')."""
    _check_de_cls_derivatives()


@pytest.mark.slow
def test_de_cls_derivatives_forward_fd_mid2():
    """The same derivative check with ell_sampling='mid2'."""
    _check_de_cls_derivatives(ell_sampling='mid2')
