"""Parity test for the bessel_dx kwarg.

compute_cls(...) and compute_cls(..., bessel_dx=0.1) must produce
bit-identical C_ℓ at fiducial cosmology — the kwarg is build-time
(used to construct the Bessel table) and the default is 0.1 (0.01 in earlier versions).

Two tests: fast signature-check, then slow equality check
checked by pytest.mark.slow.
"""
import inspect

import numpy as np
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls


FIDUCIAL = {
    'h': 0.6736,
    'omega_c_h2': 0.1200,
    'omega_b_h2': 0.02237,
    'tau_reion': 0.0544,
    'n_s': 0.9649,
    'A_s': 2.1e-9,
    'N_eff': 3.044,
    'T_cmb': 2.7255,
    'Y_He': 0.245,
    'ell_max': 2500,
    'k_pivot': 0.05,
}


def test_bessel_dx_kwarg_signature():
    """Fast signature check."""
    sig = inspect.signature(compute_cls)
    assert 'bessel_dx' in sig.parameters, (
        f"compute_cls signature missing 'bessel_dx' kwarg. "
        f"Current params: {list(sig.parameters.keys())}"
    )
    default = sig.parameters['bessel_dx'].default
    assert default == 0.1, (                       # the default
        f"Default for bessel_dx should be 0.1, got {default}"
    )


@pytest.mark.slow
def test_bessel_dx_default_matches_explicit_0p1():
    """compute_cls() and compute_cls(bessel_dx=0.1) bit-identical at fiducial."""
    bg = compute_background(FIDUCIAL)
    thermo = compute_thermodynamics(bg, FIDUCIAL)

    res_default = compute_cls(bg, thermo, FIDUCIAL, source_cache_dir=None)
    res_explicit = compute_cls(bg, thermo, FIDUCIAL,
                               bessel_dx=0.1, source_cache_dir=None)

    np.testing.assert_array_equal(
        np.asarray(res_default['Dl_TT']),
        np.asarray(res_explicit['Dl_TT']),
        err_msg='Dl_TT not bit-identical between default and bessel_dx=0.1',
    )
    np.testing.assert_array_equal(
        np.asarray(res_default['Dl_EE']),
        np.asarray(res_explicit['Dl_EE']),
        err_msg='Dl_EE not bit-identical between default and bessel_dx=0.1',
    )
    np.testing.assert_array_equal(
        np.asarray(res_default['Dl_TE']),
        np.asarray(res_explicit['Dl_TE']),
        err_msg='Dl_TE not bit-identical between default and bessel_dx=0.1',
    )
