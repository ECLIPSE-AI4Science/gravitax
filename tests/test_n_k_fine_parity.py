"""Parity test for the N_k_fine kwarg of compute_cls.

compute_cls(...) and compute_cls(..., N_k_fine=3000) must produce
bit-identical C_l at fiducial cosmology — N_k_fine=3000 is the
default (6000 until 1.0.1).
"""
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


@pytest.mark.slow
def test_n_k_fine_default_matches_explicit_3000():
    """compute_cls() and compute_cls(N_k_fine=3000) bit-identical."""
    bg = compute_background(FIDUCIAL)
    thermo = compute_thermodynamics(bg, FIDUCIAL)

    res_default = compute_cls(bg, thermo, FIDUCIAL, source_cache_dir=None)
    res_explicit = compute_cls(bg, thermo, FIDUCIAL,
                               N_k_fine=3000, source_cache_dir=None)

    np.testing.assert_array_equal(
        np.asarray(res_default['Dl_TT']),
        np.asarray(res_explicit['Dl_TT']),
        err_msg='Dl_TT not bit-identical between default and N_k_fine=3000',
    )
    np.testing.assert_array_equal(
        np.asarray(res_default['Dl_EE']),
        np.asarray(res_explicit['Dl_EE']),
        err_msg='Dl_EE not bit-identical between default and N_k_fine=3000',
    )
    np.testing.assert_array_equal(
        np.asarray(res_default['Dl_TE']),
        np.asarray(res_explicit['Dl_TE']),
        err_msg='Dl_TE not bit-identical between default and N_k_fine=3000',
    )
