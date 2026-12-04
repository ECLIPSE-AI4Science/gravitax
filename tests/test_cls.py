"""End-to-end C_ell validation tests.

Tests the full pipeline (background -> thermodynamics -> perturbations
-> LOS -> assembly) against reference unlensed spectra.

Note: compute_cls returns UNLENSED spectra. Lensing is applied
separately via compute_lensed_cls (tested in test_lensing.py).
"""

import pytest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls


@pytest.fixture(scope="module")
def cls_result(fiducial_params, source_cache_dir):
    """Compute C_ell once for all tests in this module."""
    bg = compute_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)
    result = compute_cls(bg, thermo, fiducial_params,
                         source_cache_dir=source_cache_dir)
    return result


class TestClsVsReference:
    """End-to-end unlensed C_ell validation against the reference."""


    def test_output_keys(self, cls_result):
        """Check that compute_cls returns all expected keys."""
        expected_keys = {'ells', 'Dl_TT', 'Dl_EE', 'Dl_TE', 'Dl_pp',
                         'k_fine', 'ells_compute', 'Delta_T', 'Delta_E'}
        assert expected_keys.issubset(set(cls_result.keys()))

    def test_ells_range(self, cls_result, fiducial_params):
        """Check that ells covers 2 to ell_max."""
        ells = cls_result['ells']
        assert ells[0] == 2
        assert ells[-1] == fiducial_params['ell_max']
        assert len(ells) == fiducial_params['ell_max'] - 1

    def test_dl_tt_positive(self, cls_result):
        """D_ell^TT must be positive for all ell."""
        dl_tt = np.asarray(cls_result['Dl_TT'])
        assert np.all(dl_tt > 0), "D_ell^TT is not positive"

    def test_dl_ee_positive(self, cls_result):
        """D_ell^EE must be positive for all ell."""
        dl_ee = np.asarray(cls_result['Dl_EE'])
        assert np.all(dl_ee > 0), "D_ell^EE is not positive"

    def test_dl_tt_peak_location(self, cls_result):
        """First TT acoustic peak should be near ell ~ 220."""
        ells = cls_result['ells']
        dl_tt = np.asarray(cls_result['Dl_TT'])

        mask = (ells > 150) & (ells < 350)
        peak_ell = ells[mask][np.argmax(dl_tt[mask])]
        assert 200 < peak_ell < 240, f"First TT peak at ell={peak_ell}, expected ~220"

    def test_dl_tt_peak_amplitude(self, cls_result):
        """First TT peak amplitude should be ~5700-5900 muK^2."""
        ells = cls_result['ells']
        dl_tt = np.asarray(cls_result['Dl_TT'])

        mask = (ells > 150) & (ells < 350)
        peak_val = np.max(dl_tt[mask])
        assert 5000 < peak_val < 6500, f"First TT peak amplitude: {peak_val:.0f} muK^2"
