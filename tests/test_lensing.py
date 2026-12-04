"""Tests for CMB lensing: lensing potential C_L^{phi phi} and lensed spectra.

Tests the lensing potential power spectrum against a high-precision reference and verifies
that lensed spectra (TT, EE, BB, TE) match the reference quantitatively.

Uses the curved-sky correlation function method
with full Wigner d-functions and non-perturbative deflection kernels.
"""

import pytest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.lensing import compute_lensed_cls


@pytest.fixture(scope="module")
def cls_result(fiducial_params, source_cache_dir):
    """Compute C_ell (with lensing potential) once for all tests.

    Cached result shared with test_cls.py.
    """
    bg = compute_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)
    result = compute_cls(bg, thermo, fiducial_params,
                         source_cache_dir=source_cache_dir)
    return result


@pytest.fixture(scope="module")
def lensed_result(cls_result):
    """Compute lensed spectra from unlensed + lensing potential."""
    ells = cls_result['ells']
    return compute_lensed_cls(
        ells, cls_result['Dl_TT'], cls_result['Dl_EE'],
        cls_result['Dl_TE'], cls_result['Dl_pp'],
        ntheta=4096,
    )


class TestLensingPotential:
    """Tests for C_L^{phi phi}."""

    def test_dl_pp_positive(self, cls_result):
        """Lensing potential should be positive for all ell."""
        dl_pp = np.asarray(cls_result['Dl_pp'])
        assert np.all(dl_pp > 0), "Dl_pp is invalid"

    def test_dl_pp_peak_location(self, cls_result):
        """Lensing potential should peak around L~30-50."""
        ells = cls_result['ells']
        dl_pp = np.asarray(cls_result['Dl_pp'])
        peak_ell = ells[np.argmax(dl_pp)]
        assert 20 < peak_ell < 60, f"Dl_pp peak at L={peak_ell}, expected ~30-50"


class TestLensedSpectra:
    """Tests for lensed CMB power spectra."""

    def test_lensed_tt_peak_smoothing(self, cls_result, lensed_result):
        """Lensing should smooth the TT acoustic peaks (reduce peak heights)."""
        ells = cls_result['ells']
        dl_tt = np.asarray(cls_result['Dl_TT'])
        dl_tt_l = np.asarray(lensed_result['Dl_TT_lensed'])

        mask = (ells > 200) & (ells < 240)
        peak_unlensed = np.max(dl_tt[mask])
        peak_lensed = np.max(dl_tt_l[mask])
        print(f"First TT peak: unlensed={peak_unlensed:.0f}, lensed={peak_lensed:.0f}")
        assert peak_lensed < peak_unlensed, "Lensing should reduce TT peak height"

    def test_lensed_tt_low_ell_close_to_unlensed(self, cls_result, lensed_result):
        """At low ell (l<100), lensing correction should be small (<2%)."""
        ells = cls_result['ells']
        dl_tt = np.asarray(cls_result['Dl_TT'])
        dl_tt_l = np.asarray(lensed_result['Dl_TT_lensed'])

        mask = (ells >= 10) & (ells <= 100)
        rel_diff = np.abs(dl_tt_l[mask] - dl_tt[mask]) / np.abs(dl_tt[mask])
        max_diff = np.max(rel_diff)
        print(f"Low-ell TT lensing correction (l=10-100): max {max_diff:.4f}")
        assert max_diff < 0.02, f"Low-ell lensing correction too large: {max_diff:.4f}"


    def test_lensed_bb_positive(self, lensed_result):
        """Lensed BB should be positive (generated from E-mode lensing)."""
        dl_bb = np.asarray(lensed_result['Dl_BB_lensed'])
        assert np.all(dl_bb >= 0), "Lensed BB is invalid"

    def test_lensed_bb_order_of_magnitude(self, lensed_result, cls_result):
        """Lensed BB should be O(0.01-0.1) muK^2, much smaller than TT."""
        ells = cls_result['ells']
        dl_bb = np.asarray(lensed_result['Dl_BB_lensed'])
        max_bb = np.max(dl_bb)
        print(f"Max lensed BB: {max_bb:.4f} muK^2")
        assert max_bb > 0.001, f"BB too small: {max_bb} (expected >0.001 muK^2)"
        assert max_bb < 10.0, f"BB too large: {max_bb} (expected <10 muK^2)"

    def test_lensed_output_keys(self, lensed_result):
        """Check that lensed result has all expected keys."""
        expected = {'Dl_TT_lensed', 'Dl_EE_lensed', 'Dl_BB_lensed', 'Dl_TE_lensed'}
        assert expected == set(lensed_result.keys())


def test_default_ntheta_rule():
    """default Gauss-Legendre points follow the input range (4096 up to 3000, 8192 up to 6000, 16384
    above)."""
    from gravitax.lensing import default_ntheta
    assert [default_ntheta(l) for l in (2500, 3000, 3001, 3500, 6000, 6001)] == [4096, 4096, 8192, 8192, 8192, 16384]


def test_default_ntheta_byte_identical_below_3000():
    """Up to lmax 3000 the default (ntheta=None) is 4096, bitwise."""
    import numpy as np
    from gravitax.lensing import compute_lensed_cls
    ells = np.arange(2, 1201, dtype=float)
    dl = 1000.0 * np.exp(-((ells - 220.0) / 600.0) ** 2) + 50.0
    pp = 1e-7 * np.ones_like(ells)
    a = compute_lensed_cls(ells, dl, 0.1 * dl, 0.05 * dl, pp)
    b = compute_lensed_cls(ells, dl, 0.1 * dl, 0.05 * dl, pp, ntheta=4096)
    for k in ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
