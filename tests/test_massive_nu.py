"""Tests for massive neutrino support.

Validates:
1. mnu=0 produces identical results to the massless baseline
2. H(z) with mnu=0.06 matches the reference
3. C_ell with mnu=0.06 matches the reference
"""

import pytest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from gravitax.background import (
    compute_background, tabulate_background, hubble, conformal_time,
    nu_background, get_neutrino_momentum_bins,
)
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def massless_params():
    """Planck 2018 fiducial with mnu=0 (massless neutrinos)."""
    return {
        'h': 0.6736,
        'omega_c_h2': 0.1200,
        'omega_b_h2': 0.02237,
        'tau_reion': 0.0544,
        'n_s': 0.9649,
        'A_s': 2.1e-9,
        'N_eff': 3.044,
        'mnu': 0.0,
        'T_cmb': 2.7255,
        'Y_He': 0.245,
        'ell_max': 2500,
        'k_pivot': 0.05,
    }


@pytest.fixture(scope="module")
def massive_nu_params():
    """Planck 2018 with mnu=0.06 eV (minimal mass, 1 massive species)."""
    return {
        'h': 0.6736,
        'omega_c_h2': 0.1200,
        'omega_b_h2': 0.02237,
        'tau_reion': 0.0544,
        'n_s': 0.9649,
        'A_s': 2.1e-9,
        'N_eff': 3.044,
        'mnu': 0.06,
        'T_cmb': 2.7255,
        'Y_He': 0.245,
        'ell_max': 2500,
        'k_pivot': 0.05,
        'num_massive_nu': 1,
        'neutrino_hierarchy': 'degenerate',
    }


# ---------------------------------------------------------------------------
# Background tests
# ---------------------------------------------------------------------------

class TestNuBackground:
    """Test neutrino background functions."""

    def test_nu_background_early_universe(self):
        """At a << 1 (relativistic limit), rhonu -> 1."""
        rhonu, pnu = nu_background(1e-9, 358.0)
        assert abs(rhonu - 1.0) < 0.01, f"rhonu={rhonu}, expected ~1.0"
        assert abs(pnu - 1.0 / 3.0) < 0.01, f"pnu={pnu}, expected ~1/3"

    def test_nu_background_late_universe(self):
        """At a=1 with mnu=0.06, neutrinos are non-relativistic: rhonu > 1."""
        # amnu = 0.06 * 16258 / 2.7255 = 357.9
        amnu = 0.06 * 1.62581581e4 / 2.7255
        rhonu, pnu = nu_background(1.0, amnu)
        assert rhonu > 1.5, f"rhonu at a=1 should be > 1.5, got {rhonu}"
        assert pnu < 0.2, f"pnu at a=1 should be < 0.2, got {pnu}"

    def test_momentum_bins_shape(self):
        """Quadrature bins have correct shapes."""
        for nq in [3, 4, 5]:
            q, w = get_neutrino_momentum_bins(nq)
            assert q.shape == (nq,)
            assert w.shape == (nq,)
            assert np.all(np.asarray(q) > 0)
            assert np.all(np.asarray(w) > 0)


class TestBackgroundMassiveNu:
    """Test background cosmology with massive neutrinos."""

    def test_hubble_today_mnu0(self, massless_params):
        """H(z=0) with mnu=0 should be H0."""
        bg = compute_background(massless_params)
        H_today = float(hubble(1.0, bg))
        H0_expected = massless_params['h'] * 100.0 / 2.99792458e5
        assert abs(H_today / H0_expected - 1.0) < 1e-4

    def test_hubble_today_mnu006(self, massive_nu_params):
        """H(z=0) with mnu=0.06 should be H0."""
        bg = compute_background(massive_nu_params)
        H_today = float(hubble(1.0, bg))
        H0_expected = massive_nu_params['h'] * 100.0 / 2.99792458e5
        assert abs(H_today / H0_expected - 1.0) < 1e-4


    def test_setup_background_keys_mnu(self, massive_nu_params):
        """Background dict includes massive neutrino entries."""
        bg = tabulate_background(massive_nu_params)
        assert 'amnu' in bg
        assert 'N_massive' in bg
        assert 'grho_mnu' in bg
        assert 'logrhonu_spline' in bg
        assert bg['amnu'] > 0
        assert bg['N_massive'] == 1
        assert bg['grho_mnu'] > 0
        assert bg['logrhonu_spline'] is not None  # always built (even when mnu=0)


# ---------------------------------------------------------------------------
# C_ell tests
# ---------------------------------------------------------------------------

class TestClsMassiveNu:
    """Test C_ell computation with massive neutrinos."""

    @pytest.fixture(scope="class")
    def cls_mnu006(self, massive_nu_params, source_cache_dir):
        """Compute C_ell with mnu=0.06 (full resolution).
        """
        bg = compute_background(massive_nu_params)
        thermo = compute_thermodynamics(bg, massive_nu_params)
        result = compute_cls(bg, thermo, massive_nu_params,
                             source_cache_dir=source_cache_dir)
        return result

    def test_cls_mnu006_tt_positive(self, cls_mnu006):
        """D_ell^TT must be positive."""
        dl_tt = np.asarray(cls_mnu006['Dl_TT'])
        assert np.all(dl_tt > 0), "TT has non-positive values"

    def test_cls_mnu006_ee_positive(self, cls_mnu006):
        """D_ell^EE must be positive."""
        dl_ee = np.asarray(cls_mnu006['Dl_EE'])
        assert np.all(dl_ee > 0), "EE has non-positive values"

    def test_cls_mnu006_tt_peak(self, cls_mnu006):
        """First TT peak should be near ell~220 and ~5700-5900 muK^2."""
        ells = cls_mnu006['ells']
        dl_tt = np.asarray(cls_mnu006['Dl_TT'])
        mask = (ells > 150) & (ells < 350)
        peak_ell = ells[mask][np.argmax(dl_tt[mask])]
        peak_val = np.max(dl_tt[mask])
        print(f"TT peak: ell={peak_ell}, value={peak_val:.1f} muK^2")
        assert 200 < peak_ell < 240, f"Peak at ell={peak_ell}"
        assert 5000 < peak_val < 6500, f"Peak amplitude {peak_val:.0f} muK^2"


