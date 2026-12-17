"""Tests for P_cb (CDM+baryon matter power spectrum).

P_cb is the rho-weighted CDM+baryon linear power spectrum, EXCLUDING massive
neutrino density perturbations. P_m (total matter) INCLUDES them. The two
properties:

  - mnu=0  => P_cb == P_m exactly (no neutrinos -> cb IS total matter).
  - mnu>0  => P_cb > P_m at k > 0.1 Mpc^-1 (free-streaming neutrinos suppress
    the total-matter spectrum below the clustered cb spectrum).

And the default path: the compute_pk 'P_k' key is the cb combination.
"""

import os

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import compute_pk


_BASELINE = os.path.join(os.path.dirname(__file__), "data", "pk_baseline_mnu0.npz")


def _params(mnu=0.0):
    p = {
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
    if mnu:
        p['mnu'] = mnu
    return p


@pytest.fixture(scope="module")
def pk_mnu0():
    p = _params(mnu=0.0)
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    return compute_pk(bg, th, p, z_arr=[0.0], kmax=2.0, nk=100)


# The settings the stored reference was made with: compute_pk's earlier defaults (1.1 changed them to
# lmax_pk 50, polarisation kept, the radiation-streaming approximations off; P(k) moves by up to ~2e-3).
_LEGACY_DEFAULTS = dict(lmax_pk=25, drop_polarization=True, rsa_threshold=160.0, ufa_threshold=240.0)


@pytest.fixture(scope="module")
def pk_mnu0_pre_dec8():
    p = _params(mnu=0.0)
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    return compute_pk(bg, th, p, z_arr=[0.0], kmax=2.0, nk=100, **_LEGACY_DEFAULTS)


@pytest.fixture(scope="module")
def pk_mnu01():
    p = _params(mnu=0.1)
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    return compute_pk(bg, th, p, z_arr=[0.0], kmax=2.0, nk=100)


class TestPcbKeysPresent:
    """compute_pk returns the P_cb and P_m keys."""

    def test_p_cb_key_present(self, pk_mnu0):
        assert 'P_cb' in pk_mnu0, "compute_pk must return a 'P_cb' key"

    def test_p_m_key_present(self, pk_mnu0):
        assert 'P_m' in pk_mnu0, "compute_pk must return a neutrino-inclusive 'P_m' key"

    def test_p_cb_shape(self, pk_mnu0):
        assert pk_mnu0['P_cb'].shape == pk_mnu0['P_k'].shape
        assert pk_mnu0['P_m'].shape == pk_mnu0['P_k'].shape


class TestG1Gates:
    """acceptance checks."""

    def test_mnu0_pcb_equals_pm(self, pk_mnu0):
        """mnu=0: P_cb == P_m exactly (no neutrinos -> cb IS total matter)."""
        P_cb = np.asarray(pk_mnu0['P_cb'])
        P_m = np.asarray(pk_mnu0['P_m'])
        assert np.allclose(P_cb, P_m, rtol=1e-10, atol=0.0), (
            f"mnu=0: P_cb and P_m must be identical; "
            f"max rel diff = {np.max(np.abs(P_cb - P_m) / np.abs(P_m)):.3e}")

    def test_mnu0_pcb_equals_pk(self, pk_mnu0):
        """mnu=0: 'P_k' (= cb by construction) equals the new P_cb."""
        P_cb = np.asarray(pk_mnu0['P_cb'])
        P_k = np.asarray(pk_mnu0['P_k'])
        assert np.allclose(P_cb, P_k, rtol=1e-10, atol=0.0)

    def test_mnu01_pcb_gt_pm_at_high_k(self, pk_mnu01):
        """mnu=0.1: P_cb > P_m for k > 0.1 Mpc^-1 (neutrino free-streaming
        suppresses total matter below the clustered cb spectrum)."""
        k = np.asarray(pk_mnu01['k'])
        P_cb = np.asarray(pk_mnu01['P_cb'])[0]
        P_m = np.asarray(pk_mnu01['P_m'])[0]
        mask = k > 0.1
        assert np.sum(mask) > 3
        cb_over_m = P_cb[mask] / P_m[mask]
        # cb must exceed total matter everywhere above 0.1, and measurably so.
        assert np.all(cb_over_m > 1.0), (
            f"P_cb must exceed P_m for all k>0.1; min ratio={cb_over_m.min():.6f}")
        assert cb_over_m.max() > 1.001, (
            f"P_cb/P_m suppression must be measurable (>0.1%); "
            f"max ratio={cb_over_m.max():.6f}")

    def test_mnu01_pcb_differs_from_pm_pk_is_cb(self, pk_mnu01):
        """mnu=0.1: 'P_k' is the cb combination (== P_cb), not P_m.
        Checks that 'P_k' is the cb combination."""
        P_cb = np.asarray(pk_mnu01['P_cb'])
        P_k = np.asarray(pk_mnu01['P_k'])
        assert np.allclose(P_cb, P_k, rtol=1e-10, atol=0.0), (
            "'P_k' must be the cb combination (== P_cb)")


class TestDefaultPathNoDrift:
    """compute_pk 'P_k' at the settings of the stored reference (_LEGACY_DEFAULTS) agrees with it to rtol 1e-3."""

    def test_pk_unchanged_vs_baseline(self, pk_mnu0_pre_dec8):
        pk_mnu0 = pk_mnu0_pre_dec8
        if not os.path.exists(_BASELINE):
            pytest.skip(f"reference {_BASELINE} not available")
        ref = np.load(_BASELINE)
        P_k = np.asarray(pk_mnu0['P_k'])
        assert np.allclose(P_k, ref['P_k'], rtol=1e-3, atol=0.0), (
            "P_k at the reference's settings differs from the stored reference "
            f"(max rel diff={np.max(np.abs(P_k - ref['P_k']) / np.abs(ref['P_k'])):.3e})")
        assert np.allclose(np.asarray(pk_mnu0['k']), ref['k'], rtol=1e-14, atol=0.0)
        assert np.allclose(np.asarray(pk_mnu0['sigma_8']), ref['sigma_8'],
                           rtol=1e-3, atol=0.0)
