"""Tests for the Latin hypercube cosmology generator."""

import numpy as np
import pytest


def test_lhs_cosmologies_returns_dict_with_expected_keys():
    from gravitax.gpu.cosmo_pool import lhs_cosmologies
    batch = lhs_cosmologies(n=8, seed=42)
    expected = {'omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion'}
    assert set(batch.keys()) >= expected, f"missing keys: {expected - set(batch.keys())}"


def test_lhs_cosmologies_shapes():
    from gravitax.gpu.cosmo_pool import lhs_cosmologies
    batch = lhs_cosmologies(n=8, seed=42)
    for k, v in batch.items():
        assert v.shape == (8,), f"{k} has shape {v.shape}, expected (8,)"


def test_lhs_cosmologies_within_2sigma_planck18():
    from gravitax.gpu.cosmo_pool import lhs_cosmologies
    batch = lhs_cosmologies(n=8, seed=42)
    bounds = {
        'omega_b_h2': (0.02207, 0.02267),
        'omega_c_h2': (0.1176, 0.1224),
        'h':          (0.6628, 0.6844),
        'n_s':        (0.9565, 0.9733),
        'A_s':        (2.04e-9, 2.16e-9),
        'tau_reion':  (0.0398, 0.0690),
    }
    for k, (lo, hi) in bounds.items():
        v = batch[k]
        assert v.min() >= lo - 1e-12, f"{k} min {v.min()} < lower bound {lo}"
        assert v.max() <= hi + 1e-12, f"{k} max {v.max()} > upper bound {hi}"


def test_lhs_cosmologies_reproducible():
    from gravitax.gpu.cosmo_pool import lhs_cosmologies
    a = lhs_cosmologies(n=8, seed=42)
    b = lhs_cosmologies(n=8, seed=42)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_lhs_cosmologies_truncates_correctly():
    """Smaller batch sizes get the first N rows of the same LHS — guarantees"""
    from gravitax.gpu.cosmo_pool import lhs_cosmologies
    full = lhs_cosmologies(n=8, seed=42)
    truncated = lhs_cosmologies(n=4, seed=42)
    for k in full:
        np.testing.assert_array_equal(truncated[k], full[k][:4])


def test_planck18_fiducial_keys():
    from gravitax.gpu.cosmo_pool import planck18_fiducial
    fid = planck18_fiducial()
    expected = {'omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion',
                'mnu', 'nnu', 'YHe', 'TCMB', 'k_pivot', 'ell_max', 'n_run'}
    assert set(fid.keys()) >= expected
    assert fid['omega_b_h2'] == pytest.approx(0.02237)
    assert fid['h'] == pytest.approx(0.6736)
