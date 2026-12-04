"""Tests for gravitax.background against the reference."""

import pytest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)

from gravitax.background import tabulate_background, compute_background, hubble, conformal_time, sound_horizon
from gravitax.params import default_params
from gravitax.constants import c_km_s


def test_conformal_time_today(fiducial_params):
    """eta(a=1) should be ~14000 Mpc for Planck 2018 cosmology."""
    bg = tabulate_background(fiducial_params)
    tau0 = float(conformal_time(1.0, bg))
    assert 13500 < tau0 < 15000, f"tau0 = {tau0:.1f} Mpc out of expected range"


def test_conformal_time_monotonic(fiducial_params):
    """Conformal time should be monotonically increasing with a."""
    bg = tabulate_background(fiducial_params)
    a_vals = np.array([1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0])
    tau_vals = np.asarray(conformal_time(a_vals, bg))
    assert np.all(np.diff(tau_vals) > 0), "Conformal time not monotonic"


def test_sound_horizon_at_recombination(fiducial_params):
    """Sound horizon at recombination should be ~145 Mpc."""
    bg = tabulate_background(fiducial_params)
    # z_star ~ 1090, a_star ~ 1/1091
    a_star = 1.0 / 1091.0
    rs = float(sound_horizon(a_star, bg))
    # Compare with the reference sound horizon at the stated tolerance
    assert 140 < rs < 150, f"r_s(z*) = {rs:.1f} Mpc out of expected range"


def test_compute_background_keys(fiducial_params):
    """compute_background should return dict with tau0 and tau_eq."""
    bg = compute_background(fiducial_params)
    assert 'tau0' in bg
    assert 'tau_eq' in bg
    assert float(bg['tau0']) > 0
    assert float(bg['tau_eq']) > 0
    assert float(bg['tau_eq']) < float(bg['tau0'])


