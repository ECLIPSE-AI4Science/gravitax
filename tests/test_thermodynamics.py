"""Tests for gravitax.thermodynamics against the reference."""

import pytest
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax.background import tabulate_background, compute_background
from gravitax.thermodynamics import solve_recombination_history, compute_thermodynamics
from gravitax.params import default_params


def test_xe_fully_ionized_high_z(fiducial_params):
    """x_e should be ~1 + 2*f_He at z > 8000 (fully ionized)."""
    bg = tabulate_background(fiducial_params)
    z_rec, xe_rec, _ = solve_recombination_history(bg, fiducial_params)

    f_He = float(bg['f_He'])
    # At z = 10000 (start), should be 1 + 2*f_He
    xe_high = float(xe_rec[0])  # z=10000
    expected = 1.0 + 2.0 * f_He
    assert abs(xe_high - expected) / expected < 1e-3, \
        f"x_e(z=10000) = {xe_high:.4f}, expected {expected:.4f}"


def test_xe_freeze_out(fiducial_params):
    """x_e should freeze out to ~1e-4 to 1e-3 at low z (before reionization)."""
    bg = tabulate_background(fiducial_params)
    z_rec, xe_rec, _ = solve_recombination_history(bg, fiducial_params)

    # At z ~ 20-50 (after recombination, before reionization)
    z_np = np.asarray(z_rec)
    xe_np = np.asarray(xe_rec)
    mask = (z_np > 20) & (z_np < 50)
    if np.any(mask):
        xe_low = np.mean(xe_np[mask])
        assert 1e-5 < xe_low < 1e-2, f"x_e freeze-out = {xe_low:.2e}"


def test_thermodynamics_keys(fiducial_params):
    """compute_thermodynamics should return all expected keys."""
    bg = tabulate_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)

    expected_keys = [
        'Tmat', 'a_arr', 'cs2_b', 'exptau', 'exptau_interp', 'k_D', 'opacity', 'opacity_interp',
        'r_s', 'tau_arr', 'tau_optical', 'tau_star', 'visibility', 'visibility_interp',
        'xe', 'z_arr', 'z_reion', 'z_star',
    ]
    for key in expected_keys:
        assert key in thermo, f"Missing key: {key}"


def test_optical_depth_at_reionization(fiducial_params):
    """Optical depth should approximately match tau_reion input."""
    bg = tabulate_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)

    # Total optical depth at z=0 should be close to tau_reion
    # (the reionization contribution dominates at low z)
    tau_total = float(thermo['tau_optical'][0])  # tau at earliest time (highest z)
    # This should be > tau_reion since it includes recombination contribution
    assert tau_total > fiducial_params['tau_reion'] * 0.5, \
        f"Total tau = {tau_total:.4f}, expected > {fiducial_params['tau_reion']*0.5:.4f}"


def test_sound_horizon_at_decoupling(fiducial_params):
    """Sound horizon at decoupling should be ~145 Mpc."""
    bg = tabulate_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)

    rs = float(thermo['r_s'])
    assert 140 < rs < 150, f"r_s = {rs:.1f} Mpc out of expected range"


def test_compute_recombination_jacfwd_finite(fiducial_params):
    """The derivative through solve_recombination_history is nonzero and well defined."""
    base = dict(fiducial_params)

    def recomb_scalar(ombh2):
        p = dict(base)
        p['omega_b_h2'] = ombh2
        bg = compute_background(p)
        z_arr, xe_arr, Tmat_arr = solve_recombination_history(bg, p)
        return jnp.sum(xe_arr) + jnp.sum(Tmat_arr)

    g = jax.jacfwd(recomb_scalar)(jnp.asarray(float(base['omega_b_h2'])))
    assert np.isfinite(g), f"unexpected derivative: {g}"
    assert g != 0, "unexpected derivative"


