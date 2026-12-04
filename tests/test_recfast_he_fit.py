"""Tests for the opt-in refit of the RECFAST recombination fit, selected with
`recombination='recfast_he_fit'` (the refit of Lewis et al. 2026, JCAP 10, 013, Sec. 5).

Two things differ from the standard fit:

  (A) The Sobolev factor K of Lyman-alpha carries two Gaussian corrections whose amplitudes, centres
      and widths are refit, and the exponent of the He singlet continuum-opacity fit is refit too, all
      against a more detailed recombination calculation. The hydrogen fudge factor F = 1.125 is kept.
  (B) The summed helium ionisation derivative is multiplied by a correction that acts only inside
      the OPEN window 1500 < z_scale < 3000 (outside it the multiplier is exactly 1).

Checks in this file:
  1. `recombination='recfast'` (implicit default and explicit choice) gives output identical to
     the default behaviour; none of the new constants reaches the default branch.
  2. `recombination='recfast_he_fit'` gives a DIFFERENT x_e(z), so the switch has an effect.
  3. `_he_fit_correction` equals 1.0 outside the open window (1500, 3000) and follows the rational
     function inside it (the window edges are checked in test_he_rate_factor_window_edges).
  4. The derivative of a scalar summary of x_e with respect to omega_b_h2 is finite with 'recfast_he_fit',
     i.e. the new branch stays differentiable.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax.background import tabulate_background
from gravitax.thermodynamics import (
    compute_thermodynamics,
    solve_recombination_history,
    _he_fit_correction,
)
from gravitax import constants as C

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

THERMO_KEYS = ('xe', 'opacity', 'visibility', 'tau_optical')


# ------------------------------ 1. the default is untouched ------------------------------

def test_default_recombination_byte_identical_to_explicit_recfast():
    """Leaving 'recombination' unset and passing 'recfast' explicitly must agree to the last
    bit. 'recfast_he_fit' must be its own branch."""
    background = tabulate_background(FIDUCIAL)

    out_implicit = compute_thermodynamics(background, FIDUCIAL)
    out_explicit = compute_thermodynamics(background, {**FIDUCIAL, 'recombination': 'recfast'})

    for name in THERMO_KEYS:
        lhs = np.asarray(out_implicit[name])
        rhs = np.asarray(out_explicit[name])
        assert np.array_equal(lhs, rhs), f"{name} differs between implicit default and explicit 'recfast'"


def test_he_fit_constants_are_not_the_default_constants():
    """Every constant added for the refit has to differ from the constant the default branch reads,
    so that the default branch keeps its own constants."""
    assert C.AGauss1 != C.AGAUSS1_HEFIT
    assert C.AGauss2 != C.AGAUSS2_HEFIT
    assert C.zGauss1 != C.ZGAUSS1_HEFIT
    assert C.zGauss2 != C.ZGAUSS2_HEFIT
    assert C.wGauss1 != C.WGAUSS1_HEFIT
    assert C.wGauss2 != C.WGAUSS2_HEFIT
    # The hydrogen fudge factor is shared by both branches (there is no refit counterpart).
    assert C.RECFAST_fudge == 1.125
    # The default branch keeps the original He singlet exponent 0.86; the refit has its own value.
    assert C.RECFAST_FUDGE_HE_HEFIT != 0.86
    assert C.RECFAST_FUDGE_HE_HEFIT == pytest.approx(0.8472367977)


def test_default_params_recombination_field_unchanged():
    """The default entry for 'recombination' is 'recfast'."""
    from gravitax.params import default_params
    assert default_params['recombination'] == 'recfast'


# --------------------------- 2. the refit changes x_e ---------------------------

def test_he_fit_xe_differs_from_default():
    background = tabulate_background(FIDUCIAL)
    z_std, xe_std, _T_std = solve_recombination_history(background, FIDUCIAL, recombination='recfast')
    _z_ref, xe_ref, _T_ref = solve_recombination_history(background, FIDUCIAL, recombination='recfast_he_fit')

    z_std = np.asarray(z_std)
    xe_std = np.asarray(xe_std)
    xe_ref = np.asarray(xe_ref)

    assert not np.array_equal(xe_std, xe_ref), "recfast_he_fit gave x_e identical to recfast"

    # Expect a localised, modest change around helium recombination and above: the helium
    # correction is active for 1500 < z_scale < 3000, and the refit K Gaussians act at the epoch
    # of the default ones. The change stays bounded.
    in_band = (z_std >= 100) & (z_std <= 3000)
    delta = np.abs(xe_ref[in_band] - xe_std[in_band])
    assert np.all(np.isfinite(delta))
    assert delta.max() > 0.0
    # Ceiling: the refit tunes an already good fitting formula and is not a new physical model,
    # so x_e must move by much less than order unity.
    assert delta.max() < 0.05, f"he_fit vs recfast x_e shift implausibly large: {delta.max()}"


def test_he_fit_thermo_dict_runs_end_to_end():
    """Selecting 'recfast_he_fit' through params (the route the other recombination backends use) must give a
    complete, finite thermodynamics dict, beyond what a bare solve_recombination_history call shows."""
    background = tabulate_background(FIDUCIAL)
    out = compute_thermodynamics(background, {**FIDUCIAL, 'recombination': 'recfast_he_fit'})
    for name in THERMO_KEYS:
        values = np.asarray(out[name])
        assert np.all(np.isfinite(values)), f"{name} under recfast_he_fit"
    z_star = float(out['z_star'])
    assert 1000 < z_star < 1200, f"z_star out of range under recfast_he_fit: {z_star}"


def test_unknown_recombination_still_raises():
    background = tabulate_background(FIDUCIAL)
    with pytest.raises(ValueError):
        solve_recombination_history(background, FIDUCIAL, recombination='not_a_real_backend')


# ----------------------------- 3. window of the helium correction -----------------------------

def test_he_rate_factor_is_exactly_one_outside_window():
    below_window = jnp.array([-500.0, 0.0, 500.0, 1000.0, 1499.999, 1500.0])
    above_window = jnp.array([3000.0, 3000.001, 4000.0, 8000.0, 10000.0])
    for z_vals in (below_window, above_window):
        factor = _he_fit_correction(z_vals)
        assert np.array_equal(np.asarray(factor), np.ones_like(np.asarray(z_vals))), \
            f"factor != 1 outside or on the edge of (1500, 3000) for z_scale={np.asarray(z_vals)}"


def test_he_rate_factor_matches_formula_inside_window():
    centre = C.HE_RATE_Z0_HEFIT
    for z_scale in (1600.0, centre, 2500.0, 2999.0):
        x = (z_scale - C.HE_RATE_Z0_HEFIT) / C.HE_RATE_WIDTH_HEFIT
        x2 = x * x
        want = 1.0 + (C.HE_RATE_A0_HEFIT + C.HE_RATE_A1_HEFIT * x
                      + C.HE_RATE_A2_HEFIT * x2) / (
                          1.0 + C.HE_RATE_D2_HEFIT * x2 + C.HE_RATE_D4_HEFIT * x2 * x2)
        have = float(_he_fit_correction(jnp.array(z_scale)))
        assert have == pytest.approx(want, rel=1e-12)


def test_he_rate_factor_window_edges():
    """The helium correction follows the published window: it equals 1 outside (1500, 3000)
    and the rational function inside. With the published coefficients:
        z_scale -> 1500 from below : factor = 1.0      (outside the window)
        z_scale -> 1500 from above : factor ~ 0.6693   (inside, rational function)
        z_scale -> 3000 from below : factor ~ 0.9358   (inside, rational function)
        z_scale -> 3000 from above : factor = 1.0      (outside the window)
    """
    eps = 1e-3
    lo_out = float(_he_fit_correction(jnp.array(1500.0 - eps)))
    lo_in = float(_he_fit_correction(jnp.array(1500.0 + eps)))
    hi_in = float(_he_fit_correction(jnp.array(3000.0 - eps)))
    hi_out = float(_he_fit_correction(jnp.array(3000.0 + eps)))

    assert lo_out == pytest.approx(1.0, abs=1e-9)
    assert lo_in == pytest.approx(0.6693, abs=2e-3)
    assert hi_in == pytest.approx(0.9358, abs=2e-3)
    assert hi_out == pytest.approx(1.0, abs=1e-9)

    step_lo = abs(lo_in - lo_out)
    step_hi = abs(hi_out - hi_in)
    assert step_lo > 0.1, "expected the window edge at z_scale=1500"
    assert step_hi > 0.01, "expected the window edge at z_scale=3000"


# ------------------------------- 4. differentiability -------------------------------

def test_he_fit_derivative_wrt_omega_b_h2_is_finite():
    background = tabulate_background(FIDUCIAL)

    def xe_sum(omega_b_h2):
        q = {**FIDUCIAL, 'omega_b_h2': omega_b_h2, 'recombination': 'recfast_he_fit'}
        _, xe, _ = solve_recombination_history(background, q, recombination='recfast_he_fit')
        return jnp.sum(xe)

    deriv = jax.jacfwd(xe_sum)(FIDUCIAL['omega_b_h2'])
    assert np.isfinite(float(deriv)), f"d(sum(xe))/d(omega_b_h2) under recfast_he_fit: {deriv}"

    # Finite-difference check of sign and scale.
    step = 1e-5
    up = float(xe_sum(FIDUCIAL['omega_b_h2'] + step))
    down = float(xe_sum(FIDUCIAL['omega_b_h2'] - step))
    fd_slope = (up - down) / (2 * step)
    assert np.isfinite(fd_slope)
    scale = max(abs(fd_slope), 1e-8)
    assert abs(float(deriv) - fd_slope) / scale < 0.1, f"derivative {float(deriv)} vs FD {fd_slope} disagree by >10%"
