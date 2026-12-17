"""compute_pk and compute_cls_and_pk never start a mode before the tables' first knot.

The P(k) start rule max(min(0.01/k, tau_out[0]/2), 1e-5) and the joint rule max(min(0.001/k, 0.1), 1e-5) are floored at
the first knot of the background / thermodynamics tables (a = 1e-9, tau ~ 4.6e-4 Mpc) by solvers._floor_at_table."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax import solvers
from gravitax.spline import CubicSpline


def test_floor_is_identity_inside_the_table():
    sp = CubicSpline(jnp.linspace(4.6e-4, 1.0, 50), jnp.linspace(0.0, 1.0, 50))
    t = jnp.asarray([1e-3, 4.6e-4, 0.5])
    assert np.array_equal(np.asarray(solvers._floor_at_table(t, sp)), np.asarray(t))       # bitwise
    assert float(solvers._floor_at_table(jnp.asarray(1e-4), sp)) == pytest.approx(4.6e-4, rel=1e-15)
    assert solvers._floor_at_table(1e-4, object()) == 1e-4                                  # unknown type: no floor


def test_joint_lane_starts_inside_the_table(fiducial_params, monkeypatch):
    """The joint lane keeps the C_l rule where it starts inside the tables (k = 0.05) and starts at the first knot where
    0.001 / k falls before it (k = 6.6 Mpc^-1, where a start outside the tables made the step size collapse at tolerances
    ten times tighter than the defaults). The initial-state call is intercepted, so no ODE is solved."""
    from gravitax.background import compute_background
    from gravitax.perturbations import tabulate_perturbation_inputs
    from gravitax.thermodynamics import compute_thermodynamics
    bg = compute_background(fiducial_params)
    pg = tabulate_perturbation_inputs(bg, compute_thermodynamics(bg, fiducial_params))
    t_knot = float(solvers._spline_tau_min(pg['sp_a']))
    starts = []

    class _Stop(Exception):
        pass

    def _record(k, tau_start, *args, **kwargs):
        starts.append(float(tau_start))
        raise _Stop

    monkeypatch.setattr(solvers, 'initial_state_adiabatic', _record)
    args = (jnp.logspace(0.0, 4.0, 4), pg['bg_vec'], pg['sp_a'], pg['sp_opacity'], pg['sp_cs2'], pg['sp_vis'],
            pg['sp_exptau'], jnp.asarray(bg['tau0']), jnp.float64(bg['grhornomass']), jnp.float64(bg['grhob']),
            jnp.float64(bg['grhoc']), jnp.float64(pg['grho_rad']))
    for k in (0.05, 6.6):
        with pytest.raises(_Stop):
            solvers._evolve_single_k_joint(jnp.asarray(k), *args, logrhonu_spline=pg['logrhonu_spline'],
                                           has_massive_nu_pert=False, lmax=25)
    assert starts[0] == pytest.approx(0.001 / 0.05, rel=1e-15)
    assert 0.001 / 6.6 < t_knot
    assert starts[1] == pytest.approx(t_knot, rel=1e-15)


@pytest.mark.slow
def test_compute_pk_high_k_finite_and_close_to_reference():
    """k = 48.33 and 100 Mpc^-1 at z = 0 for the massless fiducial: finite and within 1e-3 of the stored reference values."""
    from gravitax.background import compute_background
    from gravitax.kernel_spec import _params
    from gravitax.power_spectrum import compute_pk
    from gravitax.thermodynamics import compute_thermodynamics
    theta = dict(omega_b_h2=0.02242, omega_c_h2=0.11933, h=0.6766, n_s=0.9665, A_s=1e-10 * np.exp(3.047),
                 tau_reion=0.0544)
    p = _params(theta)
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    k = np.array([48.32930238571752, 100.0])
    P = np.asarray(compute_pk(bg, th, p, z_arr=[0.0], k_arr=k)["P_k"])[0]
    assert np.all(np.isfinite(P))
    # GRAVITAX's own stored values, 1.1 defaults. Converged CAMB 1.6.5 (AccuracyBoost 4, k_per_logint 30, kmax 250, delta_nonu):
    # 3.76678e-3, 4.98575e-4; these values are +0.109 % / +0.133 % from it, the 1.0.x values (3.75309e-3, 4.96624e-4) were -0.364 % / -0.391 %.
    P_ref = np.array([0.0037708786750607686, 0.0004992373545230654])
    assert np.all(np.abs(P / P_ref - 1) < 1e-3), P / P_ref - 1
