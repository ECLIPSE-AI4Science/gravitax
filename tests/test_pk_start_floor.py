"""compute_pk never starts a mode before the tables' first knot.

The P(k) start rule max(min(0.01/k, tau_out[0]/2), 1e-5) is floored at the first knot of the background / thermodynamics
tables (a = 1e-9, tau ~ 4.6e-4 Mpc) by solvers._floor_at_table."""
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
    P_ref = np.array([0.0037530914671094549, 0.00049662350001369252])   # GRAVITAX's own stored values
    assert np.all(np.abs(P / P_ref - 1) < 1e-3), P / P_ref - 1
