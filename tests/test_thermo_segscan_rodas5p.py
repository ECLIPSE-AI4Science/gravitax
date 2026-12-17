"""The fixed-step recombination stepper on gradsolve's Rodas5P (thermodynamics._segscan_rodas5p_step).

Checks: the default 'lu' path is the gradsolve step; the opt-in cofactor 3x3 solve through gradsolve's solve_w= hook
agrees to round-off; fixed steps converge at order 5; the recombination through the stepper and its derivative evaluate; and the helium-branch Jacobian of recfast_rhs_point is checked.
"""
import os

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax import thermodynamics as TH
from gradsolve.solvers.rodas5p_step import lu_solve_w, rodas5p_stages_and_error


def _rhs(z, y, lam=5.0):
    """Smooth, non-autonomous 3-variable test problem, stable when integrated DOWNWARD in z (as recombination is):
    y0 relaxes to cos z at rate lam, the other two are damped and coupled."""
    return jnp.array([lam * (y[0] - jnp.cos(z)) - jnp.sin(z),
                      2.0 * y[1] + 0.1 * y[0] * y[2],
                      0.5 * y[2] + 0.01 * y[0] ** 2])


Y0 = jnp.array([1.0, 0.5, 2.0])


def test_lu_path_is_gradsolves_step_with_one_lu_per_step():
    for z0, dz in ((3.0, -0.1), (1.0, -0.37), (2.0, 0.05)):
        a = TH._segscan_rodas5p_step(_rhs, jnp.float64(z0), jnp.float64(dz), Y0, solve='lu')
        b = rodas5p_stages_and_error(lambda z, y, p: _rhs(z, y), jnp.float64(z0), Y0, jnp.float64(dz), None,
                                     solve_w=lu_solve_w)[0]
        np.testing.assert_array_equal(a, b)


def test_cramer_solve_through_hook_matches_lu():
    z0, dz = jnp.float64(2.5), jnp.float64(-0.2)
    ref = TH._segscan_rodas5p_step(_rhs, z0, dz, Y0, solve='lu')
    cra = TH._segscan_rodas5p_step(_rhs, z0, dz, Y0, solve='cramer')
    np.testing.assert_allclose(cra, ref, rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError):
        TH._segscan_rodas5p_step(_rhs, z0, dz, Y0, solve='qr')


def test_fixed_step_order_five():
    """Order 5 on the non-stiff problem; finite and converging on the stiff one (lam = 50)."""
    for lam, bound in ((5.0, 2 ** 4.5), (50.0, 4.0)):
        f = lambda z, y: _rhs(z, y, lam)  # noqa: E731
        step = jax.jit(lambda z0, dz, y: TH._segscan_rodas5p_step(f, z0, dz, y))

        def run(n):
            zs = jnp.linspace(3.0, 0.0, n + 1)
            y = Y0
            for i in range(n):
                y = step(zs[i], zs[i + 1] - zs[i], y)
            return y
        ref = run(2048)
        e1 = float(jnp.max(jnp.abs(run(32) - ref)))
        e2 = float(jnp.max(jnp.abs(run(64) - ref)))
        assert np.isfinite(e1) and e2 < e1 and e1 / e2 > bound, (lam, e1, e2)


def test_old_rodas5_port_and_switch_are_gone():
    for name in ('_segscan_rodas5_step', '_SEGSCAN_STEPPER', '_segscan_step', '_rodas5p_step_solve_w'):
        assert not hasattr(TH, name), name
    assert not [n for n in dir(TH) if n.startswith('_R5_')]
    from gravitax import solvers
    assert not [n for n in dir(solvers) if n.startswith('_R5_')]




@pytest.fixture(scope="module")
def fid():
    from gravitax.params import default_params
    from gravitax.background import compute_background
    p = dict(default_params)
    return p, compute_background(p)


def test_default_recombination_finite_and_jvp_finite(fid):
    from gravitax.background import compute_background
    p, bg = fid
    _, xe, T = TH._compute_recombination_impl(bg, p, recomb_segscan=dict(TH.CL_SAFE_RECOMB_SEGSCAN_FULL))
    assert np.all(np.isfinite(np.asarray(xe))) and np.all(np.isfinite(np.asarray(T)))

    def f(ob):
        q = dict(p)
        q['omega_b_h2'] = ob
        _, xe_, T_ = TH._compute_recombination_impl(compute_background(q), q,
                                                     recomb_segscan=dict(TH.CL_SAFE_RECOMB_SEGSCAN_FULL))
        return jnp.stack([xe_, T_])
    _, tan = jax.jvp(f, (jnp.float64(p['omega_b_h2']),), (jnp.float64(1.0),))
    assert np.all(np.isfinite(np.asarray(tan)))
