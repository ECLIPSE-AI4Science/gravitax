"""Tests for the Rodas5P solvers (gravitax/rodas5p.py).

1. The step equals gradsolve's, bitwise, when gradsolve is importable.
2. The one-call step (y_next, y_err, dense bundle) equals gradsolve's two calls, bitwise; the hooks: the coloured
   Jacobian equals the dense Jacobian, a supplied jnp.linalg.solve factory gives the default step to round-off, the fp32
   factor/solve stays within float32 accuracy and is differentiable.
3. Rodas5P in the ODE solver loop is accurate on a stiff problem with a known solution, its dense
   output is exact at the nodes and accurate between them, and the derivative of the solve
   agrees with central finite differences.
4. Rodas5PBatched with one shared step equals Rodas5P when every mode of the batch is the same.
"""
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gravitax import _gradsolve_rodas5p_step as V
from gravitax.rodas5p import (Rodas5P, Rodas5PBatched, Rodas5PHermite, coloured_jacobian,
                               rodas5p_step_with_dense, solve_w_fp32)


@pytest.fixture(autouse=True)
def _enable_x64():
    jax.config.update("jax_enable_x64", True)


# Prothero-Robinson, three stiffness scales plus a weak nonlinear coupling: y_i' = lam_i (y_i - phi_i)
# + phi_i' + c (y_0 - phi_0)^2. With y(0) = phi(0) the exact solution is y = phi for any c.
LAM = jnp.array([-1.0e4, -50.0, -1.0])


def _phi(t):
    return jnp.stack([jnp.sin(t), jnp.cos(2.0 * t), jnp.exp(-0.3 * t)])


def _dphi(t):
    return jnp.stack([jnp.cos(t), -2.0 * jnp.sin(2.0 * t), -0.3 * jnp.exp(-0.3 * t)])


def _rhs(t, y, p):
    c = 0.5 if p is None else p
    return LAM * (y - _phi(t)) + _dphi(t) + c * (y[0] - _phi(t)[0]) ** 2


def _rhs_nonlin(t, y, p):
    """Van der Pol (mu = p), mildly stiff; used for derivatives in p and for the batched check."""
    return jnp.stack([y[1], p * ((1.0 - y[0] ** 2) * y[1]) - y[0]])


def _solve(solver, f, y0, t1, rtol=1e-8, atol=1e-10, ts=None, args=None):
    saveat = diffrax.SaveAt(ts=ts) if ts is not None else diffrax.SaveAt(t1=True)
    ctrl = diffrax.PIDController(rtol=rtol, atol=atol, pcoeff=0.25, icoeff=0.8, dcoeff=0.0,
                                 factormax=20.0, factormin=0.3)
    return diffrax.diffeqsolve(diffrax.ODETerm(f), solver, t0=0.0, t1=t1, dt0=1e-4, y0=y0,
                               saveat=saveat, stepsize_controller=ctrl, args=args,
                               max_steps=100000, adjoint=diffrax.DirectAdjoint())


def test_vendored_step_is_gradsolve_bitwise():
    gs = pytest.importorskip("gradsolve.solvers.rodas5p_step")
    for name in ("RODAS5P_ALPHA", "RODAS5P_GAMMA", "RODAS5P_M", "RODAS5P_MHAT", "RODAS5P_HD",
                 "RODAS5P_C", "RODAS5P_D"):
        np.testing.assert_array_equal(getattr(V, name), getattr(gs, name), err_msg=name)
    y = jnp.array([0.3, -0.7, 1.1]); t, dt = 0.2, 0.05
    a, b = V.rodas5p_trial_step(_rhs, t, y, dt, 0.5), gs.rodas5p_trial_step(_rhs, t, y, dt, 0.5)
    np.testing.assert_array_equal(a.y_next, b.y_next)
    np.testing.assert_array_equal(a.y_err, b.y_err)
    ya, ca = V.rodas5p_stages_and_dense(_rhs, t, y, dt, 0.5)
    yb, cb = gs.rodas5p_stages_and_dense(_rhs, t, y, dt, 0.5)
    np.testing.assert_array_equal(ya, yb)
    for u, v in zip(ca, cb):
        np.testing.assert_array_equal(u, v)
    if hasattr(gs, "rodas5p_stages_and_error"):      # gradsolve versions that provide it: the public entry point and its hooks
        for kw in ({}, dict(jac=lambda tt, yy, pp: jax.jacfwd(_rhs, argnums=1)(tt, yy, pp)),
                   dict(solve_w=solve_w_fp32)):
            a3, b3 = V.rodas5p_stages_and_error(_rhs, t, y, dt, 0.5, **kw), gs.rodas5p_stages_and_error(_rhs, t, y, dt, 0.5, **kw)
            for u, v in zip(jax.tree_util.tree_leaves(a3), jax.tree_util.tree_leaves(b3)):
                np.testing.assert_array_equal(u, v)


def test_vendored_header_names_the_source_commit():
    head = open(V.__file__).read(2000)
    assert "c76ccaabda96d5a2f34947707a3a9a7c2d559f21" in head and "86b111a5251f7317c962b03ecbf8e7e6" in head


def test_coloured_jacobian_equals_jacfwd():
    # tridiagonal f: columns j and j+3 share no row, so 3 colours suffice
    D = 7
    def fy(y):
        return jnp.concatenate([y[:1] ** 2 + y[1:2], y[:-2] * y[1:-1] + jnp.sin(y[2:]), y[-2:-1] * y[-1:]])
    y = jnp.linspace(0.3, 1.1, D)
    colors = jnp.arange(D) % 3
    seed = jnp.stack([(colors == c).astype(jnp.float64) for c in range(3)])
    mask = (jnp.abs(jnp.arange(D)[:, None] - jnp.arange(D)[None, :]) <= 1).astype(jnp.float64)
    np.testing.assert_array_equal(coloured_jacobian(fy, y, seed, colors, mask), jax.jacfwd(fy)(y) * mask)
    np.testing.assert_array_equal(jax.jacfwd(fy)(y) * mask, jax.jacfwd(fy)(y))


def test_solve_w_hooks_on_a_step():
    y = jnp.array([0.3, -0.7, 1.1]); t, dt = 0.2, 0.05
    ref = rodas5p_step_with_dense(_rhs, t, y, dt, 0.5)
    lin = rodas5p_step_with_dense(_rhs, t, y, dt, 0.5, solve_w=lambda W: (lambda b: jnp.linalg.solve(W, b)))
    f32 = rodas5p_step_with_dense(_rhs, t, y, dt, 0.5, solve_w=solve_w_fp32)
    np.testing.assert_allclose(lin[0], ref[0], rtol=1e-14, atol=1e-15)
    assert f32[0].dtype == jnp.float64
    np.testing.assert_allclose(f32[0], ref[0], rtol=1e-5, atol=1e-7)
    g = jax.jacfwd(lambda c: rodas5p_step_with_dense(_rhs, t, y, dt, c, solve_w=solve_w_fp32)[0])(0.5)
    g64 = jax.jacfwd(lambda c: rodas5p_step_with_dense(_rhs, t, y, dt, c)[0])(0.5)
    assert np.all(np.isfinite(np.asarray(g)))
    np.testing.assert_allclose(g, g64, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("jit", [False, True])
def test_one_call_step_equals_gradsolve_two_calls(jit):
    y = jnp.array([0.3, -0.7, 1.1]); t, dt = 0.2, 0.05
    step = jax.jit(rodas5p_step_with_dense, static_argnums=0) if jit else rodas5p_step_with_dense
    y1, err, coeffs = step(_rhs, t, y, dt, 0.5)
    ref = V.rodas5p_trial_step(_rhs, t, y, dt, 0.5)
    y1d, cd = V.rodas5p_stages_and_dense(_rhs, t, y, dt, 0.5)
    if not jit:   # eager: the same op sequence, so bitwise
        np.testing.assert_array_equal(y1, ref.y_next)
        np.testing.assert_array_equal(err, ref.y_err)
        for u, v in zip(coeffs, cd):
            np.testing.assert_array_equal(u, v)
    else:         # one fused program against eager ops: equal to round-off
        np.testing.assert_allclose(y1, ref.y_next, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(err, ref.y_err, rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(y1d, ref.y_next)


def test_accuracy_and_dense_output_on_stiff_problem():
    y0 = _phi(0.0)
    ts = jnp.linspace(0.0, 5.0, 241)
    sol = _solve(Rodas5P(), _rhs, y0, 5.0, ts=ts)
    assert sol.result == diffrax.RESULTS.successful
    exact = jax.vmap(_phi)(ts)
    err = float(jnp.max(jnp.abs(sol.ys - exact)))
    assert err < 1e-7, err                       # saved through the continuous extension
    # Hermite variant: same mesh (same mesh), values at the saves close too
    solh = _solve(Rodas5PHermite(), _rhs, y0, 5.0, ts=ts)
    assert int(solh.stats["num_accepted_steps"]) == int(sol.stats["num_accepted_steps"])
    assert int(solh.stats["num_rejected_steps"]) == int(sol.stats["num_rejected_steps"])
    assert float(jnp.max(jnp.abs(solh.ys - exact))) < 1e-6


def test_dense_output_exact_at_nodes():
    y = jnp.array([0.3, -0.7, 1.1]); t, dt = 0.2, 0.05
    sol = Rodas5P()
    term = diffrax.ODETerm(_rhs)
    y1, _, dense, _, _ = sol.step(term, t, t + dt, y, 0.5, None, False)
    interp = sol.interpolation_cls(t0=t, t1=t + dt, **dense)
    np.testing.assert_array_equal(interp.evaluate(t), y)
    np.testing.assert_allclose(interp.evaluate(t + dt), y1, rtol=4 * np.finfo(float).eps, atol=0)


def test_jacfwd_through_solve_matches_finite_differences():
    y0 = jnp.array([2.0, 0.0])

    def final(mu):
        return _solve(Rodas5P(), _rhs_nonlin, y0, 3.0, rtol=1e-10, atol=1e-12, args=mu).ys[-1]

    mu0 = 5.0
    d_ad = jax.jacfwd(final)(mu0)
    h = 1e-4
    d_fd = (final(mu0 + h) - final(mu0 - h)) / (2 * h)
    np.testing.assert_allclose(d_ad, d_fd, rtol=2e-4, atol=1e-6)


def test_batched_equals_scalar_for_identical_modes():
    y0 = jnp.array([2.0, 0.0]); mu = 5.0; ts = jnp.linspace(0.0, 3.0, 31)
    ref = _solve(Rodas5P(), _rhs_nonlin, y0, 3.0, ts=ts, args=mu)

    def rhs_batched(t, yb, args):
        if isinstance(args, tuple) and len(args) == 2:       # the solver's calls outside the step
            return jnp.zeros_like(yb)
        return jax.vmap(_rhs_nonlin, in_axes=(None, 0, 0))(t, yb, args)

    yb0 = jnp.stack([y0, y0, y0])
    ctrl = diffrax.PIDController(rtol=1e-8, atol=1e-10, pcoeff=0.25, icoeff=0.8, dcoeff=0.0,
                                 factormax=20.0, factormin=0.3,
                                 norm=lambda e: jnp.max(jnp.sqrt(jnp.mean(e ** 2, axis=-1))))
    sol = diffrax.diffeqsolve(diffrax.ODETerm(rhs_batched), Rodas5PBatched(), t0=0.0, t1=3.0,
                              dt0=1e-4, y0=yb0, saveat=diffrax.SaveAt(ts=ts),
                              stepsize_controller=ctrl, args=(_rhs_nonlin, jnp.full(3, mu)),
                              max_steps=100000, adjoint=diffrax.DirectAdjoint())
    assert int(sol.stats["num_accepted_steps"]) == int(ref.stats["num_accepted_steps"])
    for b in range(3):
        np.testing.assert_allclose(sol.ys[:, b], ref.ys, rtol=1e-12, atol=1e-13)
