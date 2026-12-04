"""UniformCubicSpline: search-free arithmetic-index cubic spline.

Parity with CubicSpline on a uniform grid, and HLO confirmation that the
binary search is replaced by floor-index arithmetic.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from gravitax.spline import CubicSpline, UniformCubicSpline


def test_uniform_matches_cubic_on_uniform_grid():
    x = jnp.linspace(0.3, 11.0, 256)            # uniform knots
    y = jnp.sin(1.3 * x) * jnp.exp(-0.05 * x)
    ref = CubicSpline(x, y)
    uni = UniformCubicSpline(x, y)
    xq = jnp.linspace(0.3, 11.0, 5000)
    assert np.allclose(np.asarray(ref.evaluate(xq)), np.asarray(uni.evaluate(xq)),
                       rtol=1e-10, atol=1e-12)
    assert np.allclose(np.asarray(ref.derivative(xq)), np.asarray(uni.derivative(xq)),
                       rtol=1e-8, atol=1e-10)
    # passes through its own knots
    assert np.allclose(np.asarray(uni.evaluate(x)), np.asarray(y), atol=1e-10)


def test_uniform_evaluate_drops_searchsorted():
    x = jnp.linspace(0.0, 1.0, 64)
    y = jnp.cos(x)
    ref_hlo = jax.jit(CubicSpline(x, y).evaluate).lower(jnp.array(0.5)).compile().as_text().lower()
    uni_hlo = jax.jit(UniformCubicSpline(x, y).evaluate).lower(jnp.array(0.5)).compile().as_text().lower()
    # Check for the while loop that searchsorted lowers to.
    assert "while" in ref_hlo            # baseline searchsorted -> binary-search while-loop
    # The uniform path uses floor-index arithmetic: no search loop, floor op present.
    assert "while" not in uni_hlo
    assert "floor" in uni_hlo


def test_uniform_is_pytree_jittable():
    x = jnp.linspace(0.0, 1.0, 32)
    y = x ** 2
    uni = UniformCubicSpline(x, y)
    f = jax.jit(lambda s, q: s.evaluate(q))   # spline passed as a (non-static) pytree arg
    assert np.isfinite(float(f(uni, jnp.array(0.4))))
    # the derivative of the spline value w.r.t. the query point is finite (gradient-safe)
    g = jax.jacfwd(lambda q: uni.evaluate(q))(jnp.array(0.4))
    assert np.isfinite(float(g))


def test_logtau_uniform_derivative_matches_analytic_and_autodiff():
    """LogTauUniformSpline.derivative : equals d/dtau of evaluate (autodiff) to round-off, and an opacity-like power law
    v = 3 tau^-2 (exactly linear in ln-ln space) to the spline's accuracy."""
    from gravitax.spline import LogTauUniformSpline
    u = jnp.linspace(np.log(1e-3), np.log(1.4e4), 4000)
    sp = LogTauUniformSpline(UniformCubicSpline(u, jnp.log(3.0) - 2.0 * u))
    tau = jnp.asarray(np.geomspace(2e-3, 1.3e4, 257))
    d = jax.vmap(sp.derivative)(tau)
    d_ad = jax.vmap(jax.grad(sp.evaluate))(tau)
    np.testing.assert_allclose(np.asarray(d), np.asarray(d_ad), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(d), np.asarray(-6.0 * tau ** -3), rtol=1e-9, atol=0)
