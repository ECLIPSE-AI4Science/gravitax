"""The opt-in parallel-cyclic-reduction tridiagonal solve of gravitax.spline (``_TRIDIAG = 'pcr'``).

The default ('lax') is unchanged; 'pcr' must give the same second derivatives, values and derivatives to round-off, for
one spline and for a batch of splines with different knots (the pre stage's case, under jax.vmap over cosmologies), and
must contain no tridiagonal_solve and no loop primitive.
"""
import re

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax import spline as sc  # noqa: E402


@pytest.fixture
def tridiag(monkeypatch):
    def set_mode(mode):
        monkeypatch.setattr(sc, "_TRIDIAG", mode)
    return set_mode


def knots(rng, n):
    h = rng.uniform(0.2, 1.8, size=n - 1) * 0.7
    return np.concatenate([[-1.3], -1.3 + np.cumsum(h)])


def test_default_is_lax():
    assert sc._TRIDIAG == "lax"
    x = np.linspace(0.0, 1.0, 50)
    assert "tridiagonal_solve" in str(jax.make_jaxpr(lambda v: sc.CubicSpline(x, v)._S)(jnp.sin(4 * x)))


@pytest.mark.parametrize("n", [3, 4, 5, 6, 17, 300, 4097])
def test_pcr_equals_lax_second_derivatives(tridiag, n):
    rng = np.random.default_rng(n)
    x = jnp.asarray(knots(rng, n)); Y = jnp.asarray(rng.standard_normal((n, 3)) * 10.0 ** rng.uniform(-3, 3, size=3))
    tridiag("lax"); ref = np.asarray(sc._natural_second_derivatives(x, Y))
    tridiag("pcr"); got = np.asarray(sc._natural_second_derivatives(x, Y))
    scale = np.max(np.abs(ref), axis=0)
    assert np.all(np.max(np.abs(got - ref), axis=0) <= 1e-12 * scale), np.max(np.abs(got - ref), axis=0) / scale


def test_pcr_values_derivative_integral(tridiag):
    gen = np.random.default_rng(7)
    n = 2000
    x = np.sort(gen.uniform(0.0, 3.0, n)); x[0], x[-1] = 0.0, 3.0
    y = np.exp(-x) * np.cos(9 * x)
    q = jnp.asarray(gen.uniform(0.0, 3.0, 5000))
    out = {}
    for mode in ("lax", "pcr"):
        tridiag(mode)
        s = sc.CubicSpline(x, y)
        out[mode] = [np.asarray(s.evaluate(q)), np.asarray(s.derivative(q)), np.asarray(s.integral(q))]
    for a, b in zip(out["lax"], out["pcr"]):
        assert np.max(np.abs(a - b)) <= 1e-12 * max(np.max(np.abs(a)), 1e-300)


def test_pcr_batched_over_different_knots(tridiag):
    """vmap over 5 splines with different knots (one per cosmology), against each spline built alone with 'lax'."""
    rng = np.random.default_rng(11)
    n, B = 777, 5
    X = np.stack([knots(rng, n) for _ in range(B)]); Yv = np.sin(1.7 * X) * np.exp(0.1 * X)
    tridiag("lax")
    ref = np.stack([np.asarray(sc.CubicSpline(X[b], Yv[b])._S) for b in range(B)])
    tridiag("pcr")
    got = np.asarray(jax.jit(jax.vmap(lambda x, y: sc.CubicSpline(x, y)._S))(jnp.asarray(X), jnp.asarray(Yv)))
    assert np.max(np.abs(got - ref)) <= 1e-12 * np.max(np.abs(ref))


def test_pcr_jvp_matches_lax(tridiag):
    rng = np.random.default_rng(3)
    n = 400
    x = jnp.asarray(knots(rng, n)); y = jnp.asarray(np.cos(x)); dy = jnp.asarray(rng.standard_normal(n))
    q = jnp.linspace(float(x[0]), float(x[-1]), 333)
    res = {}
    for mode in ("lax", "pcr"):
        tridiag(mode)
        f = lambda v: sc.CubicSpline(x, v).evaluate(q)  # noqa: E731
        res[mode] = [np.asarray(t) for t in jax.jvp(f, (y,), (dy,))] + [np.asarray(jax.grad(lambda v: jnp.sum(f(v) ** 2))(y))]
    for a, b in zip(res["lax"], res["pcr"]):
        assert np.max(np.abs(a - b)) <= 1e-11 * np.max(np.abs(a))


def test_pcr_structure_and_bad_mode(tridiag):
    x = np.linspace(0.0, 1.0, 300)
    tridiag("pcr")
    text = str(jax.make_jaxpr(lambda v: sc.CubicSpline(x, v)._S)(jnp.sin(4 * x)))
    assert "tridiagonal_solve" not in text
    assert not re.search(r"\b(while|scan)\[", text)
    tridiag("nonsense")
    with pytest.raises(ValueError):
        sc.CubicSpline(x, np.zeros(300))
