"""Tests for the spline module ``gravitax.spline``.

The numbered sections cover the public classes and their numerical properties.
``scipy.interpolate.CubicSpline`` and
``scipy.linalg.solve_banded`` are used only as black-box oracles.
"""

import hashlib
import re

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax import spline as sc  # noqa: E402

scipy_interpolate = pytest.importorskip("scipy.interpolate")
scipy_linalg = pytest.importorskip("scipy.linalg")


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------
def random_knots(rng, n, x0=-1.3, mean_h=0.7):
    """Strictly ascending non-uniform knots: spacings uniform in [0.2, 1.8] * mean_h."""
    h = mean_h * rng.uniform(0.2, 1.8, size=n - 1)
    return x0 + np.concatenate([[0.0], np.cumsum(h)])


def query_points(rng, x, n_inside=400, n_outside=60):
    """Random points inside, both sides outside, plus every knot and every piece midpoint."""
    span = x[-1] - x[0]
    inside = rng.uniform(x[0], x[-1], n_inside)
    below = rng.uniform(x[0] - 0.3 * span, x[0], n_outside)
    above = rng.uniform(x[-1], x[-1] + 0.3 * span, n_outside)
    mids = 0.5 * (x[1:] + x[:-1])
    return np.concatenate([inside, below, above, x, mids])


def near_query_points(rng, x, n_inside=400, n_out=40, spacings=3.0):
    """Inside points, knots, and points at most ``spacings`` end-piece widths outside the range."""
    inside = rng.uniform(x[0], x[-1], n_inside)
    below = x[0] - spacings * (x[1] - x[0]) * rng.uniform(0.0, 1.0, n_out)
    above = x[-1] + spacings * (x[-1] - x[-2]) * rng.uniform(0.0, 1.0, n_out)
    return np.concatenate([inside, below, above, x])


def assert_close(ours, ref, rtol, atol, what=""):
    ours = np.asarray(ours)
    ref = np.asarray(ref)
    assert ours.shape == ref.shape, (what, ours.shape, ref.shape)
    assert np.all(np.isfinite(ours)), what
    err = np.abs(ours - ref)
    bound = rtol * np.abs(ref) + atol
    worst = int(np.argmax(err / bound))
    assert np.all(err <= bound), (
        f"{what}: worst |diff| {err.flat[worst]:.3e} at ref {ref.flat[worst]:.6e} (bound {bound.flat[worst]:.3e})"
    )


def normwise_rel(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def gauss_legendre_integral(f, a, b, breaks, order=8):
    """Integral of f from a to b (either order), split at every break strictly between them."""
    lo, hi = min(a, b), max(a, b)
    inner = [p for p in np.asarray(breaks) if lo < p < hi]
    edges = np.array([lo, *inner, hi])
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = 0.5 * (edges[1:] - edges[:-1])[:, None]
    mid = 0.5 * (edges[1:] + edges[:-1])[:, None]
    values = np.asarray(f(mid + half * nodes[None, :]))  # one call for all sub-intervals
    total = float(np.sum(half * weights[None, :] * values))
    return total if b >= a else -total


def central_fd_jacobian(f, y, step):
    """Central differences of f (evaluated under jit, which does not involve any derivative rule)."""
    fj = jax.jit(f)
    y = np.asarray(y, dtype=np.float64)
    cols = []
    for j in range(y.size):
        e = np.zeros_like(y)
        e[j] = step
        cols.append((np.asarray(fj(jnp.asarray(y + e))) - np.asarray(fj(jnp.asarray(y - e)))) / (2.0 * step))
    return np.stack(cols, axis=-1)


def expected_hash(x, y, n):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(y, dtype=np.float64)).tobytes())
    digest.update(int(n).to_bytes(8, "little", signed=False))
    return int.from_bytes(digest.digest()[:8], "big", signed=True)


@pytest.fixture
def uniform_mode(monkeypatch):
    def set_mode(mode):
        monkeypatch.setattr(sc, "_UNIFORM_S", mode)

    return set_mode


# ---------------------------------------------------------------------------------------------------
# 1. Values, derivatives and integrals against scipy (black box)
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 5, 50, 1000])
def test_against_scipy_natural_spline(n):
    rng = np.random.default_rng(1000 + n)
    x = random_knots(rng, n)
    y = rng.normal(size=n)
    q = query_points(rng, x)
    ref = scipy_interpolate.CubicSpline(x, y, bc_type="natural")
    anti = ref.antiderivative()
    s = sc.CubicSpline(x, y)
    assert_close(s.evaluate(q), ref(q), 1e-12, 1e-13, f"value n={n}")
    assert_close(s.derivative(q), ref(q, 1), 1e-12, 1e-13, f"derivative n={n}")
    assert_close(s.integral(q), anti(q) - anti(x[0]), 1e-12, 1e-13, f"integral n={n}")
    assert_close(s._S, ref(x, 2), 1e-12, 1e-13, f"second derivatives n={n}")


def test_scalar_and_array_shapes():
    gen = np.random.default_rng(7)
    x = random_knots(gen, 9)
    s = sc.CubicSpline(x, gen.normal(size=9))
    assert s.evaluate(0.3).shape == ()
    assert s.derivative(0.3).shape == ()
    assert s.integral(0.3).shape == (1,)
    q = gen.uniform(x[0], x[-1], (3, 4))
    assert s.evaluate(q).shape == (3, 4)
    assert s.derivative(q).shape == (3, 4)
    assert s.integral(q).shape == (3, 4)
    assert s._x.dtype == jnp.float64 and s._S.dtype == jnp.float64
    assert isinstance(s._n, int) and s._n == 9
    assert s._S.shape == (9,) and s._I_cum.shape == (9,) and float(s._I_cum[0]) == 0.0


def test_interval_rule_at_knots():
    """A query exactly at interior knot x[i] uses interval i-1; ends clip to 0 and n-2."""
    rng = np.random.default_rng(11)
    n = 12
    x = random_knots(rng, n)
    s = sc.CubicSpline(x, rng.normal(size=n))
    q = np.concatenate([x, [x[0] - 5.0, x[-1] + 5.0], 0.5 * (x[1:] + x[:-1])])
    expected = np.clip(np.searchsorted(x, q, side="left") - 1, 0, n - 2)
    np.testing.assert_array_equal(np.asarray(s._interval(q)), expected)
    np.testing.assert_array_equal(np.asarray(s._interval(x[1:-1])), np.arange(n - 2))


def test_constructor_rejects_bad_shapes():
    with pytest.raises(ValueError):
        sc.CubicSpline([0.0], [1.0])
    with pytest.raises(ValueError):
        sc.CubicSpline([0.0, 1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        sc.CubicSpline(np.zeros((2, 3)), np.zeros((2, 3)))


# ---------------------------------------------------------------------------------------------------
# 2. Linear functions reproduced; natural end conditions
# ---------------------------------------------------------------------------------------------------
def _linear_classes():
    return ["cubic", "uniform_tridiagonal", "uniform_toeplitz", "linear"]


@pytest.mark.parametrize("kind", _linear_classes())
def test_linear_function_reproduced(kind, uniform_mode):
    rng = np.random.default_rng(21)
    a, b = 0.37, -1.9
    if kind == "cubic":
        x = random_knots(rng, 40)
        s = sc.CubicSpline(x, a + b * x)
    else:
        x = np.linspace(-2.0, 3.0, 300)  # n - 2 > 120, so 'toeplitz' is active
        if kind == "linear":
            s = sc.UniformLinearSpline(x, a + b * x)
        else:
            uniform_mode(kind.split("_")[1])
            s = sc.UniformCubicSpline(x, a + b * x)
    q = near_query_points(rng, x)
    scale = np.max(np.abs(a + b * q))
    assert_close(s.evaluate(q), a + b * q, 1e-13, 1e-14 * scale, f"{kind} value")
    assert_close(s.derivative(q), np.full_like(q, b), 1e-12, 0.0, f"{kind} slope")
    if kind != "linear":
        dx_min = np.min(np.diff(x))
        assert np.max(np.abs(np.asarray(s._S))) < 1e-9 * abs(b) / dx_min
        exact = a * (q - x[0]) + 0.5 * b * (q * q - x[0] * x[0])
        assert_close(s.integral(q), exact, 1e-12, 1e-13 * np.max(np.abs(exact)), f"{kind} integral")


def test_power_law_reproduced_by_log_tau_spline(uniform_mode):
    """A linear function in (ln tau, ln value) is a power law: reproduced, with exact slope."""
    for mode in ("tridiagonal", "toeplitz"):
        uniform_mode(mode)
        u = np.linspace(np.log(1e-3), np.log(1e4), 250)
        amp, p = 2.5, -1.7
        s = sc.LogTauUniformSpline(sc.UniformCubicSpline(u, np.log(amp) + p * u))
        tau = np.exp(near_query_points(np.random.default_rng(3), u, 300, 30))
        assert_close(s.evaluate(tau), amp * tau**p, 1e-12, 0.0, f"{mode} power law")
        assert_close(s.derivative(tau), amp * p * tau ** (p - 1.0), 1e-11, 0.0, f"{mode} power-law slope")


@pytest.mark.parametrize("n", [2, 3, 4, 17, 300])
def test_natural_end_conditions(n, uniform_mode):
    rng = np.random.default_rng(n)
    y = rng.normal(size=n)
    for s in (sc.CubicSpline(random_knots(rng, n), y), sc.UniformCubicSpline(np.linspace(0, 1, n), y)):
        S = np.asarray(s._S)
        assert S[0] == 0.0 and S[-1] == 0.0
    uniform_mode("toeplitz")
    S = np.asarray(sc.UniformCubicSpline(np.linspace(0, 1, n), y)._S)
    assert S[0] == 0.0 and S[-1] == 0.0


def test_two_knots_is_straight_line():
    s = sc.CubicSpline([1.0, 3.0], [2.0, 6.0])
    np.testing.assert_array_equal(np.asarray(s._S), [0.0, 0.0])
    q = np.array([-1.0, 1.0, 2.0, 3.0, 5.0])
    assert_close(s.evaluate(q), 2.0 * q, 1e-15, 1e-15)
    assert_close(s.derivative(q), np.full(5, 2.0), 1e-15, 0.0)
    assert_close(s.integral(q), q * q - 1.0, 1e-15, 1e-15)


# ---------------------------------------------------------------------------------------------------
# 3. derivative == autodiff of evaluate; integral == quadrature of evaluate
# ---------------------------------------------------------------------------------------------------
def _cubic_variants(rng, n=30):
    xr = random_knots(rng, n)
    xu = np.linspace(-1.0, 4.0, 200)
    out = {
        "cubic": (sc.CubicSpline(xr, rng.normal(size=n)), xr),
        "uniform": (sc.UniformCubicSpline(xu, np.sin(2.0 * xu) + 0.1 * rng.normal(size=200)), xu),
    }
    return out


@pytest.mark.parametrize("kind", ["cubic", "uniform", "uniform_toeplitz"])
def test_derivative_is_grad_of_evaluate(kind, uniform_mode):
    if kind == "uniform_toeplitz":
        uniform_mode("toeplitz")
    rng = np.random.default_rng(31)
    s, x = _cubic_variants(rng)[kind.split("_")[0]]
    q = query_points(rng, x, 200, 30)
    g = jax.vmap(jax.grad(s.evaluate))(jnp.asarray(q))
    d = s.derivative(q)
    assert_close(g, d, 1e-11, 1e-12 * np.max(np.abs(d)), kind)


def test_linear_spline_derivative_is_grad_of_evaluate():
    rng = np.random.default_rng(32)
    x = np.linspace(0.0, 2.0, 25)
    s = sc.UniformLinearSpline(x, rng.normal(size=25))
    q = rng.uniform(-0.5, 2.5, 200)
    assert_close(jax.vmap(jax.grad(s.evaluate))(jnp.asarray(q)), s.derivative(q), 1e-12, 1e-13)


@pytest.mark.parametrize("kind", ["cubic", "uniform", "uniform_toeplitz"])
def test_integral_is_quadrature_of_evaluate(kind, uniform_mode):
    if kind == "uniform_toeplitz":
        uniform_mode("toeplitz")
    rng = np.random.default_rng(41)
    s, x = _cubic_variants(rng)[kind.split("_")[0]]
    span = x[-1] - x[0]
    q = np.concatenate([rng.uniform(x[0] - 0.2 * span, x[-1] + 0.2 * span, 40), [x[0], x[-1], x[5]]])
    quad = np.array([gauss_legendre_integral(s.evaluate, x[0], b, x) for b in q])
    ours = np.asarray(s.integral(q))
    assert_close(ours, quad, 1e-12, 1e-13 * np.max(np.abs(quad)), kind)


# ---------------------------------------------------------------------------------------------------
# 4. jit, vmap, derivatives with respect to y, against central finite differences
# ---------------------------------------------------------------------------------------------------
N_AD = 12
X_UNIF = np.linspace(-1.0, 2.0, N_AD)
X_TOEP = np.linspace(-1.0, 2.0, 140)  # n - 2 > 120: the 'toeplitz' path


def _builders():
    rng = np.random.default_rng(51)
    x_rand = random_knots(rng, N_AD)
    u = np.linspace(np.log(0.1), np.log(50.0), N_AD)
    return {
        "cubic": (lambda y: sc.CubicSpline(x_rand, y), x_rand),
        "uniform_cubic": (lambda y: sc.UniformCubicSpline(X_UNIF, y), X_UNIF),
        "uniform_cubic_toeplitz": (lambda y: sc.UniformCubicSpline(X_TOEP, y), X_TOEP),
        "uniform_linear": (lambda y: sc.UniformLinearSpline(X_UNIF, y), X_UNIF),
        "log_tau": (lambda y: sc.LogTauUniformSpline(sc.UniformCubicSpline(u, y)), np.exp(u)),
    }


def _ad_queries(x, kind):
    if kind == "log_tau":
        lo, hi = np.log(x[0]), np.log(x[-1])
        return np.exp(np.array([lo - 0.4, lo + 0.13, 0.5 * (lo + hi), hi - 0.31, hi + 0.5]))
    span = x[-1] - x[0]
    return np.array([x[0] - 0.3 * span, x[0] + 0.07 * span, x[0] + 0.5 * span + 1e-3, x[-1] - 0.11 * span,
                     x[-1] + 0.2 * span])


@pytest.mark.parametrize("kind", list(_builders().keys()))
def test_autodiff_against_finite_differences(kind, uniform_mode):
    if kind.endswith("toeplitz"):
        uniform_mode("toeplitz")
    build, x = _builders()[kind]
    rng = np.random.default_rng(52)
    y0 = rng.normal(size=x.size) * (0.3 if kind == "log_tau" else 1.0)
    q = jnp.asarray(_ad_queries(x, kind))
    w = jnp.asarray(rng.normal(size=q.size))

    def values(y):
        return build(y).evaluate(q)

    def slopes(y):
        return build(y).derivative(q)

    def loss(y):
        return jnp.sum(w * values(y)) + 0.3 * jnp.sum(w * slopes(y))

    step = 1e-5 if kind == "log_tau" else 1e-4
    for f in (values, slopes):
        J = np.asarray(jax.jacfwd(f)(jnp.asarray(y0)))
        Jj = np.asarray(jax.jit(jax.jacfwd(f))(jnp.asarray(y0)))
        Jr = np.asarray(jax.jacrev(f)(jnp.asarray(y0)))
        J_fd = central_fd_jacobian(f, y0, step)
        scale = np.max(np.abs(J_fd))
        assert_close(J, J_fd, 1e-7, 1e-7 * scale, f"{kind} {f.__name__} derivative")
        assert_close(Jj, J, 1e-12, 1e-14 * scale, f"{kind} {f.__name__} jit derivative")
        assert_close(Jr, J, 1e-12, 1e-14 * scale, f"{kind} {f.__name__} jacobian, second path")
    g = np.asarray(jax.grad(loss)(jnp.asarray(y0)))
    gj = np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(y0)))
    g_fd = central_fd_jacobian(loss, y0, step)
    assert_close(g, g_fd, 1e-7, 1e-7 * np.max(np.abs(g_fd)), f"{kind} grad")
    assert_close(gj, g, 1e-12, 1e-14 * np.max(np.abs(g)), f"{kind} jit(grad)")
    if kind not in ("uniform_linear", "log_tau"):

        def integrals(y):
            return build(y).integral(q)

        J = np.asarray(jax.jacfwd(integrals)(jnp.asarray(y0)))
        J_fd = central_fd_jacobian(integrals, y0, step)
        assert_close(J, J_fd, 1e-7, 1e-7 * np.max(np.abs(J_fd)), f"{kind} integral derivative")


@pytest.mark.parametrize("kind", list(_builders().keys()))
def test_jit_and_vmap(kind, uniform_mode):
    if kind.endswith("toeplitz"):
        uniform_mode("toeplitz")
    build, x = _builders()[kind]
    rng = np.random.default_rng(61)
    q = jnp.asarray(_ad_queries(x, kind))
    ys = [rng.normal(size=x.size) * 0.3 for _ in range(4)]
    splines = [build(y) for y in ys]
    s = splines[0]
    ref = np.asarray(s.evaluate(q))
    # spline as a jit argument (PyTree), as a closed-over constant, and built inside jit
    assert_close(jax.jit(lambda sp, z: sp.evaluate(z))(s, q), ref, 1e-14, 1e-15)
    assert_close(jax.jit(lambda z: s.evaluate(z))(q), ref, 1e-14, 1e-15)
    assert_close(jax.jit(lambda y, z: build(y).evaluate(z))(jnp.asarray(ys[0]), q), ref, 1e-14, 1e-15)
    # vmap over query points
    assert_close(jax.vmap(s.evaluate)(q), ref, 1e-14, 1e-15)
    assert_close(jax.vmap(s.derivative)(q), s.derivative(q), 1e-14, 1e-15)
    # vmap over a tree_stack of splines
    stacked = sc.tree_stack(splines)
    Q = jnp.stack([q + 0.01 * b for b in range(4)])
    out = jax.vmap(lambda sp, z: sp.evaluate(z))(stacked, Q)
    out_d = jax.jit(jax.vmap(lambda sp, z: sp.derivative(z)))(stacked, Q)
    for b, sp in enumerate(splines):
        assert_close(out[b], sp.evaluate(Q[b]), 1e-14, 1e-15, f"{kind} stacked value {b}")
        assert_close(out_d[b], sp.derivative(Q[b]), 1e-14, 1e-15, f"{kind} stacked slope {b}")
    # vmap over construction
    out_c = jax.vmap(lambda y: build(y).evaluate(q))(jnp.asarray(np.stack(ys)))
    for b, sp in enumerate(splines):
        assert_close(out_c[b], sp.evaluate(q), 1e-13, 1e-14, f"{kind} vmapped construction {b}")


def test_tree_stack_shapes():
    rng = np.random.default_rng(62)
    x = np.linspace(0.0, 1.0, 10)
    stacked = sc.tree_stack([sc.UniformCubicSpline(x, rng.normal(size=10)) for _ in range(3)])
    assert isinstance(stacked, sc.UniformCubicSpline)
    assert stacked._x.shape == (3, 10) and stacked._S.shape == (3, 10) and stacked._dx.shape == (3,)
    assert stacked._n == 10


def test_jacfwd_with_respect_to_knot_positions():
    """Derivatives with respect to the knots x are exact too."""
    rng = np.random.default_rng(63)
    x0 = random_knots(rng, 10)
    y = rng.normal(size=10)
    q = jnp.asarray(0.5 * (x0[1:] + x0[:-1]))  # midpoints: no knot crosses a query under the FD step

    def f(x):
        s = sc.CubicSpline(x, y)
        return jnp.concatenate([s.evaluate(q), s.derivative(q), s.integral(q)])

    J = np.asarray(jax.jacfwd(f)(jnp.asarray(x0)))
    Jr = np.asarray(jax.jacrev(f)(jnp.asarray(x0)))
    J_fd = central_fd_jacobian(f, x0, 1e-6)
    scale = np.max(np.abs(J_fd))
    assert_close(J, J_fd, 1e-6, 1e-7 * scale, "derivative wrt knots")
    assert_close(Jr, J, 1e-12, 1e-13 * scale, "jacobian wrt knots, second path")


def test_inside_ode_solver_right_hand_side():
    diffrax = pytest.importorskip("diffrax")
    rng = np.random.default_rng(64)
    x = random_knots(rng, 15, mean_h=0.4)
    y0 = rng.normal(size=15)

    def solve(s, closed):
        if closed:
            term = diffrax.ODETerm(lambda t, z, args: s.evaluate(t))
            args = None
        else:
            term = diffrax.ODETerm(lambda t, z, args: args.evaluate(t))
            args = s
        sol = diffrax.diffeqsolve(term, diffrax.Tsit5(), t0=x[0], t1=x[-1], dt0=0.01,
                                  y0=jnp.zeros(()), args=args, max_steps=20000,
                                  stepsize_controller=diffrax.PIDController(rtol=1e-11, atol=1e-13))
        return sol.ys[-1]

    s = sc.CubicSpline(x, y0)
    exact = float(s.integral(x[-1])[0])
    tol = 1e-8 * max(1.0, abs(exact))
    assert abs(float(jax.jit(lambda: solve(s, True))()) - exact) < tol  # closed-over constant
    assert abs(float(jax.jit(lambda sp: solve(sp, False))(s)) - exact) < tol  # PyTree argument
    g = np.asarray(jax.jit(jax.grad(lambda y: solve(sc.CubicSpline(x, y), False)))(jnp.asarray(y0)))
    g_exact = np.asarray(jax.grad(lambda y: sc.CubicSpline(x, y).integral(x[-1])[0])(jnp.asarray(y0)))
    assert_close(g, g_exact, 1e-7, 1e-8 * np.max(np.abs(g_exact)), "derivative through an ODE solve")


# ---------------------------------------------------------------------------------------------------
# 5. Uniform vs general; 'toeplitz' vs 'tridiagonal'; 'scan_unrolled' vs 'scan'
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [3, 10, 200])
def test_uniform_equals_general_on_uniform_knots(n):
    rng = np.random.default_rng(71)
    x = np.linspace(-0.7, 2.3, n)
    y = rng.normal(size=n)
    g = sc.CubicSpline(x, y)
    u = sc.UniformCubicSpline(x, y)
    np.testing.assert_array_equal(np.asarray(u._S), np.asarray(g._S))
    q = query_points(rng, x)
    for name in ("evaluate", "derivative", "integral"):
        ref = np.asarray(getattr(g, name)(q))
        assert_close(getattr(u, name)(q), ref, 1e-13, 1e-13 * np.max(np.abs(ref)), f"{name} n={n}")
    # Lookup rule clip(floor((q - x0)/dx), 0, n-2). The compiled division may differ from numpy's by one ulp,
    # which moves floor() only when (q - x0)/dx is within rounding of an integer (a query on a knot,
    # where both neighbouring pieces give the same value); there either neighbour is accepted.
    ratio = (q - x[0]) / ((x[-1] - x[0]) / (n - 1))
    idx = np.clip(np.floor(ratio).astype(np.int64), 0, n - 2)
    got = np.asarray(u._interval(q))
    tie = np.abs(ratio - np.round(ratio)) < 1e-9
    np.testing.assert_array_equal(got[~tie], idx[~tie])
    assert np.all(np.abs(got[tie] - idx[tie]) <= 1)


def _uniform_test_values(x, which):
    if which == "smooth":
        return np.sin(1.3 * x) + 0.05 * x * x
    return np.random.default_rng(x.size).normal(size=x.size)


@pytest.mark.parametrize("n", [200, 4000])
@pytest.mark.parametrize("which", ["smooth", "random"])
def test_toeplitz_matches_tridiagonal(n, which, uniform_mode):
    x = np.linspace(-2.0, 9.5, n)
    y = _uniform_test_values(x, which)
    uniform_mode("tridiagonal")
    tri = sc.UniformCubicSpline(x, y)
    uniform_mode("toeplitz")
    toe = sc.UniformCubicSpline(x, y)
    assert normwise_rel(toe._S, tri._S) < 1e-9
    q = np.random.default_rng(n).uniform(x[0] - 1.0, x[-1] + 1.0, 500)
    for name in ("evaluate", "derivative", "integral"):
        assert normwise_rel(getattr(toe, name)(q), getattr(tri, name)(q)) < 1e-9, name


@pytest.mark.parametrize("n", [123, 200, 4000])
@pytest.mark.parametrize("which", ["smooth", "random"])
def test_toeplitz_solves_exact_uniform_system(n, which, uniform_mode):
    """'toeplitz' against scipy.linalg.solve_banded of tridiag(1, 4, 1) S = (6/dx^2) second differences."""
    x = np.linspace(-2.0, 9.5, n)
    y = _uniform_test_values(x, which)
    dx = (x[-1] - x[0]) / (n - 1)
    m = n - 2
    ab = np.zeros((3, m))
    ab[0, 1:] = 1.0
    ab[1, :] = 4.0
    ab[2, :-1] = 1.0
    rhs = (6.0 / dx**2) * (y[2:] - 2.0 * y[1:-1] + y[:-2])
    exact = scipy_linalg.solve_banded((1, 1), ab, rhs)
    uniform_mode("toeplitz")
    toe = np.asarray(sc.UniformCubicSpline(x, y)._S)
    assert toe[0] == 0.0 and toe[-1] == 0.0
    assert normwise_rel(toe[1:-1], exact) < 1e-13


def test_toeplitz_only_above_120_interior_knots(uniform_mode):
    rng = np.random.default_rng(73)
    for n in (50, 122):  # n - 2 <= 120: uses the tridiagonal solve
        x = np.linspace(0.0, 1.0, n)
        y = rng.normal(size=n)
        uniform_mode("tridiagonal")
        tri = np.asarray(sc.UniformCubicSpline(x, y)._S)
        uniform_mode("toeplitz")
        np.testing.assert_array_equal(np.asarray(sc.UniformCubicSpline(x, y)._S), tri)
    uniform_mode("nonsense")
    with pytest.raises(ValueError):
        sc.UniformCubicSpline(np.linspace(0.0, 1.0, 10), np.zeros(10))


def _primitive_text(f, *args):
    return str(jax.make_jaxpr(f)(*args))


def test_solver_structure(uniform_mode):
    """Default path calls tridiagonal_solve; 'toeplitz' has no tridiagonal solve and no loop primitive."""
    x = np.linspace(0.0, 1.0, 300)
    y = jnp.asarray(np.sin(4.0 * x))
    for build in (lambda v: sc.CubicSpline(x, v)._S, lambda v: sc.UniformCubicSpline(x, v)._S):
        text = _primitive_text(build, y)
        assert "tridiagonal_solve" in text
        assert not re.search(r"\b(while|scan)\[", text)
    uniform_mode("toeplitz")
    text = _primitive_text(lambda v: sc.UniformCubicSpline(x, v)._S, y)
    assert "tridiagonal_solve" not in text
    assert not re.search(r"\b(while|scan)\[", text)


def test_scan_unrolled_gives_identical_indices(monkeypatch):
    rng = np.random.default_rng(74)
    for n in (2, 3, 17, 1000):
        x = random_knots(rng, n)
        s = sc.CubicSpline(x, rng.normal(size=n))
        q = query_points(rng, x)
        monkeypatch.setattr(sc, "_SEARCH", "scan")
        i_scan = np.asarray(s._interval(q))
        v_scan = np.asarray(jax.jit(s.evaluate)(q))
        monkeypatch.setattr(sc, "_SEARCH", "scan_unrolled")
        i_unrolled = np.asarray(s._interval(q))
        v_unrolled = np.asarray(jax.jit(s.evaluate)(q))
        np.testing.assert_array_equal(i_unrolled, i_scan)
        # same indices; the two compiled programs may fuse differently, so values agree to one ulp
        assert_close(v_unrolled, v_scan, 1e-14, 1e-15 * np.max(np.abs(v_scan)))
        np.testing.assert_array_equal(i_scan, np.clip(np.searchsorted(x, q, side="left") - 1, 0, n - 2))


def test_uniform_linear_spline_against_numpy_interp():
    rng = np.random.default_rng(75)
    x = np.linspace(-1.0, 3.0, 41)
    y = rng.normal(size=41)
    s = sc.UniformLinearSpline(x, y)
    assert not hasattr(s, "_S") and not hasattr(s, "_x")
    q = rng.uniform(x[0], x[-1], 500)
    assert_close(s.evaluate(q), np.interp(q, x, y), 1e-13, 1e-14)
    outside = np.array([x[0] - 0.5, x[-1] + 0.7])
    slope_lo = (y[1] - y[0]) / (x[1] - x[0])
    slope_hi = (y[-1] - y[-2]) / (x[-1] - x[-2])
    assert_close(s.evaluate(outside), [y[0] - 0.5 * slope_lo, y[-1] + 0.7 * slope_hi], 1e-13, 1e-14)
    assert_close(s.derivative(outside), [slope_lo, slope_hi], 1e-12, 1e-14)


# ---------------------------------------------------------------------------------------------------
# 6. shared_knots
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls", [sc.CubicSpline, sc.UniformCubicSpline])
@pytest.mark.parametrize("n", [2, 3, 30, 300])
@pytest.mark.parametrize("mode", ["tridiagonal", "toeplitz"])
def test_shared_knots_equals_separate(cls, n, mode, uniform_mode):
    uniform_mode(mode)
    rng = np.random.default_rng(81 + n)
    x = random_knots(rng, n) if cls is sc.CubicSpline else np.linspace(0.0, 5.0, n)
    ys = [rng.normal(size=n) for _ in range(3)]
    shared = cls.shared_knots(x, ys)
    assert len(shared) == 3
    q = query_points(rng, x, 100, 20)
    for s_sh, y in zip(shared, ys):
        s_sep = cls(x, y)
        assert type(s_sh) is cls and s_sh == s_sep
        for attr in ("_S", "_I_cum"):
            ref = np.asarray(getattr(s_sep, attr))
            assert_close(getattr(s_sh, attr), ref, 1e-14, 1e-14 * max(1.0, np.max(np.abs(ref))), attr)
        for name in ("evaluate", "derivative", "integral"):
            ref = np.asarray(getattr(s_sep, name)(q))
            assert_close(getattr(s_sh, name)(q), ref, 1e-14, 1e-14 * np.max(np.abs(ref)), name)
    assert cls.shared_knots(x, []) == []


def test_shared_knots_jvp_matches_separate():
    rng = np.random.default_rng(82)
    n = 25
    x = random_knots(rng, n)
    ys = tuple(jnp.asarray(rng.normal(size=n)) for _ in range(3))
    dys = tuple(jnp.asarray(rng.normal(size=n)) for _ in range(3))
    q = jnp.asarray(query_points(rng, x, 60, 10))

    def shared(*yy):
        return jnp.stack([jnp.concatenate([s.evaluate(q), s.derivative(q), s.integral(q)])
                          for s in sc.CubicSpline.shared_knots(x, yy)])

    def separate(*yy):
        return jnp.stack([jnp.concatenate([s.evaluate(q), s.derivative(q), s.integral(q)])
                          for s in (sc.CubicSpline(x, y) for y in yy)])

    p_sh, t_sh = jax.jvp(shared, ys, dys)
    p_sep, t_sep = jax.jvp(separate, ys, dys)
    assert_close(p_sh, p_sep, 1e-14, 1e-14 * np.max(np.abs(np.asarray(p_sep))), "primal")
    assert_close(t_sh, t_sep, 1e-14, 1e-14 * np.max(np.abs(np.asarray(t_sep))), "derivative")
    jit_t = jax.jit(lambda *a: jax.jvp(shared, a[:3], a[3:])[1])(*ys, *dys)
    assert_close(jit_t, t_sep, 1e-13, 1e-14 * np.max(np.abs(np.asarray(t_sep))), "jit derivative")


def test_shared_knots_uses_one_solve():
    x = np.linspace(0.0, 1.0, 40) ** 1.5
    ys = [jnp.asarray(np.sin(k * x)) for k in (1.0, 2.0, 3.0, 4.0)]
    text = _primitive_text(lambda *yy: [s._S for s in sc.CubicSpline.shared_knots(x, yy)], *ys)
    assert text.count("tridiagonal_solve") == 1


# ---------------------------------------------------------------------------------------------------
# 7. LogTauUniformSpline.derivative == autodiff of evaluate
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["tridiagonal", "toeplitz"])
def test_log_tau_derivative_is_grad_of_evaluate(mode, uniform_mode):
    uniform_mode(mode)
    rng = np.random.default_rng(91)
    u = np.linspace(np.log(0.5), np.log(2e4), 300)
    logv = -2.0 * u + 0.3 * np.sin(1.7 * u) + 0.01 * rng.normal(size=u.size)
    s = sc.LogTauUniformSpline(sc.UniformCubicSpline(u, logv))
    tau = jnp.asarray(np.exp(rng.uniform(np.log(0.2), np.log(5e4), 300)))
    g = jax.vmap(jax.grad(s.evaluate))(tau)
    d = s.derivative(tau)
    assert_close(g, d, 1e-11, 0.0, mode)
    inner = s._u
    assert_close(s.evaluate(tau), np.exp(np.asarray(inner.evaluate(jnp.log(tau)))), 1e-15, 0.0)


# ---------------------------------------------------------------------------------------------------
# 8. Hash and equality by content
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls", [sc.CubicSpline, sc.UniformCubicSpline])
def test_hash_and_equality(cls):
    rng = np.random.default_rng(101)
    x = np.linspace(0.0, 3.0, 20) if cls is sc.UniformCubicSpline else random_knots(rng, 20)
    y = rng.normal(size=20)
    a = cls(np.array(x), np.array(y))
    b = cls(np.array(x), np.array(y))  # separate construction from equal arrays
    assert a is not b and a == b and hash(a) == hash(b)
    assert a.__hash__() == expected_hash(x, y, 20)
    y_ulp = y.copy()
    y_ulp[7] = np.nextafter(y_ulp[7], np.inf)
    c = cls(x, y_ulp)
    assert a != c and hash(a) != hash(c)
    x_ulp = x.copy()
    x_ulp[4] = np.nextafter(x_ulp[4], np.inf)
    d = cls(x_ulp, y)
    assert a != d and hash(a) != hash(d)
    assert a.__eq__(3.0) is NotImplemented and a.__eq__("spline") is NotImplemented
    assert (a == 3.0) is False and a != 3.0
    assert a != cls(x[:-1], y[:-1])
    # equal splines as static jit arguments share one compiled trace
    traces = []

    def f(s, z):
        traces.append(1)
        return s.evaluate(z)

    g = jax.jit(f, static_argnums=0)
    z = jnp.asarray(x[:5] + 0.01)
    g(a, z)
    g(b, z)
    assert len(traces) == 1
    g(c, z)
    assert len(traces) == 2


# ---------------------------------------------------------------------------------------------------
# 9. PyTree round trip and child order
# ---------------------------------------------------------------------------------------------------
def test_pytree_round_trip_and_child_order():
    rng = np.random.default_rng(111)
    n = 15
    x = random_knots(rng, n)
    y = rng.normal(size=n)
    xu = np.linspace(0.0, 2.0, n)
    cases = [
        (sc.CubicSpline(x, y), ("_x", "_y", "_S", "_I_cum")),
        (sc.UniformCubicSpline(xu, y), ("_x", "_y", "_S", "_I_cum", "_x0", "_dx")),
        (sc.UniformLinearSpline(xu, y), ("_y", "_x0", "_dx")),
    ]
    for s, names in cases:
        children, aux = s.tree_flatten()
        assert aux == {"n": n}
        assert len(children) == len(names)
        for child, name in zip(children, names):
            assert child is getattr(s, name), name
        leaves, treedef = jax.tree_util.tree_flatten(s)
        assert len(leaves) == len(names)
        for leaf, name in zip(leaves, names):
            assert leaf is getattr(s, name), name
        back = jax.tree_util.tree_unflatten(treedef, leaves)
        assert type(back) is type(s) and back._n == n
        for name in names:
            assert getattr(back, name) is getattr(s, name)
            np.testing.assert_array_equal(np.asarray(getattr(back, name)), np.asarray(getattr(s, name)))
        # unflatten stores the children as given and computes nothing
        tokens = [object() for _ in names]
        raw = jax.tree_util.tree_unflatten(treedef, tokens)
        for token, name in zip(tokens, names):
            assert getattr(raw, name) is token
    inner = sc.UniformCubicSpline(xu, y)
    lt = sc.LogTauUniformSpline(inner)
    children, aux = lt.tree_flatten()
    assert aux == {} and len(children) == 1 and children[0] is inner
    leaves, treedef = jax.tree_util.tree_flatten(lt)
    assert [id(v) for v in leaves] == [id(v) for v in jax.tree_util.tree_leaves(inner)]
    back = jax.tree_util.tree_unflatten(treedef, leaves)
    assert type(back) is sc.LogTauUniformSpline and type(back._u) is sc.UniformCubicSpline
    np.testing.assert_array_equal(np.asarray(back._u._S), np.asarray(inner._S))
