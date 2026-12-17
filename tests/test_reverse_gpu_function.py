"""gpu_function: jax.grad through a GPU route = the contraction of the route's own Jacobian (gravitax/reverse.py).

A mock route with the GPU functions' conventions (values out[key] (B, n); derivatives out['d_' + key] (B, 5, n) along
('omega_b_h2', 'omega_c_h2', 'h', 'logA', 'n_s'), logA = ln(10^10 A_s); tau_reion an input without a direction; numpy
in and out). The reference gradient is jax.grad of the same analytic model written directly in A_s, so it does not
share the wrapper's column mapping. Planted errors in that mapping must be caught.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from gravitax import reverse as RV
from gravitax.reverse import gpu_function

jax.config.update("jax_enable_x64", True)
TOL = 1e-12
DIRS = ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")
KEYS = ("tt", "ee", "te", "bb", "pp")
ELL = jnp.arange(2.0, 30.0)


def model(ob, oc, h, A_s, ns, tau):
    """(B,) parameters -> {key: (B, n)}; smooth, every parameter matters, samples independent."""
    a = (A_s * 1e9)[:, None] * (ELL[None] / 10.0) ** (ns[:, None] - 1.0) * jnp.exp(-2.0 * tau[:, None])
    s = jnp.sin(ELL[None] * (0.1 + h[:, None])) + 2.0
    out = {"tt": a * s * (1 + 40 * ob[:, None]), "ee": a * (1 + 5 * oc[:, None]) * s ** 2,
           "te": a * jnp.cos(ELL[None] * oc[:, None]), "bb": a * ob[:, None] * oc[:, None] * 100,
           "pp": (A_s * 1e9)[:, None] * jnp.exp(-ELL[None] * h[:, None] / 50) * (1 + oc[:, None] * 3)}
    return out


def mock_route(params, mutate=None):
    """The GPU functions' calling convention, computed with numpy in and out."""
    p = {k: jnp.asarray(np.asarray(v, dtype=np.float64)) for k, v in params.items()}
    logA = jnp.log(1e10 * p["A_s"])

    def in_dirs(v):                                   # v: (5,) one sample in DIRS order, tau fixed per sample
        return v

    vals = model(p["omega_b_h2"], p["omega_c_h2"], p["h"], p["A_s"], p["n_s"], p["tau_reion"])
    B = p["h"].shape[0]
    d = {k: np.zeros((B, 5, ELL.size)) for k in KEYS}
    for b in range(B):
        def one(v):
            o = model(v[0:1], v[1:2], v[2:3], jnp.exp(v[3:4]) * 1e-10, v[4:5], p["tau_reion"][b:b + 1])
            return {k: o[k][0] for k in KEYS}
        v0 = jnp.stack([p["omega_b_h2"][b], p["omega_c_h2"][b], p["h"][b], logA[b], p["n_s"][b]])
        J = jax.jacfwd(one)(v0)
        for k in KEYS:
            d[k][b] = np.asarray(J[k]).T                  # (5, n)
    out = {k: np.asarray(vals[k]) for k in KEYS}
    out.update({"d_" + k: d[k] for k in KEYS})
    out["directions"] = DIRS
    if mutate is not None:
        out = mutate(out)
    return out


def theta_fixed(B, seed=0):
    rng = np.random.default_rng(seed)
    c = {"omega_b_h2": 0.02237, "omega_c_h2": 0.12, "h": 0.6736, "A_s": 2.1e-9, "n_s": 0.9649}
    th = {k: jnp.asarray(v * (1 + 0.01 * rng.standard_normal(B))) for k, v in c.items()}
    return th, {"tau_reion": np.full(B, 0.0544) * (1 + 0.01 * rng.standard_normal(B))}


def cot(B, seed=1):
    rng = np.random.default_rng(seed)
    return {k: jnp.asarray(rng.standard_normal((B, ELL.size))) for k in KEYS}


def loss_of(f_out, g):
    return sum(jnp.sum(f_out[k] * g[k]) for k in KEYS)


def reference_grad(th, fx, g):
    """jax.grad of the analytic model in A_s directly (no logA, no column mapping)."""
    tau = jnp.asarray(fx["tau_reion"])
    return jax.grad(lambda t: loss_of(model(t["omega_b_h2"], t["omega_c_h2"], t["h"], t["A_s"], t["n_s"], tau), g))(th)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def worst(got, ref):
    return max(rel(got[k], ref[k]) for k in ref)


@pytest.mark.parametrize("B", [1, 3])
def test_grad_equals_contracted_route_jacobian(B):
    f = gpu_function(mock_route, KEYS)
    th, fx = theta_fixed(B)
    out = f(th, **fx)
    ref_vals = mock_route({**{k: np.asarray(v) for k, v in th.items()}, **fx})
    assert all(np.array_equal(np.asarray(out[k]), ref_vals[k]) for k in KEYS)            # values unchanged
    g = cot(B)
    got = jax.grad(lambda t: loss_of(f(t, **fx), g))(th)
    assert worst(got, reference_grad(th, fx, g)) < TOL
    got_v = jax.vjp(lambda t: f(t, **fx), th)[1](g)[0]                                  # jax.vjp gives the same
    assert worst(got_v, got) < TOL


def test_subset_of_parameters_and_one_route_call_per_gradient():
    calls = []
    route = lambda p: (calls.append(1), mock_route(p))[1]
    f = gpu_function(route, KEYS)
    th, fx = theta_fixed(2)
    sub = {k: th[k] for k in ("A_s", "h")}
    fx2 = {**fx, **{k: np.asarray(th[k]) for k in th if k not in sub}}
    g = cot(2)
    got = jax.grad(lambda t: loss_of(f(t, **fx2), g))(sub)
    ref = reference_grad(th, fx, g)
    assert worst(got, {k: ref[k] for k in sub}) < TOL
    assert len(calls) == 1


def test_pk_route_convention():
    def pk_route(p):
        o = mock_route(p)
        return {"k": np.arange(ELL.size), "pk": o["pp"], "d_pk": o["d_pp"], "directions": DIRS, "status": np.zeros(len(p["h"]))}
    f = gpu_function(pk_route, ("pk",))
    th, fx = theta_fixed(2)
    g = {"pk": cot(2)["pp"]}
    got = jax.grad(lambda t: jnp.sum(f(t, **fx)["pk"] * g["pk"]))(th)
    tau = jnp.asarray(fx["tau_reion"])
    ref = jax.grad(lambda t: jnp.sum(model(t["omega_b_h2"], t["omega_c_h2"], t["h"], t["A_s"], t["n_s"], tau)["pp"] * g["pk"]))(th)
    assert worst(got, ref) < TOL


def test_refusals():
    f = gpu_function(mock_route, KEYS)
    th, fx = theta_fixed(2)
    g = cot(2)
    # tau_reion has no direction: differentiating it raises (values are still returned)
    th_tau = {**th, "tau_reion": jnp.asarray(fx["tau_reion"])}
    f(th_tau)
    with pytest.raises(ValueError, match="not available in this release"):
        jax.grad(lambda t: loss_of(f(t), g))(th_tau)
    # a fixed input that is being differentiated raises
    with pytest.raises(ValueError, match="not available in this release"):
        jax.grad(lambda tau: loss_of(f(th, tau_reion=tau), g))(jnp.asarray(fx["tau_reion"]))
    # inside jit: the route is a host call
    with pytest.raises(ValueError, match="not available in this release"):
        jax.jit(lambda t: loss_of(f(t, **fx), g))(th)
    # a route without the h direction: differentiating h raises
    no_h = lambda p: (lambda o: {**o, "directions": ("omega_b_h2", "omega_c_h2", "logA", "n_s"),
                                 **{"d_" + k: np.delete(o["d_" + k], 2, axis=1) for k in KEYS}})(mock_route(p))
    with pytest.raises(ValueError, match="not available in this release"):
        jax.grad(lambda t: loss_of(gpu_function(no_h, KEYS)(t, **fx), g))(th)


def _planted_bad(name):
    """Wrong wrappers: each must move the gradient far beyond TOL."""
    if name == "swap_directions":
        return lambda cols: [cols[1], cols[0]] + cols[2:]
    if name == "drop_logA_factor":
        return lambda cols: [(i, np.ones_like(s)) for i, s in cols]
    raise KeyError(name)


@pytest.mark.parametrize("name", ["swap_directions", "drop_logA_factor", "batch_mixup", "one_entry_1e-3"])
def test_planted_errors_are_caught(name, monkeypatch):
    th, fx = theta_fixed(3)
    g = cot(3)
    ref = reference_grad(th, fx, g)
    route = mock_route
    if name in ("swap_directions", "drop_logA_factor"):
        orig = RV._gpu_columns
        mut = _planted_bad(name)
        monkeypatch.setattr(RV, "_gpu_columns", lambda *a: mut(orig(*a)))
    elif name == "batch_mixup":                       # sample 0's Jacobian used for the whole batch
        route = lambda p: mock_route(p, mutate=lambda o: {**o, **{"d_" + k: np.repeat(o["d_" + k][:1], 3, 0) for k in KEYS}})
    else:                                             # one Jacobian entry scaled by 1 + 1e-3
        def m(o):
            d = o["d_tt"].copy(); d[1, 2, 5] *= 1 + 1e-3
            return {**o, "d_tt": d}
        route = lambda p: mock_route(p, mutate=m)
    f = gpu_function(route, KEYS)
    got = jax.grad(lambda t: loss_of(f(t, **fx), g))(th)
    assert worst(got, ref) > 1e3 * TOL, name



# ---- the mixed gradient path (gpu_derivatives and its instances: _mixed_forward / _mixed_backward) --------------------------
MIXED_DIRS = ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")


class MixedRoute:
    """The mock route plus the mixed path's two methods, from the same analytic model (its own VJP in logA). fallback=True: the
    forward returns None (a call needing the route's own handling); mutate: changes the backward's output."""

    def __init__(self, fallback=False, mutate=None):
        self.fallback, self.mutate, self.calls = fallback, mutate, []

    def __call__(self, params):
        self.calls.append("route")
        return mock_route(params)

    def _mixed_forward(self, params):
        self.calls.append("forward")
        if self.fallback:
            return None
        p = {k: jnp.asarray(np.asarray(v, dtype=np.float64)) for k, v in params.items()}
        f = lambda ob, oc, h, la, ns: model(ob, oc, h, jnp.exp(la) * 1e-10, ns, p["tau_reion"])   # noqa: E731
        vals, pull = jax.vjp(f, p["omega_b_h2"], p["omega_c_h2"], p["h"], jnp.log(1e10 * p["A_s"]), p["n_s"])
        return {k: np.asarray(v) for k, v in vals.items()}, (pull, {k: v.shape for k, v in vals.items()})

    def _mixed_backward(self, res, ct):
        self.calls.append("backward")
        pull, shapes = res
        g = pull({k: (jnp.asarray(ct[k]) if k in ct else jnp.zeros(s)) for k, s in shapes.items()})
        out = {d: np.asarray(x) for d, x in zip(MIXED_DIRS, g)}
        return self.mutate(out) if self.mutate else out


@pytest.mark.parametrize("B", [1, 3])
def test_mixed_path_grad_and_values(B):
    route = MixedRoute()
    f = gpu_function(route, KEYS)
    th, fx = theta_fixed(B)
    g = cot(B)
    val, pull = jax.vjp(lambda t: f(t, **fx), th)
    ref_vals = mock_route({**{k: np.asarray(v) for k, v in th.items()}, **fx})
    assert all(rel(val[k], ref_vals[k]) < TOL for k in KEYS)
    assert worst(pull(g)[0], reference_grad(th, fx, g)) < TOL
    assert route.calls == ["forward", "backward"]              # no Jacobian call
    route.calls.clear()
    f(th, **fx)                                                  # a plain call: the route, unchanged
    assert route.calls == ["route"]


def test_mixed_path_subsets():
    route = MixedRoute()
    f = gpu_function(route, ("tt", "pp"))
    th, fx = theta_fixed(2)
    sub = {k: th[k] for k in ("A_s", "h")}
    fx2 = {**fx, **{k: np.asarray(th[k]) for k in th if k not in sub}}
    g = cot(2)

    def loss(t):
        o = f(t, **fx2)
        return jnp.sum(o["tt"] * g["tt"]) + jnp.sum(o["pp"] * g["pp"])
    got = jax.grad(loss)(sub)
    g2 = {k: (g[k] if k in ("tt", "pp") else jnp.zeros_like(g[k])) for k in KEYS}
    ref = reference_grad(th, fx, g2)
    assert worst(got, {k: ref[k] for k in sub}) < TOL


def test_mixed_path_fallback_takes_the_jacobian():
    route = MixedRoute(fallback=True)
    f = gpu_function(route, KEYS)
    th, fx = theta_fixed(3)
    g = cot(3)
    got = jax.grad(lambda t: loss_of(f(t, **fx), g))(th)
    assert worst(got, reference_grad(th, fx, g)) < TOL
    assert route.calls == ["forward", "route"]


def test_mixed_path_refusals():
    f = gpu_function(MixedRoute(), KEYS)
    th, fx = theta_fixed(2)
    g = cot(2)
    th_tau = {**th, "tau_reion": jnp.asarray(fx["tau_reion"])}
    f(th_tau)
    with pytest.raises(ValueError, match="not available in this release"):
        jax.grad(lambda t: loss_of(f(t), g))(th_tau)


@pytest.mark.parametrize("name", ["swap_directions", "logA_times_2", "batch_mixup", "one_entry_1e-3"])
def test_mixed_path_planted_errors_are_caught(name):
    th, fx = theta_fixed(3)
    g = cot(3)
    ref = reference_grad(th, fx, g)
    mut = {"swap_directions": lambda o: {**o, "omega_b_h2": o["omega_c_h2"], "omega_c_h2": o["omega_b_h2"]},
           "logA_times_2": lambda o: {**o, "logA": 2 * o["logA"]},
           "batch_mixup": lambda o: {k: np.repeat(v[:1], v.shape[0], 0) for k, v in o.items()},
           "one_entry_1e-3": lambda o: {**o, "h": o["h"] * np.array([1.0, 1.0 + 1e-3, 1.0])}}[name]
    f = gpu_function(MixedRoute(mutate=mut), KEYS)
    got = jax.grad(lambda t: loss_of(f(t, **fx), g))(th)
    assert worst(got, ref) > 1e3 * TOL, name


def test_gpu_derivatives_takes_the_mixed_path():
    from gravitax import gpu_api_grad as GG
    assert RV._mixed_source(GG.gpu_derivatives) is not None
    assert RV._mixed_source(mock_route) is None



class MixedRouteN(MixedRoute):
    n_out = ELL.size


@pytest.mark.parametrize("B", [1, 3])
def test_mixed_path_under_jit_bitwise_equal_to_eager(B):
    """jax.jit(jax.value_and_grad) through f (the host-callback path) equals the eager call bit for bit, values and gradient."""
    route = MixedRouteN()
    f = gpu_function(route, KEYS)
    th, fx = theta_fixed(B)
    g = cot(B)
    loss = lambda t: loss_of(f(t, **fx), g)   # noqa: E731
    v0, g0 = jax.value_and_grad(loss)(th)
    v1, g1 = jax.jit(jax.value_and_grad(loss))(th)
    assert float(v0) == float(v1)
    assert all(np.array_equal(np.asarray(g0[k]), np.asarray(g1[k])) for k in th)
    assert worst(g1, reference_grad(th, fx, g)) < TOL
    o0, o1 = f(th, **fx), jax.jit(lambda t: f(t, **fx))(th)
    assert all(np.array_equal(np.asarray(o0[k]), np.asarray(o1[k])) for k in KEYS)


def test_mixed_path_under_jit_fallback_and_refusals():
    th, fx = theta_fixed(2)
    g = cot(2)
    f = gpu_function(MixedRouteN(fallback=True), KEYS)
    got = jax.jit(jax.grad(lambda t: loss_of(f(t, **fx), g)))(th)
    assert worst(got, reference_grad(th, fx, g)) < TOL
    f = gpu_function(MixedRouteN(), KEYS)
    with pytest.raises(ValueError, match="not available in this release"):
        jax.vmap(lambda t: f(t, **fx))({k: v[None] for k, v in th.items()})
    th_tau = {**th, "tau_reion": jnp.asarray(fx["tau_reion"])}
    with pytest.raises(Exception, match="not available in this release"):
        jax.jit(jax.grad(lambda t: loss_of(f(t), g)))(th_tau)


# ---- the jit path's warm-up: every program the host callbacks run is compiled at trace time, outside any callback ----
class MixedRouteW(MixedRouteN):
    """MixedRouteN with the placeholder inputs of the warm-up (GPUDerivatives._warm_params)."""

    def _warm_params(self, B):
        th, fx = theta_fixed(B, seed=5)
        return {**{k: np.asarray(v) for k, v in th.items()}, **fx}


def test_jit_path_warms_the_route_before_any_callback():
    RV._JIT_WARM.clear()
    route = MixedRouteW()
    f = gpu_function(route, KEYS)
    th, fx = theta_fixed(3)
    g = cot(3)
    vg = jax.jit(jax.value_and_grad(lambda t: loss_of(f(t, **fx), g)))
    vg(th)
    # trace time: mixed forward, mixed backward (the callback's cotangent layout), plain call; then the callbacks
    assert route.calls[:3] == ["forward", "backward", "route"], route.calls
    assert route.calls[3:] == ["forward", "backward"], route.calls
    key = (id(route), 3, tuple(KEYS))
    assert key in RV._JIT_WARM and set(RV.WARM_TIMES[key]) == {"mixed", "plain"}
    route.calls.clear()
    vg(th)                                                        # no new trace, no new warm-up
    assert route.calls == ["forward", "backward"]
    route.calls.clear()
    jax.jit(lambda t: f(t, **fx))(th)                             # another jitted function, same B and outputs: no warm-up
    assert route.calls == ["route"]
    th5, fx5 = theta_fixed(5)
    route.calls.clear()
    jax.jit(jax.grad(lambda t: loss_of(f(t, **fx5), cot(5))))(th5)   # a new batch size: warmed once more
    assert route.calls[:3] == ["forward", "backward", "route"]


def test_jit_path_warm_up_with_the_fallback_route():
    """A route whose forward returns None (a status != 0): the warm-up compiles the plain call, which the callback then runs."""
    RV._JIT_WARM.clear()
    route = MixedRouteW(fallback=True)
    f = gpu_function(route, KEYS)
    th, fx = theta_fixed(2)
    g = cot(2)
    got = jax.jit(jax.grad(lambda t: loss_of(f(t, **fx), g)))(th)
    assert route.calls[:2] == ["forward", "route"] and route.calls[2:] == ["forward", "route"]
    assert worst(got, reference_grad(th, fx, g)) < TOL


def test_gpu_derivatives_has_warm_params():
    from gravitax import gpu_api_grad as GG
    assert callable(getattr(GG.GPUDerivatives, "_warm_params", None))


# ---- traced fixed inputs under jax.jit: one compilation for every tau; a fixed input is never differentiated ----
def _tau_scaled(fx, s):
    return jnp.asarray(np.asarray(fx["tau_reion"]) * (1 + 0.05 * s))


def test_traced_fixed_input_under_jit_one_compilation():
    """jax.jit(jax.value_and_grad) with tau_reion a jit argument: one trace serves three tau values, and each call equals the eager
    call with that tau bit for bit (values and gradient) and the analytic reference."""
    f = gpu_function(MixedRouteN(), KEYS)
    th, fx = theta_fixed(3)
    g = cot(3)
    traces = []

    def loss(t, tau):
        traces.append(1)
        return loss_of(f(t, tau_reion=tau), g)
    vg = jax.jit(jax.value_and_grad(loss))
    for s in (0, 1, 2):
        tau = _tau_scaled(fx, s)
        fx_s = {"tau_reion": np.asarray(tau)}
        v1, g1 = vg(th, tau)
        v0, g0 = jax.value_and_grad(lambda t: loss_of(f(t, **fx_s), g))(th)
        assert abs(float(v0) - float(v1)) <= 1e-13 * abs(float(v0))   # the loss's own sum: XLA fuses it under jit (round-off order)
        assert all(np.array_equal(np.asarray(g0[k]), np.asarray(g1[k])) for k in th)
        assert worst(g1, reference_grad(th, fx_s, g)) < TOL
    assert len(traces) == 1
    # only the fixed input traced (theta a constant of the jitted function): values equal the eager call
    fj = jax.jit(lambda tau: f(th, tau_reion=tau))
    for s in (0, 1):
        tau = _tau_scaled(fx, s)
        o0, o1 = f(th, tau_reion=np.asarray(tau)), fj(tau)
        assert all(np.array_equal(np.asarray(o0[k]), np.asarray(o1[k])) for k in KEYS)


def test_gradient_with_respect_to_a_fixed_input_raises():
    """The important one: a gradient with respect to tau must raise, eager and under jit, never come back as zeros."""
    f = gpu_function(MixedRouteN(), KEYS)
    th, fx = theta_fixed(2)
    g = cot(2)
    tau = jnp.asarray(fx["tau_reion"])
    L = lambda t, tau: loss_of(f(t, tau_reion=tau), g)   # noqa: E731
    for fn in (jax.grad(L, argnums=1), jax.jit(jax.grad(L, argnums=1)), jax.grad(L, argnums=(0, 1)),
               jax.jit(jax.grad(L, argnums=(0, 1))), jax.jit(jax.value_and_grad(L, argnums=(0, 1)))):
        with pytest.raises(Exception, match="not available in this release"):
            fn(th, tau)
    with pytest.raises(Exception, match="not available in this release"):
        jax.jacfwd(lambda tau: f(th, tau_reion=tau)["tt"])(tau)
    with pytest.raises(Exception, match="not available in this release"):
        jax.jvp(lambda tau: f(th, tau_reion=tau)["tt"], (tau,), (jnp.ones_like(tau),))
    with pytest.raises(Exception, match="not available in this release"):
        jax.jit(jax.jacfwd(lambda tau: f(th, tau_reion=tau)["tt"]))(tau)


def test_vmap_over_a_fixed_input_raises():
    f = gpu_function(MixedRouteN(), KEYS)
    th, fx = theta_fixed(2)
    tau = jnp.asarray(fx["tau_reion"])
    with pytest.raises(Exception, match="not available in this release"):
        jax.vmap(lambda tau: f(th, tau_reion=tau))(jnp.stack([tau, tau]))
    with pytest.raises(Exception, match="not available in this release"):
        jax.jit(jax.vmap(lambda tau: f(th, tau_reion=tau)))(jnp.stack([tau, tau]))


def test_fixed_input_of_the_wrong_batch_size_is_refused():
    f = gpu_function(MixedRouteN(), KEYS)
    th, _ = theta_fixed(3)
    with pytest.raises(ValueError, match="fixed input 'tau_reion' has shape"):
        f(th, tau_reion=np.full(4, 0.0544))
    with pytest.raises(ValueError, match="fixed input 'tau_reion' has shape"):
        jax.jit(lambda tau: f(th, tau_reion=tau))(jnp.full(4, 0.0544))


def test_jacobian_path_still_refuses_a_traced_fixed_input():
    """Routes without the mixed path (grad_via_jacfwd over the route's Jacobian) have no jit path: a traced fixed input raises."""
    f = gpu_function(mock_route, KEYS)
    th, fx = theta_fixed(2)
    with pytest.raises(ValueError, match="not available in this release"):
        jax.jit(lambda tau: f(th, tau_reion=tau))(jnp.asarray(fx["tau_reion"]))


_JTRACES = []


@jax.jit
def _jhelper(x):
    _JTRACES.append(1)
    return jnp.sin(x) * 2.0


class MixedRouteJ(MixedRouteW):
    """MixedRouteW whose forward also runs an internal jitted function (counting its traces), as the GPU route's stages do."""

    def _mixed_forward(self, params):
        np.asarray(_jhelper(np.asarray(params["h"], dtype=np.float64)))
        return super()._mixed_forward(params)


def test_warm_up_programs_are_reused_inside_the_callback():
    """The warm-up runs in the callbacks' JAX context (default device: the CPU), so the callback finds the warm-up's compiled programs:
    the route's internal jitted function is traced once in the process, not again inside the callback."""
    RV._JIT_WARM.clear()
    _JTRACES.clear()
    f = gpu_function(MixedRouteJ(), KEYS)
    th, fx = theta_fixed(2)
    g = cot(2)
    jax.jit(jax.value_and_grad(lambda t: loss_of(f(t, **fx), g)))(th)
    assert len(_JTRACES) == 1, len(_JTRACES)

