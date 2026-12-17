"""grad_via_jacfwd: the wrapper's gradient equals J^T g from jax.jacfwd (gravitax/reverse.py).

Light CPU tests: analytic functions, a mock with the GPU route's tree structure (dict of (B,) parameters in, tuple of 8 (B, L)
spectra out), and one cheap GRAVITAX call (the background's ages). Tolerance 1e-12 relative on the contraction, as the
Jacobian is the same array on both sides.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from gravitax.reverse import grad_via_jacfwd
from gravitax.reverse import grad_via_jacfwd as grad_via_jacfwd_mod

jax.config.update("jax_enable_x64", True)
TOL = 1e-12


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def analytic(x):
    """Pytree in (dict of a vector and a matrix), pytree out (dict with a scalar, a vector, a matrix)."""
    p, q = x["p"], x["q"]
    return {"s": jnp.sum(jnp.sin(p) * q[0, 0]), "v": jnp.exp(p) * q[1, 1] + p ** 2,
            "m": jnp.outer(p, q[:, 0]) + jnp.cos(q[0, 1]) * jnp.ones((p.size, 2))}


X = {"p": jnp.array([0.3, 0.5, 0.7]), "q": jnp.array([[1.1, 0.2], [0.4, 2.2]])}


def cot_like(y, seed):
    key = jax.random.PRNGKey(seed)
    leaves, td = jax.tree_util.tree_flatten(y)
    ks = jax.random.split(key, len(leaves))
    return jax.tree_util.tree_unflatten(td, [jax.random.normal(k, jnp.shape(l)) for k, l in zip(ks, leaves)])


def jtg_reference(fn, x, g):
    """J^T g from jax.jacfwd of fn, flattened by ravel_pytree (an independent route to the same number)."""
    xv, unx = ravel_pytree(x)
    J = jax.jacfwd(lambda v: ravel_pytree(fn(unx(v)))[0])(xv)
    gv, _ = ravel_pytree(g)
    return unx(J.T @ gv)


def test_grad_equals_jacfwd_transpose_pytree():
    w = grad_via_jacfwd(analytic)
    y = analytic(X)
    assert jax.tree_util.tree_all(jax.tree_util.tree_map(lambda a, b: bool(jnp.all(a == b)), w(X), y))   # values unchanged
    g = cot_like(y, 0)
    _, vjp = jax.vjp(w, X)
    got = vjp(g)[0]
    ref = jtg_reference(analytic, X, g)
    for k in X:
        assert got[k].shape == X[k].shape and got[k].dtype == X[k].dtype
        assert rel(got[k], ref[k]) < TOL, k
    # and of a scalar loss, against the gradient of the unwrapped function
    loss = lambda yy: jnp.sum(yy["s"] ** 2) + jnp.sum(yy["v"] * g["v"]) + jnp.sum(yy["m"] * g["m"])
    g1 = jax.grad(lambda x: loss(w(x)))(X)
    g2 = jax.grad(lambda x: loss(analytic(x)))(X)
    for k in X:
        assert rel(g1[k], g2[k]) < TOL, k


def test_jit_and_vmap():
    w = grad_via_jacfwd(analytic)
    loss = lambda x: sum(jnp.sum(l ** 2) for l in jax.tree_util.tree_leaves(w(x)))
    ref = jax.grad(lambda x: sum(jnp.sum(l ** 2) for l in jax.tree_util.tree_leaves(analytic(x))))(X)
    gj = jax.jit(jax.grad(loss))(X)
    for k in X:
        assert rel(gj[k], ref[k]) < TOL
    xb = {k: jnp.stack([v * (1 + 0.1 * i) for i in range(4)]) for k, v in X.items()}
    gb = jax.vmap(jax.grad(loss))(xb)
    rb = jax.vmap(jax.grad(lambda x: sum(jnp.sum(l ** 2) for l in jax.tree_util.tree_leaves(analytic(x)))))(xb)
    for k in X:
        assert rel(gb[k], rb[k]) < TOL
    gbj = jax.jit(jax.vmap(jax.grad(loss)))(xb)                                   # jit over vmap over grad
    for k in X:
        assert rel(gbj[k], rb[k]) < TOL


def _mock_route(th):
    """Same tree structure as MassiveSpectra: dict of 7 (B,) parameters in, tuple of 8 (B, L) spectra out; independent samples."""
    ells = jnp.arange(2, 12.0)
    base = (th["omega_b_h2"] * 40 + th["omega_c_h2"] * 5)[:, None] * jnp.sin(ells[None] * th["h"][:, None])
    mod = jnp.exp(th["lnA"])[:, None] * ells[None] ** (th["n_s"][:, None] - 1) + th["mnu"][:, None] * th["tau_reion"][:, None]
    return tuple(base * (i + 1) + mod * (0.3 * i) for i in range(8))


def _mock_x(b):
    key = jax.random.PRNGKey(3)
    names = ("omega_b_h2", "omega_c_h2", "h", "tau_reion", "mnu", "lnA", "n_s")
    centre = (0.0224, 0.12, 0.67, 0.054, 0.06, 3.04, 0.965)
    ks = jax.random.split(key, 7)
    return {n: c * (1 + 0.05 * jax.random.normal(k, (b,))) for n, c, k in zip(names, centre, ks)}


def test_batched_matches_vmap_and_reference():
    b = 5
    x = _mock_x(b)
    wb = grad_via_jacfwd(_mock_route, batched=True)
    y = _mock_route(x)
    assert all(bool(jnp.all(p == q)) for p, q in zip(wb(x), y))
    g = tuple(jax.random.normal(jax.random.PRNGKey(10 + i), (b, 10)) for i in range(8))
    got = jax.vjp(wb, x)[1](g)[0]
    # reference: per sample, J^T g from jacfwd of the single-sample function
    one = lambda xi: tuple(r[0] for r in _mock_route({k: v[None] for k, v in xi.items()}))
    for i in range(b):
        xi = {k: v[i] for k, v in x.items()}
        ref = jtg_reference(one, xi, tuple(gg[i] for gg in g))
        for k in x:
            assert rel(got[k][i], ref[k]) < TOL, (i, k)
    # the unbatched wrapper under vmap gives the same numbers
    wv = jax.vmap(grad_via_jacfwd(one))
    gv = jax.vjp(wv, x)[1](g)[0]
    for k in x:
        assert rel(got[k], gv[k]) < TOL, k
    # under jit
    gj = jax.jit(lambda x_, g_: jax.vjp(wb, x_)[1](g_)[0])(x, g)
    for k in x:
        assert rel(gj[k], got[k]) < TOL, k


def test_batched_loss_grad_equals_unwrapped_reverse():
    x = _mock_x(4)
    wb = grad_via_jacfwd(_mock_route, batched=True)
    loss = lambda f: lambda xx: sum(jnp.sum(l ** 2) for l in f(xx))
    g1 = jax.grad(loss(wb))(x)
    g2 = jax.grad(loss(_mock_route))(x)
    for k in x:
        assert rel(g1[k], g2[k]) < TOL, k


def test_own_jacobian_equals_default():
    """jac= in the flat layout gives the same gradient as the default; wrong shapes raise a clear error."""
    def jac(x):
        xv, unx = ravel_pytree(x)
        f = lambda v: ravel_pytree(analytic(unx(v)))[0]
        return analytic(x), jax.jacfwd(f)(xv)
    g = cot_like(analytic(X), 1)
    a = jax.vjp(grad_via_jacfwd(analytic, jac=jac), X)[1](g)[0]
    b_ = jax.vjp(grad_via_jacfwd(analytic), X)[1](g)[0]
    for k in X:
        assert rel(a[k], b_[k]) < TOL
    bad = grad_via_jacfwd(analytic, jac=lambda x: (analytic(x), jnp.zeros((3, 3))))
    with pytest.raises(ValueError, match="Jacobian has shape"):
        jax.vjp(bad, X)
    bad2 = grad_via_jacfwd(analytic, jac=lambda x: (analytic(x), jnp.zeros((5, 7))))
    with pytest.raises(ValueError, match="rows"):
        jax.vjp(bad2, X)


def test_own_jacobian_may_be_a_host_function():
    """A jac= that cannot be traced (it reads numpy values, as a GPU kernel driver does) works outside jit."""
    calls = []

    def jac(x):
        pv = np.asarray(x["p"], dtype=np.float64)                  # raises TracerArrayConversionError under jit / vmap
        calls.append(pv.copy())
        y = {"a": jnp.asarray(np.sin(pv) ** 2)}
        return y, jnp.asarray(np.diag(2 * np.sin(pv) * np.cos(pv)))

    w = grad_via_jacfwd(lambda x: {"a": jnp.sin(x["p"]) ** 2}, jac=jac)
    x = {"p": jnp.array([0.4, 0.9, 1.3])}
    g = jax.grad(lambda xx: jnp.sum(w(xx)["a"] * jnp.array([1.0, 2.0, 3.0])))(x)
    ref = np.array([1.0, 2.0, 3.0]) * 2 * np.sin(np.asarray(x["p"])) * np.cos(np.asarray(x["p"]))
    assert rel(g["p"], ref) < TOL
    assert len(calls) == 1                                          # one Jacobian evaluation per gradient


def test_refusals():
    w = grad_via_jacfwd(lambda x: {"a": jnp.sin(x["p"]) ** 2}, )
    x = {"p": jnp.array([0.4, 0.9])}
    # second-order derivatives (hessian): refused with a clear error
    with pytest.raises(NotImplementedError, match="not available in this release"):
        jax.grad(lambda xx: jax.grad(lambda x2: jnp.sum(w(x2)["a"]))(xx)["p"].sum())(x)
    with pytest.raises(NotImplementedError, match="not available in this release"):
        jax.hessian(lambda xx: jnp.sum(w(xx)["a"]))(x)
    # forward mode of the wrapper: JAX's own custom_vjp error (differentiate fn itself)
    with pytest.raises(TypeError, match="custom_vjp"):
        jax.jvp(w, (x,), (x,))
    # inconsistent batch axes
    with pytest.raises(ValueError, match="batch"):
        jax.vjp(grad_via_jacfwd(lambda x: x, batched=True), {"a": jnp.ones(3), "b": jnp.ones(4)})


def test_module_export_is_the_same_function():
    assert grad_via_jacfwd is grad_via_jacfwd_mod


def test_gravitax_background_ages():
    """One cheap real GRAVITAX call (the background, 0.4 s on the CPU): the wrapper's gradient = J^T g from jacfwd."""
    from gravitax.background import compute_background
    from gravitax.params import default_params

    def ages(x):
        p = {**default_params, **x}
        bkg = compute_background(p)
        return {"tau0": bkg["tau0"], "age": bkg["age_Gyr"], "tau_eq": bkg["tau_eq"]}

    x = {"omega_b_h2": jnp.asarray(0.02237), "omega_c_h2": jnp.asarray(0.1200), "h": jnp.asarray(0.6736)}
    w = grad_via_jacfwd(ages)
    y = ages(x)
    assert all(float(a) == float(b) for a, b in zip(jax.tree_util.tree_leaves(w(x)), jax.tree_util.tree_leaves(y)))
    g = {"tau0": jnp.asarray(1.3), "age": jnp.asarray(-0.7), "tau_eq": jnp.asarray(0.4)}
    got = jax.vjp(w, x)[1](g)[0]
    ref = jtg_reference(ages, x, g)
    for k in x:
        assert rel(got[k], ref[k]) < TOL, k
    # finite-difference sanity of the derivative itself (central, step 1e-5 relative): the gradient is not just self-consistent
    loss = lambda xx: sum(g[k] * v for k, v in ages(xx).items())
    for k in x:
        eps = 1e-5 * float(x[k])
        fd = (loss({**x, k: x[k] + eps}) - loss({**x, k: x[k] - eps})) / (2 * eps)
        assert abs(float(got[k]) - float(fd)) < 1e-5 * max(abs(float(fd)), 1e-12) + 1e-9, (k, float(got[k]), float(fd))
