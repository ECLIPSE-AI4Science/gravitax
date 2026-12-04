"""The GPU route passes the multipoles ells as a jax.jit ARGUMENT, so they are traced, in
compute_lensed_cls_batch_chunked inside jax.jit and in the batched lensing derivative (lensing_jvp.lens_jvp_batched).
The lensing must not need concrete ells (np.asarray(ells)).
Every batched entry point must accept traced ells and give the same result as concrete ells (gather and scatter
only: no arithmetic depends on how the indices arrive). The Pallas kernel runs in interpret mode on the CPU."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.lensing import (compute_lensed_cls, compute_lensed_cls_batch, compute_lensed_cls_batch_chunked,  # noqa: E402
                               compute_lensed_cls_batch_fused, lensing_tables)
from gravitax.lensing_jvp import lens_jvp_batched  # noqa: E402
from gravitax.lensing_pallas import stack_tables  # noqa: E402
from tests.test_lensing_batch import toy_spectra  # noqa: E402

LMAX, B = 800, 3
PAL = dict(pallas=True, TB=256, BB=4, num_warps=4, interpret=True)


@pytest.fixture(scope="module")
def setup():
    tabs = lensing_tables(LMAX)
    tabs = dict(tabs, _stack=stack_tables(tabs))
    sp = [toy_spectra(LMAX, 1.0 + 0.04 * i, 1.0 - 0.05 * i) for i in range(B)]
    ells = np.asarray(sp[0][0])
    X = [jnp.stack([jnp.asarray(s[j]) for s in sp]) for j in (1, 2, 3, 4)]     # tt, ee, te, pp, each (B, n)
    return tabs, ells, X


def _same(a, b):
    a, b = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape and np.all(np.isfinite(x))
        if jax.default_backend() == "cpu":   # agreement to round-off
            assert np.allclose(x, y, rtol=1e-12, atol=0)
        else:
            assert np.array_equal(x, y)


ROUTES = {
    "batch": lambda e, X, t: compute_lensed_cls_batch(e, *X, t, lmax=LMAX),
    "fused": lambda e, X, t: compute_lensed_cls_batch_fused(e, *X, t, lmax=LMAX),
    "fused_pallas": lambda e, X, t: compute_lensed_cls_batch_fused(e, *X, t, lmax=LMAX, l_unroll=PAL),
    "chunked": lambda e, X, t: compute_lensed_cls_batch_chunked(e, *X, t, LMAX, 2),
    "chunked_fused_pallas": lambda e, X, t: compute_lensed_cls_batch_chunked(e, *X, t, LMAX, 2, fused=True, l_unroll=PAL),
}


@pytest.mark.parametrize("route", list(ROUTES))
def test_traced_ells_equal_concrete(setup, route):
    tabs, ells, X = setup
    f = ROUTES[route]
    concrete = jax.jit(lambda X, t: f(ells, X, t))(X, tabs)                  # ells closed over (concrete)
    traced = jax.jit(lambda X, e, t: f(e, X, t))(X, jnp.asarray(ells), tabs)  # ells as a jit argument (the GPU route's form)
    _same(concrete, traced)


def test_batched_lensing_call_form(setup):
    """The exact call form of the batched GPU lensing (with Pallas), ells_all and the tables as arguments."""
    tabs, ells, X = setup
    f = jax.jit(lambda tt, ee, te, pp, ells_all, tb: compute_lensed_cls_batch_chunked(
        ells_all, tt, ee, te, pp, tb, LMAX, 2, fused=True, l_unroll=PAL))
    ref = compute_lensed_cls_batch_chunked(ells, *X, tabs, LMAX, 2, fused=True, l_unroll=PAL)
    _same(ref, f(*X, jnp.asarray(ells), tabs))


def test_batched_lensing_jvp_form(setup):
    """The batched lensing jvp with ells as a jit argument, against the same call with ells closed over."""
    tabs, ells, X = setup
    U = jnp.stack(X, axis=1)                                                  # (B, 4, n)
    Ud = jnp.asarray(np.random.default_rng(3).standard_normal(U.shape)) * U
    opts = dict(TB=256, BB=4, num_warps=4, interpret=True)
    concrete = jax.jit(lambda u, ud: lens_jvp_batched(u, ud, ells, tabs, LMAX, 2, opts))(U, Ud)
    traced = jax.jit(lambda u, ud, e: lens_jvp_batched(u, ud, e, tabs, LMAX, 2, opts))(U, Ud, jnp.asarray(ells))
    _same(concrete, traced)


def test_single_route_traced_ells(setup):
    tabs, ells, X = setup
    one = [x[0] for x in X]
    concrete = jax.jit(lambda *a: compute_lensed_cls(ells, *a, lmax=LMAX, tables=tabs))(*one)
    traced = jax.jit(lambda e, *a: compute_lensed_cls(e, *a, lmax=LMAX, tables=tabs))(jnp.asarray(ells), *one)
    _same(concrete, traced)


def test_traced_ells_need_lmax(setup):
    tabs, ells, X = setup
    with pytest.raises(ValueError, match="lmax must be given"):
        jax.jit(lambda e: compute_lensed_cls_batch(e, *X, tabs))(jnp.asarray(ells))