"""k_interp='cheb_panels': composite Chebyshev k-nodes and their panel-by-panel barycentric interpolation."""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.assembly import (CHEB_PANELS_DEFAULT, _cheb_panel_n, _cheb_panel_nodes,
                                _panel_barycentric_interp1d, _k_interp_col, _barycentric_interp1d,
                                _cheb_k_nodes)


def test_nodes_count_order_edges():
    k = _cheb_panel_nodes()
    edges, ns = CHEB_PANELS_DEFAULT
    assert k.shape == (_cheb_panel_n(),) == (sum(ns) - len(ns) + 1,)
    assert np.all(np.diff(k) > 0)
    for e in edges:
        assert np.min(np.abs(np.log(k) - np.log(e))) < 1e-12


def test_exact_at_nodes_and_per_panel_polynomials():
    k = _cheb_panel_nodes(); xn = jnp.log(jnp.asarray(k))
    edges, ns = CHEB_PANELS_DEFAULT
    xq = jnp.log(jnp.geomspace(edges[0], edges[-1], 3001))
    f = jnp.sin(3.0 * xn) + 0.1 * xn ** 2
    assert np.allclose(_panel_barycentric_interp1d(xn, xn, f), f, atol=1e-13, rtol=0)
    # a cubic in ln k is reproduced exactly on every panel (each panel has >= 4 nodes)
    g = lambda x: 0.3 * x ** 3 - x + 2.0
    err = np.max(np.abs(np.asarray(_panel_barycentric_interp1d(xq, xn, g(xn))) - np.asarray(g(xq))))
    assert err < 1e-8 * float(np.max(np.abs(np.asarray(g(xq)))))
    # 2-D columns behave like the 1-D call column by column
    F = jnp.stack([f, 2.0 * f], axis=1)
    out = _panel_barycentric_interp1d(xq, xn, F)
    assert np.allclose(out[:, 1], 2.0 * _panel_barycentric_interp1d(xq, xn, f), atol=1e-12)


def test_dispatch_unchanged_for_cheb():
    k = _cheb_k_nodes(160); xn = jnp.log(jnp.asarray(k)); xq = jnp.log(jnp.geomspace(1e-5, 0.5, 777))
    f = jnp.cos(xn)
    assert np.array_equal(np.asarray(_k_interp_col('cheb', xq, xn, f)),
                          np.asarray(_barycentric_interp1d(xq, xn, f)))
