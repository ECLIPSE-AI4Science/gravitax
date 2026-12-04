"""Unavailable options raise a clear error."""
import numpy as np
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from tests._params import PARAMS


@pytest.fixture(scope="module")
def bg_th():
    bg = compute_background(PARAMS)
    return bg, compute_thermodynamics(bg, PARAMS)


def test_curvature_raises(bg_th):
    from gravitax.assembly import compute_cls
    from gravitax.power_spectrum import compute_pk
    bg, th = bg_th
    p = dict(PARAMS, omk=0.01)
    with pytest.raises(NotImplementedError, match="not available in this release"):
        compute_cls(bg, th, p)
    with pytest.raises(NotImplementedError, match="not available in this release"):
        compute_pk(bg, th, p, nk=4)


def test_ppf_raises(bg_th):
    from gravitax.assembly import compute_cls
    from gravitax.params import CosmologicalParams
    bg, th = bg_th
    with pytest.raises(NotImplementedError, match="not available in this release"):
        compute_cls(bg, th, PARAMS, dark_energy_model="ppf")
    with pytest.raises(NotImplementedError, match="not available in this release"):
        CosmologicalParams(dark_energy_model="ppf").validate_de()


def test_log_a_time_variable_raises(bg_th):
    from gravitax.assembly import compute_cls
    bg, th = bg_th
    with pytest.raises(NotImplementedError, match="not available in this release"):
        compute_cls(bg, th, PARAMS, time_variable="lna")


def test_lean_bessel_raises(bg_th):
    from gravitax.assembly import compute_cls
    bg, th = bg_th
    with pytest.raises(ValueError, match="not available in this release"):
        compute_cls(bg, th, PARAMS, bessel_method="lean")


def test_hierarchy_config_refuses_ppf_and_curvature():
    from gravitax.perturbations import make_hierarchy_config
    with pytest.raises(NotImplementedError):
        make_hierarchy_config(de_dynamical=True, de_model="ppf")
    with pytest.raises(NotImplementedError):
        make_hierarchy_config(curved=True)


def test_k_nodes_research_purposes_removed(bg_th):
    from gravitax.grids import place_k_nodes
    bg, th = bg_th
    for mode in ("cl_hybrid", "cl_envelope_nyquist", "cl_envelope_plus_nyquist"):
        with pytest.raises(ValueError):
            place_k_nodes(purpose=mode, n_nodes=50, bg=bg, thermo=th, params=PARAMS)
    assert len(place_k_nodes(purpose="acoustic", n_nodes=50, bg=bg, thermo=th, params=PARAMS)) == 50


def test_chunked_vmap_matches_plain_vmap():
    import jax
    import jax.numpy as jnp
    from gravitax.assembly import _chunked_vmap
    f = lambda i: (jnp.sin(i * 1.0) * jnp.arange(3.0), i * 2.0)
    for n, c in [(10, 4), (10, 10), (10, 16), (7, 3), (1, 4)]:
        got = _chunked_vmap(f, n, c)
        ref = jax.vmap(f)(jnp.arange(n))
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
            np.testing.assert_array_equal(np.asarray(g), np.asarray(r))


def test_ell_loop_scan_matches_map():
    import jax.numpy as jnp
    from gravitax.assembly import _apply_over_ells
    g = lambda il: (jnp.cos(il * 1.3) * jnp.ones(4), il + 0.5)
    ref = _apply_over_ells(g, 7, "map")
    got = _apply_over_ells(g, 7, "scan")
    np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(ref[0]))
    np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(ref[1]))
