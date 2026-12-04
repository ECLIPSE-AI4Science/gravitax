"""Tests for the multipole sampling (gravitax/grids.build_ells_compute)."""
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax.grids import build_ells_compute

def _inline_ours(ell_max):
    """The explicit construction of the default knot set."""
    ells = np.unique(np.concatenate([
        np.arange(2, 100, 1),
        np.arange(100, 500, 2),
        np.arange(500, 1000, 4),
        np.arange(1000, ell_max + 1, 4),
        np.array([ell_max]),
    ]))
    return ells[ells <= ell_max]


@pytest.mark.parametrize("em", [700, 1500, 2000, 2500])
def test_ours_byte_identical_to_inline(em):
    assert np.array_equal(build_ells_compute(em, "ours"), _inline_ours(em))


def test_default_scheme_is_ours():
    assert np.array_equal(build_ells_compute(2500), build_ells_compute(2500, "ours"))


def _sparse_axis(ell_max):
    """A sparse explicit knot set: every l below 31, step 5 to 100, 20 to 500, 40 above."""
    return np.unique(np.concatenate([np.arange(2, 31), np.arange(35, 100, 5), np.arange(100, 500, 20),
                                     np.arange(500, ell_max, 40), [ell_max]])).astype(np.int64)


def test_bad_scheme_raises():
    with pytest.raises(ValueError):
        build_ells_compute(2500, "turbo")


def test_compute_cls_ell_sampling_default_is_mid():
    """Bare compute_cls() defaults to the dense 'mid' knots. The 799-knot set stays the precision='reference' path."""
    from gravitax.assembly import compute_cls
    from gravitax.presets import _REFERENCE, _DEFAULT
    sig = inspect.signature(compute_cls)
    assert "ell_sampling" in sig.parameters
    assert sig.parameters["ell_sampling"].default == "mid"
    assert _DEFAULT["ell_sampling"] == "mid"
    assert _REFERENCE["ell_sampling"] == "ours"  # reference keeps 799-knot 'ours'


@pytest.mark.parametrize("scheme, ell_max, expected", [
    ("sparse", 2500, "cubic2"), ("sparse", 4530, "cubic2"), ("sparse", 5000, "cubic2"), ("sparse", 6000, "cubic2"),
    ("mid", 400, "cubic2"), ("mid", 2500, "cubic"), ("mid", 6000, "cubic"), ("ours", 2500, "cubic"),
])
def test_knot_spline_rule(monkeypatch, scheme, ell_max, expected):
    """The C1 'cubic' spline is used only for >= 150 knots at <= 10 output multipoles per knot;
    sparser knot sets use 'cubic2'."""
    import gravitax.assembly as A
    seen = {}
    real = A.interpax.interp1d
    def spy(xq, xk, cl, method):
        seen["method"] = method
        return real(xq, xk, cl, method=method)
    monkeypatch.setattr(A.interpax, "interp1d", spy)
    ek = jnp.asarray((_sparse_axis(ell_max) if scheme == 'sparse' else build_ells_compute(ell_max, scheme)).astype(np.float64))
    ea = jnp.arange(2, ell_max + 1, dtype=jnp.float64)
    A._interp_cl_to_all_ell(ea, ek, jnp.ones_like(ek))
    assert seen["method"] == expected


def test_high_preset_pins_ell_sampling_ours():
    from gravitax.presets import _HIGH
    assert _HIGH["ell_sampling"] == "ours"


def test_ell_sampling_threaded_not_dropped(monkeypatch):
    """Activation spy: compute_cls must pass ell_sampling to build_ells_compute.

    build_ells_compute is called before the ODE solve,
    so raising inside the spy keeps this test cheap (no perturbation solve)."""
    import gravitax.assembly as A
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from tests._params import PARAMS

    seen = {}

    class _Stop(Exception):
        pass

    def spy(ell_max, scheme="ours"):
        seen["scheme"] = scheme
        raise _Stop

    monkeypatch.setattr(A, "build_ells_compute", spy)
    bg = compute_background(PARAMS)
    thermo = compute_thermodynamics(bg, PARAMS)
    with pytest.raises(_Stop):
        A.compute_cls(bg, thermo, PARAMS, ell_sampling="mid2", N_k_ode=8, N_tau=16)
    assert seen["scheme"] == "mid2"


def test_sparse_sampling_jacfwd_finite():
    """A sparse knot set must support autodiff through the LOS kernel (smooth stand-in for the Bessel evaluator)."""
    from gravitax.assembly import _los_transfer_vmap_scan

    ells = jnp.asarray(_sparse_axis(900).astype(np.float64))
    n_k, n_tau = 20, 31
    rng = np.random.default_rng(2)
    k_fine = jnp.asarray(np.linspace(1e-4, 0.4, n_k))
    tau = jnp.asarray(np.linspace(1.0, 14000.0, n_tau))
    tau0 = jnp.asarray(14000.0)
    mk = lambda: jnp.asarray(rng.standard_normal((n_k, n_tau)))
    s1, s2, sE, sl = mk(), mk(), mk(), mk()
    be = lambda x, il: (jnp.sin(x) / (1.0 + x), jnp.cos(x) / (1.0 + x))

    def f(s0):
        T, E, P = _los_transfer_vmap_scan(s0, s1, s2, sE, sl, k_fine, tau, tau0, ells, be)
        return jnp.sum(T) + jnp.sum(E) + jnp.sum(P)

    g = jax.jacfwd(f)(mk())
    assert np.all(np.isfinite(np.asarray(g))), "unexpected derivative through the sparse-sampled LOS"