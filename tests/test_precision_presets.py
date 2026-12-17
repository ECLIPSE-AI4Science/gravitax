"""Tests for the precision presets (gravitax/presets.py).

`test_default_matches_compute_cls_defaults` compares the 'default' preset (the default configuration) with the
compute_cls signature. `test_reference_restores_floor` checks the rodas5 reference configuration.
"""
import inspect

import pytest

from gravitax.presets import (
    resolve_precision, PRECISION_PRESETS, PRESET_KEYS,
    _DEFAULT, _KVAERNO5_PER_K, _REFERENCE, _HIGH, _KVAERNO5, DEFAULT_PER_K_TOL, DEFAULT_PER_K_TOL_RODAS5P, REFERENCE_PER_K_TOL,
)


def test_resolve_default_is_default_preset():
    assert resolve_precision("default", {}) == _DEFAULT
    assert resolve_precision("default") == _DEFAULT
    assert resolve_precision("kvaerno5_per_k") == _KVAERNO5_PER_K


def test_default_is_rodas5p_with_its_per_k_schedule():
    """The default runs Rodas5P with its per-k schedule on the Chebyshev k nodes of 'kvaerno5_per_k' (the default of
    1.0.0), with the alias-free fine-k rule (3000 nodes) and 2800 time nodes."""
    d = resolve_precision("default")
    assert d["solver"] == "rodas5p"
    assert d["per_k_tol"] is DEFAULT_PER_K_TOL_RODAS5P
    assert d["ell_sampling"] == "mid"              # dense knots
    assert d["parallel_mode"] == "chunked"
    assert d["lmax"] == 12 and d["N_k_fine"] == 3000 and d["N_tau"] == 2800 and d["k_fine_mode"] == "trapu"
    k = resolve_precision("kvaerno5_per_k")
    assert k["solver"] == "kvaerno5" and k["per_k_tol"] is DEFAULT_PER_K_TOL
    rest = lambda c: {key: v for key, v in c.items()  # noqa: E731
                      if key not in ("solver", "per_k_tol", "k_fine_mode", "N_k_fine", "N_tau")}
    assert k["k_fine_mode"] == "envelope" and k["N_k_fine"] == 4000 and k["N_tau"] == 1400
    assert rest(d) == rest(k)


def test_per_k_tol_default_resolves_per_solver():
    from gravitax.assembly import _resolve_per_k_tol as r
    assert r(DEFAULT_PER_K_TOL_RODAS5P, "rodas5p") is DEFAULT_PER_K_TOL_RODAS5P
    assert r(DEFAULT_PER_K_TOL_RODAS5P, "kvaerno5") is DEFAULT_PER_K_TOL     # the 1.0.0 default
    assert r(DEFAULT_PER_K_TOL_RODAS5P, "ap_imex") is None
    assert r(DEFAULT_PER_K_TOL, "rodas5p") is None and r(DEFAULT_PER_K_TOL, "kvaerno5") is DEFAULT_PER_K_TOL
    own = dict(DEFAULT_PER_K_TOL_RODAS5P)
    assert r(own, "rodas5p") is own and r(None, "rodas5p") is None
    with pytest.raises(ValueError):
        r(own, "ap_imex")


def test_resolve_reference_and_high_alias():
    """'high' is an alias of 'reference'."""
    assert resolve_precision("reference") == _REFERENCE
    assert resolve_precision("high") == _REFERENCE


def test_reference_restores_floor():
    """precision='reference' sets the reference knobs on the Rosenbrock solver (Rodas5P), regardless of the signature defaults."""
    r = resolve_precision("reference")
    assert r["solver"] == "rodas5p"
    assert r["per_k_tol"] is REFERENCE_PER_K_TOL
    assert r["ell_sampling"] == "ours" and r["bessel_method"] == "table"
    assert r["N_k_fine"] == 6000 and r["N_tau"] == 2800 and r["lmax"] is None
    assert r["ode_on_fine_grid"] is False and r["N_k_ode"] == 400 and r["k_interp"] == "cheb"
    assert r["k_fine_mode"] == "trapu"
    assert r["parallel_mode"] == "chunked" and r["ell_loop"] == "auto"
    assert r["rsa_threshold"] == 160.0 and r["ufa_threshold"] == 240.0


def test_resolve_kvaerno5_has_speed_knobs():
    k = resolve_precision("kvaerno5")
    assert k["ode_on_fine_grid"] is False   # the setting that matters most
    assert k["lmax"] == 12
    assert k["rtol"] == 1e-5 and k["atol"] == 1e-8


def test_override_wins_and_none_ignored():
    k = resolve_precision("kvaerno5", {"lmax": 15, "N_tau": None})
    assert k["lmax"] == 15        # explicit override wins
    assert k["N_tau"] == _KVAERNO5["N_tau"]  # None override is ignored (keeps preset)


def test_bad_precision_raises():
    with pytest.raises(ValueError):
        resolve_precision("turbo")


def test_coerce_parallel_mode_for_solver():
    """Parallel-mode handling of compute_cls for each solver."""
    from gravitax.assembly import _coerce_parallel_mode_for_solver as coerce
    # rodas5p keeps the requested mode
    for pm in ("batched", "vmap", "chunked", "sequential", "auto"):
        assert coerce(pm, "rodas5p") == pm
    # ap_imex with a batched/vmap mode
    for pm in ("batched", "vmap"):
        with pytest.warns(UserWarning, match="using parallel_mode='chunked'"):
            assert coerce(pm, "ap_imex") == "chunked"
    # ap_imex with an already-honouring mode is left alone (no warning)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert coerce("chunked", "ap_imex") == "chunked"
        assert coerce("sequential", "ap_imex") == "sequential"


def test_resolve_kvaerno5_preset():
    """The 'kvaerno5' preset = the kvaerno5 solver at one uniform tolerance (no per-k tol)."""
    k = resolve_precision("kvaerno5")
    assert k["solver"] == "kvaerno5"
    assert k["ell_sampling"] == "mid"        # 400 knots
    assert k["rtol"] == 1e-5 and k["atol"] == 1e-8   # floor (adaptive) tolerances
    assert k["N_k_fine"] == 4000 and k["N_tau"] == 2800 and k["lmax"] == 12 and k["k_fine_mode"] == "trapu"
    assert k["rsa_threshold"] >= 1e9 and k["ufa_threshold"] >= 1e9   # blends OFF (concat needs it)
    assert k["rhs_concat"] is True           # kvaerno5 fast concat RHS


def test_kvaerno5_pins_chunked_parallel_mode():
    """The 'kvaerno5' preset carries parallel_mode='chunked'."""
    k = resolve_precision("kvaerno5")
    assert k["solver"] == "kvaerno5"
    assert k["parallel_mode"] == "chunked", (
        "kvaerno5 preset must pin parallel_mode='chunked'")
    # _HIGH (floor knobs) must NOT carry dispatch keys
    for extra in ("parallel_mode", "solver", "ell_loop"):
        assert extra not in _HIGH


def test_default_matches_compute_cls_defaults():
    """The 'default' preset equals the compute_cls defaults, including solver / per_k_tol / parallel_mode / ell_loop."""
    from gravitax.assembly import compute_cls
    sig = inspect.signature(compute_cls)
    for key in PRESET_KEYS:
        assert key in sig.parameters, f"preset key {key!r} not a compute_cls kwarg"
        assert sig.parameters[key].default == _DEFAULT[key], (
            f"{key}: compute_cls default={sig.parameters[key].default!r} "
            f"but _DEFAULT={_DEFAULT[key]!r} — preset drifted from the real default")
    # the per_k_tol default must be the SAME object as the sentinel (identity check)
    assert sig.parameters["per_k_tol"].default is DEFAULT_PER_K_TOL_RODAS5P
