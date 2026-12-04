"""Opt-in uniform-tau resample of the per-step bg/thermo splines.

The resampled UniformCubicSplines (sp_a, sp_opacity, sp_cs2) must match the originals across the
tau range, especially through recombination. compute_cls(uniform_interp=True) matches the
searchsorted baseline C_l.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.perturbations import tabulate_perturbation_inputs
from gravitax.spline import LogTauUniformSpline
from tests._params import PARAMS


@pytest.fixture(scope="module")
def bg_thermo():
    bg = compute_background(PARAMS)
    # the resample baseline is the adaptive floor
    thermo = compute_thermodynamics(bg, PARAMS, recomb_precision='reference')
    return bg, thermo


def test_uniform_resample_matches_searchsorted_grid(bg_thermo):
    bg, thermo = bg_thermo
    base = tabulate_perturbation_inputs(bg, thermo)
    uni = tabulate_perturbation_inputs(bg, thermo, uniform_interp=True, n_uniform=16000)
    assert isinstance(uni['sp_opacity'], LogTauUniformSpline)
    tau0 = float(base['tau0'])
    tq = jnp.linspace(1.0, tau0 - 1.0, 8000)        # spans recombination + late times
    # a and opacity are clean strictly-positive power-laws -> full-range parity (near-exact in log-log).
    for key in ('sp_a', 'sp_opacity'):
        a = np.asarray(base[key].evaluate(tq))
        b = np.asarray(uni[key].evaluate(tq))
        rel = np.nanmax(np.abs(a - b) / (np.abs(a) + 1e-30))
        assert rel < 5e-3, f"{key} max rel diff {rel:.2e} (raise n_uniform if under-resolved)"
    # cs2: require parity only where it is dynamically meaningful (baryon-pressure era, |cs2|>1e-12).
    # Elsewhere the resample is checked to stay bounded.
    cs2_b = np.asarray(base['sp_cs2'].evaluate(tq))
    cs2_u = np.asarray(uni['sp_cs2'].evaluate(tq))
    meaningful = np.abs(cs2_b) > 1e-12
    rel_cs2 = np.nanmax(np.abs(cs2_b - cs2_u)[meaningful] / (np.abs(cs2_b[meaningful]) + 1e-30))
    assert rel_cs2 < 5e-3, f"cs2 max rel diff (meaningful region) {rel_cs2:.2e}"
    assert np.nanmax(np.abs(cs2_u)) < 1e-6, f"cs2 resample unbounded: max {np.nanmax(np.abs(cs2_u)):.2e}"
    # The early-tau region must be sane + positive.
    tq_early = jnp.linspace(0.5, 5.0, 400)
    for key in ('sp_a', 'sp_opacity', 'sp_cs2'):
        b = np.asarray(uni[key].evaluate(tq_early))
        assert np.all(b > 0), f"{key} non-positive at early tau"


def test_compute_cls_uniform_interp_matches_baseline(bg_thermo):
    """compute_cls(uniform_interp=True) threads the flag and matches the searchsorted baseline C_l (reduced config)."""
    from gravitax.assembly import compute_cls
    bg, thermo = bg_thermo
    cfg = dict(solver='kvaerno5', lmax=12, bessel_method='table',
               parallel_mode='chunked', chunk_size=64, N_k_ode=64,
               max_steps=16384, rhs_concat=True, source_cache_dir=None)
    P = dict(PARAMS, ell_max=100)    # small ell_max keeps the uniform Bessel tables small
    base = compute_cls(bg, thermo, P, **cfg)
    uni = compute_cls(bg, thermo, P, uniform_interp=True, **cfg)
    bt = np.asarray(base['Dl_TT'])
    ut = np.asarray(uni['Dl_TT'])
    assert np.all(np.isfinite(ut)), "uniform-interp Dl_TT is invalid"
    rel = np.abs(ut - bt) / (np.abs(bt) + 1e-30)
    assert np.nanmax(rel) < 0.01, f"TT max rel diff (uniform vs searchsorted) {np.nanmax(rel):.3e}"


def test_compute_cls_threads_uniform_interp(monkeypatch, bg_thermo):
    """compute_cls passes uniform_interp to tabulate_perturbation_inputs (the setup is spied and stopped after the grid build)."""
    import gravitax.assembly as A
    bg, thermo = bg_thermo
    seen = {}

    def spy(bg_, thermo_, **kw):
        seen['uniform_interp'] = kw.get('uniform_interp', False)
        raise RuntimeError("bail-after-grid")  # stop before the solve

    monkeypatch.setattr(A, 'tabulate_perturbation_inputs', spy)
    with pytest.raises(RuntimeError, match="bail-after-grid"):
        A.compute_cls(bg, thermo, PARAMS, uniform_interp=True,
                      solver='kvaerno5', source_cache_dir=None)
    assert seen.get('uniform_interp') is True, \
        "compute_cls did not pass uniform_interp to tabulate_perturbation_inputs"
