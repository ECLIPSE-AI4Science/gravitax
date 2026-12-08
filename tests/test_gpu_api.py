"""gravitax.gpu_api without a GPU: the named settings, the environment of a named setting, the input checks and the
one-setting-per-process rule. The GPU call itself: test_gpu_api_runs_on_gpu below (skipped without a CUDA card and gradsolve)."""
import filecmp
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gravitax import gpu_api as G

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(G.__file__).resolve().parent / "data" / "gpu_settings"


def test_named_settings_available():
    assert G.available_settings() == ("default", "balanced", "analysis", "accurate_cmb")     # what gpu_spectra runs
    files = G._setting_files()
    for n in ("default", "balanced", "analysis", "default_derivatives", "default_pk_derivatives", "accurate_cmb"):
        assert n in files


@pytest.mark.parametrize("name", [s for s in G._setting_files() if s not in ("default", "balanced", "analysis", "accurate_cmb")])
def test_spectra_refuse_settings_they_do_not_run(name):
    """gpu_spectra runs at its four settings; every other settings name raises before anything is applied."""
    with pytest.raises(ValueError, match="not available in this release"):
        G.GPUSpectra(name)
    with pytest.raises(ValueError, match="not available in this release"):
        G.gpu_spectra({k: [v] for k, v in G.CENTRE.items()}, setting=name)
    assert G._ACTIVE["setting"] is None


def test_apply_setting_clears_user_route_variables():
    """Variables with the route's prefixes (PRE_ included) that were set before the first setting do not reach the route."""
    code = ("import os, gravitax.gpu_api as G; G.apply_setting('default')\n"
            "print(os.environ.get('PRE_REC_SOLVE'), os.environ.get('E2E_CHUNK'), os.environ.get('E2E_ENGINE_DIR'))\n")
    env = dict(os.environ, PRE_REC_SOLVE="x", E2E_CHUNK="7", E2E_ENGINE_DIR="/kept", JAX_PLATFORMS="cpu")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-3:] == ["None", "None", "/kept"]


def test_analysis_is_preset_env_alone():
    env = G.setting_environment("analysis")
    assert env["E2E_ELL_SAMPLING"] == "seg_6_12_20_h30s3" and "GX_TOL_FACTOR" not in env


def test_unknown_setting_refused():
    with pytest.raises(ValueError):
        G.setting_environment("no_such_setting")
    with pytest.raises(ValueError):
        G.setting_environment("../etc")


def test_theta_forms_agree():
    d = {k: [G.CENTRE[k], G.CENTRE[k] * 1.001] for k in G.SAMPLED}
    a = G._theta(d)
    b = G._theta([{k: v[i] for k, v in d.items()} for i in range(2)])
    c = G._theta(np.array([[d[k][i] for k in G.SAMPLED] for i in range(2)]))
    for k in G.SAMPLED:
        assert np.array_equal(a[k], b[k]) and np.array_equal(a[k], c[k])
    with pytest.raises(ValueError):
        G._theta(np.zeros((2, 5)))
    with pytest.raises(ValueError):
        G._theta({**d, "h": [0.67]})


def test_outside_box():
    d = {k: np.array([G.CENTRE[k]] * 3) for k in G.SAMPLED}
    assert G.outside_box(d) == 0
    d["h"] = np.array([0.6736, 0.6736 + 2.1 * 0.0054, 0.6736 - 1.9 * 0.0054])
    assert G.outside_box(d) == 1


def test_one_setting_per_process():
    code = ("import gravitax.gpu_api as G; G.apply_setting('default'); G.apply_setting('default')\n"
            "try:\n    G.apply_setting('balanced')\nexcept RuntimeError as e:\n    print('ERROR')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert "ERROR" in r.stdout, r.stderr[-2000:]


def _write_engine(tmp_path, text):
    d = tmp_path / "eng" / "gradsolve" / "cuda"
    d.mkdir(parents=True)
    (d / "_rodas5p_codegen.py").write_text(text)
    return tmp_path / "eng"


def test_engine_has_float32_reads_the_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("E2E_ENGINE_DIR", str(_write_engine(tmp_path, 'raise NotImplementedError("float64 only")')))
    assert G.engine_has_float32() is False
    monkeypatch.setenv("E2E_ENGINE_DIR", str(_write_engine(tmp_path / "b", "precision = 'float32'")))
    assert G.engine_has_float32() is True


def test_default_uses_balanced_without_float32():
    assert G.setting_environment("default").get("E2E_KERNEL_PRECISION") == "float32"
    with pytest.warns(RuntimeWarning, match="gradsolve>=0.5.0"):
        assert G.resolve_setting("default", has_float32=False) == "balanced"


def test_default_kept_with_float32(recwarn):
    assert G.resolve_setting("default", has_float32=True) == "default"
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_float64_settings_never_fall_back(recwarn):
    assert G.resolve_setting("balanced", has_float32=False) == "balanced"
    assert G.resolve_setting("analysis", has_float32=False) == "analysis"
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_other_float32_setting_raises_without_float32(monkeypatch):
    monkeypatch.setattr(G, "setting_environment", lambda name: {"E2E_KERNEL_PRECISION": "float32"})
    with pytest.raises(RuntimeError, match="gradsolve>=0.5.0"):
        G.resolve_setting("another_float32_setting", has_float32=False)


def test_apply_setting_rereads_import_time_variables(monkeypatch):
    """The variables gravitax reads at import (E2E_TAB_TAU_END, E2E_OPAC_HE2, GX_BG_QUAD_PANELS) follow the setting's environment."""
    from gravitax import perturbations as P, background as BG
    monkeypatch.setattr(P, "_TAB_TAU_END", 123.0)
    monkeypatch.setattr(P, "_OPAC_HE2", False)
    monkeypatch.setattr(BG, "_QUAD_PANELS", False)
    G._reread_import_time({"E2E_TAB_TAU_END": "20000"})
    assert P._TAB_TAU_END == 20000.0 and P._OPAC_HE2 is True and BG._QUAD_PANELS is True
    G._reread_import_time({"E2E_OPAC_HE2": "0", "GX_BG_QUAD_PANELS": "0"})
    assert P._TAB_TAU_END is None and P._OPAC_HE2 is False and BG._QUAD_PANELS is False


def test_no_gpu_engine_raises_for_every_setting(monkeypatch):
    """Checks the error raised when gradsolve or its CUDA module is absent."""
    monkeypatch.setattr(G, "engine_has_float32", lambda: None)
    for name in ("default", "balanced", "analysis"):
        with pytest.raises(RuntimeError, match="no GPU engine found"):
            G.resolve_setting(name)


ARRAYS = ("tt", "ee", "te", "bb", "pp", "tt_unlensed", "ee_unlensed", "te_unlensed")


def _fake_spec(compute):
    spec = object.__new__(G.GPUSpectra)
    spec.setting, spec._f64_on, spec.ell, spec.donor = "default", True, np.arange(2, 6), dict(G.CENTRE)
    spec._compute = compute
    return spec


def _arrays(m, n, value, nan_rows=(), failed_rows=()):
    o = {k: np.full((m, n), value) for k in ARRAYS}
    for r in nan_rows:
        for k in ARRAYS:
            o[k][r] = np.nan
    o["status_lanes"] = np.zeros((m, 5), dtype=int)
    for r in failed_rows:
        o["status_lanes"][r, 3] = 1
    for v in o.values():                 # as np.asarray of device arrays: read-only
        v.setflags(write=False)
    return o


def _gpu_ready():
    try:
        import jax
        import gradsolve  # noqa: F401
        return any(d.platform == "gpu" for d in jax.devices())
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _gpu_ready(), reason="needs a CUDA card and gradsolve")
def test_gpu_api_runs_on_gpu():
    code = ("import numpy as np, gravitax as g\n"
            "d = {k: [v, v] for k, v in g.gpu_api.CENTRE.items()}\n"
            "o = g.gpu_spectra(d)\n"
            "assert o['tt'].shape == o['pp'].shape == (2, o['ell'].size) and o['ell'][0] == 2\n"
            "assert np.all(np.isfinite(o['tt'])) and not np.any(o['status'])\n"
            "assert np.array_equal(o['tt'][0], o['tt'][1])\n"
            "print('OK', o['tt'][0, 218])\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3600)
    assert "OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]