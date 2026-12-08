"""gravitax.gpu_api_grad (gravitax.gpu_derivatives) without a GPU: the input conversion, the output assembly, the
one-route-per-process rules, the module variables 'import gravitax' reads before the setting, and (opt-in,
GRAVITAX_GPU_API_GRAD_SMOKE=1) a CPU smoke run of the whole route."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from gravitax import gpu_api as API  # noqa: E402
from gravitax import gpu_api_grad as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# the variables the route reads
PREFIXES = ("E2E_", "GX_", "MNU_", "PK_", "CMB_", "PRESET_", "HIGHL_", "XLA_", "TF_")
EXTRA = ("PRE_REC", "JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES", "GRADSOLVE_CPU_THREADS", "OMP_NUM_THREADS")
SKIP = ("E2E_LABEL", "GX_GRAD_KERNEL_DEVICE")


def _sub(code, env=None):
    """Run code in a fresh interpreter (the route changes os.environ and module state); returns its last stdout line, JSON."""
    e = {k: v for k, v in os.environ.items() if not (k.startswith(PREFIXES) or k in ("PRE_REC", "GRADSOLVE_DIR"))}
    e.update(env or {})
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=e, capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _same(a, b):
    """Equal strings, or two existing files with the same bytes (the package copies of the settings, grids, profiles)."""
    if a == b:
        return True
    return bool(a) and bool(b) and os.path.isfile(a) and os.path.isfile(b) and _sha(a) == _sha(b)


def test_route_environment_respects_the_callers_threads_and_engine():
    env = G.route_environment("default_derivatives", "gpu", base={"GRADSOLVE_CPU_THREADS": "7", "OMP_NUM_THREADS": "2",
                                                                    "GRADSOLVE_DIR": "/x/gradsolve"})
    assert env["GRADSOLVE_CPU_THREADS"] == "7" and env["OMP_NUM_THREADS"] == "2" and env["E2E_ENGINE_DIR"] == "/x/gradsolve"
    assert "JAX_PLATFORMS" not in env and env["E2E_KERNEL_DEVICE"] == "gpu"
    env = G.route_environment("default_derivatives", "cpu", base={})
    assert env["GRADSOLVE_CPU_THREADS"] == str(G.usable_cores()) and env["OMP_NUM_THREADS"] == "1"
    assert env["JAX_PLATFORMS"] == "cpu" and env["CUDA_VISIBLE_DEVICES"] == "" and "E2E_ENGINE_DIR" not in env
    with pytest.raises(ValueError):
        G.route_environment("default", "gpu", base={})       # a forward setting
    with pytest.raises(ValueError):
        G.route_environment("default_derivatives", "tpu", base={})


def test_to_theta():
    """gpu_spectra's input (gpu_api._theta) -> the sampled parameter vector theta (ln10^10A_s), bit for bit."""
    rng = np.random.default_rng(1)
    B = 3
    cols = {"omega_b_h2": rng.uniform(0.022, 0.0225, B), "omega_c_h2": rng.uniform(0.118, 0.122, B),
            "h": rng.uniform(0.66, 0.68, B), "n_s": rng.uniform(0.96, 0.97, B), "A_s": rng.uniform(2.0e-9, 2.2e-9, B),
            "tau_reion": rng.uniform(0.05, 0.06, B)}
    ref = np.stack([cols["omega_b_h2"], cols["omega_c_h2"], cols["h"], np.log(1e10 * cols["A_s"]), cols["n_s"],
                    cols["tau_reion"]], axis=1).astype(np.float64)              # reference theta
    theta, c = G.to_theta(cols)
    assert np.array_equal(theta, ref) and set(c) == set(API.SAMPLED)
    arr = np.stack([cols[k] for k in API.SAMPLED], axis=1)                      # (B, 6) in gpu_spectra's order
    assert np.array_equal(G.to_theta(arr)[0], ref)
    assert np.array_equal(G.to_theta([{k: float(v[i]) for k, v in cols.items()} for i in range(B)])[0], ref)
    assert np.array_equal(G.to_theta({k: float(v[0]) for k, v in cols.items()})[0], ref[:1])
    for bad in (dict(cols, A_s=-cols["A_s"]), dict(cols, h=np.full(B, np.nan)), np.zeros((2, 5)), dict(cols, h=cols["h"][:2])):
        with pytest.raises(ValueError):
            G.to_theta(bad)
    with pytest.raises(KeyError):
        G.to_theta({k: v for k, v in cols.items() if k != "h"})


def test_cosmology_status():
    st = np.zeros(3 * 4, int)
    st[5], st[7], st[11] = 2, 3, 1
    lanes = G.status_lanes(st, 3)
    assert lanes.shape == (3, 4) and G.cosmology_status(lanes).tolist() == [0, 2, 1]


def test_assemble_output():
    B, n = 2, G.ELL_MAX - 1
    vals = {nm: np.full((B, n), float(i)) for i, nm in enumerate(G.NAMES)}
    jacs = {nm: np.concatenate([np.ones((B, 5, n)), np.full((B, 1, n), np.nan)], axis=1) for nm in G.NAMES}
    out = G.assemble_output(np.arange(2, G.ELL_MAX + 1), vals, jacs, [True] * 5 + [False], np.zeros(B, int), "s", {})
    spectra = ("tt", "ee", "te", "bb", "pp")
    assert set(out) == ({"ell", "directions", "status", "setting", "info"} | set(spectra)
                        | {"d_" + k for k in spectra})
    assert out["directions"] == ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")
    for k, nm in (("tt", "dl_tt_lensed"), ("ee", "dl_ee_lensed"), ("te", "dl_te_lensed"), ("bb", "dl_bb_lensed"), ("pp", "dl_pp")):
        assert out[k] is vals[nm]
        assert out["d_" + k].shape == (B, 5, n) and np.all(np.isfinite(out["d_" + k]))
    assert out["ell"][0] == 2 and out["ell"][-1] == G.ELL_MAX and out["ell"].shape == (n,)


def test_route_environment_tolerance_factor():
    env = G.route_environment("default_derivatives", "gpu", base={}, tol_factor=G.F64_TOL_FACTOR)
    assert env["GX_TOL_FACTOR"] == env["GX_GRAD_TOL_FACTOR"] == "0.1"
    assert G.route_environment("default_derivatives", "gpu", base={})["GX_GRAD_TOL_FACTOR"] == "1"
    assert G.F64_SETTING in G.SETTINGS
    assert not [s for s in API._setting_files() if "balanced" in s and "deriv" in s]


@pytest.mark.parametrize("name", [s for s in API._setting_files() if s not in ("default_derivatives", "default_derivatives_b1",
                                                                               "default_derivatives_b512")])
def test_other_settings_refused_before_anything_is_applied(name):
    """gpu_derivatives serves its three settings only; any other name raises before an environment is applied."""
    with pytest.raises(ValueError, match="not available in this release"):
        G.GPUDerivatives(name)
    assert G._STATE["key"] is None and API._ACTIVE["setting"] is None


# ---- a route stand-in (no solve) -------------------------------------------------------------------
N_ELL, N_K = 4, 5


class _Mem(dict):
    def __missing__(self, B):
        return dict(layout="engine", post_chunk=0, halvings=[])


class _FakeRoute:
    AVAIL = [True] * 5 + [False]
    ELLS = np.arange(2, 2 + N_ELL)
    FACTOR, TOLREC, builds, gradsolve_file, LENS_PALLAS, LENS_PASS = 1.0, {}, {}, None, None, 128
    DIRS = ("omega_b_h2", "omega_c_h2", "h")

    def __init__(self):
        self.MEM, self.donor = _Mem(), dict(API.CENTRE)
        self.E = type("E", (), {"ENGINE_COMMIT": "test"})


def _arrays(B, fill):
    vals = {n: np.full((B, N_ELL), fill) for n in G.NAMES}
    jacs = {n: np.concatenate([np.full((B, 5, N_ELL), fill), np.full((B, 1, N_ELL), np.nan)], axis=1) for n in G.NAMES}
    return vals, jacs


def _fake(compute, f64_eval, setting="default_derivatives", tol_factor=None):
    g = object.__new__(G.GPUDerivatives)
    g.route, g.setting, g.kernel_device, g.tol_factor, g._seen = _FakeRoute(), setting, "cpu", tol_factor, set()
    g.is_f64 = setting == G.F64_SETTING and tol_factor == G.F64_TOL_FACTOR
    g._f64_on = not g.is_f64
    g._compute, g._f64_eval = compute, f64_eval
    return g


def test_helper_plumbing(monkeypatch):
    """GPUDerivatives._f64_eval and _f64_main (run here in-process with a route stand-in): the arrays come back."""
    seen = {}

    class FakeChild:
        def __init__(self, setting, donor=None, kernel_device="gpu", tol_factor=None):
            seen.update(setting=setting, donor=donor, kernel_device=kernel_device, tol_factor=tol_factor)
            seen["child"] = self

        def _compute(self, theta, B):
            seen["theta"] = theta
            vals, jacs = _arrays(B, 3.0)
            return dict(values=vals, jacobian=jacs, status_lanes=np.zeros((B, N_K), dtype=int))

    def run(cmd, env=None, capture_output=False, text=False):
        seen["cmd"] = cmd[1:6]
        monkeypatch.setattr(G, "GPUDerivatives", FakeChild)
        G._f64_main(cmd[3:])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    parent = _fake(None, None)
    monkeypatch.setattr(G.subprocess, "run", run)
    cols = {k: np.array([v, v]) for k, v in API.CENTRE.items()}
    fb = G.GPUDerivatives._f64_eval(parent, cols)
    assert seen["cmd"] == ["-c", G._F64_CHILD, "default_derivatives", "0.1", "cpu"]
    assert seen["setting"] == "default_derivatives" and seen["tol_factor"] == 0.1 and seen["child"]._f64_on is False
    assert seen["kernel_device"] == "cpu" and seen["donor"] == parent.route.donor
    assert np.array_equal(seen["theta"], G.to_theta(cols)[0])
    assert fb["status_lanes"].shape == (2, N_K) and set(fb["values"]) == set(fb["jacobian"]) == set(G.NAMES)
    assert fb["jacobian"]["dl_tt_lensed"].shape == (2, 6, N_ELL) and np.all(fb["values"]["dl_pp"] == 3.0)


def test_apply_environment_once_per_process():
    """Steps 1-4 in a fresh process: the applied environment, the CPU override, the re-read module variables, the same
    route again (no-op) and a second route, which is not accepted in the same process."""
    r = _sub("""
        import json, os, sys
        import gravitax
        from gravitax import gpu_api_grad as G
        from gravitax import perturbations as P, background as BG
        env = G.apply_environment("default_derivatives_b512", "cpu")
        out = dict(match=all(os.environ.get(k) == v for k, v in env.items()), pallas=os.environ.get("GX_GRAD_LENS_PALLAS"),
                   pre_rec=os.environ.get("PRE_REC"), jax=os.environ.get("JAX_PLATFORMS"), tab_end=P._TAB_TAU_END,
                   he2=P._OPAC_HE2, quad=BG._QUAD_PANELS, same=G.apply_environment("default_derivatives_b512", "cpu") is env,
                   e2e_imported="gravitax.gpu.e2e_kernel" in sys.modules)
        for args in (("default_derivatives", "cpu"), ("default_derivatives_b512", "gpu")):
            try:
                G.apply_environment(*args); out[str(args)] = "accepted"
            except RuntimeError as e:
                out[str(args)] = "refused"
        print(json.dumps(out))
        """)
    assert r["match"] and r["pallas"] is None and r["pre_rec"] == "kernel" and r["jax"] == "cpu"
    assert r["tab_end"] == 20000.0 and r["he2"] is True and r["quad"] is True and r["same"]
    assert not r["e2e_imported"]
    assert r[str(("default_derivatives", "cpu"))] == "refused" and r[str(("default_derivatives_b512", "gpu"))] == "refused"


@pytest.mark.parametrize("mod", ["gravitax.gpu.e2e_kernel", "gravitax.gpu.pre_tangents"])
def test_refuses_modules_imported_before_the_setting(mod):
    r = _sub(f"""
        import json, sys, types, os
        from gravitax import gpu_api_grad as G
        sys.modules[{mod!r}] = types.ModuleType({mod!r})        # stands for an import under another environment
        try:
            G.apply_environment("default_derivatives", "cpu"); res = "accepted"
        except RuntimeError as e:
            res = "refused" if "already imported" in str(e) else str(e)
        print(json.dumps(dict(res=res, applied=os.environ.get("GX_GRAD_DIRS"))))
        """)
    assert r == {"res": "refused", "applied": None}


def test_reread_list_is_complete():
    """Every module-level environment read of the modules a fresh 'import gravitax' imports is in G.REREAD (step 4)."""
    mods = _sub("""
        import json, sys
        import gravitax
        print(json.dumps(sorted((m, getattr(sys.modules[m], "__file__", None)) for m in sys.modules if m.startswith("gravitax"))))
        """)
    found = set()
    for name, path in mods:
        if not path or not path.endswith(".py"):
            continue
        for line in Path(path).read_text().splitlines():
            m = re.match(r"^([A-Za-z_]\w*)\s*=.*environ", line.split("#")[0])    # code, not comments
            if m:
                found.add((name, m.group(1)))
    found.discard(("gravitax", "_cache_dir"))   # the compilation cache location (BOLTZMANN_CACHE_DIR): no number depends on it
    assert found == {(m, v) for m, v, _ in G.REREAD}, found


@pytest.mark.skipif(os.environ.get("GRAVITAX_GPU_API_GRAD_SMOKE") != "1",
                    reason="opt-in: GRAVITAX_GPU_API_GRAD_SMOKE=1")
def test_smoke_run_shapes(tmp_path):
    """The whole route at B = 1 (kernel on the CPU unless GRAVITAX_GPU_API_GRAD_SMOKE_DEVICE=gpu): keys, shapes, finite.
    Every cache (JAX compilation, Bessel tables, gradsolve builds) goes to tmp_path and is deleted afterwards."""
    dev = os.environ.get("GRAVITAX_GPU_API_GRAD_SMOKE_DEVICE", "cpu")
    caches = {"BOLTZMANN_CACHE_DIR": str(tmp_path / "jax"), "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax"),
              "BOLTZMANN_BESSEL_CACHE_DIR": str(tmp_path / "bessel"), "GRADSOLVE_CUDA_CACHE": str(tmp_path / "gradsolve")}
    try:
        r = _sub(f"""
            import json
            import numpy as np
            from gravitax.gpu_api import CENTRE
            from gravitax.gpu_api_grad import GPUDerivatives
            G = GPUDerivatives("default_derivatives", kernel_device={dev!r})
            out = G(dict(CENTRE))
            keys = ("tt", "ee", "te", "bb", "pp")
            print(json.dumps(dict(ell=[int(out["ell"][0]), int(out["ell"][-1]), len(out["ell"])],
                                  shapes={{k: [list(out[k].shape), list(out["d_" + k].shape)] for k in keys}},
                                  directions=list(out["directions"]), status=out["status"].tolist(), setting=out["setting"],
                                  finite=bool(out["info"]["finite"]), tols=out["info"]["tolerances"]["equal_to_file_times_factor"],
                                  build=out["info"]["kernel_build"])))
            """, env=dict(caches, GRADSOLVE_DIR=os.environ.get("GRADSOLVE_DIR", "")))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
    n = 2499
    assert r["ell"] == [2, 2500, n]
    assert r["shapes"] == {k: [[1, n], [1, 5, n]] for k in ("tt", "ee", "te", "bb", "pp")}
    assert r["directions"] == ["omega_b_h2", "omega_c_h2", "h", "logA", "n_s"] and r["setting"] == "default_derivatives"
    assert r["finite"] and r["status"] == [0] and r["tols"] and r["build"] == "per_thread"
