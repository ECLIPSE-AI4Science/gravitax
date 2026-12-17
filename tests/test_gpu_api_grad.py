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
    assert [s for s in API._setting_files() if "balanced" in s and "deriv" in s] == ["balanced_derivatives", "balanced_derivatives_b512"]


@pytest.mark.parametrize("name", [s for s in API._setting_files() if s not in G.SETTINGS])
def test_other_settings_refused_before_anything_is_applied(name):
    """gpu_derivatives serves its own settings only; any other name raises before an environment is applied."""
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



@pytest.mark.skipif(os.environ.get("GRAVITAX_GPU_API_GRAD_SMOKE") != "1",
                    reason="opt-in: GRAVITAX_GPU_API_GRAD_SMOKE=1")
def test_smoke_mixed_gradient(tmp_path):
    """gravitax.gpu_function's jax.vjp on the route (the mixed path: tangent kernel forward, one reverse pass through the line of
    sight and lensing) against the route's own Jacobian contracted, B = 2, a scalar of the lensed TT, EE, TE and C_L^pp at
    l 30-1999 with random weights: gradient within MIXED_TOL of its largest entry per parameter, values within 1e-5 of the route's.
    Kernel on the CPU unless GRAVITAX_GPU_API_GRAD_SMOKE_DEVICE=gpu."""
    dev = os.environ.get("GRAVITAX_GPU_API_GRAD_SMOKE_DEVICE", "cpu")
    caches = {"BOLTZMANN_CACHE_DIR": str(tmp_path / "jax"), "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax"),
              "BOLTZMANN_BESSEL_CACHE_DIR": str(tmp_path / "bessel"), "GRADSOLVE_CUDA_CACHE": str(tmp_path / "gradsolve")}
    try:
        r = _sub(f"""
            import json
            import numpy as np
            import jax
            import jax.numpy as jnp
            import gravitax
            from gravitax.gpu_api import CENTRE
            from gravitax.gpu_api_grad import GPUDerivatives
            G = GPUDerivatives("default_derivatives", kernel_device={dev!r})
            keys = ("tt", "ee", "te", "pp")
            f = gravitax.gpu_function(G, keys)
            rng = np.random.default_rng(0)
            B = 2
            names = ("omega_b_h2", "omega_c_h2", "h", "A_s", "n_s")
            th = {{k: jnp.asarray(float(CENTRE[k]) * (1 + 1e-3 * rng.uniform(-1, 1, B))) for k in names}}
            fx = {{"tau_reion": np.full(B, float(CENTRE["tau_reion"]))}}
            out = G({{**{{k: np.asarray(v) for k, v in th.items()}}, **fx}})
            ell = np.asarray(out["ell"])
            sel = ((ell >= 30) & (ell <= 1999)).astype(float)
            w = {{k: jnp.asarray(rng.standard_normal((B, ell.size)) * sel / np.max(np.abs(out[k]))) for k in keys}}
            vals, pull = jax.vjp(lambda t: f(t, **fx), th)
            gm = pull(w)[0]
            dirs = list(out["directions"])
            ref = {{}}
            for n in names:
                i = dirs.index("logA" if n == "A_s" else n)
                v = sum(np.sum(np.asarray(w[k]) * np.asarray(out["d_" + k])[:, i, :], axis=1) for k in keys)
                ref[n] = v / np.asarray(th["A_s"]) if n == "A_s" else v
            rel = {{n: float(np.max(np.abs(np.asarray(gm[n]) - ref[n])) / np.max(np.abs(ref[n]))) for n in names}}
            vrel = {{k: float(np.max(np.abs(np.asarray(vals[k]) - out[k])) / np.max(np.abs(out[k]))) for k in keys}}
            print(json.dumps(dict(rel=rel, vrel=vrel, finite=bool(all(np.all(np.isfinite(np.asarray(gm[n]))) for n in names)))))
            """, env=dict(caches, GRADSOLVE_DIR=os.environ.get("GRADSOLVE_DIR", "")))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
    assert r["finite"], r
    assert max(r["rel"].values()) <= MIXED_TOL, r
    assert max(r["vrel"].values()) <= 1e-5, r


MIXED_TOL = 1e-3     # the two paths round the bf16x3 projection differently (1e-5 on the CPU, up to 1.5e-3 on the card, 11 Dec)



def test_mixed_backward_puts_the_cotangent_on_the_residual_device():
    """Inside jax.pure_callback the cotangent arrives as a host array on JAX's default device, while the residuals stay where the
    forward ran (the card's jit arm, 11 Dec): mixed_backward must move the cotangent to the residuals' device. Two host CPU devices,
    residuals on device 1, a stand-in post VJP that checks where the cotangent lives (on one platform JAX would move an uncommitted array
    silently; across the card and the host it refuses)."""
    r = _sub("""
        import json
        import numpy as np
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        from gravitax import gpu_api_grad as G
        d1 = jax.devices()[1]
        put = lambda x: jax.device_put(jnp.asarray(x, jnp.float64), d1)
        B, NK, NS, NO = 2, 2, 3, 5

        class PV:
            def backward(self, res, g, U):
                assert next(iter(g.devices())) == d1, "the cotangent is not on the residuals' device"
                bars = dict(t_save=put(np.ones((B, NS))), tau0=put(np.ones(B)), tau_star=put(np.ones(B)), A_s=put(np.ones(B)),
                            n_s=put(np.ones(B)))
                return put(np.ones((B, NK, NS, 5))), bars
        R0 = G._Route.__new__(G._Route)
        R0.jax, R0.jnp, R0.N_OUT, R0.DIRS, R0._PV = jax, jnp, NO, ("omega_b_h2",), PV()
        R0.blk = lambda x: x
        kt = dict(t_save_dot=put(np.ones((1, B, NS))), tau0_dot=put(np.ones((1, B))), tau_star_dot=put(np.ones((1, B))))
        R = dict(B=B, dS4=put(np.ones((1, B, NK, NS, 5))), kt=kt, A_s=put(np.ones(B)), parts=[(slice(0, B), None, put(np.ones((B, 4, NO))))])
        out = R0.mixed_backward(R, {4: np.ones((B, NO))})
        print(json.dumps(dict(devices=sorted({str(next(iter(v.devices()))) for v in out.values()}), d1=str(d1))))
        """, env={"XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu"})
    assert r["devices"] == [r["d1"]], r


# device=True: the spectra and derivatives stay on the device (JAX arrays); the same values, statuses and warnings as the host outputs

@pytest.mark.parametrize("f64_on", [True, False])
def test_device_outputs_equal_the_host_outputs(f64_on):
    """A batch with a non-finite row and a row with a failed lane: evaluated again (f64_on) or flagged, on either output."""
    import warnings

    import jax
    import jax.numpy as jnp
    B = 4

    def compute(theta, B, device=False):
        vals, jacs = _arrays(B, 1.0)
        vals = {n: v + np.arange(B)[:, None] for n, v in vals.items()}
        jacs = {n: v * np.arange(1, B + 1)[:, None, None] for n, v in jacs.items()}
        vals["dl_tt_lensed"][1, 3] = np.nan
        lanes = np.zeros((B, N_K), dtype=np.int64)
        lanes[2, 4] = 3
        if device:
            vals = {n: jnp.asarray(v) for n, v in vals.items()}
            jacs = {n: jnp.asarray(v) for n, v in jacs.items()}
        return dict(values=vals, jacobian=jacs, status_lanes=lanes, stages={}, kinfo=dict(tstatus_flagged=0))

    def f64_eval(cols):
        m = len(cols["h"])
        vals, jacs = _arrays(m, 7.0)
        return dict(values=vals, jacobian=jacs, status_lanes=np.zeros((m, N_K), dtype=np.int64))

    d = {k: np.full(B, v) for k, v in API.CENTRE.items()}
    outs = []
    for device in (False, True):
        g = _fake(compute, f64_eval)
        g._f64_on = f64_on
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            outs.append((g(d, return_all=True, device=device), sorted(str(x.message) for x in w)))
    (a, wa), (b, wb) = outs
    assert wa == wb and set(a) == set(b)
    for k in list(G.SPECTRA) + [f"d_{k}" for k in G.SPECTRA]:
        assert isinstance(b[k], jax.Array) and isinstance(a[k], np.ndarray), k
        assert np.array_equal(np.asarray(b[k]), a[k], equal_nan=True), k
    for part in ("values", "jacobian"):
        for n in G.NAMES:
            assert np.array_equal(np.asarray(b["all"][part][n]), a["all"][part][n], equal_nan=True), (part, n)
    assert isinstance(b["status"], np.ndarray) and np.array_equal(a["status"], b["status"])
    assert a["directions"] == b["directions"] and a["info"]["finite"] == b["info"]["finite"]
    if f64_on:
        assert not a["status"].any() and a["info"]["finite"] and np.all(a["tt"][1:3] == 7.0)
    else:
        assert a["status"][2] != 0 and not a["info"]["finite"]


@pytest.mark.parametrize("nt", [4, 3])
def test_to_arrays_on_the_device_equals_the_host(nt):
    """_Route.to_arrays(device=True): the same moves as on the host (direction order, the NaN column of an uncomputed
    direction), so the same bits."""
    import jax
    import jax.numpy as jnp
    r = object.__new__(G._Route)
    r.jnp, r.NT, r.P6_TO_CANON = jnp, nt, (0, 1, 2, 4, 5, 3)
    rng = np.random.default_rng(3)
    Dl = rng.standard_normal((3, 8, N_ELL))
    Dld = rng.standard_normal((6 if nt == 4 else 5, 3, 8, N_ELL))
    hv, hj = r.to_arrays(Dl, Dld)
    dv, dj = r.to_arrays(jnp.asarray(Dl), jnp.asarray(Dld), device=True)
    for n in G.NAMES:
        assert isinstance(dv[n], jax.Array) and isinstance(dj[n], jax.Array)
        assert np.array_equal(np.asarray(dv[n]), hv[n]) and np.array_equal(np.asarray(dj[n]), hj[n], equal_nan=True), n
        assert hj[n].shape == (3, 6, N_ELL)


# The environment of the paper's balanced derivative run (arXiv v1 Table III: the five
# directions nt3; B 512 with memory fraction 0.95), on every variable that run set, the preset's PAPER1_* names as PRESET_*, file paths aside
# (GX_TOL_FACTOR: "1.0" in that run, the same number).
BALANCED_DERIVATIVES_ENV = {"CMB_TOL_FACTOR": "0.1", "E2E_ATOL_WEIGHT": "4:1000,5:1000", "E2E_DEAD_SCALE": "4500", "E2E_DROP_BESSEL": "1", "E2E_ELL_SAMPLING": "seg_6_12_20_h30s3", "E2E_KERNEL_BLOCK": "32:128,128", "E2E_KERNEL_LIVE": "1", "E2E_KNODES": "panels149", "E2E_LENSED": "1", "E2E_LENS_CHUNK": "16", "E2E_LENS_HEADROOM": "1000", "E2E_LOS_CL": "1", "E2E_LOS_GROUPS": "4", "E2E_LOS_KSPLIT": "1", "E2E_LOS_K_CHUNK": "500", "E2E_LOS_PREC": "tf32x3", "E2E_LOS_PROJ": "f32", "E2E_LOS_TABLES": "1", "E2E_NU_LMAX": "25", "E2E_PHOTON_LMAX": "15", "E2E_PP_LIMBER": "1", "E2E_REC": "gpu", "E2E_RESIDUAL": "normwise_cheap", "E2E_SPLINES": "fast", "E2E_STEP_LANE": "psi1000", "GX_GRAD_DIRS": "nt3", "GX_GRAD_DIRS_PER_CALL": "3", "GX_GRAD_LENS_PALLAS": "32,8,4", "GX_GRAD_LENS_PASS": "128", "GX_GRAD_PK": "0", "GX_GRAD_POST_CHUNK": "16", "GX_LENS_BATCH": "1", "GX_LENS_PALLAS": "32,8,4", "GX_POST_CHUNK": "256", "GX_TOL_FACTOR": "1", "GX_TRIDIAG": "pcr", "PRESET_GPU_FMA": "1", "PRESET_REC_NSEG": "880", "PRESET_TOL_FACTOR": "0.1"}


@pytest.mark.parametrize("name, extra", [("balanced_derivatives", {"GX_GRAD_PRE_REST": "gpu", "GX_GRAD_PRE_REST_BMIN": "16"}),
                                         ("balanced_derivatives_b512", {"GX_GRAD_PRE_REST": "gpu", "GX_GRAD_PRE_REST_BMIN": "16"})])
def test_balanced_derivatives_is_the_printed_configuration(name, extra):
    """balanced_derivatives{,_b512} give that run's environment, with GRAVITAX's default opacity and quadrature (E2E_OPAC_HE2 and
    GX_BG_QUAD_PANELS unset), memory fraction 0.75 and the fine-k quadrature of the default derivative settings (E2E_KFINE_FILE empty,
    E2E_KFINE_RULE trapu:n3000, in place of that run's k_fine_box2s_N6000.npy) and kernel tolerance factor 0.1 (that run: 1), and
    nothing else of the route's variables;
    Both run the pre-rest on the GPU from batches of 16 cosmologies, as the default derivative settings."""
    env = API.setting_environment(name)
    assert {k: env.get(k) for k in BALANCED_DERIVATIVES_ENV} == dict(BALANCED_DERIVATIVES_ENV, GX_TOL_FACTOR="0.1")
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.75"
    assert {k: env.get(k) for k in ("GX_GRAD_PRE_REST", "GX_GRAD_PRE_REST_BMIN")} == {k: extra.get(k) for k in ("GX_GRAD_PRE_REST", "GX_GRAD_PRE_REST_BMIN")}
    assert [os.path.basename(env[k]) for k in ("E2E_CHI_FILE", "E2E_TOLS_FILE")] == ["chi_box2s_N2000.npy", "tols_panels149.npz"]
    assert (env["E2E_KFINE_FILE"], env["E2E_KFINE_RULE"]) == ("", "trapu:n3000")
    assert {k: env.get(k) for k in ("E2E_KFINE_FILE", "E2E_KFINE_RULE")} == \
        {k: API.setting_environment("default_derivatives").get(k) for k in ("E2E_KFINE_FILE", "E2E_KFINE_RULE")}
    route = {k for k in env if k.startswith(("E2E_", "GX_", "PRESET_", "CMB_", "MNU_", "XLA_"))}
    assert route - set(BALANCED_DERIVATIVES_ENV) == {"E2E_CHI_FILE", "E2E_KFINE_FILE", "E2E_KFINE_RULE", "E2E_TOLS_FILE", "PRESET_DIR",
                                                    "XLA_PYTHON_CLIENT_MEM_FRACTION"} | set(extra)
