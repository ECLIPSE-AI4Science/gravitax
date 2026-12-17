"""Batched CMB spectra on one NVIDIA GPU at the named settings of GRAVITAX 1.0 (public interface of the GPU route).

    from gravitax import gpu_spectra
    out = gpu_spectra({"omega_b_h2": [...], "omega_c_h2": [...], "h": [...], "n_s": [...], "A_s": [...], "tau_reion": [...]})
    out["tt"], out["ee"], out["te"]      # lensed D_l = l(l+1) C_l / 2pi [muK^2], shape (B, n_ell), at out["ell"] = 2 .. l_max
    out["pp"]                            # [L(L+1)]^2 C_L^phiphi / 2pi, same shape

What it runs. The GPU route (gravitax/gpu/e2e_kernel.py with gradsolve's CUDA kernels): the setting's environment
variables (the base preset file, then gravitax/data/gpu_settings/settings/<setting>.env, both sourced
by bash), the settings the forward driver applies itself (kernel tolerance factor, batched lensing, spline solves,
chunked post stage), then the pre stage, the kernel and the post stage of the e2e_kernel batch driver. The settings files,
grids and profiles under gravitax/data/gpu_settings are the released settings, grids and profiles.

Settings (README, "Range of validity"): "default" (the fastest; the +-2 sigma box
around the Planck 2018 means), "balanced" (tolerance factor 1, same box, float64 kernel), "accurate" (lensed CMB spectra to
l = 2500, same box), "analysis" (the base preset alone, the whole prior range), "accurate_cmb" (CMB spectra to l = 5000, the
whole prior range). Any other name raises (available_settings() lists these five). Massless neutrinos, N_eff 3.044, T_CMB 2.7255 K, Y_He 0.245, k_pivot 0.05 /Mpc.

Massive neutrinos: params with the key 'mnu' (the sum of the neutrino masses in eV, from 0 to 0.3 eV) run at 'default',
'balanced' or 'accurate_cmb' with their massive-neutrino settings files (default_massive, balanced_massive,
accurate_massive_cmb); gpu_spectra(..., num_massive_nu=1) has one massive state and two massless ones, num_massive_nu=3 three
degenerate states. N_eff 3.044 in total.

One setting is applied per process, fixed at the first call. Call it before any other JAX work on the GPU so that the
setting's XLA options take effect. The first call of a process builds the shared tables (Bessel tables, lensing
tables; cached on disk under BOLTZMANN_BESSEL_CACHE_DIR / BOLTZMANN_CACHE_DIR) and compiles one kernel per batch size B.
Later calls with a B already seen reuse the compiled kernel.

Requirements: Linux, one NVIDIA GPU with CUDA 12 (the CUDA compiler nvcc on PATH, or in /usr/local/cuda/bin), and the extra
'gpu' (pip install "gravitax[gpu]": jax[cuda12] and gradsolve >= 0.5.0). The default setting needs gradsolve >= 0.5.0. Derivatives: gravitax.gpu_api_grad.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

_DATA = Path(__file__).resolve().parent / "data"
SETTINGS_DIR = _DATA / "gpu_settings" / "settings"
SAMPLED = ("omega_b_h2", "omega_c_h2", "h", "n_s", "A_s", "tau_reion")
# the +-2 sigma box around the Planck 2018 means (README "Range of validity")
PLANCK18_MEAN_SIGMA = {"omega_b_h2": (0.02237, 0.00015), "omega_c_h2": (0.1200, 0.0012), "h": (0.6736, 0.0054),
                       "n_s": (0.9649, 0.0042), "A_s": (2.1e-9, 0.03e-9), "tau_reion": (0.0544, 0.0073)}
CENTRE = {k: v[0] for k, v in PLANCK18_MEAN_SIGMA.items()}
BOX_SETTINGS = ("default", "balanced", "accurate")              # supported in the +-2 sigma box around the Planck 2018 means
SPECTRA_SETTINGS = ("default", "balanced", "accurate", "analysis", "accurate_cmb")   # the settings gpu_spectra runs
# with massive neutrinos (params with 'mnu'): the settings file each of them runs
MASSIVE_SETTINGS = {"default": "default_massive", "balanced": "balanced_massive", "accurate_cmb": "accurate_massive_cmb"}
MNU_RANGE = (0.0, 0.3)           # the supported range of the sum of the neutrino masses [eV]
F64_MASSIVE_SETTING = "balanced_massive"   # the tolerance factor of the float64 re-run with massive neutrinos
_F32_FALLBACK = {"default": "balanced", "default_massive": "balanced_massive"}   # without gradsolve's float32 kernel
_CLEARED = ("E2E_", "GX_", "MNU_", "PKO_", "PK_", "CMB_", "PRESET_", "HIGHL_", "PRE_")
_KEPT = ("E2E_ENGINE_DIR",)
_ACTIVE = {"setting": None, "E": None}
_ENV0 = {}                       # os.environ before the first apply_setting
F64_SETTING = "balanced"     # the settings of the float64 kernel
_FACTOR = {"value": None}        # the kernel tolerance factor read by the tolerance-file hook
_INSTANCES = {}


def preset_dir() -> Path:
    """The preset folder (GRAVITAX_PRESET_DIR overrides it)."""
    return Path(os.environ.get("GRAVITAX_PRESET_DIR") or (_DATA / "reference_preset"))


def available_settings():
    """Names accepted by gpu_spectra's setting=. gpu_derivatives and gpu_pk_derivatives list theirs in
    gravitax.gpu_api_grad.SETTINGS and gravitax.gpu_api_pk.SETTINGS."""
    return SPECTRA_SETTINGS


def _setting_files():
    """'analysis' and every settings file of gravitax/data/gpu_settings/settings."""
    return ("analysis",) + tuple(sorted(p.stem for p in SETTINGS_DIR.glob("*.env") if p.stem != "analysis"))


def setting_environment(name: str) -> dict:
    """The environment variables of a named setting: the base preset file, then settings/<name>.env ('analysis': the base preset,
    then settings/analysis.env if present), sourced by bash in a clean environment. Returns {name: value}."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name or ""):
        raise ValueError(f"setting {name!r}: expected one of {_setting_files()}")
    f = SETTINGS_DIR / f"{name}.env"
    if name == "analysis" and not f.is_file():
        f = None
    if f is not None and not f.is_file():
        raise ValueError(f"setting {name!r}: no file {f}; expected one of {_setting_files()}")
    bash = shutil.which("bash")
    if bash is None:
        raise RuntimeError("gravitax.gpu_api needs bash to read the settings files")
    base = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp")}
    script = ('export PRESET_DIR="$1"; set -e; source "$PRESET_DIR/preset.env"; '
              '[ -n "$2" ] && source "$2"; env -0')
    out = subprocess.run([bash, "-c", script, "bash", str(preset_dir()), "" if f is None else str(f)], env=base,
                         capture_output=True, check=True).stdout.decode()
    env = dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)
    return {k: v for k, v in sorted(env.items()) if k not in base and k not in ("PWD", "OLDPWD", "SHLVL", "_")}


def engine_has_float32():
    """True if the gradsolve that the GPU route will load compiles the float32 Rodas5P kernel (gradsolve >= 0.5.0), False if it does not, None if no gradsolve is
    found. Reads the engine's source (E2E_ENGINE_DIR first, as the GPU route), does not import it."""
    roots = []
    if os.environ.get("E2E_ENGINE_DIR"):
        roots.append(Path(os.environ["E2E_ENGINE_DIR"]) / "gradsolve")
    try:
        spec = importlib.util.find_spec("gradsolve")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        roots += [Path(p) for p in spec.submodule_search_locations]
    for r in roots:
        f = r / "cuda" / "_rodas5p_codegen.py"
        if f.is_file():
            return "float64 only" not in f.read_text(errors="replace")
    return None


def _memory_check(key: str, B: int, name: str, caller: str) -> None:
    """The batch-size check of the GPU route (gravitax.gpu.memory_guard): ValueError, naming the largest batch that fits, when a
    call at batch size B is estimated not to fit in JAX's memory pool on this GPU. GRAVITAX_MEMORY_CHECK=0 skips it."""
    from gravitax.gpu import memory_guard
    memory_guard.check(key, B, name, caller)


def resolve_setting(name: str, has_float32=None) -> str:
    """The setting that will run. The float32 settings (E2E_KERNEL_PRECISION=float32, as the default setting) need a gradsolve
    with the float32 kernel. has_float32: None = engine_has_float32()."""
    if has_float32 is None:
        has_float32 = engine_has_float32()
        if has_float32 is None:
            raise RuntimeError("gravitax.gpu_api: no GPU engine found: the GPU route needs gradsolve >= 0.5.0 with its CUDA "
                               "module (gradsolve/cuda): pip install 'gradsolve>=0.5.0'")
    env = setting_environment(name)
    f32 = env.get("E2E_KERNEL_PRECISION") == "float32" or "float32" in (env.get("MNU_KERNEL_L1_PRECISION"),
                                                                         env.get("MNU_KERNEL_L2_PRECISION"))
    if not f32 or has_float32:
        return name
    fix = "pip install 'gradsolve>=0.5.0'"
    if name in _F32_FALLBACK:
        warnings.warn(f"gravitax.gpu_api: the {name!r} setting needs a gradsolve with the float32 kernel; "
                      f"running with the {_F32_FALLBACK[name]!r} setting. Install: {fix}",
                      RuntimeWarning, stacklevel=3)
        return _F32_FALLBACK[name]
    raise RuntimeError(f"gravitax.gpu_api: setting {name!r} needs a gradsolve with the float32 kernel. Install: {fix}")


# Module variables that `import gravitax` reads from the environment, before any setting is applied. apply_setting re-reads them
# from the setting's environment: default_derivatives_b512 sets E2E_TAB_TAU_END; no forward setting sets any of them.
_REREAD = (("gravitax.perturbations", "_TAB_TAU_END",
            lambda env: float(env["E2E_TAB_TAU_END"]) if env.get("E2E_TAB_TAU_END") else None),
           ("gravitax.perturbations", "_OPAC_HE2", lambda env: env.get("E2E_OPAC_HE2", "1") != "0"),
           ("gravitax.background", "_QUAD_PANELS", lambda env: env.get("GX_BG_QUAD_PANELS", "1") != "0"))


def _reread_import_time(env=None) -> None:
    """Set the import-time module variables of _REREAD from env (os.environ by default)."""
    import importlib
    env = os.environ if env is None else env
    for mod, attr, read in _REREAD:
        setattr(importlib.import_module(mod), attr, read(env))


def _jax_backends_started() -> bool:
    """True when JAX has already created its backends in this process (they read the XLA variables once, then)."""
    try:
        from jax._src import xla_bridge
        return bool(getattr(xla_bridge, "_backends", None))
    except Exception:  # noqa: BLE001
        return False


_MEMORY_VARS = ("XLA_PYTHON_CLIENT_", "TF_GPU_ALLOCATOR")   # JAX's memory variables: the caller's own values win
_ROUTE_MEMORY = {}   # the route sets none of them: XLA's defaults apply (BFC allocator, preallocated), as in the drivers
_XLA_DEFAULTS = {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.75", "XLA_PYTHON_CLIENT_PREALLOCATE": "true"}   # XLA's values when unset
_WARNED = {"memory": False}


def _memory_wanted(env: dict) -> dict:
    """The setting's memory variables (and the route's, none at present) that the caller's environment (before apply_setting)
    leaves unset."""
    want = dict(_ROUTE_MEMORY, **{k: v for k, v in env.items() if k.startswith(_MEMORY_VARS)})
    return {k: v for k, v in want.items() if k not in _ENV0}


def _check_started_backend(wanted: dict) -> None:
    """JAX reads its memory variables once, when it starts. If it started before this call and a variable filled now
    differs from the value JAX runs with (XLA's default, the variable being unset), warn once per process."""
    if _WARNED["memory"] or not _jax_backends_started():
        return
    diff = {k: v for k, v in wanted.items() if v != _XLA_DEFAULTS.get(k)}
    if diff:
        _WARNED["memory"] = True
        warnings.warn("gravitax.gpu_api: JAX started before the GPU route, so "
                      + " ".join(f"{k}={v}" for k, v in sorted(diff.items()))
                      + " do not apply in this process. Set them before the first JAX computation to use them.",
                      RuntimeWarning, stacklevel=4)


def apply_setting(name: str) -> None:
    """Put the setting's variables into os.environ (after removing every E2E_/GX_/MNU_/PK.../PRE_/preset variable already
    there); once per process. A second, different setting raises."""
    if _ACTIVE["setting"] == name:
        return
    if _ACTIVE["setting"] is not None or "gravitax.gpu.e2e_kernel" in sys.modules:
        raise RuntimeError(f"gravitax.gpu_api: this process already runs the GPU route "
                           f"(setting {_ACTIVE['setting'] or 'set outside gpu_api'!r}); one setting per process, "
                           f"start a new process for setting {name!r}")
    env = setting_environment(name)
    _ENV0.update(os.environ)
    for k in [k for k in os.environ if k.startswith(_CLEARED) and k not in _KEPT]:
        del os.environ[k]
    wanted = _memory_wanted(env)                                          # the caller's own memory variables win
    os.environ.update({k: v for k, v in env.items() if not k.startswith(_MEMORY_VARS)})
    os.environ.update(wanted)
    _reread_import_time()                                                 # the variables gravitax read at its import
    _check_started_backend(wanted)
    if shutil.which("nvcc") is None and Path("/usr/local/cuda/bin/nvcc").exists():   # gradsolve compiles its kernels
        os.environ["PATH"] = "/usr/local/cuda/bin" + os.pathsep + os.environ.get("PATH", "")
    _ACTIVE["setting"] = name


def _oom(e) -> bool:
    return "RESOURCE_EXHAUSTED" in str(e) or "out of memory" in str(e).lower()


def post_chunked(post, S, pr, B, chunks, post_chunk=0):
    """post(S, pr) over the batch of B cosmologies, in chunks of the batch when needed. The chunk is chunks[B] if set (then
    fixed: an error is raised as it is), else post_chunk (GX_POST_CHUNK; 0 = the whole batch). On an out-of-memory error the
    chunk is halved (from B when none is set) and the call repeated, down to one cosmology; the chunk that ran is stored in
    chunks[B] for the next calls at this B (0 = the whole batch). The outputs are concatenated along the batch."""
    import jax
    import jax.numpy as jnp
    fixed = B in chunks
    c = chunks.get(B, post_chunk)
    while True:
        try:
            if not c or B <= c:
                out = jax.block_until_ready(post(S, pr))
            else:
                outs = [post(S[i:i + c], {k: v[i:i + c] for k, v in pr.items()}) for i in range(0, B, c)]
                out = jax.block_until_ready(tuple(jnp.concatenate([o[j] for o in outs], axis=0) for j in range(len(outs[0]))))
            break
        except Exception as e:  # noqa: BLE001
            if fixed or not _oom(e) or B <= 1 or (c and c <= 1):
                raise
            c = (B if not c or c > B else c) // 2
    if not fixed:
        chunks[B] = c if c and B > c else 0
    return out


def _configure():
    """The setup of the forward driver, on the environment already applied. Returns the configured gravitax.gpu.e2e_kernel module."""
    if _ACTIVE["E"] is not None:
        return _ACTIVE["E"]
    pdir = Path(os.environ["PRESET_DIR"])
    preset = json.load(open(pdir / "preset.json"))
    factor = float(os.environ.get("GX_TOL_FACTOR") or preset["tolerance_factor"])
    tridiag = os.environ.get("GX_TRIDIAG") or None
    lens_batch = os.environ.get("GX_LENS_BATCH", "0") == "1"
    lens_lloop = int(os.environ.get("GX_LENS_LLOOP") or 0)
    lens_pallas = tuple(int(x) for x in os.environ["GX_LENS_PALLAS"].split(",")) if os.environ.get("GX_LENS_PALLAS") else None
    if not (lens_batch or not (lens_lloop or lens_pallas)):
        raise AssertionError("GX_LENS_LLOOP / GX_LENS_PALLAS need GX_LENS_BATCH=1")
    if not (not (lens_pallas and lens_lloop)):
        raise AssertionError("GX_LENS_PALLAS and GX_LENS_LLOOP exclude each other")
    if tridiag:
        from gravitax import spline as _spline
        if not (tridiag in ("lax", "pcr")):
            raise AssertionError(tridiag)
        _spline._TRIDIAG = tridiag
    from gravitax.gpu import e2e_kernel as E
    if os.environ.get("E2E_HIGHL") == "1":           # the l <= 5000 option (accurate settings), before any trace
        from gravitax.gpu import highl as _hl
        cache = Path(os.environ.get("BOLTZMANN_CACHE_DIR") or Path.home() / ".cache" / "boltzmann_jax") / "gpu_api_highl"
        cache.mkdir(parents=True, exist_ok=True)
        _hl.apply(str(cache))
    elif os.environ.get("E2E_KMID"):                 # the k-panel split without the l <= 5000 option, before any trace
        from gravitax.gpu import highl as _hl
        cache = Path(os.environ.get("BOLTZMANN_CACHE_DIR") or Path.home() / ".cache" / "boltzmann_jax") / "gpu_api_kmid"
        cache.mkdir(parents=True, exist_ok=True)
        _hl.apply_kmid(str(cache))
    import jax
    if lens_batch:
        def _make_lens_batched(st):
            from gravitax.lensing import compute_lensed_cls_batch_chunked
            lmax = int(np.asarray(st["ells_all"])[-1])
            if lens_pallas:
                from gravitax.lensing_pallas import stack_tables
                if "_stack" not in st["lens"]:
                    st["lens"] = dict(st["lens"], _stack=jax.block_until_ready(stack_tables(st["lens"])))
                opt = dict(fused=True, l_unroll=dict(pallas=True, TB=lens_pallas[0], BB=lens_pallas[1], num_warps=lens_pallas[2],
                                                     rec=bool(lens_pallas[3]) if len(lens_pallas) > 3 else False))
            else:
                opt = dict(fused=True, l_unroll=lens_lloop) if lens_lloop else {}
            f = jax.jit(lambda tt, ee, te, pp, ells_all, tabs: compute_lensed_cls_batch_chunked(
                ells_all, tt, ee, te, pp, tabs, lmax, E.LENS_CHUNK, **opt))
            lens = lambda tt, ee, te, pp: f(tt, ee, te, pp, st["ells_all"], st["lens"])  # noqa: E731
            lens.one = None
            return lens
        E.make_lens = _make_lens_batched
    tols = os.path.realpath(E.TOLS_FILE)
    tfile = {k: np.asarray(v) for k, v in np.load(tols).items()}
    _np = E.np

    class _NumpyWithFactor:
        """numpy, except that loading the kernel's tolerance file returns rtol and atol times the factor."""

        def __getattr__(self, n):
            return getattr(_np, n)

        def load(self, path, *a, **kw):
            if os.path.realpath(str(path)) == tols:
                f = _FACTOR["value"]
                return {"k": tfile["k"], "rtol": tfile["rtol"] * f, "atol": tfile["atol"] * f, "rule": tfile["rule"]}
            return _np.load(path, *a, **kw)

    _FACTOR["value"] = factor
    E.np = _NumpyWithFactor()
    post_chunk = int(os.environ.get("GX_POST_CHUNK") or 0)
    if not (not int(os.environ.get("E2E_CHUNK") or 0)):
        raise NotImplementedError("This configuration is not available in this release.")
    chunks = {}

    def _post_chunked(post, S, pr, B):                 # chunked post stage
        return post_chunked(post, S, pr, B, chunks, post_chunk)

    E.post_chunked = _post_chunked
    E.post_chunk_for = lambda B: chunks.get(B, post_chunk)
    E.post_chunks = chunks                             # {B: chunk} found per batch size (tests may fix one)
    E.GPU_API = dict(setting=_ACTIVE["setting"], tolerance_factor=factor, tols_file=tols, preset_factor=float(preset["tolerance_factor"]))
    _ACTIVE["E"] = E
    return E


def _has_mnu(params) -> bool:
    """True when params (a dict, or a list of dicts) carry the sum of the neutrino masses 'mnu'."""
    if isinstance(params, dict):
        return "mnu" in params
    return isinstance(params, (list, tuple)) and bool(params) and isinstance(params[0], dict) and "mnu" in params[0]


def _theta(params, mnu=False):
    """{name: (B,) float64} from a dict of arrays (keys SAMPLED), a list of such dicts, or a (B, 6) array in SAMPLED order.
    mnu=True: the key 'mnu' too (the sum of the neutrino masses in eV, >= 0; dict forms only)."""
    keys = SAMPLED + (("mnu",) if mnu else ())
    if isinstance(params, dict):
        cols = {k: np.atleast_1d(np.asarray(params[k], dtype=np.float64)) for k in keys}
    elif isinstance(params, (list, tuple)) and params and isinstance(params[0], dict):
        cols = {k: np.asarray([float(p[k]) for p in params], dtype=np.float64) for k in keys}
    elif mnu:
        raise ValueError("params with 'mnu': a dict of arrays or a list of dicts")
    else:
        a = np.asarray(params, dtype=np.float64)
        a = a[None] if a.ndim == 1 else a
        if a.ndim != 2 or a.shape[1] != len(SAMPLED):
            raise ValueError(f"params: a dict of {SAMPLED}, a list of such dicts, or an array (B, {len(SAMPLED)}) in that order")
        cols = {k: a[:, i] for i, k in enumerate(SAMPLED)}
    n = {v.shape for v in cols.values()}
    if len(n) != 1 or len(next(iter(n))) != 1 or next(iter(n))[0] < 1:
        raise ValueError(f"params: every parameter needs the same number B >= 1 of values, got {n}")
    if not all(np.all(np.isfinite(v)) for v in cols.values()):
        raise ValueError("params: invalid value")
    if mnu and np.any(cols["mnu"] < 0):
        raise ValueError("params: mnu, the sum of the neutrino masses, must be >= 0")
    return cols


def outside_box(cols, n_sigma=2.0):
    """Number of cosmologies outside the n_sigma box around the Planck 2018 means."""
    out = np.zeros(next(iter(cols.values())).shape[0], dtype=bool)
    for k, (m, s) in PLANCK18_MEAN_SIGMA.items():
        out |= np.abs(cols[k] - m) > n_sigma * s * (1 + 1e-9)
    return int(out.sum())


def _to_device(cols: dict) -> dict:
    """The host parameter columns on JAX's default device in one batched transfer (jax.device_put of the dict)."""
    import jax
    return jax.device_put({k: np.asarray(v) for k, v in cols.items()})


def _finite_rows(Dl, idx: dict, B: int) -> dict:
    """{name: (B,) bool}: whether every value of each row of Dl[idx[name]][:B] is finite, reduced on the device and moved to the
    host in one transfer."""
    import jax.numpy as jnp
    names = list(idx)
    flags = np.asarray(jnp.stack([jnp.all(jnp.isfinite(Dl[idx[n]][:B]), axis=1) for n in names]))
    return {n: flags[i] for i, n in enumerate(names)}


def _row_finite(out: dict, k: str) -> np.ndarray:
    """(B,) bool: the rows of out[k] with every value finite; from the device flags of _compute when present, reduced on the
    device for device arrays, else on the host."""
    f = out.get("_finite")
    if f is not None and k in f:
        return f[k]
    if isinstance(out[k], np.ndarray):
        return np.all(np.isfinite(out[k]), axis=1)
    import jax.numpy as jnp
    return np.asarray(jnp.all(jnp.isfinite(out[k]), axis=1))


def _set_rows(a, rows, values):
    """a with the given rows replaced: in place for a host array, .at[].set for a JAX array."""
    if isinstance(a, np.ndarray):
        a[rows] = values
        return a
    return a.at[rows].set(values)


class GPUSpectra:
    """Batched lensed CMB spectra on the GPU at one named setting (see the module docstring). Build once per process;
    call with batches of any size B (one kernel is compiled per B).

    donor: the cosmology whose background sets the shared tables of the batch (e2e_kernel.statics); default the Planck 2018
    means."""

    def __init__(self, setting: str = "default", donor: dict | None = None):
        if setting not in SPECTRA_SETTINGS:
            raise ValueError("This configuration is not available in this release.")
        self.requested_setting = setting
        setting = resolve_setting(setting) if _ACTIVE["setting"] is None else setting
        self.setting = setting
        apply_setting(setting)
        self.E = E = _configure()
        from gravitax._verbose import quiet_kernel_builds
        quiet_kernel_builds()
        self.donor = {k: float((donor or CENTRE)[k]) for k in SAMPLED}
        self.st = E.statics(self.donor)
        self.post = E.make_post(self.st)
        self.ell = np.arange(2, E.ELL_MAX + 1)
        self._runs, self._f64_runs = {}, {}
        self._f64_on = True

    def _kernels(self, B):
        E = self.E
        if B not in self._runs:
            if bool(E.CALL_PIPELINE) and B >= E.CALL_PIPELINE_BMIN:
                cb = E.call_bounds(B, E.CALL_PIPELINE, E.CALL_PIPELINE_FIRST)
                runs = {hi - lo: None for lo, hi in cb}
                self._runs[B] = ("pipeline", {sz: E.make_kernel(sz, route="plain") for sz in runs})
            else:
                self._runs[B] = ("single", E.make_kernel(B, route="plain"))
        return self._runs[B]

    def _compute(self, cols, f64: bool = False, device: bool = False) -> dict:
        """One batched call of the GPU route: the arrays of the batch driver (host numpy; device=True: JAX arrays on the GPU), status
        per cosmology (B, n_k), host numpy."""
        import jax
        E = self.E
        B = int(next(iter(cols.values())).shape[0])
        if f64:
            Bp = 1 << (B - 1).bit_length()
            th = _to_device({k: np.concatenate([cols[k], np.repeat(cols[k][-1:], Bp - B)]) for k in SAMPLED})
            kind, run = "single", self._f64_kernel(Bp)
        else:
            Bp = B
            th = _to_device({k: cols[k] for k in SAMPLED})
            kind, run = self._kernels(B)
        if kind == "pipeline":
            S, status, n_acc, n_rej, Dl = E.blk(E.call_pipelined(th, self.st["chi"], Bp, self.post, run))
        else:
            pr = E.blk(E.pre_chunked(th, self.st["chi"], Bp))
            S, status, n_acc, n_rej = E.blk(run(pr))
            pr_post = jax.device_put(pr, E._gpu_dev()) if E.E2E_KERNEL_DEVICE == "cpu" else pr
            Dl = E.blk(E.post_chunked(self.post, S, pr_post, Bp))
        idx = dict(tt_unlensed=0, ee_unlensed=1, te_unlensed=2, pp=3, **(dict(tt=4, ee=5, te=6, bb=7) if E.LENSED else {}))
        finite = _finite_rows(Dl, idx, B)                    # on the device: one small transfer, before the host copies
        get = (lambda x: x[:B]) if device else (lambda x: np.asarray(x)[:B])
        out = dict(pp=get(Dl[3]), status_lanes=np.asarray(status).reshape(Bp, -1)[:B],
                   tt_unlensed=get(Dl[0]), ee_unlensed=get(Dl[1]), te_unlensed=get(Dl[2]))
        if E.LENSED:
            out.update(tt=get(Dl[4]), ee=get(Dl[5]), te=get(Dl[6]), bb=get(Dl[7]))
        out["_finite"] = finite
        return out

    def _f64_kernel(self, B):
        """The float64 ODE kernel for batch size B."""
        E = self.E
        if B not in self._f64_runs:
            env = setting_environment(F64_SETTING)
            saved = (E.KPREC, E.RESIDUAL, _FACTOR["value"])
            try:
                E.KPREC = env.get("E2E_KERNEL_PRECISION") or None
                E.RESIDUAL = env.get("E2E_RESIDUAL") or None
                _FACTOR["value"] = float(env.get("GX_TOL_FACTOR") or E.GPU_API["preset_factor"])
                self._f64_runs[B] = E.make_kernel(B, route="plain")
            finally:
                E.KPREC, E.RESIDUAL, _FACTOR["value"] = saved
        return self._f64_runs[B]

    @staticmethod
    def _bad(out, arrays):
        bad = np.any(out["status_lanes"] != 0, axis=1)
        for k in arrays:
            bad |= ~_row_finite(out, k)
        return bad

    def __call__(self, params, unlensed: bool = False, device: bool = False) -> dict:
        cols = _theta(params)
        B = int(next(iter(cols.values())).shape[0])
        _memory_check(self.requested_setting, B, repr(self.requested_setting), "gravitax.gpu_spectra")
        if self.setting in BOX_SETTINGS and outside_box(cols):
            warnings.warn(f"gravitax.gpu_spectra: {outside_box(cols)} of {B} cosmologies lie outside the +-2 sigma Planck 2018 "
                          f"box, the supported range of the {self.setting!r} setting; use setting='analysis' for wider ranges",
                          RuntimeWarning, stacklevel=2)
        dk = {"device": True} if device else {}
        out = self._compute(cols, **dk)
        arrays = [k for k in ("tt", "ee", "te", "bb", "pp", "tt_unlensed", "ee_unlensed", "te_unlensed") if k in out]
        bad = self._bad(out, arrays)
        if bad.any() and self._f64_on and self.setting != F64_SETTING:
            out.pop("_finite", None)                            # the rows change below: finiteness is read again from the arrays
            # writable host copies (views of device arrays are read-only); device=True: the device arrays, updated with .at[].set
            cp = (lambda v: v) if device else np.array
            out = {k: (np.array(v) if k == "status_lanes" else cp(v)) for k, v in out.items()}
            idx = np.flatnonzero(bad)
            fb = {k: (np.array(v) if k == "status_lanes" else cp(v))
                  for k, v in self._compute({k: v[idx] for k, v in cols.items()}, f64=True, **dk).items() if k != "_finite"}
            still = self._bad(fb, arrays)
            if still.any() and idx.size > 1:
                for j in np.flatnonzero(still):
                    one = self._compute({k: v[idx[j:j + 1]] for k, v in cols.items()}, f64=True, **dk)
                    for k in arrays + ["status_lanes"]:
                        fb[k] = _set_rows(fb[k], j, one[k][0])
                still = self._bad(fb, arrays)
            for k in arrays + ["status_lanes"]:
                out[k] = _set_rows(out[k], idx, fb[k])
            warnings.warn(f"gravitax.gpu_spectra: {idx.size} of {B} cosmologies were evaluated with the float64 kernel",
                          RuntimeWarning, stacklevel=2)
        elif bad.any():
            warnings.warn(f"gravitax.gpu_spectra: {int(bad.sum())} of {B} cosmologies have status != 0 (see out['status'])", RuntimeWarning, stacklevel=2)
        status = out["status_lanes"].astype(bool).sum(axis=1).astype(np.int64)
        for k in arrays:
            status[~_row_finite(out, k) & (status == 0)] = -1
        res = dict(ell=self.ell, setting=self.setting, status=status,
                   **{k: out[k] for k in ("tt", "ee", "te", "bb", "pp") if k in out})
        if unlensed or "tt" not in out:
            res.update({k: out[k] for k in ("tt_unlensed", "ee_unlensed", "te_unlensed")})
        return res

def _mnu_options(env) -> dict | None:
    """The setting's massive-neutrino options: GX_MNU_OPTS (or MNU_OPTS_JSON), a JSON dict over the preset's options, resolved;
    None = the preset's options."""
    a, b = env.get("GX_MNU_OPTS"), env.get("MNU_OPTS_JSON")
    if a and b:
        raise ValueError("This configuration is not available in this release.")
    if not (a or b):
        return None
    from gravitax.gpu import mnu_e2e as ME
    from gravitax.solvers import resolve_mnu_options
    return resolve_mnu_options(dict(ME.preset_options(), **json.loads(a or b)))


def _mnu_tol_factor(env) -> float:
    """The C_l tolerance factor of a massive setting: under E2E_HIGHL=1 gravitax.gpu.highl's (E2E_HIGHL_TOL_FACTOR, else
    PRESET_TOL_FACTOR, else 0.1), as its drivers apply it; otherwise GX_TOL_FACTOR, else the preset's tolerance factor."""
    if env.get("E2E_HIGHL") == "1":
        return float(env.get("E2E_HIGHL_TOL_FACTOR") or env.get("PRESET_TOL_FACTOR") or 0.1)
    if env.get("GX_TOL_FACTOR"):
        return float(env["GX_TOL_FACTOR"])
    return float(json.load(open(Path(env.get("PRESET_DIR") or preset_dir()) / "preset.json"))["tolerance_factor"])


def _mnu_status_rows(diag, B, weyl_floor=None):
    """(B, n) per cosmology, 0 = ok: the recombination kernel's status, then one column per launch of the C_l modes and of the
    high-k Weyl modes, 1 where any of the cosmology's modes disagrees with its launch window: saves empty or filled, status 4
    (saves left to another launch) or 0, finite inside, as the window expects (mnu_two_launch._pattern_rows, the paper drivers'
    check per mode). A launch without per-mode flags counts its batch pattern: any bad mode marks every row. With the Weyl lane,
    a table start after weyl_floor marks the row."""
    cols = []
    if diag.get("rec_status") is not None:
        cols.append((np.asarray(diag["rec_status"]).reshape(B, 1) != 0).astype(np.int32))
    for lane in ("cl", "weyl"):
        d = diag.get(lane) or {}
        for i in ("1", "2", "3"):
            if d.get("status" + i) is None:
                continue
            bad = d.get("bad" + i)
            if bad is not None:
                cols.append(np.any(np.asarray(bad).reshape(B, -1), axis=1, keepdims=True).astype(np.int32))
            else:
                pb = (d.get("pattern") or {}).get("launch" + i)
                any_bad = True if pb is None else int(np.sum(np.asarray(pb))) > 0
                cols.append(np.full((B, 1), int(any_bad), np.int32))
        if lane == "weyl" and weyl_floor is not None and d.get("tau_tab0") is not None:
            tt = np.asarray(d["tau_tab0"], dtype=float)
            tt = np.broadcast_to(tt.reshape(-1)[:B] if tt.size >= B else np.full(B, tt.max()), (B,))
            cols.append((tt > weyl_floor).astype(np.int32).reshape(B, 1))
    return np.concatenate(cols, axis=1)


_MASSIVE_STATICS = {}


class GPUMassiveSpectra:
    """Batched lensed CMB spectra with massive neutrinos on the GPU at one named setting ('default', 'balanced' or
    'accurate_cmb'; module docstring). num_massive_nu: 1 (one massive state) or 3 (three degenerate states); the sum of the
    masses is an input per cosmology ('mnu', eV). Build once per process; call with batches of any size B (one kernel is
    compiled per B)."""

    def __init__(self, setting: str = "default", num_massive_nu: int = 1, donor: dict | None = None):
        if setting not in MASSIVE_SETTINGS or int(num_massive_nu) not in (1, 3):
            raise ValueError("This configuration is not available in this release.")
        self.requested_setting = setting
        name = MASSIVE_SETTINGS[setting]
        name = resolve_setting(name) if _ACTIVE["setting"] is None else name
        self.setting = name
        apply_setting(name)
        self.E = E = _configure()
        from gravitax._verbose import quiet_kernel_builds
        quiet_kernel_builds()
        from gravitax.gpu import mnu_e2e as ME
        self.donor = {k: float((donor or CENTRE)[k]) for k in SAMPLED}
        key = tuple(sorted(self.donor.items()))
        if key not in _MASSIVE_STATICS:                 # the shared tables, for both state counts
            st = E.statics(self.donor)
            _MASSIVE_STATICS[key] = (st, E.make_post(st))
        self.st, self.post = _MASSIVE_STATICS[key]
        self.num_massive_nu = int(num_massive_nu)
        self.opts = _mnu_options(os.environ)
        self.tol_factor = _mnu_tol_factor(os.environ)
        self.ms = ME.MassiveSpectra(self.num_massive_nu, lanes=("cl",), st=self.st, post=self.post,
                                    cl_tol_factor=self.tol_factor, opts=self.opts)
        self.ell = np.arange(2, E.ELL_MAX + 1)
        self._f64 = None
        self._f64_on = True

    def _f64_ms(self):
        """The float64 re-run: the same options and statics, every kernel launch in float64, at the tolerance factor of
        F64_MASSIVE_SETTING."""
        if self._f64 is None:
            from gravitax.gpu import mnu_e2e as ME
            env = setting_environment(F64_MASSIVE_SETTING)
            self._f64 = ME.MassiveSpectra(self.num_massive_nu, lanes=("cl",), st=self.st, post=self.post,
                                          cl_tol_factor=_mnu_tol_factor(env),
                                          opts=self.opts, kernel_variants={})
        return self._f64

    def _compute(self, cols, f64: bool = False) -> dict:
        """One batched call: the eight spectra (host numpy) and the statuses per cosmology (B, n)."""
        import jax.numpy as jnp
        B = int(cols["mnu"].shape[0])
        Bp = (1 << (B - 1).bit_length()) if f64 else B
        th = {k: jnp.asarray(np.concatenate([v, np.repeat(v[-1:], Bp - B)])) for k, v in cols.items()}
        o = (self._f64_ms() if f64 else self.ms)(th)
        Dl = [np.asarray(x)[:B] for x in o["cl"]]
        return dict(tt_unlensed=Dl[0], ee_unlensed=Dl[1], te_unlensed=Dl[2], pp=Dl[3], tt=Dl[4], ee=Dl[5], te=Dl[6], bb=Dl[7],
                    status_lanes=_mnu_status_rows(o["diag"], Bp, getattr(self._f64_ms() if f64 else self.ms, "weyl_floor", None))[:B])

    def __call__(self, params, unlensed: bool = False) -> dict:
        cols = _theta(params, mnu=True)
        B = int(cols["mnu"].shape[0])
        _memory_check("massive:" + self.requested_setting, B, f"{self.requested_setting!r} (massive neutrinos)",
                      "gravitax.gpu_spectra")
        if self.requested_setting in BOX_SETTINGS and outside_box(cols):
            warnings.warn(f"gravitax.gpu_spectra: {outside_box(cols)} of {B} cosmologies lie outside the +-2 sigma Planck 2018 "
                          f"box, the supported range of the {self.requested_setting!r} setting; use setting='accurate_cmb' for wider ranges",
                          RuntimeWarning, stacklevel=2)
        n_m = int(np.sum((cols["mnu"] < MNU_RANGE[0]) | (cols["mnu"] > MNU_RANGE[1])))
        if n_m:
            warnings.warn(f"gravitax.gpu_spectra: {n_m} of {B} cosmologies have mnu outside the supported range "
                          f"{MNU_RANGE[0]:g} to {MNU_RANGE[1]:g} eV", RuntimeWarning, stacklevel=2)
        out = self._compute(cols)
        arrays = ["tt", "ee", "te", "bb", "pp", "tt_unlensed", "ee_unlensed", "te_unlensed"]
        bad = GPUSpectra._bad(out, arrays)
        if bad.any() and self._f64_on:
            out = {k: np.array(v) for k, v in out.items()}
            idx = np.flatnonzero(bad)
            fb = self._compute({k: v[idx] for k, v in cols.items()}, f64=True)
            for k in arrays + ["status_lanes"]:
                out[k][idx] = fb[k]
            warnings.warn(f"gravitax.gpu_spectra: {idx.size} of {B} cosmologies were evaluated with the float64 kernel",
                          RuntimeWarning, stacklevel=2)
        bad = GPUSpectra._bad(out, arrays)
        if bad.any():
            warnings.warn(f"gravitax.gpu_spectra: {int(bad.sum())} of {B} cosmologies have status != 0 (see out['status'])",
                          RuntimeWarning, stacklevel=2)
        status = out["status_lanes"].astype(bool).sum(axis=1).astype(np.int64)
        for k in arrays:
            status[~np.all(np.isfinite(out[k]), axis=1) & (status == 0)] = -1
        res = dict(ell=self.ell, setting={v: k for k, v in MASSIVE_SETTINGS.items()}[self.setting],
                   num_massive_nu=self.num_massive_nu, status=status,
                   **{k: out[k] for k in ("tt", "ee", "te", "bb", "pp")})
        if unlensed:
            res.update({k: out[k] for k in ("tt_unlensed", "ee_unlensed", "te_unlensed")})
        return res


def gpu_spectra(params, setting: str = "default", unlensed: bool = False, device: bool = False, num_massive_nu: int = 1) -> dict:
    """Lensed TT, EE, TE (and BB) D_l [muK^2] and [L(L+1)]^2 C_L^phiphi / 2pi for a batch of cosmologies on one GPU, at the
    named setting ('default': the fastest, supported in the +-2 sigma Planck 2018 box). params: a dict of arrays with keys
    omega_b_h2, omega_c_h2, h, n_s, A_s, tau_reion (or a list of such dicts, or an array (B, 6) in that order).
    Massive neutrinos: add the key 'mnu', the sum of the neutrino masses in eV (a dict of arrays or a list of dicts), at the
    settings 'default', 'balanced' or 'accurate_cmb'; num_massive_nu = 1 (one massive state, default) or 3 (three degenerate
    states). The supported range of mnu is 0 to 0.3 eV.
    Returns a dict with ell (2 .. l_max), tt, ee, te, bb, pp of shape (B, n_ell), status (B,): 0 for every cosmology.
    device=True: the spectra stay on the GPU as JAX arrays (no copy to the host); ell, setting and status are NumPy as before
    (massless neutrinos).
    One setting per process (with or without massive neutrinos); the first call builds the shared tables and compiles. See
    gravitax.gpu_api."""
    if _has_mnu(params):
        if setting not in MASSIVE_SETTINGS or device:
            raise ValueError("This configuration is not available in this release.")
        key = ("mnu", setting, int(num_massive_nu))
        if key not in _INSTANCES:
            _INSTANCES[key] = GPUMassiveSpectra(setting, num_massive_nu)
        return _INSTANCES[key](params, unlensed=unlensed)
    if int(num_massive_nu) != 1:
        raise ValueError("num_massive_nu needs params with 'mnu'")
    if setting not in _INSTANCES:
        _INSTANCES[setting] = GPUSpectra(setting)
    return _INSTANCES[setting](params, unlensed=unlensed, device=device)


