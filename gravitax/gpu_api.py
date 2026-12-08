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
around the Planck 2018 means), "balanced" (tolerance factor 1, same box, float64 kernel), "analysis" (the base preset alone,
the whole prior range), "accurate_cmb" (CMB spectra to l = 5000, the whole prior range). Any other name raises
(available_settings() lists these four). Massless neutrinos, N_eff 3.044, T_CMB 2.7255 K, Y_He 0.245, k_pivot 0.05 /Mpc.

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
BOX_SETTINGS = ("default", "balanced")              # supported in the +-2 sigma box around the Planck 2018 means
SPECTRA_SETTINGS = ("default", "balanced", "analysis", "accurate_cmb")   # the settings gpu_spectra runs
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
    return ("analysis",) + tuple(sorted(p.stem for p in SETTINGS_DIR.glob("*.env")))


def setting_environment(name: str) -> dict:
    """The environment variables of a named setting: the base preset file, then settings/<name>.env ('analysis': the base preset alone),
    sourced by bash in a clean environment. Returns {name: value}."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name or ""):
        raise ValueError(f"setting {name!r}: expected one of {_setting_files()}")
    f = None if name == "analysis" else SETTINGS_DIR / f"{name}.env"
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


def resolve_setting(name: str, has_float32=None) -> str:
    """The setting that will run. The float32 settings (E2E_KERNEL_PRECISION=float32, as the default setting) need a gradsolve
    with the float32 kernel. has_float32: None = engine_has_float32()."""
    if has_float32 is None:
        has_float32 = engine_has_float32()
        if has_float32 is None:
            raise RuntimeError("gravitax.gpu_api: no GPU engine found: the GPU route needs gradsolve >= 0.5.0 with its CUDA "
                               "module (gradsolve/cuda): pip install 'gradsolve>=0.5.0'")
    if setting_environment(name).get("E2E_KERNEL_PRECISION") != "float32" or has_float32:
        return name
    fix = "pip install 'gradsolve>=0.5.0'"
    if name == "default":
        warnings.warn(f"gravitax.gpu_api: the 'default' setting needs a gradsolve with the float32 kernel; "
                      f"running with the 'balanced' setting. Install: {fix}",
                      RuntimeWarning, stacklevel=3)
        return "balanced"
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
    os.environ.update(env)
    _reread_import_time()                                                 # the variables gravitax read at its import
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    if shutil.which("nvcc") is None and Path("/usr/local/cuda/bin/nvcc").exists():   # gradsolve compiles its kernels
        os.environ["PATH"] = "/usr/local/cuda/bin" + os.pathsep + os.environ.get("PATH", "")
    _ACTIVE["setting"] = name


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
    assert lens_batch or not (lens_lloop or lens_pallas), "GX_LENS_LLOOP / GX_LENS_PALLAS need GX_LENS_BATCH=1"
    assert not (lens_pallas and lens_lloop), "GX_LENS_PALLAS and GX_LENS_LLOOP exclude each other"
    if tridiag:
        from gravitax import spline as _spline
        assert tridiag in ("lax", "pcr"), tridiag
        _spline._TRIDIAG = tridiag
    from gravitax.gpu import e2e_kernel as E
    if os.environ.get("E2E_HIGHL") == "1":           # the l <= 5000 option (accurate settings), before any trace
        from gravitax.gpu import highl as _hl
        cache = Path(os.environ.get("BOLTZMANN_CACHE_DIR") or Path.home() / ".cache" / "boltzmann_jax") / "gpu_api_highl"
        cache.mkdir(parents=True, exist_ok=True)
        _hl.apply(str(cache))
    import jax
    import jax.numpy as jnp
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
    from gravitax import los_integration as _li
    _orig_bt = E._tabulate_jl

    def _bt_disk(ells, x_max, dx, dtype=None):        # write the Bessel tables to the disk cache after a build
        out = _orig_bt(ells, x_max, dx, dtype)
        if _li.LAST_BESSEL_BUILD.get("source") not in ("disk", "disk_superset", "memory") and dtype in (None, np.float64):
            xmc = max(np.ceil(x_max / _li.JL_XMAX_ROUNDING) * _li.JL_XMAX_ROUNDING, x_max + dx)
            key = _li._bessel_cache_key(np.asarray(ells), xmc, dx)
            if not (_li._bessel_disk_cache_dir() / f"{key}.npz").exists():
                os.makedirs(_li._bessel_disk_cache_dir(), exist_ok=True)
                _li._bessel_disk_save(key, out, ells_compute=np.asarray(ells))
        return out

    E._tabulate_jl = _bt_disk
    post_chunk = int(os.environ.get("GX_POST_CHUNK") or 0)
    assert not int(os.environ.get("E2E_CHUNK") or 0), "This configuration is not available in this release."
    chunks = {}

    def _oom(e):
        return "RESOURCE_EXHAUSTED" in str(e) or "out of memory" in str(e).lower()

    def _post_chunked(post, S, pr, B):                 # chunked post stage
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
                if fixed or not _oom(e) or not c or c <= 1:
                    raise
                c = (B if c > B else c) // 2
        if not fixed:
            chunks[B] = c if c and B > c else 0
        return out

    E.post_chunked = _post_chunked
    E.post_chunk_for = lambda B: chunks.get(B, post_chunk)
    E.GPU_API = dict(setting=_ACTIVE["setting"], tolerance_factor=factor, tols_file=tols, preset_factor=float(preset["tolerance_factor"]))
    _ACTIVE["E"] = E
    return E


def _theta(params):
    """{name: (B,) float64} from a dict of arrays (keys SAMPLED), a list of such dicts, or a (B, 6) array in SAMPLED order."""
    if isinstance(params, dict):
        cols = {k: np.atleast_1d(np.asarray(params[k], dtype=np.float64)) for k in SAMPLED}
    elif isinstance(params, (list, tuple)) and params and isinstance(params[0], dict):
        cols = {k: np.asarray([float(p[k]) for p in params], dtype=np.float64) for k in SAMPLED}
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
    return cols


def outside_box(cols, n_sigma=2.0):
    """Number of cosmologies outside the n_sigma box around the Planck 2018 means."""
    out = np.zeros(next(iter(cols.values())).shape[0], dtype=bool)
    for k, (m, s) in PLANCK18_MEAN_SIGMA.items():
        out |= np.abs(cols[k] - m) > n_sigma * s * (1 + 1e-9)
    return int(out.sum())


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

    def _compute(self, cols, f64: bool = False) -> dict:
        """One batched call of the GPU route: the arrays of the batch driver (host numpy), status per cosmology (B, n_k)."""
        import jax
        import jax.numpy as jnp
        E = self.E
        B = int(next(iter(cols.values())).shape[0])
        if f64:
            Bp = 1 << (B - 1).bit_length()
            th = {k: jnp.asarray(np.concatenate([cols[k], np.repeat(cols[k][-1:], Bp - B)])) for k in SAMPLED}
            kind, run = "single", self._f64_kernel(Bp)
        else:
            Bp = B
            th = {k: jnp.asarray(cols[k]) for k in SAMPLED}
            kind, run = self._kernels(B)
        if kind == "pipeline":
            S, status, n_acc, n_rej, Dl = E.blk(E.call_pipelined(th, self.st["chi"], Bp, self.post, run))
        else:
            pr = E.blk(E.pre_chunked(th, self.st["chi"], Bp))
            S, status, n_acc, n_rej = E.blk(run(pr))
            pr_post = jax.device_put(pr, E._gpu_dev()) if E.E2E_KERNEL_DEVICE == "cpu" else pr
            Dl = E.blk(E.post_chunked(self.post, S, pr_post, Bp))
        out = dict(pp=np.asarray(Dl[3])[:B], status_lanes=np.asarray(status).reshape(Bp, -1)[:B],
                   tt_unlensed=np.asarray(Dl[0])[:B], ee_unlensed=np.asarray(Dl[1])[:B], te_unlensed=np.asarray(Dl[2])[:B])
        if E.LENSED:
            out.update(tt=np.asarray(Dl[4])[:B], ee=np.asarray(Dl[5])[:B], te=np.asarray(Dl[6])[:B], bb=np.asarray(Dl[7])[:B])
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
            bad |= ~np.all(np.isfinite(out[k]), axis=1)
        return bad

    def __call__(self, params, unlensed: bool = False) -> dict:
        cols = _theta(params)
        B = int(next(iter(cols.values())).shape[0])
        if self.setting in BOX_SETTINGS and outside_box(cols):
            warnings.warn(f"gravitax.gpu_spectra: {outside_box(cols)} of {B} cosmologies lie outside the +-2 sigma Planck 2018 "
                          f"box, the supported range of the {self.setting!r} setting; use setting='analysis' for wider ranges",
                          RuntimeWarning, stacklevel=2)
        out = self._compute(cols)
        arrays = [k for k in ("tt", "ee", "te", "bb", "pp", "tt_unlensed", "ee_unlensed", "te_unlensed") if k in out]
        bad = self._bad(out, arrays)
        if bad.any() and self._f64_on and self.setting != F64_SETTING:
            out = {k: np.array(v) for k, v in out.items()}      # writable copies (views of device arrays are read-only)
            idx = np.flatnonzero(bad)
            fb = {k: np.array(v) for k, v in self._compute({k: v[idx] for k, v in cols.items()}, f64=True).items()}
            still = self._bad(fb, arrays)
            if still.any() and idx.size > 1:
                for j in np.flatnonzero(still):
                    one = self._compute({k: v[idx[j:j + 1]] for k, v in cols.items()}, f64=True)
                    for k in arrays + ["status_lanes"]:
                        fb[k][j] = one[k][0]
                still = self._bad(fb, arrays)
            for k in arrays + ["status_lanes"]:
                out[k][idx] = fb[k]
            warnings.warn(f"gravitax.gpu_spectra: {idx.size} of {B} cosmologies were evaluated with the float64 kernel",
                          RuntimeWarning, stacklevel=2)
        elif bad.any():
            warnings.warn(f"gravitax.gpu_spectra: {int(bad.sum())} of {B} cosmologies have status != 0 (see out['status'])", RuntimeWarning, stacklevel=2)
        status = out["status_lanes"].astype(bool).sum(axis=1).astype(np.int64)
        for k in arrays:
            status[~np.all(np.isfinite(out[k]), axis=1) & (status == 0)] = -1
        res = dict(ell=self.ell, setting=self.setting, status=status,
                   **{k: out[k] for k in ("tt", "ee", "te", "bb", "pp") if k in out})
        if unlensed or "tt" not in out:
            res.update({k: out[k] for k in ("tt_unlensed", "ee_unlensed", "te_unlensed")})
        return res

def gpu_spectra(params, setting: str = "default", unlensed: bool = False) -> dict:
    """Lensed TT, EE, TE (and BB) D_l [muK^2] and [L(L+1)]^2 C_L^phiphi / 2pi for a batch of cosmologies on one GPU, at the
    named setting ('default': the fastest, supported in the +-2 sigma Planck 2018 box). params: a dict of arrays with keys
    omega_b_h2, omega_c_h2, h, n_s, A_s, tau_reion (or a list of such dicts, or an array (B, 6) in that order).
    Returns a dict with ell (2 .. l_max), tt, ee, te, bb, pp of shape (B, n_ell), status (B,): 0 for every cosmology.
    One setting per process; the first call builds the shared tables and compiles. See gravitax.gpu_api."""
    if setting not in _INSTANCES:
        _INSTANCES[setting] = GPUSpectra(setting)
    return _INSTANCES[setting](params, unlensed=unlensed)


