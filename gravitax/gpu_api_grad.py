"""Value and Jacobian of the lensed CMB spectra on one NVIDIA GPU at the derivative settings of GRAVITAX 1.0.

    from gravitax.gpu_api_grad import gpu_derivatives
    out = gpu_derivatives({"omega_b_h2": [...], "omega_c_h2": [...], "h": [...], "n_s": [...], "A_s": [...], "tau_reion": [...]})
    out["tt"], out["ee"], out["te"], out["bb"]   # lensed D_l = l(l+1) C_l / 2pi [muK^2], (B, n_ell), at out["ell"] = 2 .. 2500
    out["pp"]                                    # [L(L+1)]^2 C_L^phiphi / 2pi, same shape
    out["d_tt"], ..., out["d_pp"], out["d_bb"]   # (B, 5, n_ell): their derivatives along out["directions"] =
                                                 # ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s"), logA = ln(1e10 A_s)
    out["status"]                                # (B,) int: 0 for every cosmology

Input as gravitax.gpu_spectra (gravitax.gpu_api._theta): a dict of arrays with the keys omega_b_h2, omega_c_h2, h, n_s, A_s,
tau_reion, a list of such dicts, or an array (B, 6) in that order.

What it runs. The matched (derivatives) setting, massless neutrinos: gradsolve's C_l tangent kernel
(in-kernel sensitivities in omega_b h^2, omega_c h^2 and h: three tangents), the pre stage and its jvp on the CPU
cores (gradsolve's recombination tangent kernel), the batched line-of-sight jvp and the lensing jvp, with ln A_s and n_s
added after the solve. The call path
covers the builds, the statics, and the line-of-sight and lensing jvp. The returned arrays are
tt, ee, te, bb, pp (= dl_tt_lensed, dl_ee_lensed, dl_te_lensed, dl_bb_lensed, dl_pp) and d_* (their Jacobian rows). Outside the +-2 sigma box a
RuntimeWarning is raised, as gpu_spectra does for its box settings.

Settings (setting=): "default_derivatives" (valid at every B), "default_derivatives_b1"
(warp-layout tangent build, intended for B 1), "default_derivatives_b512" (shared-primal build with a fixed table
end and late tangent starts, intended for B 512). Range: the +-2 sigma box around the Planck 2018 means (as gpu_spectra's
'default'). Massless neutrinos, N_eff 3.044, T_CMB 2.7255 K, Y_He 0.245, k_pivot 0.05 /Mpc.

One setting per process. gravitax.gpu.e2e_kernel and gravitax.gpu.pre_tangents read their configuration from the environment
when they are imported; the first GPUDerivatives (or gpu_derivatives call) fixes the setting and the kernel device of the
process.
The environment is put in place in this order, before those modules are imported:
  1. gravitax.gpu_api.apply_setting(setting): preset.env, then gravitax/data/gpu_settings/settings/<setting>.env, both
     sourced by bash (every E2E_/GX_/MNU_/PKO_/PK_/CMB_/PRESET_/HIGHL_/PRE_ variable already in the environment is removed first,
     except E2E_ENGINE_DIR).
  2. the variables derived by route_environment:
       GX_GRAD_SETTINGS              the settings file
       GX_GRAD_TOL_FACTOR            = GX_TOL_FACTOR when the setting has one (1 for the three settings); tol_factor= sets
                                     both GX_TOL_FACTOR and GX_GRAD_TOL_FACTOR
       PRE_REC                       kernel (E2E_REC=gpu), else jax
       E2E_PRE_DEVICE                GX_GRAD_PRE_DEVICE of the setting, else cpu
       E2E_KERNEL_DEVICE             kernel_device: gpu (cpu for a test run, which also sets JAX_PLATFORMS=cpu and
                                     CUDA_VISIBLE_DEVICES='', and jax's jax_platforms option: jax is already imported)
       E2E_ENGINE_DIR                = GRADSOLVE_DIR when it is set (a gradsolve checkout or export, put first on sys.path)
       XLA_PYTHON_CLIENT_*            the setting's values (the caller's own values win); the route adds none, so XLA's
                                     defaults apply (BFC allocator, preallocated)
       GRADSOLVE_CPU_THREADS         when PRE_REC=kernel and E2E_PRE_DEVICE=cpu: kept if set, else the usable cores
                                     (os.sched_getaffinity)
       OMP_NUM_THREADS               same condition: kept if set, else 1
  3. kernel_device="cpu" only: GX_GRAD_LENS_PALLAS is removed (the per-cosmology
     lensing jvp runs instead).
  4. three module variables that 'import gravitax' reads from the environment before step 1 can run are read again from
     the applied environment, as an import under it would have read them (each is used at trace time only):
     gravitax.perturbations._TAB_TAU_END (E2E_TAB_TAU_END, set by default_derivatives_b512), gravitax.perturbations._OPAC_HE2
     (E2E_OPAC_HE2) and gravitax.background._QUAD_PANELS (GX_BG_QUAD_PANELS).
Reproducibility. Results are reproducible for identical settings.

Requirements: as gravitax.gpu_api (Linux, one NVIDIA GPU, CUDA 12 with nvcc), and a gradsolve whose C_l tangent build has
the options of the settings (lu_reciprocal, fuse_start, tan_check, shared_primal, tan_late, layout='warp' with tangents).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

from gravitax import gpu_api as API

PARAMS = ("omega_b_h2", "omega_c_h2", "h", "ln10^10A_s", "n_s", "tau_reion")     # theta order (PARAMS)
DIRECTION_NAMES = {"ln10^10A_s": "logA"}                                          # output names of PARAMS where they differ
SETTINGS = ("default_derivatives", "default_derivatives_b1", "default_derivatives_b512", "balanced_derivatives", "balanced_derivatives_b512")
F64_SETTING, F64_TOL_FACTOR = "default_derivatives", 0.1
_F64_CHILD = "import sys; from gravitax.gpu_api_grad import _f64_main; _f64_main(sys.argv[1:])"
ELL_MAX = 2500
SPECTRA = {"tt": "dl_tt_lensed", "ee": "dl_ee_lensed", "te": "dl_te_lensed", "bb": "dl_bb_lensed", "pp": "dl_pp"}   # key: output name
NAMES = ("dl_tt", "dl_ee", "dl_te", "dl_pp", "dl_tt_lensed", "dl_ee_lensed", "dl_te_lensed", "dl_bb_lensed")   # output names
# modules that read the route's configuration from the environment when imported: must not be imported before the setting
ENV_MODULES = ("gravitax.gpu.e2e_kernel", "gravitax.gpu.pre_tangents", "gravitax.gpu.pk_d1_problem", "gravitax.gpu.highl",
               "gravitax.gpu.mnu_e2e", "gravitax.kernel_spec")
# step 4 of the module docstring: (module, variable, its import-time reading of the environment)
REREAD = (("gravitax.perturbations", "_TAB_TAU_END",
           lambda env: float(env["E2E_TAB_TAU_END"]) if env.get("E2E_TAB_TAU_END") else None),
          ("gravitax.perturbations", "_OPAC_HE2", lambda env: env.get("E2E_OPAC_HE2", "1") != "0"),
          ("gravitax.background", "_QUAD_PANELS", lambda env: env.get("GX_BG_QUAD_PANELS", "1") != "0"))
_STATE = {"key": None, "env": None, "route": None}
_INSTANCES = {}


def _api():
    return API


def usable_cores():
    """The cores this process may run on."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def route_environment(setting, kernel_device="gpu", base=None, settings_env=None, tol_factor=None):
    """The environment of the route (pure: os.environ is not changed): the setting's variables (gpu_api.setting_environment,
    or settings_env) and those derived from them (step 2 of the module docstring).
    base: the caller's environment, where GRADSOLVE_DIR, GRADSOLVE_CPU_THREADS and OMP_NUM_THREADS are read (default os.environ)."""
    if setting not in SETTINGS:
        raise ValueError(f"gpu_derivatives: setting {setting!r}; expected one of {SETTINGS}")
    if kernel_device not in ("gpu", "cpu"):
        raise ValueError(f"gpu_derivatives: kernel_device {kernel_device!r}; 'gpu' (or 'cpu' for a test run)")
    api = _api()
    base = os.environ if base is None else base
    env = dict(api.setting_environment(setting) if settings_env is None else settings_env)
    out = dict(env)
    out["GX_GRAD_SETTINGS"] = str(api.SETTINGS_DIR / f"{setting}.env")
    if env.get("GX_TOL_FACTOR"):
        out["GX_GRAD_TOL_FACTOR"] = env["GX_TOL_FACTOR"]
    if tol_factor is not None:          # settings file ending in 'export GX_TOL_FACTOR=<tol_factor>'
        out["GX_TOL_FACTOR"] = out["GX_GRAD_TOL_FACTOR"] = format(float(tol_factor), "g")
    out["PRE_REC"] = "kernel" if (env.get("E2E_REC") or "segscan") == "gpu" else "jax"
    out["E2E_PRE_DEVICE"] = env.get("GX_GRAD_PRE_DEVICE") or "cpu"
    out["E2E_KERNEL_DEVICE"] = kernel_device
    if kernel_device == "cpu":
        out["JAX_PLATFORMS"], out["CUDA_VISIBLE_DEVICES"] = "cpu", ""
    if base.get("GRADSOLVE_DIR"):
        out["E2E_ENGINE_DIR"] = base["GRADSOLVE_DIR"]
    out.update({k: base[k] for k in out if k.startswith(api._MEMORY_VARS) and k in base})   # the caller's memory variables win
    out["E2E_LABEL"] = (f"gravitax.gpu_derivatives: value + Jacobian (settings {setting}; tolerance factor "
                        f"{out.get('GX_GRAD_TOL_FACTOR') or env.get('PRESET_TOL_FACTOR')}; PRE_REC={out['PRE_REC']})")
    if out["PRE_REC"] == "kernel" and out["E2E_PRE_DEVICE"] == "cpu":
        out["GRADSOLVE_CPU_THREADS"] = base.get("GRADSOLVE_CPU_THREADS") or str(usable_cores())
        out["OMP_NUM_THREADS"] = base.get("OMP_NUM_THREADS") or "1"
    return out


def cpu_overrides(kernel_device):
    """Step 3 of the module docstring: {name: None (removed)} for a CPU test run, {} on the GPU."""
    return {"GX_GRAD_LENS_PALLAS": None} if kernel_device == "cpu" else {}


def _jax_backends_started():
    try:
        from jax._src import xla_bridge
        return bool(getattr(xla_bridge, "_backends", None))
    except Exception:  # noqa: BLE001
        return False


def apply_environment(setting, kernel_device="gpu", tol_factor=None):
    """Steps 1-4 of the module docstring, once per process; the same (setting, kernel_device) again is a no-op, another
    one raises. Returns the applied variables (the route's environment after step 3)."""
    key = (setting, kernel_device, None if tol_factor is None else float(tol_factor))
    if _STATE["key"] is not None:
        if _STATE["key"] != key:
            raise RuntimeError(f"gravitax.gpu_derivatives: this process runs setting {_STATE['key'][0]!r} with the kernel on "
                               f"{_STATE['key'][1]!r}; one route per process: start a new process for {key}")
        return _STATE["env"]
    pre = [m for m in ENV_MODULES if m in sys.modules]
    if pre:
        raise RuntimeError(f"gravitax.gpu_derivatives: {pre} already imported, under an environment this module did not set "
                           "(they read the route's configuration when imported): call gpu_derivatives / GPUDerivatives "
                           "first, in a new process")
    eng = os.environ.get("GRADSOLVE_DIR") or ""
    if eng and "gradsolve" in sys.modules:
        f = os.path.realpath(getattr(sys.modules["gradsolve"], "__file__", "") or "")
        if not f.startswith(os.path.realpath(eng) + os.sep):
            raise RuntimeError(f"gravitax.gpu_derivatives: GRADSOLVE_DIR={eng} but gradsolve is already imported from {f}")
    if kernel_device == "cpu" and _jax_backends_started():
        import jax
        if jax.devices()[0].platform != "cpu":
            raise RuntimeError("gravitax.gpu_derivatives(kernel_device='cpu'): JAX has already started on a GPU; new process")
    env = route_environment(setting, kernel_device, tol_factor=tol_factor)
    if env.get("GX_GRAD_PK", "1") == "1":
        raise ValueError("This configuration is not available in this release.")
    _api().apply_setting(setting)       # step 1
    for k, v in env.items():            # step 2 (with the setting's own variables, unchanged)
        os.environ[k] = v
    applied = dict(env)
    for k, v in cpu_overrides(kernel_device).items():   # step 3
        if v is None:
            applied.pop(k, None)
            os.environ.pop(k, None)
        else:
            applied[k] = os.environ[k] = v
    if kernel_device == "cpu" and not _jax_backends_started():
        import jax                      # jax read JAX_PLATFORMS when 'import gravitax' imported it, before step 2
        jax.config.update("jax_platforms", "cpu")
    if eng and eng not in sys.path:
        sys.path.insert(0, eng)
    for mod, name, read in REREAD:      # step 4
        if mod in sys.modules:
            setattr(sys.modules[mod], name, read(os.environ))
    _STATE["key"], _STATE["env"] = key, applied
    return applied


def to_theta(params):
    """gpu_spectra's input, normalised by gpu_api._theta (a dict of arrays with the keys SAMPLED = omega_b_h2, omega_c_h2, h,
    n_s, A_s, tau_reion, a list of such dicts, or an array (B, 6) in that order) -> (theta, cols): theta (B, 6) float64 in
    the order PARAMS, with ln10^10A_s = ln(1e10 A_s); cols the
    {name: (B,)} of gpu_api._theta."""
    cols = API._theta(params)
    if np.any(cols["A_s"] <= 0):
        raise ValueError("params: A_s must be positive")
    theta = np.stack([cols["omega_b_h2"], cols["omega_c_h2"], cols["h"], np.log(1e10 * cols["A_s"]), cols["n_s"],
                      cols["tau_reion"]], axis=1).astype(np.float64)
    return theta, cols


def status_lanes(st, B):
    """(B, N_K): the kernel status of each cosmology's modes (trajectories b * N_K + k, the caller's order)."""
    return np.asarray(st).reshape(B, -1)


def cosmology_status(lanes):
    """(B,) int64: 0 for every cosmology (gpu_spectra's status)."""
    return (np.asarray(lanes) != 0).sum(axis=1).astype(np.int64)


def assemble_output(ell, vals, jacs, avail, status, setting, info):
    """The returned dict, gpu_spectra's convention (one small function). vals / jacs: the arrays by name, (B, n) and
    (B, 6, n) in PARAMS order; the derivatives keep the computed columns (avail)."""
    cols = [i for i, a in enumerate(avail) if a]
    out = dict(ell=ell)
    out.update({k: vals[n] for k, n in SPECTRA.items()})
    out.update({f"d_{k}": jacs[n][:, cols] for k, n in SPECTRA.items()})
    out.update(directions=tuple(DIRECTION_NAMES.get(PARAMS[i], PARAMS[i]) for i in cols), status=status,
               setting=setting, info=info)
    return out


def _is_oom(e):
    s = str(e)
    return "RESOURCE_EXHAUSTED" in s or "out of memory" in s.lower() or "OUT_OF_MEMORY" in s


class _Route:
    """The setup of the route and its call path, built once per process on the applied environment."""

    def __init__(self, env, kernel_device, donor):
        self.env = env
        # ---- environment asserts -----------------------------------------------------------------------------------------
        if not (os.environ.get("E2E_PRE_DEVICE") in ("cpu", "gpu")):
            raise AssertionError("E2E_PRE_DEVICE: cpu or gpu")
        self.REC = os.environ.get("E2E_REC", "segscan")
        if not (os.environ.get("PRE_REC", "jax") == {"segscan": "jax", "gpu": "kernel"}[self.REC]):
            raise AssertionError(f"PRE_REC={os.environ.get('PRE_REC', 'jax')} does not match E2E_REC={self.REC}")
        if not (os.environ.get("E2E_LENSED") == "1" and os.environ.get("E2E_PP_LIMBER") == "1"):
            raise AssertionError("settings file not applied")
        if not (not os.environ.get("PK_TOL_FACTOR")):
            raise AssertionError("PK_TOL_FACTOR would scale the P(k) tolerances a second time")
        if not (not int(os.environ.get("E2E_CHUNK") or 0)):
            raise NotImplementedError("This configuration is not available in this release.")
        if not (os.environ.get("E2E_HIGHL") != "1"):
            raise NotImplementedError("This configuration is not available in this release.")
        self.SETTINGS = os.environ.get("GX_GRAD_SETTINGS") or None
        self.FACTOR = float(os.environ.get("GX_GRAD_TOL_FACTOR") or os.environ["PRESET_TOL_FACTOR"])
        if not (self.SETTINGS or self.FACTOR == 0.1):
            raise AssertionError(self.FACTOR)
        if not (os.environ.get("GX_GRAD_PK", "1") == "0"):
            raise NotImplementedError("This configuration is not available in this release.")
        self.POST_CHUNK0 = int(os.environ.get("GX_GRAD_POST_CHUNK") or 0)
        self.HOST_FROM = int(os.environ.get("GX_GRAD_HOST_FROM") or 10 ** 9)
        self.LAYOUTS = ("engine", "devraw", "host")    # the kernel output path
        self.LAYOUT0 = os.environ.get("GX_GRAD_LAYOUT") or "engine"
        if not (self.LAYOUT0 in self.LAYOUTS):
            raise AssertionError(self.LAYOUT0)
        self.DIRS_PER_CALL = int(os.environ.get("GX_GRAD_DIRS_PER_CALL") or 6)
        self.GRAD_DIRS = os.environ.get("GX_GRAD_DIRS") or "nt4"
        if not (self.GRAD_DIRS in ("nt4", "nt3")):
            raise AssertionError(self.GRAD_DIRS)
        self.LENS_PALLAS = (tuple(int(x) for x in os.environ["GX_GRAD_LENS_PALLAS"].split(","))
                            if os.environ.get("GX_GRAD_LENS_PALLAS") else None)
        self.LENS_PASS = int(os.environ.get("GX_GRAD_LENS_PASS") or 128)
        self.LOS_BATCHED = os.environ.get("GX_GRAD_LOS_BATCHED") == "1"
        self.LOS_STAGE_TIMES = os.environ.get("GX_GRAD_LOS_STAGE_TIMES") == "1"
        LOS_B_KCHUNK = int(os.environ.get("GX_GRAD_LOS_BATCHED_KCHUNK") or 0) or None
        LOS_B_PROJ = os.environ.get("GX_GRAD_LOS_BATCHED_PROJ") or None
        LOS_B_PREC = os.environ.get("GX_GRAD_LOS_BATCHED_PREC") or None
        LOS_B_LBATCH = int(os.environ.get("GX_GRAD_LOS_BATCHED_LBATCH") or 0) or None
        if not (LOS_B_PROJ in (None, "f64", "f32")):
            raise AssertionError(LOS_B_PROJ)

        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        tridiag = os.environ.get("GX_TRIDIAG") or None      # the spline tables' tridiagonal solves, as the forward route (gpu_api._configure)
        if tridiag:
            from gravitax import spline as _spline
            if not (tridiag in ("lax", "pcr")):
                raise AssertionError(tridiag)
            _spline._TRIDIAG = tridiag
        from gravitax.gpu import e2e_kernel as E
        from gravitax._verbose import quiet_kernel_builds
        quiet_kernel_builds()
        if os.environ.get("E2E_KMID"):     # the setting's k-panel split (gravitax.gpu.highl.apply_kmid), before pre_tangents reads the nodes
            from gravitax.gpu import highl as _hl
            _kc = Path(os.environ.get("BOLTZMANN_CACHE_DIR") or Path.home() / ".cache" / "boltzmann_jax") / "gpu_api_grad_kmid"
            _kc.mkdir(parents=True, exist_ok=True)
            self.KMID_REC = _hl.apply_kmid(str(_kc))
        from gravitax.gpu import pre_tangents as PT
        from gravitax.gpu import pk_d1_problem as PK
        from gravitax import kernel_spec as KS
        from gradsolve.cuda import cuda_rodas5p as C
        self.jax, self.jnp, self.E, self.PT, self.C = jax, jnp, E, PT, C
        self.gradsolve_file = getattr(sys.modules.get("gradsolve"), "__file__", None)

        if not ((PT.PRE_REC == "jax" and PT.REC_TANGENTS is PT.rec_tangents_jax) or (PT.PRE_REC == "kernel" and self.REC == "gpu")):
            raise AssertionError
        if not (E.MNU == 0.0 and not E.SRC6 and E.LENSED and E.PP_LIMBER):
            raise AssertionError
        if not (not (E.KPREC or E.KLAYOUT or E.REC_DEVICE)):
            raise AssertionError(f"unsupported kernel options: E2E_KERNEL_PRECISION={E.KPREC} E2E_KERNEL_LAYOUT={E.KLAYOUT} E2E_REC_DEVICE={E.REC_DEVICE}")
        if not (E.STEP_LANE is None or (self.SETTINGS and not E.STEP_LANE.rsa)):
            raise AssertionError(E.STEP_LANE)
        if not (int(E.NVAR_C) == 60 or self.SETTINGS):
            raise AssertionError(E.NVAR_C)
        if not (float(E.BASE["T_cmb"]) == 2.7255 and E.BASE.get("recombination") != "recfast_he_fit"):
            raise AssertionError
        if not (not (E.PP_WEYL or E.PP_NONLIN)):
            raise NotImplementedError("This configuration is not available in this release.")
        if not (tuple(PT.DIRS) == ("omega_b_h2", "omega_c_h2", "h", "tau_reion") == tuple(PK.DIRS)):
            raise AssertionError
        if self.GRAD_DIRS == "nt3":
            PT.DIRS = tuple(PT.DIRS[:3])               # before anything is traced
            if not (PT.D_REC == 3 == len(PT.DIRS)):
                raise AssertionError
        self.DIRS = tuple(PT.DIRS)
        self.NT, self.NS, self.NK, self.NV = len(self.DIRS), 5, int(E.N_K), int(E.NVAR_C)
        if not (self.NT == (4 if self.GRAD_DIRS == "nt4" else 3)):
            raise AssertionError
        self.NP = self.NT + 2                          # line-of-sight directions: DIRS + (ln A_s, n_s)
        self.P6_TO_CANON = (0, 1, 2, 4, 5, 3)
        self.AVAIL = [True] * 6 if self.NT == 4 else [True] * 5 + [False]
        self.CPU = jax.devices("cpu")[0]
        self.GPU = jax.devices()[0]
        self.KDEV = "cpu" if os.environ.get("E2E_KERNEL_DEVICE") == "cpu" else "cuda"
        if not (self.KDEV == ("cpu" if kernel_device == "cpu" else "cuda")):
            raise AssertionError((self.KDEV, kernel_device))
        if not (self.KDEV == "cpu" or self.GPU.platform == "gpu"):
            raise AssertionError(self.GPU)
        THR = dict(cpu_threads=True) if self.KDEV == "cpu" else {}

        # ---- tolerances: the preset's unscaled file x FACTOR -----------------------------------------------------------------
        self.TOLS = os.path.realpath(E.TOLS_FILE)
        TV = np.load(self.TOLS)
        if not (np.allclose(TV["k"], np.asarray(E.K_NODES), rtol=1e-12, atol=0)):
            raise AssertionError
        self.TV_RTOL, self.TV_ATOL = np.asarray(TV["rtol"]), np.asarray(TV["atol"])
        self.CL_RTOL, self.CL_ATOL = TV["rtol"] * self.FACTOR, TV["atol"] * self.FACTOR
        self.TOLREC = {}

        # ---- builds (the C_l tangent build, its shared-primal and warp twins) ------------------------------------------
        from gravitax.gpu import tangent_layout as TLAY
        self.TLAY = TLAY
        t_b = time.perf_counter()
        _res = os.environ.get("GX_GRAD_RESIDUAL") or "normwise_cheap"
        RESIDUAL = None if _res == "default" else _res
        _psi = os.environ.get("GX_GRAD_PSI_UNTIL") or "1000"
        PSI_UNTIL = None if _psi == "none" else float(_psi)
        RESIDUAL_BUILD = RESIDUAL or E.registry_residual_check(E.RHS_C, self.NV, "gravitax", range(6), E.PSI_GUARD_C, PSI_UNTIL,
                                                               E.KOPT_BUILD.get("atol_weight"))
        if E.STEP_LANE is not None:
            _lane_build, _ = E._SL.kernel_options(E.STEP_LANE, E._HIER_C)
            if not (_lane_build.get("psi_until") == PSI_UNTIL and set(_lane_build) <= {"psi_until"}):
                raise AssertionError((_lane_build, PSI_UNTIL))
        if os.environ.get("E2E_RESIDUAL"):
            if not (os.environ["E2E_RESIDUAL"] == RESIDUAL):
                raise AssertionError((os.environ["E2E_RESIDUAL"], RESIDUAL))
        BUILD_CL = dict(tangents=self.NT, sources=E.SRC_C, src_row=4, controller="gravitax", norm_idx=tuple(range(6)),
                        psi_guard=tuple(E.PSI_GUARD_C), device=self.KDEV, live=True, fmad=True, **E.KOPT_BUILD, **THR,
                        residual_check=RESIDUAL_BUILD, **({"psi_until": PSI_UNTIL} if PSI_UNTIL else {}))
        if not (self.SETTINGS or list(BUILD_CL["psi_guard"]) == [0.001, 6, 36]):
            raise AssertionError(BUILD_CL["psi_guard"])
        LU_RECIP = os.environ.get("GX_GRAD_LU_RECIPROCAL") or ""
        if not (LU_RECIP in ("", "1", "exact")):
            raise AssertionError(LU_RECIP)
        if LU_RECIP:
            BUILD_CL["lu_reciprocal"] = True if LU_RECIP == "1" else "exact"
        SRC_DTYPE = os.environ.get("GX_GRAD_SRC_DTYPE") or ""
        if not (SRC_DTYPE in ("", "float32")):
            raise AssertionError(SRC_DTYPE)
        if SRC_DTYPE:
            BUILD_CL["src_dtype"] = SRC_DTYPE
        BUILD_CL_DEF = TLAY.per_thread_kw(BUILD_CL, env=env)
        TAN_KW = TLAY.kernel_kw(env=env)
        self.TAN_START_ON = TLAY.tan_late_on(env=env) and bool(TLAY.tan_start_spec(env=env))
        if TAN_KW:
            BUILD_CL_DEF = dict(BUILD_CL_DEF, **TAN_KW)
        self.H_CL = C.build(E.RHS_C, self.NV, 7, KS.TAB_LEN, **BUILD_CL_DEF)
        self.SP_BMIN = TLAY.sp_bmin(env=env)
        self.H_CL_SP = C.build(E.RHS_C, self.NV, 7, KS.TAB_LEN, **dict(BUILD_CL_DEF, shared_primal=True)) if self.SP_BMIN else None
        self.KLAY = TLAY.config(env=env)
        self.H_CL_W = TLAY.build_warp(C, E.RHS_C, self.NV, 7, KS.TAB_LEN, BUILD_CL, self.KLAY, tan_kw=TAN_KW) if self.KLAY else None
        # GX_GRAD_KERNEL_HYBRID=M (opt-in; unset = no build, nothing changes): at B <= GX_GRAD_KERNEL_HYBRID_BMAX (16) the M slowest
        # modes (GX_GRAD_KERNEL_COST) run on the warp layout and the rest on H_CL, in one launch (tangent_layout.hybrid_*).
        self.HYB = TLAY.hybrid_config(env=env)
        self.H_CL_HY, self.H_CL_HW = (TLAY.build_hybrid(C, E.RHS_C, self.NV, 7, KS.TAB_LEN, BUILD_CL, self.H_CL, self.HYB)
                                      if self.HYB else (None, None))
        # GX_GRAD_STREAM = "T:W[:x[:k_min[:tol2]]]" (research, opt-in; unset: nothing below runs): the C_l tangent kernel as gradsolve's two-phase tangent
        # one launch (gravitax/gpu/streaming.py). Phase 1 is the build above with the blend source, phase 2 the four live states, joined by the linear map
        # streaming.phase_map; the switch time depends on k only. Layouts as the route chooses them: per-thread; the warp twin (GX_GRAD_KERNEL_LAYOUT=warp,
        # B <= its BMAX: the B 1 setting); and the hybrid's two roles (GX_GRAD_KERNEL_HYBRID, B <= its BMAX) as two launches, the M slowest modes on the warp pair, the others on
        # the per-thread pair, one after the other (a concurrent one-launch hybrid of two-phase handles is gradsolve's). No shared-primal twin, no tan_late.
        self.STREAM, self.OH_STREAM, self.OH_STREAM_W = None, None, None
        if env.get("GX_GRAD_STREAM"):
            from gravitax.gpu import streaming as _ST
            from gradsolve.cuda import onelaunch as _OL
            if not (not (TAN_KW.get("tan_late") or BUILD_CL_DEF.get("shared_primal") or TLAY.sp_bmin(env=env))):
                raise NotImplementedError("This configuration is not available in this release.")
            self.STREAM = _ST.parse_derivative(env["GX_GRAD_STREAM"])      # a source ramp W > 0 is required
            self.OH_STREAM, _ = _ST.tangent_pair(C, _OL, E, KS, self.NT, BUILD_CL_DEF, self.STREAM)
            if self.KLAY or self.HYB:
                wf = (self.KLAY or self.HYB)["warp_field"]
                # the warp pair takes the per-thread build's tan_check, as the warp twin (TLAY.with_tan_check; gradsolve 0.6.0: without it)
                self.OH_STREAM_W = TLAY.with_tan_check(
                    lambda kw: _ST.tangent_pair(C, _OL, E, KS, self.NT, kw, self.STREAM, warp_field=wf)[0], BUILD_CL, TAN_KW)
        self.build_names = {id(self.H_CL): "shared_primal" if BUILD_CL_DEF.get("shared_primal") else "per_thread"}
        if self.H_CL_SP is not None:
            self.build_names[id(self.H_CL_SP)] = "shared_primal_twin"
        if self.H_CL_W is not None:
            self.build_names[id(self.H_CL_W)] = "warp"
        if self.H_CL_HY is not None:
            self.build_names[id(self.H_CL_HY)] = "hybrid"
        self.builds = {nm: dict(key=getattr(getattr(h, "gen", None), "key", None), lane=getattr(h, "lane", None),
                                residual_check=getattr(h, "residual_check_resolved", None))
                       for nm, h in (("cl_tangent", self.H_CL), ("cl_tangent_warp", self.H_CL_W), ("cl_tangent_sp", self.H_CL_SP),
                                     ("cl_tangent_hybrid", self.H_CL_HY), ("cl_tangent_hybrid_warp", self.H_CL_HW))
                       if h is not None}
        if self.H_CL_HY is not None:
            self.builds["cl_tangent_hybrid"]["options"] = {k: str(v) for k, v in self.HYB.items()}
        self.builds["cl_tangent"]["options"] = {k: str(v) for k, v in BUILD_CL_DEF.items()}
        self.builds_s = time.perf_counter() - t_b

        # ---- statics: chi grid, fine k, Bessel and lensing tables; the jvp functions -----------------------------------------
        t_s = time.perf_counter()
        self.donor = dict(donor)
        self.CHI = jnp.asarray(np.load(E.CHI_FILE))
        self.ST = ST = E.statics(self.donor, self.CHI)
        if not (int(ST["ell_out"]) == ELL_MAX):
            raise AssertionError(ST["ell_out"])
        self.PJ = PT.post_jvp_lensed(ST)
        self.PJB = None
        if self.LOS_BATCHED:
            self.PJB = PT.post_jvp_batched(ST, k_chunk=LOS_B_KCHUNK,
                                           proj_dtype="forward" if LOS_B_PROJ is None else (jnp.float32 if LOS_B_PROJ == "f32" else None),
                                           proj_precision="forward" if LOS_B_PREC is None else LOS_B_PREC, limber_lbatch=LOS_B_LBATCH)
            self.PJB.unlensed_jvp.times = {} if self.LOS_STAGE_TIMES else None
            self.PJB.unlensed_jvp.memory = None
        _post = E.make_post(ST)
        self.STAT, self.N_OUT = _post.stat, _post.n_out
        if not (self.N_OUT == ELL_MAX - 1):
            raise AssertionError
        self.los_jvp_impl = PT.make_los_jvp(self.PJ, self.STAT, self.NT, self.NP, self.DIRS_PER_CALL, PJB=self.PJB)
        self.statics_s = time.perf_counter() - t_s
        if self.LENS_PALLAS:
            from gravitax.lensing_jvp import lens_jvp_batched
            from gravitax.lensing_pallas import stack_tables
            self._LT = dict(ST["lens"], _stack=jax.block_until_ready(stack_tables(ST["lens"])))     # hoisted with the statics
            _LMAX = int(np.asarray(ST["ells_all"])[-1])
            if not (int(ST["lens"]["weights"].shape[0]) % self.LENS_PALLAS[0] == 0):
                raise AssertionError(f"lensing nodes {int(ST['lens']['weights'].shape[0])} not a multiple of the Pallas theta tile {self.LENS_PALLAS[0]}")
            _OPTS = dict(TB=self.LENS_PALLAS[0], BB=self.LENS_PALLAS[1], num_warps=self.LENS_PALLAS[2])
            _PASS = self.LENS_PASS
            self._FLB = jax.jit(lambda u, ud, ea, lt: lens_jvp_batched(u, ud, ea, lt, _LMAX, _PASS, _OPTS))
        self.MEM = {}            # per B: post chunk, kernel output path
        self.ELLS = np.arange(2, ELL_MAX + 1)

    def blk(self, x):
        self.jax.block_until_ready(x)
        return x

    def run_host_layout(self, h, inputs, max_steps, block=128):
        """run()'s outputs bitwise, the permutation and transposes on the host."""
        inv = inputs.get("inv")
        o = h.run({k: v for k, v in inputs.items() if k != "inv"}, max_steps=max_steps, block=block, raw=True)
        o = [np.asarray(x) for x in o]
        take = (lambda x, ax: x) if inv is None else (lambda x, ax: np.take(x, np.asarray(inv), axis=ax))
        n_acc, n_rej, status = take(o[1], 0), take(o[2], 0), take(o[3], 0)
        S = take(o[4], 1); n, nsave = S.shape[1], S.shape[0] // h.nsrc
        S = np.ascontiguousarray(np.transpose(S.reshape(nsave, h.nsrc, n), (2, 0, 1)))
        dS = take(o[6], 2)
        dS = np.ascontiguousarray(np.transpose(dS.reshape(dS.shape[0], -1, h.nsrc, n), (0, 3, 1, 2)))
        tst = take(o[7], 1)
        if not (len(o) == 8):
            raise AssertionError(len(o))
        return S, dS, status, tst, n_acc, n_rej

    def run_device_layout(self, h, inputs, max_steps, block=128):
        """run(raw=True) with run_host_layout's permutation and transposes on the card."""
        jnp = self.jnp
        inv = inputs.get("inv")
        o = list(h.run({k: v for k, v in inputs.items() if k != "inv"}, max_steps=max_steps, block=block, raw=True))
        if not (len(o) == 8):
            raise AssertionError(len(o))
        iv = None if inv is None else jnp.asarray(inv)
        take = (lambda x, ax: x) if iv is None else (lambda x, ax: jnp.take(x, iv, axis=ax))
        n_acc, n_rej, status = (np.asarray(take(jnp.asarray(o[i]), 0)) for i in (1, 2, 3))
        tst = np.asarray(take(jnp.asarray(o[7]), 1))
        S = take(jnp.asarray(o[4]), 1); o[4] = None
        n, nsave = S.shape[1], S.shape[0] // h.nsrc
        S = jnp.transpose(S.reshape(nsave, h.nsrc, n), (2, 0, 1))
        raw = jnp.asarray(o[6]); o[6] = None
        parts = [jnp.transpose(take(raw[i], 1).reshape(nsave, h.nsrc, n), (2, 0, 1)) for i in range(raw.shape[0])]
        del raw
        dS = jnp.stack(parts)
        del parts
        return S, dS, status, tst, n_acc, n_rej

    def theta_dict(self, theta):
        jnp = self.jnp
        t = np.asarray(theta, dtype=np.float64)
        return {"omega_b_h2": jnp.asarray(t[:, 0]), "omega_c_h2": jnp.asarray(t[:, 1]), "h": jnp.asarray(t[:, 2]),
                "n_s": jnp.asarray(t[:, 4]), "A_s": jnp.asarray(1e-10 * np.exp(t[:, 3])), "tau_reion": jnp.asarray(t[:, 5])}

    def _check_tols(self, x, B):
        """The tolerance check, on the arrays this call passes: rtol / atol = the file x the factor, row by row."""
        if B in self.TOLREC:
            return
        rt, at = np.asarray(x["rtol"]), np.asarray(x["atol"])
        r0, a0 = np.tile(self.TV_RTOL, B), np.tile(self.TV_ATOL, B)
        self.TOLREC[B] = dict(equal_to_file_times_factor=bool(np.array_equal(rt, np.tile(self.TV_RTOL * self.FACTOR, B))
                                                              and np.array_equal(at, np.tile(self.TV_ATOL * self.FACTOR, B))),
                              factor=self.FACTOR, file=self.TOLS,
                              scale_vs_unscaled=dict(rtol=[float((rt / r0).min()), float((rt / r0).max())],
                                                     atol=[float((at / a0).min()), float((at / a0).max())]))

    def cl_kernel(self, pr, kt, B, layout, th=None):
        jnp, E, TLAY, env = self.jnp, self.E, self.TLAY, self.env
        NK = self.NK
        if self.STREAM is not None:        # GX_GRAD_STREAM: the two-phase tangent launch (streaming.tangent_launch)
            from gravitax.gpu import streaming as _ST
            kn = np.asarray(E.K_NODES)
            kw = dict(nk=NK, nv=self.NV, t0=E.T0, rtol=self.CL_RTOL, atol=self.CL_ATOL, k_nodes=kn)
            hyb = TLAY.hybrid_launch(B, NK, self.HYB, env=env, k_nodes=lambda: kn) if self.HYB is not None else None
            if hyb is not None:                                    # the hybrid's two roles: the M slowest modes on the warp pair, the rest per thread
                if not (self.OH_STREAM_W is not None):
                    raise AssertionError
                perm, _, nw = hyb
                blk_k = TLAY.pt_block(B, env=env)
                S, dS, cnt = _ST.tangent_launch(self.OH_STREAM, self.STREAM, pr, kt, B, block=blk_k, oh_slow=self.OH_STREAM_W,
                                                slow_traj=np.asarray(perm)[:nw], block_slow=32, order=perm, **kw)
                name = "streaming_hybrid_split"
            elif self.OH_STREAM_W is not None and self.KLAY is not None and B <= self.KLAY["bmax"]:       # the warp twin, as TLAY.choose
                blk_k = self.KLAY["block"]
                S, dS, cnt = _ST.tangent_launch(self.OH_STREAM_W, self.STREAM, pr, kt, B, block=blk_k, **kw)
                name = "streaming_warp"
            else:                                                  # per thread: the launch order as the default path's (GX_GRAD_KERNEL_ORDER)
                blk_k = TLAY.pt_block(B, env=env)
                perm = TLAY.launch_order(B, NK, env=env, k_nodes=lambda: kn)
                S, dS, cnt = _ST.tangent_launch(self.OH_STREAM, self.STREAM, pr, kt, B, block=blk_k, order=perm, **kw)
                name = "streaming_two_phase"
            self.blk((S, dS))
            st = np.asarray(cnt["status"]).reshape(-1)
            self._last_counts = cnt
            info = dict(_status=st, status_nonzero=int((st != 0).sum()), tstatus_flagged=int(np.asarray(cnt["tflagged"]).sum()),
                        accepted_per_cosmo=float(cnt["n_acc"].sum() / B), rejected_per_cosmo=float(cnt["n_rej"].sum() / B),
                        kernel_build=name, kernel_block=int(blk_k), stream=self.STREAM.describe())
            return S, dS, info
        n = B * NK
        group = jnp.repeat(jnp.arange(B, dtype=jnp.int32), NK)
        x = dict(t0=jnp.tile(E.T0, B), t1=jnp.repeat(pr["t_save"][:, -1], NK), rtol=jnp.tile(jnp.asarray(self.CL_RTOL), B),
                 atol=jnp.tile(jnp.asarray(self.CL_ATOL), B), tab=pr["tab"], group=group, save_times=pr["t_save"],
                 srctab=pr["src"], live=pr["live"].astype(jnp.int32), dy0=kt["y0_dot"], dparams=kt["p_dot"],
                 dtab=kt["tab_dot"], dsrctab=kt["src_dot"], dsave_times=kt["t_save_dot"],
                 dt1=kt["t_save_dot"][:, group, -1], **E.KOPT_PREP)
        H, blk_k = TLAY.choose(self.H_CL, self.H_CL_W, self.KLAY, B)     # the warp build at B <= GX_GRAD_KERNEL_BMAX
        if H is self.H_CL:
            H, blk_k = TLAY.choose_pt(self.H_CL, self.H_CL_SP, self.SP_BMIN, B), TLAY.pt_block(B, env=env)
            perm = TLAY.launch_order(B, NK, env=env, k_nodes=lambda: np.asarray(pr["p"]).reshape(B, NK, -1)[0, :, 0])
            hyb = (TLAY.hybrid_launch(B, NK, self.HYB, env=env, k_nodes=lambda: np.asarray(pr["p"]).reshape(B, NK, -1)[0, :, 0])
                   if self.H_CL_HY is not None and layout not in ("host", "devraw") else None)
            if hyb is not None:                         # at B <= its BMAX: the slow modes first, block = 32 + (nW << 20)
                H, perm, blk_k = self.H_CL_HY, hyb[0], hyb[1]
            if perm is not None:
                x["order"] = jnp.asarray(perm)
            if self.TAN_START_ON:
                if not (th is not None):
                    raise AssertionError("GX_GRAD_TAN_START: cl_kernel needs the batch's parameters (th)")
                ts = TLAY.tan_start(self.DIRS, np.asarray(th["omega_b_h2"]), np.asarray(th["omega_c_h2"]), NK, env=env)
                if ts is not None:
                    x["tan_start"] = jnp.asarray(ts)
        self._check_tols(x, B)
        inp = self.C.prepare_device(H, pr["y0"].reshape(n, self.NV), pr["p"].reshape(n, 7), **x)
        if layout == "host":
            S, dS, st, tst, nacc, nrej = self.run_host_layout(H, inp, 16384, blk_k)
            S, dS = self.jax.device_put(jnp.asarray(S), self.GPU), self.jax.device_put(jnp.asarray(dS), self.GPU)
        elif layout == "devraw":
            S, dS, st, tst, nacc, nrej = self.run_device_layout(H, inp, 16384, blk_k)
        else:
            o = H.run(inp, max_steps=16384, block=blk_k)
            S, dS, st, tst, nacc, nrej = o[4], o[6], o[3], o[7], o[1], o[2]
        self.blk((S, dS))
        st = np.asarray(st)
        info = dict(_status=st, status_nonzero=int(np.sum(st != 0)),
                    tstatus_flagged=int(np.isin(np.asarray(tst), (1, 2, 3)).sum()),
                    accepted_per_cosmo=float(np.sum(np.asarray(nacc)) / B), rejected_per_cosmo=float(np.sum(np.asarray(nrej)) / B),
                    kernel_build=self.build_names[id(H)], kernel_block=int(blk_k))
        if H is self.H_CL_HY and H is not None:
            info["kernel_hybrid_nw"] = int(blk_k) >> 20
        if self.TAN_START_ON:
            info["tan_start"] = ("given" if "tan_start" in x else "none (-inf)") + f" {TLAY.tan_start_spec(env=env)}"
        return jnp.asarray(S).reshape(B, NK, -1, self.NS), jnp.asarray(dS).reshape(self.NT, B, NK, -1, self.NS), info

    def lens_jvp(self, U, Ud):
        jnp = self.jnp
        out, outd = None, []
        for i in range(Ud.shape[0]):
            if self.LENS_PALLAS:
                Lm, Ld = self._FLB(U, Ud[i], self.ST["ells_all"], self._LT)
            else:
                Lm, Ld = self.PJ.lens_jvp(U, Ud[i], self.ST["ells_all"], self.ST["lens"])
            if out is None:
                out = jnp.concatenate([U, Lm], axis=1)[..., :self.N_OUT]
            outd.append(jnp.concatenate([Ud[i], Ld], axis=1)[..., :self.N_OUT])
        return self.blk((out, jnp.stack(outd)))

    def one_call(self, theta, B, cold):
        """One call: (stage times, (Dl, Dld), kernel info). cold: the first call at this B."""
        E, PT = self.E, self.PT
        m = self.MEM.setdefault(B, dict(post_chunk=self.POST_CHUNK0 if self.POST_CHUNK0 and B > self.POST_CHUNK0 else 0,
                                        layout=("host" if B >= self.HOST_FROM else self.LAYOUT0), halvings=[]))
        tm = {}
        th = self.theta_dict(theta)
        t0 = time.perf_counter()
        pr, kt = PT.kernel_tangents(th, self.CHI)
        self.blk((pr, kt))
        t1 = time.perf_counter(); tm["pre_jvp"] = t1 - t0
        if E.CHI_STAR_REF is not None:
            s_c = np.asarray((pr["tau0"] - pr["tau_star"]) / E.CHI_STAR_REF)
            if s_c.min() < E.STRETCH_MIN or s_c.max() > E.STRETCH_MAX:
                raise ValueError(f"E2E_CHI_STRETCH: the batch has s_c in [{s_c.min():.4f}, {s_c.max():.4f}], outside "
                                 f"[{E.STRETCH_MIN}, {E.STRETCH_MAX}]")
        while True:
            try:
                S4, dS4, kinfo = self.cl_kernel(pr, kt, B, m["layout"], th)
                break
            except Exception as e:  # noqa: BLE001
                L = self.LAYOUTS
                nxt = L[L.index(m["layout"]) + 1] if m["layout"] != L[-1] else None
                eng = "Autotuning failed" in str(e) or "wrapped_transpose" in str(e)
                if not (cold and (_is_oom(e) or eng) and nxt):
                    raise
                m["halvings"].append(dict(stage="kernel", layout=m["layout"], to=nxt,
                                          kind=("kernel option" if eng else "resource limit"),
                                          error=f"{type(e).__name__}: {str(e)[:600]}"))
                m["layout"] = nxt
                t1 = time.perf_counter()
        t2 = time.perf_counter(); tm["cl_kernel"] = t2 - t1
        while True:
            try:
                U, Ud = self.los_jvp_impl(S4, dS4, pr, kt, B, m["post_chunk"])
                break
            except Exception as e:  # noqa: BLE001
                c = m["post_chunk"] or B
                if not (cold and _is_oom(e) and c > 1):
                    raise
                m["halvings"].append(dict(stage="los", chunk=c, error=f"{type(e).__name__}: {str(e)[:300]}"))
                m["post_chunk"] = c // 2
                t2 = time.perf_counter()
        t3 = time.perf_counter(); tm["los_jvp"] = t3 - t2
        if self.LOS_BATCHED and self.LOS_STAGE_TIMES:
            tm.update(self.PJB.unlensed_jvp.times)
        Dl, Dld = self.lens_jvp(U, Ud)
        del U, Ud
        t4 = time.perf_counter(); tm["lens_jvp"] = t4 - t3
        tm["total_cl"] = t4 - t0
        return tm, (Dl, Dld), kinfo

    def _post_vjp(self):
        """The post stage's reverse mode on this route's statics (gravitax/gpu/post_vjp.py), built once."""
        if getattr(self, "_PV", None) is None:
            from gravitax.gpu.post_vjp import make_post_vjp
            self._PV = make_post_vjp(self.ST, self.PJB)
            self._LENS = self.E.make_post(self.ST).lens
        return self._PV

    def mixed_forward(self, theta, B):
        """The values of one call and what its gradient needs, by the mixed path: the pre-stage jvp and the tangent kernel as in
        one_call, then the post stage as values with its transfer functions kept. Returns (Dl (B, 8, N_OUT), residuals), or None
        when a mode or a tangent has a non-zero status or a value is not finite (the caller then takes one_call's route)."""
        jnp, PT = self.jnp, self.PT
        pv = self._post_vjp()
        m = self.MEM.setdefault(B, dict(post_chunk=self.POST_CHUNK0 if self.POST_CHUNK0 and B > self.POST_CHUNK0 else 0,
                                        layout=("host" if B >= self.HOST_FROM else self.LAYOUT0), halvings=[]))
        tm = self.mixed_times = {}                          # stage wall times of the last call (s); synced only with time_stages
        sync = self.blk if getattr(self, "time_stages", False) else (lambda x: x)
        t0 = time.perf_counter()
        th = self.theta_dict(theta)
        pr, kt = PT.kernel_tangents(th, self.CHI)
        pr = dict(pr)
        pr.setdefault("T_cmb", jnp.full_like(pr["tau0"], 2.7255))
        sync((pr, kt))
        t1 = time.perf_counter(); tm["pre_jvp"] = t1 - t0
        S4, dS4, kinfo = self.cl_kernel(pr, kt, B, m["layout"], th)
        t2 = time.perf_counter(); tm["cl_kernel"] = t2 - t1
        if np.any(status_lanes(kinfo["_status"], B) != 0) or kinfo["tstatus_flagged"]:
            return None
        c = m["post_chunk"] or B
        parts, Dls = [], []
        for i in range(0, B, c):
            s = slice(i, min(B, i + c))
            U, res = pv.forward(S4[s], {k: v[s] for k, v in pr.items()})
            L = self._LENS(U[:, 0], U[:, 1], U[:, 2], U[:, 3])
            Dls.append(jnp.concatenate([U, jnp.stack(L, axis=1)], axis=1)[..., :self.N_OUT])
            parts.append((s, res, U))
        Dl = jnp.concatenate(Dls)                           # stays on the device; one scalar comes to the host
        finite = bool(jnp.all(jnp.isfinite(Dl)))
        tm["post_value"] = time.perf_counter() - t2
        if not finite:
            return None
        return Dl, dict(B=B, dS4=dS4, kt=kt, A_s=pr["A_s"], parts=parts)

    def mixed_backward(self, R, g):
        """The gradient of <g, Dl> by the mixed path, g (B, 8, N_OUT) in the route's channel order or {channel: (B, N_OUT)} (built on
        the device): one reverse pass through the lensing step and the line of sight (post_vjp), contracted with the tangent kernel's
        source derivatives and the pre-stage tangents. Returns {direction: (B,)} device arrays over DIRS, 'logA' and 'n_s'."""
        jnp = self.jnp
        pv = self._post_vjp()
        tm = getattr(self, "mixed_times", None)
        tm = {} if tm is None else tm
        sync = self.blk if getattr(self, "time_stages", False) else (lambda x: x)
        t0 = time.perf_counter()
        dev = next(iter(R["dS4"].devices()))               # the residuals' device (inside a host callback JAX's default is the CPU)
        if isinstance(g, dict):
            gd = self.jax.device_put(jnp.zeros((R["B"], 8, self.N_OUT), jnp.float64), dev)
            for c, v in g.items():
                gd = gd.at[:, c].set(self.jax.device_put(jnp.asarray(v, jnp.float64), dev))
            g = gd
        else:
            g = self.jax.device_put(jnp.asarray(g), dev)
        Sb, bars = [], []
        for s, res, U in R["parts"]:
            a, b = pv.backward(res, g[s], U)
            Sb.append(a)
            bars.append(b)
        Sb = jnp.concatenate(Sb)
        bars = {k: jnp.concatenate([b[k] for b in bars]) for k in bars[0]}
        sync((Sb, bars))
        t1 = time.perf_counter(); tm["post_vjp"] = t1 - t0
        kt, dS4 = R["kt"], R["dS4"]
        gb = jnp.einsum("bkts,dbkts->bd", Sb, dS4) + jnp.einsum("bt,dbt->bd", bars["t_save"], kt["t_save_dot"]) \
            + bars["tau0"][:, None] * kt["tau0_dot"].T + bars["tau_star"][:, None] * kt["tau_star_dot"].T
        out = {d: gb[:, i] for i, d in enumerate(self.DIRS)}
        out["logA"] = bars["A_s"] * R["A_s"]
        out["n_s"] = bars["n_s"]
        sync(out)
        tm["contraction"] = time.perf_counter() - t1
        return out

    def to_arrays(self, Dl, Dld, device=False):
        """{name: (B, n)}, {name: (B, 6, n)} in PARAMS order (the column of an uncomputed direction is NaN). Host numpy;
        device=True: JAX arrays on the device of the route's outputs (the same moves, so the same values)."""
        if device:
            xp = self.jnp
            Dl, Dld = xp.asarray(Dl), xp.asarray(Dld)
        else:
            xp = np
            Dl, Dld = np.asarray(Dl), np.asarray(Dld)          # (B, 8, n), (NP, B, 8, n)
        if self.NT == 4:
            J = xp.moveaxis(Dld, 0, 1)[:, list(self.P6_TO_CANON)]
        else:
            J5 = xp.moveaxis(Dld, 0, 1)
            J = xp.concatenate([J5, xp.full(J5[:, :1].shape, np.nan, J5.dtype)], axis=1)
        return {n: Dl[:, i] for i, n in enumerate(NAMES)}, {n: J[:, :, i] for i, n in enumerate(NAMES)}


def nonfinite_rows(vals, jacs, avail):
    """(B,) bool, host: the cosmologies with a non-finite value or a non-finite computed derivative. Device arrays (JAX) are
    reduced on the device and one (B,) flag comes to the host."""
    cols = [i for i, a in enumerate(avail) if a]
    if all(isinstance(v, np.ndarray) for v in (*vals.values(), *jacs.values())):
        bad = np.zeros(next(iter(vals.values())).shape[0], dtype=bool)
        for n in NAMES:
            bad |= ~np.all(np.isfinite(vals[n]), axis=1)
            bad |= ~np.all(np.isfinite(jacs[n][:, cols]), axis=(1, 2))
        return bad
    import jax.numpy as jnp
    bad = jnp.zeros(next(iter(vals.values())).shape[0], dtype=bool)
    for n in NAMES:
        bad = bad | ~jnp.all(jnp.isfinite(vals[n]), axis=1)
        bad = bad | ~jnp.all(jnp.isfinite(jacs[n][:, cols]), axis=(1, 2))
    return np.asarray(bad)


def bad_cosmologies(vals, jacs, avail, lanes):
    return np.asarray(lanes != 0).any(axis=1) | nonfinite_rows(vals, jacs, avail)


class GPUDerivatives:
    """Value and derivatives of the lensed TT, EE, TE, BB and C_L^pp at one derivative setting (module docstring). Build once
    per process (statics and kernel builds are shared by every instance of the process); call with batches of any size B.

    setting: one of SETTINGS. donor: the cosmology of the shared statics (a dict with the keys of gpu_api.SAMPLED); default
    gpu_api.CENTRE, the Planck 2018 means. kernel_device: 'gpu' (the route), or 'cpu' for a test run (gradsolve's CPU build
    and the per-cosmology lensing jvp, see the module docstring). tol_factor: None = the setting's kernel tolerance factor."""

    def __init__(self, setting: str = "default_derivatives", donor: dict | None = None, kernel_device: str = "gpu",
                 tol_factor: float | None = None):
        if setting not in SETTINGS:
            raise ValueError("This configuration is not available in this release.")
        donor = {k: float((API.CENTRE if donor is None else donor)[k]) for k in API.SAMPLED}
        env = apply_environment(setting, kernel_device, tol_factor)
        r = _STATE["route"]
        if r is None:
            r = _STATE["route"] = _Route(env, kernel_device, donor)
        elif r.donor != donor:
            raise RuntimeError("gravitax.gpu_derivatives: the statics of this process were built from another donor")
        self.route, self.setting, self.kernel_device, self.tol_factor = r, setting, kernel_device, tol_factor
        self.is_f64 = (setting == F64_SETTING and tol_factor is not None
                            and float(tol_factor) == F64_TOL_FACTOR)
        self._f64_on = not self.is_f64
        self.ell = r.ELLS
        self._seen = set()

    def _compute(self, theta, B, device=False):
        """One batched call of the route: the arrays (values (B, n), Jacobians (B, 6, n); host numpy, or JAX arrays on the
        device with device=True), the status of every ODE lane (B, N_K, host), the stage times and the kernel info."""
        r = self.route
        cold = B not in self._seen
        t0 = time.perf_counter()
        tm, (Dl, Dld), kinfo = r.one_call(theta, B, cold)
        vals, jacs = r.to_arrays(Dl, Dld, device=True) if device else r.to_arrays(Dl, Dld)
        del Dl, Dld
        tm["wall_api"] = time.perf_counter() - t0
        self._seen.add(B)
        kinfo["cold"] = cold
        return dict(values=vals, jacobian=jacs, status_lanes=status_lanes(kinfo.pop("_status"), B), stages=tm, kinfo=kinfo)

    def _f64_eval(self, cols):
        """The cosmologies of cols at the float64 kernel: {values: {name: (m, n)}, jacobian: {name: (m, 6, n)}, status_lanes: (m, N_K)}."""
        with tempfile.TemporaryDirectory(prefix="gravitax_gpu_api_grad_") as td:
            fin, fout = Path(td) / "in.npz", Path(td) / "out.npz"
            np.savez(fin, donor=json.dumps(self.route.donor), **cols)
            env = dict(API._ENV0) if API._ENV0 else dict(os.environ)
            cmd = [sys.executable, "-c", _F64_CHILD, F64_SETTING, repr(F64_TOL_FACTOR),
                   self.kernel_device, str(fin), str(fout)]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if p.returncode != 0 or not fout.exists():
                raise RuntimeError(f"gravitax.gpu_derivatives: the evaluation did not complete (exit {p.returncode}):\n"
                                   f"{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
            with np.load(fout) as z:
                return dict(values={n: z["v_" + n] for n in NAMES}, jacobian={n: z["j_" + n] for n in NAMES},
                            status_lanes=z["status_lanes"])

    def _warm_params(self, B: int) -> dict:
        """Placeholder inputs for gravitax.gpu_function's jit-path warm-up (reverse._warm_jit_path): the route's donor cosmology
        repeated B times."""
        return {k: np.full(int(B), float(v)) for k, v in self.route.donor.items()}

    def _mixed_forward(self, params):
        """gravitax.gpu_function's gradient path (jax.grad, jax.vjp): (values {key: (B, n)}, residuals) of one call by the mixed
        path (_Route.mixed_forward), or None when the call needs the route's own handling (a non-zero status, a non-finite value;
        gpu_function then contracts the Jacobian of __call__)."""
        r = self.route
        if r.PJB is None:
            return None
        theta, cols = to_theta(params)
        B = int(theta.shape[0])
        API._memory_check(self.setting, B, repr(self.setting), "gravitax.gpu_derivatives")
        n_out = API.outside_box(cols)
        if n_out:
            warnings.warn(f"gravitax.gpu_derivatives: {n_out} of {B} cosmologies lie outside the +-2 sigma Planck 2018 box, "
                          f"the supported range of the {self.setting!r} setting", RuntimeWarning, stacklevel=3)
        out = r.mixed_forward(theta, B)
        self._seen.add(B)
        if out is None:
            return None
        Dl, R = out
        return {k: Dl[:, NAMES.index(n)] for k, n in SPECTRA.items()}, R

    def _mixed_backward(self, R, ct):
        """{direction: (B,)} (the route's DIRS, 'logA', 'n_s'; device arrays): the gradient of sum over keys of <ct[key], values[key]>."""
        return self.route.mixed_backward(R, {NAMES.index(SPECTRA[k]): v for k, v in ct.items()})

    def __call__(self, params, return_all: bool = False, device: bool = False) -> dict:
        """params: as gpu_spectra (to_theta). Returns ell, tt, ee, te, bb, pp, d_tt, d_ee, d_te, d_pp, d_bb, directions,
        status, setting and info (assemble_output). return_all=True adds 'all': every array of the route (the
        8 spectra by name, (B, n), and their Jacobians (B, 6, n) in PARAMS order), the theta in PARAMS order and avail.
        device=True: the spectra and their derivatives are JAX arrays on the GPU (no copy to the host); the same values as
        device=False. ell, status, directions and info stay on the host."""
        r = self.route
        theta, cols = to_theta(params)
        B = int(theta.shape[0])
        API._memory_check(self.setting, B, repr(self.setting), "gravitax.gpu_derivatives")
        n_out = API.outside_box(cols)
        if n_out:
            warnings.warn(f"gravitax.gpu_derivatives: {n_out} of {B} cosmologies lie outside the +-2 sigma Planck 2018 box, "
                          f"the supported range of the {self.setting!r} setting", RuntimeWarning, stacklevel=2)
        o = self._compute(theta, B, device=True) if device else self._compute(theta, B)
        vals, jacs, lanes, kinfo = o["values"], o["jacobian"], o["status_lanes"], o["kinfo"]
        bad = bad_cosmologies(vals, jacs, r.AVAIL, lanes)
        if bad.any() and self._f64_on:
            idx = np.flatnonzero(bad)
            fb = self._f64_eval({k: v[idx] for k, v in cols.items()})
            lanes = np.array(lanes)
            if device:                                              # the rows replaced on the device (.at[].set)
                import jax.numpy as jnp
                vals = {n: v.at[idx].set(jnp.asarray(fb["values"][n], v.dtype)) for n, v in vals.items()}
                jacs = {n: v.at[idx].set(jnp.asarray(fb["jacobian"][n], v.dtype)) for n, v in jacs.items()}
            else:
                vals = {n: np.array(v) for n, v in vals.items()}    # the route's arrays may be read-only views
                jacs = {n: np.array(v) for n, v in jacs.items()}
                for n in NAMES:
                    vals[n][idx] = fb["values"][n]
                    jacs[n][idx] = fb["jacobian"][n]
            lanes[idx] = fb["status_lanes"]
            warnings.warn(f"gravitax.gpu_derivatives: {idx.size} of {B} cosmologies were evaluated with the float64 "
                          f"kernel", RuntimeWarning, stacklevel=2)
        elif bad.any():
            warnings.warn(f"gravitax.gpu_derivatives: {int(bad.sum())} of {B} cosmologies have status != 0 (see out['status'])", RuntimeWarning, stacklevel=2)
        status = cosmology_status(lanes)
        finite = not bool(nonfinite_rows(vals, jacs, r.AVAIL).any())
        if kinfo["tstatus_flagged"]:
            warnings.warn(f"gravitax.gpu_derivatives: tangent status flagged for {kinfo['tstatus_flagged']} trajectories",
                          RuntimeWarning, stacklevel=2)
        m = r.MEM[B]
        info = dict(kinfo, kernel_device=self.kernel_device, B=B, finite=finite, layout=m["layout"],
                    post_chunk=m["post_chunk"], stages=o["stages"], tolerances=r.TOLREC.get(B),
                    tol_factor=r.FACTOR, builds={k: v.get("key") for k, v in r.builds.items()}, engine=r.E.ENGINE_COMMIT,
                    gradsolve_file=r.gradsolve_file, solve_dirs=list(r.DIRS), donor=dict(r.donor),
                    lens_route=("batched Pallas %s, passes of %d" % (r.LENS_PALLAS, r.LENS_PASS)) if r.LENS_PALLAS else "per cosmology",
                    overrides=cpu_overrides(self.kernel_device))
        out = assemble_output(r.ELLS, vals, jacs, r.AVAIL, status, self.setting, info)
        if return_all:
            out["all"] = dict(values=vals, jacobian=jacs, theta=theta, avail=np.asarray(r.AVAIL, dtype=bool))
        return out


def gpu_derivatives(params, setting: str = "default_derivatives", return_all: bool = False, device: bool = False) -> dict:
    """Lensed TT, EE, TE, BB D_l [muK^2] and [L(L+1)]^2 C_L^phiphi / 2pi (l = 2..2500) and their derivatives along
    omega_b_h2, omega_c_h2, h, logA = ln(1e10 A_s) and n_s, for a batch of cosmologies on one GPU, at the named derivative
    setting. params: as gpu_spectra (a dict of arrays with the keys omega_b_h2, omega_c_h2, h, n_s, A_s, tau_reion, a list of
    such dicts, or an array (B, 6) in that order). Returns ell, tt, ee, te, bb, pp, d_tt, d_ee, d_te, d_pp, d_bb (B, 5,
    n_ell), directions, status (B,) (0 = solved), setting and info. device=True: the spectra and derivatives stay on the GPU
    as JAX arrays (the same values). One route per process; the first call compiles. See gravitax.gpu_api_grad."""
    if setting not in _INSTANCES:
        _INSTANCES[setting] = GPUDerivatives(setting)
    return _INSTANCES[setting](params, return_all=return_all, **({"device": True} if device else {}))


def _f64_main(argv):
    """Helper of GPUDerivatives."""
    setting, factor, kdev, fin, fout = argv
    with np.load(fin) as z:
        donor = json.loads(str(z["donor"]))
        cols = {k: z[k] for k in API.SAMPLED}
    G = GPUDerivatives(setting, donor=donor, kernel_device=kdev, tol_factor=float(factor))
    G._f64_on = False
    theta, _ = to_theta(cols)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = G._compute(theta, int(theta.shape[0]))
    np.savez(fout, status_lanes=o["status_lanes"], **{"v_" + n: v for n, v in o["values"].items()},
             **{"j_" + n: v for n, v in o["jacobian"].items()})
