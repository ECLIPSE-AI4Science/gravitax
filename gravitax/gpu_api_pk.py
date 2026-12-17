"""Linear matter power spectrum and its derivatives on one NVIDIA GPU, for a batch of cosmologies.

    from gravitax import gpu_pk_derivatives
    out = gpu_pk_derivatives({"omega_b_h2": [...], "omega_c_h2": [...], "h": [...], "n_s": [...], "A_s": [...], "tau_reion": [...]})
    out["k"]           # (400,) wavenumbers [1/Mpc], logarithmically spaced from 1e-4 to 1
    out["z"]           # (1,) the redshift, 0
    out["pk"]          # (B, 400) the linear CDM + baryon power spectrum at z = 0 [Mpc^3]
    out["d_pk"]        # (B, 5, 400) its derivatives along out["directions"] =
                       # ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s"), logA = ln(1e10 A_s)
    out["status"]      # (B,) int: 0 for every cosmology

Input as gravitax.gpu_spectra (gravitax.gpu_api._theta): a dict of arrays with the keys omega_b_h2, omega_c_h2, h, n_s, A_s,
tau_reion, a list of such dicts, or an array (B, 6) in that order. Massless neutrinos (N_eff 3.044), T_CMB 2.7255 K,
Y_He 0.245, k_pivot 0.05 /Mpc, recombination 'recfast_he_fit'.

What it runs, at the setting "default_pk_derivatives": the background, the thermodynamics and the perturbation tables of
each cosmology, with their sensitivities in omega_b h^2, omega_c h^2 and h (the recombination history and its sensitivities
from gradsolve's recombination kernel on the CPU cores); gradsolve's five-phase P(k) tangent kernel on 97 Chebyshev nodes
in k up to 5 /Mpc; the interpolation to the 400 output wavenumbers at z = 0, where ln A_s and n_s enter. The options of the
route are those of the setting file (PKD_ARGS).

One setting per process. gravitax.gpu.e2e_kernel and the modules of the P(k) lane read their configuration from the
environment when they are imported; the first GPUPkDerivatives (or gpu_pk_derivatives call) applies the setting
(gravitax.gpu_api.apply_setting) and fixes the kernel device of the process.

Requirements: as gravitax.gpu_api (Linux, one NVIDIA GPU, CUDA 12 with nvcc), and gradsolve.
"""
from __future__ import annotations

import os

import numpy as np

from gravitax import gpu_api as API

SETTINGS = ("default_pk_derivatives",)
DIRECTIONS = ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")
FIXED = {"N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05}
K_OUT = (1e-4, 1.0, 400)                                       # output wavenumbers [1/Mpc]: geomspace(lo, hi, n)
_OPTIONS = {"--factor": "1", "--nodes": "k5", "--pre-device": "card", "--pre-rec": "host", "--rec-inputs": "host",
            "--warp-field": "matvec", "--block": "128"}         # the values this route supports
_FLAGS = ("--z0", "--loopfree", "--lean")
_STATE = {"key": None, "route": None}
_INSTANCES = {}


def route_options(env):
    """The route's options from the setting's PKD_ARGS: {'factor', 'warp_bmax', 'block', 'warp_field'}; any other value raises."""
    a = (env.get("PKD_ARGS") or "").split()
    opts, i = {}, 0
    while i < len(a):
        if a[i] in _FLAGS:
            opts[a[i]] = True
            i += 1
        elif a[i] in _OPTIONS or a[i] == "--warp-bmax":
            if i + 1 >= len(a):
                raise ValueError("This configuration is not available in this release.")
            opts[a[i]] = a[i + 1]
            i += 2
        else:
            raise ValueError("This configuration is not available in this release.")
    for f in _FLAGS:
        if not opts.get(f):
            raise ValueError("This configuration is not available in this release.")
    for k, v in _OPTIONS.items():
        if k in ("--factor", "--block"):
            continue
        if opts.get(k, v) != v:
            raise ValueError("This configuration is not available in this release.")
    return dict(factor=float(opts.get("--factor", 1.0)), warp_bmax=int(opts.get("--warp-bmax", 0)),
                block=int(opts.get("--block", 128)), warp_field=opts.get("--warp-field", "matvec"))


def cosmology_status(lane_status, lane_tstatus, rec_status, rec_tstatus, B, nt):
    """(B,) int64: the number of flagged trajectories of each cosmology (0 for every cosmology).
    lane_status (B * nk,), lane_tstatus (nt * B * nk,) as P5Tan.lane_status; rec_status (B,), rec_tstatus (nt * B,) of the
    recombination kernel."""
    s = (np.asarray(lane_status).reshape(B, -1) != 0).sum(axis=1)
    s = s + np.isin(np.asarray(lane_tstatus).reshape(nt, B, -1), (1, 2, 3)).sum(axis=(0, 2))
    s = s + (np.asarray(rec_status).reshape(B, -1) != 0).sum(axis=1)
    s = s + np.isin(np.asarray(rec_tstatus).reshape(nt, B, -1), (1, 2, 3)).sum(axis=(0, 2))
    return s.astype(np.int64)


def assemble_output(k, pk, dpk, status, setting):
    """The returned dict. pk (B, nk); dpk (5, B, nk) in DIRECTIONS order."""
    return dict(k=np.asarray(k), z=np.zeros(1), pk=np.asarray(pk), d_pk=np.moveaxis(np.asarray(dpk), 0, 1),
                directions=DIRECTIONS, status=status, setting=setting)


class _Route:
    """The P(k) lane with its sensitivities, built once per process (kernel builds and jitted stages)."""

    def __init__(self, env, kernel_device):
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        o = route_options(env)
        self.kdev = "cuda" if kernel_device == "gpu" else "cpu"
        from gravitax.gpu import e2e_kernel as E
        for key, alias in (("T_cmb", "TCMB"), ("N_eff", "nnu"), ("Y_He", "YHe"), ("k_pivot", None)):
            E.BASE[key] = float(FIXED[key])
            if alias and alias in E.BASE:
                E.BASE[alias] = float(FIXED[key])
        E.BASE["recombination"] = "recfast_he_fit"
        if float(E.BASE.get("mnu", 0.0)) != 0.0:
            raise ValueError("This configuration is not available in this release.")
        from gravitax.gpu import pk_d1_problem as PK
        from gravitax.gpu import pk_p5_tan as P5T
        from gravitax import thermodynamics as THL, spline as SPL
        THL._REION_LOOPFREE = True; THL._INTERP_SEARCH = "scan_unrolled"; SPL._SEARCH = "scan_unrolled"; THL._REION_ROOT = "grid_newton"
        from gravitax import kernel_spec as KS
        from gravitax.assembly import _panel_barycentric_interp1d, _cheb_panel_nodes
        from gravitax import rec_kernel_spec as RK, thermodynamics as THm
        from gravitax.background import compute_background
        from gravitax.gpu import pk_speed as PS
        from gradsolve.cuda import cuda_rodas5p as C
        from gravitax._verbose import quiet_kernel_builds
        quiet_kernel_builds()

        dirs3 = PK.DIRS[:3]
        if not (dirs3 == ("omega_b_h2", "omega_c_h2", "h")):
            raise AssertionError(PK.DIRS)
        nt = 3
        self.nt = nt
        K = np.geomspace(*K_OUT)
        kn_all = np.asarray(PK.K_NODES_NP)
        spec = (tuple(KS.PK_PANELS[0][:-1]), tuple(KS.PK_PANELS[1][:-1]))       # the panels up to 5 /Mpc
        nku = int(_cheb_panel_nodes(spec).size)
        if not (float(spec[0][-1]) == 5.0 and np.array_equal(_cheb_panel_nodes(spec), kn_all[:nku])):
            raise AssertionError
        KN = kn_all[:nku]
        row0 = 0                                                                # the one save kept (z = 0)
        self.k = K

        def _post_core(S, A_s, n_s, k_pivot, n_run):
            ko, kn = jnp.asarray(K), jnp.asarray(KN)
            d = S[:, row0, 0] / kn ** 2
            T = _panel_barycentric_interp1d(jnp.log(ko), jnp.log(kn), d[:, None], spec=spec)[:, 0]
            lr = jnp.log(ko / k_pivot)
            Pr = 2.0 * jnp.pi ** 2 / ko ** 3 * A_s * jnp.exp(((n_s - 1.0) + 0.5 * n_run * lr) * lr)
            return Pr * (T * ko ** 2) ** 2

        _post_jvp1 = jax.jit(jax.vmap(lambda S, dS, A, dA, n, dn: jax.jvp(lambda s_, a_, n_: _post_core(s_, a_, n_, 0.05, 0.0),
                                                                            (S, A, n), (dS, dA, dn))))
        CPU = jax.devices("cpu")[0]
        KD = jax.devices()[0]

        def _rec_rhs(s, y, p):
            z = -s
            g = lambda a_: p[6] + p[7] * a_ + p[8] * a_ ** 4   # noqa: E731
            return -THm.recfast_rhs_point(z, y, p[0], p[1], p[2], p[3], p[4], p[5], g, RK.REC_Z1, RK.REC_Z0, he_fit=True)
        thr = dict(cpu_threads=True) if os.environ.get("GRADSOLVE_CPU_THREADS") else {}
        HREC = C.build(_rec_rhs, RK.REC_NVAR, len(RK.REC_P_NAMES), 0, controller="gradsolve", device="cpu",
                       residual_check="componentwise", sources=lambda t_, y, p, s_: y, src_row=1, tangents=nt, **thr)
        with jax.default_device(CPU):
            _RTS = jnp.asarray(-RK.REC_SAVE_Z, jnp.float64)
            _RST0 = jnp.zeros((1, _RTS.shape[0]), jnp.float64)

        def _rec_in(th1, xx):
            t_ = dict(th1); t_.update(zip(dirs3, [xx[i] for i in range(nt)]))
            p = dict(E.BASE); p.update(t_)
            PS._lean_params(p, t_)
            rp = RK.rec_params(compute_background(p), p)
            return rp, RK.rec_y0(rp)

        def _rec_in_tan(th1):
            x = jnp.stack([th1[d] for d in dirs3])
            (rp, y0), (drp, dy0) = jax.vmap(lambda e: jax.jvp(lambda xx: _rec_in(th1, xx), (x,), (e,)), out_axes=(None, 0))(jnp.eye(nt))
            return rp, y0, drp, dy0

        @jax.jit
        def _rec_host(th):
            rp, y0, drp, dy0 = jax.vmap(_rec_in_tan)(th)
            inp = C.prepare_device(HREC, y0, rp, t0=-RK.REC_Z0, t1=-RK.REC_Z1, rtol=E.REC_RTOL, atol=E.REC_ATOL, dt0=None,
                                   save_times=_RTS, srctab=_RST0, order=None, dy0=jnp.moveaxis(dy0, 1, 0), dparams=jnp.moveaxis(drp, 1, 0))
            yf, na, nr, st, ys, dyf, dys, tst = C.run(HREC, inp, max_steps=50000, block=128)
            return ys, jnp.moveaxis(dys, 0, 1), st, tst

        def _rest_one(th1, xx, ys1):
            t_ = dict(th1); t_.update(zip(dirs3, [xx[i] for i in range(nt)]))
            p = dict(E.BASE); p.update(t_)
            PS._lean_params(p, t_)
            rp = RK.rec_params(compute_background(p), p)
            return PS.pre_one_v(t_, RK.rec_post(ys1, rp), lean=True)

        def _rest_tan_one(th1, ys1, dys1):
            x = jnp.stack([th1[d] for d in dirs3])
            primal, tan = jax.vmap(lambda e, yd: jax.jvp(lambda xx, yy: _rest_one(th1, xx, yy), (x, ys1), (e, yd)),
                                   out_axes=(None, 0))(jnp.eye(nt), dys1)
            return primal, jax.tree_util.tree_map(lambda v: jnp.where(jnp.abs(v) < 1e-200, jnp.zeros_like(v), v), tan)
        _rest_tan = jax.jit(jax.vmap(_rest_tan_one))

        def pre_jvp(th):
            ys, dys, st, tst = _rec_host({kk: jax.device_put(v, CPU) for kk, v in th.items()})
            ys_d, dys_d = jax.device_put(ys, KD), jax.device_put(dys, KD)
            pr, tan = _rest_tan(th, ys_d, dys_d)
            mv = lambda v: jnp.moveaxis(v, 1, 0)  # noqa: E731
            dpr = dict(p_dot=mv(tan["p"])[:, :, :nku], y0_dot=mv(tan["y0"])[:, :, :nku], tab_dot=mv(tan["tab"]),
                       t_save_dot=mv(tan["t_save"]), src_dot=mv(tan["src"]))
            pr = dict(pr, p=pr["p"][:, :nku], y0=pr["y0"][:, :nku])
            pr = dict(pr, t_save=pr["t_save"][:, -1:], src=pr["src"][:, -1:])
            dpr = dict(dpr, t_save_dot=dpr["t_save_dot"][:, :, -1:], src_dot=dpr["src_dot"][:, :, -1:])
            return pr, dpr, (st, tst)

        built, _ = P5T.build_phases_tan(P5T.default_build_kw(self.kdev), nt)
        lane = P5T.P5Tan(KN, np.asarray(PK.T0_NP)[:nku], built, nt)
        lane_w = None
        if o["warp_bmax"]:
            from gravitax.gpu import pk_p5 as _P5
            import functools as _ft
            _kw = {kk: v for kk, v in P5T.default_build_kw(self.kdev).items() if kk != "cpu_threads"}
            built_w = []
            for j, ph in enumerate(_P5.phase_list()):
                hier = _P5.hier_cfg(ph["g"], ph["p"], ph["L"])
                f = _ft.partial(_P5.rhs_gen, hier=hier, nu=ph["nu"], closure="ufa")
                ex = dict(sources=KS.sources_flat_pk, src_row=4, saves_u="stepper") if j in P5T.SAVE_PHASES else {}
                try:                                    # the matvec field where the right-hand side is linear in y, else the code field
                    H = C.build(f, int(hier["nvar"]), 7, int(KS.TAB_LEN), tangents=nt, layout="warp", warp_field=o["warp_field"], **_kw, **ex)
                except Exception:  # noqa: BLE001
                    if o["warp_field"] != "matvec":
                        raise
                    H = C.build(f, int(hier["nvar"]), 7, int(KS.TAB_LEN), tangents=nt, layout="warp", warp_field="code", **_kw, **ex)
                built_w.append((H, hier, ph))
            lane_w = P5T.P5Tan(KN, np.asarray(PK.T0_NP)[:nku], built_w, nt)
        fac = np.full(nku, o["factor"])
        RT, AT = jnp.asarray(np.asarray(PK.RTOL)[:nku] * fac), jnp.asarray(np.asarray(PK.ATOL)[:nku] * fac)
        T0S = jnp.asarray(np.asarray(PK.T0_NP)[:nku])

        def lane_for(B_):
            return lane_w if (lane_w is not None and B_ <= o["warp_bmax"]) else lane

        def kernel(pr, dpr):
            prk = dict(p=pr["p"], y0=pr["y0"], tab=pr["tab"], t_save=pr["t_save"], src=pr["src"])
            B_ = int(pr["tab"].shape[0])
            if lane_w is not None and B_ <= o["warp_bmax"]:
                return lane_w.solve_tan(prk, dpr, RT, AT, T0S, block=32)
            return lane.solve_tan(prk, dpr, RT, AT, T0S, block=o["block"])

        def post5(pr, S, dS):
            B = S.shape[0]
            zB, oB = jnp.zeros((B,)), jnp.ones((B,))
            dS5 = jnp.concatenate([dS, jnp.zeros((2,) + dS.shape[1:], dS.dtype)])
            dA5 = jnp.stack([zB] * 3 + [pr["A_s"], zB])
            dn5 = jnp.stack([zB] * 4 + [oB])
            Pv, dP = jax.vmap(lambda d, da, dn: _post_jvp1(S, d, pr["A_s"], da, pr["n_s"], dn))(dS5, dA5, dn5)
            return Pv[0], dP

        self._pre_jvp, self._kernel, self._post5, self._lane_for = pre_jvp, kernel, post5, lane_for
        self._jnp, self._jax = jnp, jax

    def __call__(self, cols):
        jnp, jax = self._jnp, self._jax
        th = {kk: jnp.asarray(np.asarray(cols[kk], dtype=np.float64)) for kk in API.SAMPLED}
        B = int(th["h"].shape[0])
        pr, dpr, (rst, rtst) = self._pre_jvp(th)
        S, dS, raw = self._kernel(pr, dpr)
        Pv, dP = self._post5(pr, S, dS)
        jax.block_until_ready(dP)
        lst, ltst = self._lane_for(B).lane_status(B, raw, S, dS)
        status = cosmology_status(lst, ltst, rst, rtst, B, self.nt)
        return np.asarray(Pv), np.asarray(dP), status


class GPUPkDerivatives:
    """Linear P(k) at z = 0 and its derivatives for batches of cosmologies, on one NVIDIA GPU. One instance per process
    (the builds are shared by every call); call with batches of any size B.

    setting: one of SETTINGS. kernel_device: 'gpu', or 'cpu' for a test run on gradsolve's CPU build."""

    def __init__(self, setting: str = "default_pk_derivatives", kernel_device: str = "gpu"):
        if setting not in SETTINGS or kernel_device not in ("gpu", "cpu"):
            raise ValueError("This configuration is not available in this release.")
        key = (setting, kernel_device)
        if _STATE["key"] is not None and _STATE["key"] != key:
            raise RuntimeError(f"gravitax.gpu_pk_derivatives: this process runs {_STATE['key']}; one setting per process: "
                               f"start a new process for {key}")
        if _STATE["route"] is None:
            API.apply_setting(setting)
            if kernel_device == "cpu":
                os.environ["JAX_PLATFORMS"], os.environ["CUDA_VISIBLE_DEVICES"] = "cpu", ""
                import jax
                jax.config.update("jax_platforms", "cpu")
            env = API.setting_environment(setting)
            _STATE["route"] = _Route(env, kernel_device)
            _STATE["key"] = key
        self.route, self.setting, self.kernel_device = _STATE["route"], setting, kernel_device
        self.k = self.route.k

    def __call__(self, params) -> dict:
        """params: as gpu_spectra. Returns k, z, pk, d_pk, directions, status and setting."""
        cols = API._theta(params)
        if np.any(cols["A_s"] <= 0):
            raise ValueError("params: A_s must be positive")
        API._memory_check(self.setting, int(cols["A_s"].shape[0]), repr(self.setting), "gravitax.gpu_pk_derivatives")
        Pv, dP, status = self.route(cols)
        return assemble_output(self.route.k, Pv, dP, status, self.setting)


def gpu_pk_derivatives(params, setting: str = "default_pk_derivatives") -> dict:
    """GPUPkDerivatives(setting)(params), with the instance kept for the process."""
    if setting not in _INSTANCES:
        _INSTANCES[setting] = GPUPkDerivatives(setting)
    return _INSTANCES[setting](params)
