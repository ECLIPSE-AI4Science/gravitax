"""Massive-neutrino CMB spectra on the GPU path: one entry point, one call per batch of B cosmologies.

The module sits beside e2e_kernel.py (the massless path) and mnu_two_launch.py (the two-launch massive-neutrino kernel
driver). Settings that depend on the environment (recombination form, pre-stage device, chi grid, post stage) are
taken from the already-imported e2e_kernel module, so a massive-neutrino call follows the same settings as a massless
call in the same process.

Optional environment variables read by this module (all unset by default):
  MNU_KERNEL_LAYOUT, _WARP_FIELD, _LAYOUT_BLOCK, _LAYOUT_BLOCK_L2, _LAYOUT_BMAX, _L1_PRECISION, _L1_BMIN, _L2_PRECISION,
  _L2_BMIN, _L2_BLOCK   the forward C_l kernel builds per batch size (_kernel_variant_options)
  MNU_KERNEL_RSA, MNU_KERNEL_RSA_BMIN   a third launch with the radiation-streaming approximation (_kernel_build_options)
  MNU_LMAX_PHOTON_CL   photon hierarchy truncation of the C_l lane (solvers.mnu_lane_lmax_photon)
  MNU_PRE_FAST   pre-stage option (loop-free solves)

WHAT ONE CALL COMPUTES. ms = MassiveSpectra(num_massive_nu); out = ms(th), th = dict of (B,) float64 arrays:
omega_b_h2, omega_c_h2, h, n_s, A_s, tau_reion and mnu (the SUM of the masses, eV; three degenerate states share it
equally). Any further key (T_cmb, Y_He, ...) is merged into the pre stage's parameters.
  out["cl"]  tuple of 8 (B, 2499) arrays, l = 2..2500:
             unlensed TT, EE, TE, C_L^phiphi, then lensed TT, EE, TE, BB;
  out["diag"] device arrays for ms.assert_ok / ms.summary (statuses, attempts, pattern counts, the recombination
             kernel's statuses). No host synchronisation happens inside the call.

THE PATH, batched:
  pre     jit(vmap(mnu_two_launch.make_pre_cl)); the fixed parameters are kernel_spec._params({}) + the fiducial + mnu +
          num_massive_nu. With E2E_REC=gpu, one batched call of the recombination kernel (massive lane) followed by the
          same pre body with recomb_data, all in one jit. pre_batch='loop' instead runs jit(pre) once per cosmology and
          stacks the outputs.
  kernel  mnu_two_launch.TwoLaunch('cl', preset options) with lu_reciprocal and the forward tuning (launch 1 at
          maxrregcount 168, launch 2 at block 64). Inputs as mnu_two_launch.two_launch_inputs builds them; tau_switch is
          computed on the device as in solvers.mnu_switch_times. Tolerances: the preset's tols_panels149.npz times the
          preset's tolerance_factor; start times follow e2e_kernel.T0's rule.
  post    e2e_kernel.post_chunked(post, S, pr, B) on the statics' grids.
The massive-neutrino setting (fluid 'dfa', trigger k tau 31, k_fluid 0.05, n_q 4, l_max_nu 20) is read from
gravitax/data/reference_preset/preset_mnu.json; `opts=` overrides it (recorded in ms.check).

Usage:
    from gravitax.gpu import e2e_kernel as E; st = E.statics(rows[0]); post = E.make_post(st)
    ms = MassiveSpectra(1, st=st, post=post, cl_tol_factor=FACTOR)
    out = ms(th); jax.block_until_ready(out)
    ms.assert_ok(out)
or stage by stage: pr = ms.pre(th); ko = ms.kernel(pr); out = ms.post(pr, ko).
High-k Weyl rows: with e2e_kernel's E2E_PP_WEYL=pk the C_l post reads, after the N_K C_l rows of S, N_W rows of Phi + Psi
above k_sw. The kernel stage then also solves those modes with the massive P(k) problem at the C_l saves and the post
stage appends their rows (make_weyl_mnu, weyl_rows_mnu: the block above MassiveSpectra)."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GX = os.path.abspath(os.path.join(HERE, "..", ".."))
# The preset files are package data (gravitax/data/reference_preset/);
# GRAVITAX_PRESET_DIR overrides the folder.
from gravitax.data import reference_preset_dir, reference_preset_file  # noqa: E402
PRESET_DIR = reference_preset_dir()
PRESET_MNU = reference_preset_file("preset_mnu.json")
CL_TOLS = reference_preset_file("tols_panels149.npz")
PRESET_JSON = reference_preset_file("preset.json")

from gravitax.gpu import mnu_two_launch as M  # noqa: E402
from gravitax.gpu import pk_lane as PL  # noqa: E402
from gravitax import kernel_spec as KS  # noqa: E402
# MNU_PRE_FAST=1 (applied at import): the massive pre stage without sequential while loops or per-cosmology library
# solves: the z_re root by a vectorised bracket + Newton steps, loop-free reionization lookups, an unrolled binary
# search for the grid-constant interpolation and spline lookups, and spline solves by parallel cyclic reduction.
PRE_FAST = os.environ.get("MNU_PRE_FAST", "0") == "1"
if not (os.environ.get("MNU_PRE_FAST", "0") in ("0", "1")):
    raise AssertionError(os.environ.get("MNU_PRE_FAST"))
if PRE_FAST:
    from gravitax import thermodynamics as _THF, spline as _SPLF
    _THF._REION_ROOT = "grid_newton"; _THF._REION_LOOPFREE = True; _THF._INTERP_SEARCH = "scan_unrolled"
    _SPLF._SEARCH = "scan_unrolled"; _SPLF._TRIDIAG = "pcr"

# The fiducial parameters
FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}
CL_ROWS = ("tt", "ee", "te", "pp", "tt_lensed", "ee_lensed", "te_lensed", "bb_lensed")
CL_POST_KEYS = ("t_save", "live", "tau0", "tau_star", "A_s", "n_s", "T_cmb")
# The start-time floor of the massive P(k) problem (the high-k Weyl modes): pk_lane.t0_floor over every cell of its table
FLOOR_CELLS = ((dict(mnu=0.06), 1), (dict(mnu=0.06), 3), (dict(mnu=0.12), 3), (dict(mnu=0.30), 3), (dict(mnu=0.0), 1))
_DRIVERS = {}                               # TwoLaunch per (lane, options, device): the builds do not depend on the masses


def preset_options(path=PRESET_MNU):
    """The massive-neutrino options of the preset (preset_mnu.json 'massive_neutrinos'), resolved."""
    from gravitax.solvers import resolve_mnu_options
    with open(path) as f:
        return resolve_mnu_options(json.load(f)["massive_neutrinos"])


def base_params(num_massive_nu):
    """The pre stage's fixed parameters: mnu is replaced by th['mnu']; num_massive_nu is static (the
    background's state count)."""
    n_nu_species = int(num_massive_nu)
    return dict(KS._params({}), **FID, mnu=0.06, num_massive_nu=n_nu_species)


def floor_params(cells=FLOOR_CELLS):
    """Parameter dicts for pk_lane.t0_floor (the cell's own mnu)."""
    out = []
    for over, nm in cells:
        p = dict(KS._params({}), **FID)
        p.update(over)
        p["num_massive_nu"] = int(nm)
        out.append(p)
    return out


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ----------------------------------------------------------------------------------------------------------------------
# Pre-stage body with recomb_data (E2E_REC=gpu): a variant of mnu_two_launch.make_pre_cl whose thermodynamics call takes the
# recombination kernel's rec_post output rd (rd=None gives the standard call), as e2e_kernel.pre_one does.
# ----------------------------------------------------------------------------------------------------------------------
def make_pre_cl_rd(base, k_nodes, t0, chi, *, dead_scale, n_q, l_max_nu, lmaxnr=None):
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax import perturbations as P
    from gravitax.los_gemm import chi_save_times
    full = KS.make_flat_mnu("cl", n_q, l_max_nu, False, lmaxnr)
    k = jnp.asarray(k_nodes, jnp.float64)
    t0 = jnp.asarray(t0, jnp.float64)
    chi = jnp.asarray(chi, jnp.float64)
    nk = int(k.shape[0])

    def pre(th, rd=None):
        p = dict(base)
        p.update(th)
        bg = compute_background(params=p)
        thermo = compute_thermodynamics(bg, p) if rd is None else compute_thermodynamics(bg, p, recomb_data=rd)
        g = P.tabulate_perturbation_inputs(bg, thermo, uniform_interp=True, n_uniform=KS.N_UNIFORM)
        sp = [g["sp_a"]._u, g["sp_opacity"]._u, g["sp_cs2"]._u]
        U = sp[0]._x
        nU = U.shape[0]
        tab = jnp.concatenate([jnp.stack([U[0], (U[-1] - U[0]) / (nU - 1)])] + [x for sq in sp for x in (sq._y, sq._S)])
        nu = [jnp.concatenate([jnp.stack([sq._x[0], (sq._x[-1] - sq._x[0]) / (sq._x.shape[0] - 1)]), sq._y, sq._S])
              for sq in (g["logrhonu_spline"], g["logpnu_spline"])]
        tab = jnp.concatenate([tab] + nu)
        bgv = g["bg_vec"]
        prow = jnp.concatenate([k[:, None], jnp.broadcast_to(bgv[:7], (nk, 7))], axis=1)
        y0 = full["ics_batch"](k, t0, bg["grhornomass"], bg["grhob"], bg["grhoc"], g["grho_rad"], bgv[6], bgv[5],
                               bgv[7], bgv[8])
        t_save, live = chi_save_times(bg["tau0"], chi, scale=dead_scale)
        a_s = g["sp_a"].evaluate(t_save)
        lna = jnp.log(jnp.maximum(a_s, 1e-30))
        src = jnp.stack([a_s, g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save),
                         g["sp_exptau"].evaluate(t_save), g["logrhonu_spline"].evaluate(lna),
                         g["logpnu_spline"].evaluate(lna), g["logpnu_spline"].derivative(lna)], -1)
        return dict(tab=tab, p=prow, y0=y0, src=src, t_save=t_save, live=live, tau0=bg["tau0"],
                    tau_star=jnp.asarray(thermo["tau_star"], jnp.float64), A_s=jnp.asarray(p["A_s"], jnp.float64),
                    n_s=jnp.asarray(p["n_s"], jnp.float64), T_cmb=jnp.asarray(p["T_cmb"], jnp.float64))
    return pre


def make_rec_massive(base, device, rtol, atol):
    """jit: th (dict of (B,)) -> (recomb_data batched, statuses (B,)): the recombination kernel's massive lane, with this
    object's base. rec.raw is the same function unjitted, for a caller that puts it in one jit with the pre bodies."""
    from gravitax import rec_kernel_spec as R
    from gravitax.background import compute_background
    from gradsolve.cuda import cuda_rodas5p as C
    thr = dict(cpu_threads=True) if device == "cpu" and os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    h = C.build(lambda s, y, p, tab: R.rec_flat_ascending(s, y, p, tab), R.REC_NVAR, len(R.REC_P_NAMES),
                R.REC_NU_TAB_LEN, controller="gradsolve", device=device, residual_check="componentwise",
                sources=lambda t_, y, p, s: y, src_row=1, **thr)
    ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64)

    def a_one(th):
        p = dict(base)
        p.update(th)
        bg = compute_background(params=p)
        rp, rt = R.rec_params_mnu(bg, p)
        return rp, R.rec_y0(rp), rt

    def rec_raw(th):
        rp, y0r, rtab = jax.vmap(a_one)(th)
        nb = rp.shape[0]
        inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=rtol, atol=atol, dt0=None,
                               save_times=jnp.broadcast_to(ts, (nb, ts.shape[0])),
                               srctab=jnp.zeros((nb, ts.shape[0]), jnp.float64), order=None, tab=rtab,
                               group=jnp.arange(nb, dtype=jnp.int32))
        out = C.run(h, inp, max_steps=50000, block=128)
        return jax.vmap(R.rec_post)(out[4], rp), out[3]
    rec = jax.jit(rec_raw)
    rec.raw, rec.handle = rec_raw, h
    return rec


def make_rec_massive_host(base, rtol, atol):
    """jit: th (dict of (B,), on the host CPU) -> (rp (B, n_rec_params), saves (B, n_save, REC_NVAR), statuses (B,)), all on the host:
    the recombination kernel's massive lane (rec_params_mnu with the neutrino table) with the CPU build of gradsolve
    (GRADSOLVE_CPU_THREADS threads when set) and without the final rec_post, which the caller runs on the card
    (R.rec_post(saves, rp)). rec.handle is the build handle."""
    from gravitax import rec_kernel_spec as R
    from gravitax.background import compute_background
    from gradsolve.cuda import cuda_rodas5p as C
    cpu = jax.devices("cpu")[0]
    thr = dict(cpu_threads=True) if os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    h = C.build(lambda s, y, p, tab: R.rec_flat_ascending(s, y, p, tab), R.REC_NVAR, len(R.REC_P_NAMES),
                R.REC_NU_TAB_LEN, controller="gradsolve", device="cpu", residual_check="componentwise",
                sources=lambda t_, y, p, s: y, src_row=1, **thr)
    with jax.default_device(cpu):
        ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64)

    def a_one(th):
        p = dict(base)
        p.update(th)
        bg = compute_background(params=p)
        rp, rt = R.rec_params_mnu(bg, p)
        return rp, R.rec_y0(rp), rt

    @jax.jit
    def rec_host(th):
        rp, y0r, rtab = jax.vmap(a_one)(th)
        nb = rp.shape[0]
        inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=rtol, atol=atol, dt0=None,
                               save_times=jnp.broadcast_to(ts, (nb, ts.shape[0])),
                               srctab=jnp.zeros((nb, ts.shape[0]), jnp.float64), order=None, tab=rtab,
                               group=jnp.arange(nb, dtype=jnp.int32))
        out = C.run(h, inp, max_steps=50000, block=128)
        return rp, out[4], out[3]
    rec_host.handle, rec_host.cpu_threads = h, bool(thr)
    return rec_host


def cl_tolerance_file(E, k):
    """The C_l lane's per-node tolerance file: the preset's tols_panels149.npz on its 149 panel nodes, or, with
    E2E_HIGHL's fifth k panel (gravitax.gpu.highl._ktop, E2E_KTOP / E2E_KTOP_N; l <= 5000), the extended file in
    e2e_kernel.TOLS_FILE, checked here to extend the preset's 149 rows and the k = 0.5 node's values to the new nodes."""
    k = np.asarray(k, dtype=np.float64)
    if k.size == 149:
        return CL_TOLS
    if os.environ.get("E2E_KMID"):
        # With E2E_KMID: highl's split of the [8e-3, 0.5] panel (tols_kmid.npz, then the k-top extension), written by
        # gravitax.gpu.highl. The file must be on these nodes, and its 62 nodes below k = 8e-3 must equal the preset's values.
        tf = str(E.TOLS_FILE)
        tv, t0 = np.load(tf), np.load(CL_TOLS)
        keep = 8 + 16 + 40 - 2
        ok = (np.asarray(tv["k"]).size == k.size and np.allclose(np.asarray(tv["k"]), k, rtol=1e-12, atol=0)
              and np.array_equal(tv["rtol"][:keep], t0["rtol"][:keep]) and np.array_equal(tv["atol"][:keep], t0["atol"][:keep]))
        if not ok:
            raise ValueError(f"C_l lane with E2E_KMID and {k.size} k nodes: {tf} is not the expected tolerance file on these nodes")
        return tf
    tf = str(E.TOLS_FILE)
    tv, t0 = np.load(tf), np.load(CL_TOLS)
    n0 = int(np.asarray(t0["k"]).size)
    ok = (np.asarray(tv["k"]).size == k.size and np.allclose(np.asarray(tv["k"][:n0]), np.asarray(t0["k"]), rtol=1e-12, atol=0)
          and np.array_equal(tv["rtol"][:n0], t0["rtol"]) and np.array_equal(tv["atol"][:n0], t0["atol"])
          and np.all(tv["rtol"][n0:] == t0["rtol"][-1]) and np.all(tv["atol"][n0:] == t0["atol"][-1]))
    if not ok:
        raise ValueError(f"C_l lane with {k.size} k nodes: {tf} is not the expected tolerance file for E2E_HIGHL's fifth k panel on these nodes")
    return tf


def _switch_fn(k_nodes, opts):
    """jit: t_end (B,) -> tau_switch (B, N_K): solvers.mnu_switch_times per cosmology, on the device. The static part
    (trigger / k on the nodes that may switch, inf elsewhere) is mnu_switch_times at t_end = inf; a node switches for a
    cosmology iff its tau_sw < that cosmology's t_end."""
    from gravitax.solvers import mnu_switch_times
    sw0 = jnp.asarray(mnu_switch_times(np.asarray(k_nodes, dtype=np.float64), np.inf, opts))
    return jax.jit(lambda t_end: jnp.where(sw0[None, :] < t_end[:, None], sw0[None, :], jnp.inf))


# The default forward C_l build: residual check normwise_cheap on both launches. The P(k) problem's builds (the Weyl modes) use
# componentwise (named explicitly by mnu_two_launch.build_layout).
DEFAULT_CL_RESIDUAL_CHECK = "normwise_cheap"
# Kernel keys of the forward C_l build at the massive-neutrino setting (checked under GPU JAX only;
# the residual-check guard runs everywhere).
REFERENCE_CL_KEYS_GPU = {"launch1": "0073a69a5010028d", "launch2": "018d081f339d43a6"}
REFERENCE_ENGINE_PREFIX = "64bd7bc"
# Kernel keys of the same build for the other supported engine builds.
REFERENCE_CL_KEYS_GPU_ALT = {"launch1": "e18932fcc082fdf3", "launch2": "02f170b75880bdf8"}
ALT_ENGINE_PREFIXES = ("36f4dd3a", "f492caf1")
REFERENCE_CL_KEYS_BY_ENGINE = {REFERENCE_ENGINE_PREFIX: REFERENCE_CL_KEYS_GPU,
                               **{p: REFERENCE_CL_KEYS_GPU_ALT for p in ALT_ENGINE_PREFIXES}}
SETTING_4 = {"fluid": "dfa", "trigger_ktau": 31.0, "k_fluid": 0.05, "n_q": 4, "l_max_nu": 20}


def _engine_commit():
    d = os.environ.get("E2E_ENGINE_DIR")
    try:
        return open(os.path.join(d, "COMMIT")).read().strip() if d else ""
    except OSError:
        return ""


def _check_cl_build(drv, keys=True):
    """Raise unless both launches of a forward C_l TwoLaunch carry the expected residual check and, under GPU JAX with a
    recognised engine at the massive-neutrino setting, that engine's kernel keys (keys=False: the residual check only)."""
    chk = drv.check()
    want = DEFAULT_CL_RESIDUAL_CHECK
    for name in ("launch1", "launch2"):
        if name in chk and chk[name]["residual_check"] != want:
            raise RuntimeError("This configuration is not available in this release.")
    s4 = keys and "nu_ur" not in chk["options"] and all(chk["options"].get(k) == v for k, v in SETTING_4.items())   # nu_ur: another launch-2 layout, another key
    eng = _engine_commit()
    reference_keys = next((v for p, v in REFERENCE_CL_KEYS_BY_ENGINE.items() if eng.startswith(p)), None) if eng else None
    if s4 and jax.default_backend() == "gpu" and reference_keys is not None:
        for name, want in reference_keys.items():
            if name in chk and chk[name]["key"] != want:
                raise RuntimeError("This configuration is not available in this release.")


TAN_BLOCK_DEFAULT = 128                      # TwoLaunch's default block (the engine run()'s)


WARP_BLOCK = 32                              # the warp layout's launch block (both launches)


def _parse_block_rule(raw):
    """'32' -> ((None, 32),); '1:32,16:64' -> ((1, 32), (16, 64)): (largest B, block) pairs in increasing B."""
    pairs = []
    for part in raw.split(","):
        a = part.strip().split(":")
        if len(a) == 1 and len(pairs) == 0 and "," not in raw:
            bmax, blk = None, a[0]
        elif len(a) == 2:
            bmax, blk = a
        else:
            raise ValueError(f"MNU_KERNEL_LAYOUT_BLOCK must be an integer or BMAX:BLOCK,..., got {raw!r}")
        if not blk.isdigit() or int(blk) < 1 or (bmax is not None and (not bmax.isdigit() or int(bmax) < 1)):
            raise ValueError(f"MNU_KERNEL_LAYOUT_BLOCK must be positive integers, got {raw!r}")
        pairs.append((None if bmax is None else int(bmax), int(blk)))
    if [p[0] for p in pairs] != sorted(p[0] for p in pairs if p[0] is not None) and len(pairs) > 1:
        raise ValueError(f"MNU_KERNEL_LAYOUT_BLOCK: BMAX must increase, got {raw!r}")
    return tuple(pairs)


def _block_for(rule, B):
    """The launch block of a batch of B under a _parse_block_rule rule."""
    for bmax, blk in rule:
        if bmax is None or B <= bmax:
            return blk
    return rule[-1][1]


def _kernel_build_options(env=None):
    """MNU_KERNEL_RSA=1 (with MNU_KERNEL_RSA_BMIN), for ALL forward C_l kernel builds (None when unset): a third launch with the
    radiation-streaming approximation after tau_rsa(k) on launch 2's nodes (gravitax/rsa_mnu.py; mnu_two_launch.TwoLaunch(rsa=True)),
    run block 128, only for batches B >= MNU_KERNEL_RSA_BMIN (default 1: every batch; a run switch of the same build). Needs the fluid on."""
    env = os.environ if env is None else env
    g = lambda n: (env.get(n) or "").strip()      # noqa: E731
    rsa = g("MNU_KERNEL_RSA")
    if rsa not in ("", "0", "1"):
        raise ValueError(f"MNU_KERNEL_RSA must be 1 (or 0 / unset), got {rsa!r}")
    bmin = g("MNU_KERNEL_RSA_BMIN")
    if bmin and (not bmin.isdigit() or int(bmin) < 1 or rsa != "1"):
        raise ValueError(f"MNU_KERNEL_RSA_BMIN must be a positive integer and needs MNU_KERNEL_RSA=1, got {bmin!r}")
    if rsa != "1":
        return None
    return dict(rsa=True, l3_block=128, rsa_bmin=int(bmin) if bmin else 1)


def _kernel_variant_options(env=None):
    """The MNU_KERNEL_* options of the forward C_l kernel builds (None when none is set):
          MNU_KERNEL_LAYOUT=warp         both launches built with gradsolve's warp layout (layout='warp'), launched at block 32, no register cap;
                                         used only when B <= MNU_KERNEL_LAYOUT_BMAX
          MNU_KERNEL_WARP_FIELD=matvec   the warp layout's field form (warp_field=; 'matvec' default, or 'code')
          MNU_KERNEL_LAYOUT_BLOCK=32     the warp build's launch block (both launches): one integer, or a list BMAX:BLOCK,... (e.g. '1:32,16:64': block 32 for
                                         B <= 1, 64 for B <= 16; a batch beyond the last BMAX takes the last block). Default 32. The block is a run argument,
                                         not a build option: one build serves every block
          MNU_KERNEL_LAYOUT_BLOCK_L2     launch 2's block in the warp build, same syntax (MNU_KERNEL_LAYOUT_BLOCK then names launch 1's); unset = launch 1's block
          MNU_KERNEL_L2_BLOCK=64         the float32 launch 2's block (positive integer); default 64
          MNU_KERNEL_LAYOUT_BMAX=16      the largest batch that takes the warp build (default 16); larger batches take the per-thread default
          MNU_KERNEL_L2_PRECISION=float32  launch 2 built with precision='float32'; used at B >= MNU_KERNEL_L2_BMIN (default 128) unless the warp build applies
          MNU_KERNEL_L1_PRECISION=float32  launch 1 built with precision='float32' (live mask on); used at B >= MNU_KERNEL_L1_BMIN (default 128) unless the warp
                                         build applies; its saves and final state are cast to float64 before the merge and the projection
        Forward C_l builds only."""
    env = os.environ if env is None else env
    g = lambda n: (env.get(n) or "").strip()      # noqa: E731

    def posint(name, default):
        raw = g(name)
        if not raw:
            return default
        if not raw.isdigit() or int(raw) < 1:
            raise ValueError(f"{name} must be a positive integer, got {raw!r}")
        return int(raw)
    layout, l2p = g("MNU_KERNEL_LAYOUT"), g("MNU_KERNEL_L2_PRECISION")
    if layout not in ("", "warp"):
        raise ValueError(f"MNU_KERNEL_LAYOUT must be 'warp' (or unset), got {layout!r}")
    if l2p not in ("", "float32"):
        raise ValueError(f"MNU_KERNEL_L2_PRECISION must be 'float32' (or unset), got {l2p!r}")
    if not layout and (g("MNU_KERNEL_WARP_FIELD") or g("MNU_KERNEL_LAYOUT_BMAX") or g("MNU_KERNEL_LAYOUT_BLOCK") or g("MNU_KERNEL_LAYOUT_BLOCK_L2")):
        raise ValueError("MNU_KERNEL_WARP_FIELD / MNU_KERNEL_LAYOUT_BMAX / MNU_KERNEL_LAYOUT_BLOCK(_L2) need MNU_KERNEL_LAYOUT=warp")
    if not l2p and (g("MNU_KERNEL_L2_BMIN") or g("MNU_KERNEL_L2_BLOCK")):
        raise ValueError("MNU_KERNEL_L2_BMIN / MNU_KERNEL_L2_BLOCK need MNU_KERNEL_L2_PRECISION=float32")
    l1p = g("MNU_KERNEL_L1_PRECISION")
    if l1p not in ("", "float32"):
        raise ValueError(f"MNU_KERNEL_L1_PRECISION must be 'float32' (or unset), got {l1p!r}")
    if not l1p and g("MNU_KERNEL_L1_BMIN"):
        raise ValueError("MNU_KERNEL_L1_BMIN needs MNU_KERNEL_L1_PRECISION=float32")
    field = g("MNU_KERNEL_WARP_FIELD") or "matvec"
    if field not in ("matvec", "code"):
        raise ValueError(f"MNU_KERNEL_WARP_FIELD must be 'matvec' or 'code', got {field!r}")
    if not layout and not l2p and not l1p:
        return None
    out = dict(l1_precision=None, l1_bmin=None, l1_block=None, l1_maxrreg=None)
    if l1p:
        out.update(l1_precision=l1p, l1_bmin=posint("MNU_KERNEL_L1_BMIN", 128))
    if layout:
        out.update(layout=layout, warp_field=field, layout_bmax=posint("MNU_KERNEL_LAYOUT_BMAX", 16),
                   layout_block=_parse_block_rule(g("MNU_KERNEL_LAYOUT_BLOCK") or str(WARP_BLOCK)),
                   layout_block_l2=_parse_block_rule(g("MNU_KERNEL_LAYOUT_BLOCK_L2")) if g("MNU_KERNEL_LAYOUT_BLOCK_L2") else None)
    if l2p:
        out.update(l2_precision=l2p, l2_bmin=posint("MNU_KERNEL_L2_BMIN", 128), l2_block=posint("MNU_KERNEL_L2_BLOCK", None))
    return out


CL_ONLY_OPTION_KEYS = ("late_switch_tau",)   # option keys of the C_l lane only (solvers.resolve_mnu_options); dropped for the P(k) lane


def _lane_opts(opts, lane):
    """The options a lane's drivers get: for the P(k) lane (and the Weyl modes, which use its layout) without the C_l-only keys
    (CL_ONLY_OPTION_KEYS); for the C_l lane, opts as given."""
    if lane == "cl" or not any(k in opts for k in CL_ONLY_OPTION_KEYS):
        return opts
    return {k: v for k, v in opts.items() if k not in CL_ONLY_OPTION_KEYS}


def _pt_name(spec):
    """Name of a per-thread variant: 'l1f32', 'l2f32' or 'l1f32+l2f32'; None = the default build."""
    return "+".join(n for n, on in (("l1f32", spec["l1p"]), ("l2f32", spec["l2p"])) if on) or None


def _driver(lane, opts, k_nodes, device, variant=None):
    """TwoLaunch per (lane, options, device, nodes[, variant]): the forward C_l builds. variant: None (the default build), or
    ('warp', options) with options = _kernel_variant_options()'s dict, or ('pt', dict(l1p=bool, l2p=bool, rr=None)): the per-thread build with
    launch 1 and / or launch 2 in float32. ('l2f32', options) = ('pt', l2p only)."""
    if not (lane == "cl"):
        raise NotImplementedError("This configuration is not available in this release.")
    key = (lane, json.dumps(opts, sort_keys=True), device, np.asarray(k_nodes, np.float64).tobytes(), 0)
    bopt = _kernel_build_options()
    if bopt:
        key += ("rsa", bopt["l3_block"])
    if variant is not None:
        if variant[0] == "l2f32":
            variant = ("pt", dict(l1p=False, l2p=True, rr=None))
        if variant[0] == "warp":
            key += (variant[0], variant[1].get("warp_field"))
        else:
            key += (variant[0], tuple(sorted(variant[1].items())))
    if key not in _DRIVERS:
        build = dict(residual_check=DEFAULT_CL_RESIDUAL_CHECK)
        kw = {}
        if bopt:                                   # MNU_KERNEL_RSA=1: launch 3 (radiation streaming) on launch 2's nodes
            kw.update(rsa=True, block3=bopt["l3_block"])
        if variant is not None and variant[0] == "warp":
            build.update(layout="warp", warp_field=variant[1]["warp_field"])
            kw.update(block=WARP_BLOCK, forward_tuning=False)
        elif variant is not None and variant[0] == "pt":
            if variant[1].get("l1p"):
                kw["l1_build"] = dict(precision="float32")
            if variant[1].get("l2p"):
                kw["l2_build"] = dict(precision="float32")
        elif variant is not None:
            raise ValueError(variant)
        drv = M.TwoLaunch(lane, opts, k_nodes, device=device, tangents=0, build=build, **kw)
        _check_cl_build(drv, keys=variant is None)
        _DRIVERS[key] = drv
    return _DRIVERS[key]


# ----------------------------------------------------------------------------------------------------------------------
# High-k Weyl rows on the massive C_l lane. With e2e_kernel's E2E_PP_WEYL=pk (and E2E_PP_LIMBER=1) the C_l post
# (e2e_kernel.make_post) takes the Limber C_L^phiphi's Weyl source above k_sw from N_W extra rows of S, after the N_K C_l
# rows: (B, N_W, NS, 5), channel 4 = Phi + Psi at the C_l saves, channels 0-3 zero. On the massless lane
# e2e_kernel.make_weyl_kernel makes them; MassiveSpectra makes them here with the massive physics:
#   modes     e2e_kernel.WEYL_K (the top N_W nodes of kernel_spec.pk_k_nodes) as the massive P(k) lane's problem:
#             mnu_two_launch.TwoLaunch('pk') (the q-bin hierarchy to the switch, the fluid of opts after it), from the C_l
#             pre's tables, p-row densities and 7-column save rows, saved at the C_l saves. Tolerances e2e_kernel.WEYL_RTOL /
#             WEYL_ATOL; max_steps kernel_spec.PK_MAX_STEPS; start times pk_lane.pk_t0 with the P(k) lane's floor (fixed per run);
#             adiabatic initial states as the P(k) pre makes them.
#   Poisson   the sub-horizon Poisson equation with the massive neutrinos in the matter density, Sigma = 1, grho units
#             (background.grhoa2: 8 pi G a^2 rho_cb = grho_cb / a, 8 pi G a^2 rho_nu = grho_mnu rho_nu(a) / a^2):
#                 k^2 (Phi + Psi) = -8 pi G a^2 (rho_cb delta_cb + rho_nu delta_nu) = -(grho_cb delta_cb / a + grho_mnu rho_nu delta_nu / a^2),
#             grho_cb = grhoc + grhob (p rows 3, 4), grho_mnu (p row 6), rho_nu(a) = exp(save-row column 4) (one massless species
#             = 1), delta_cb and delta_nu = the P(k) lane's sources 0 and 3 (kernel_spec.make_flat_mnu('pk')).
#   dropped   the velocity part of the comoving densities, the photon and massless-neutrino densities, and the anisotropic
#             stress (Phi - Psi), which are small on sub-horizon scales. delta_nu is kept by default; weyl_delta_nu=False
#             (constructor) drops it.
# ----------------------------------------------------------------------------------------------------------------------
def weyl_rows_mnu(Sw, src, p, k, delta_nu=True):
    """The rows appended after the N_K C_l rows of S, (B, N_W, NS, 5): channel 4 = Phi + Psi by the Poisson equation above,
    channels 0-3 zero. Sw (B, N_W, NS, 4) the P(k) lane's sources (delta_cb, delta_c, delta_b, delta_nu) at the C_l saves;
    src (B, NS, 7) the C_l pre's save rows (column 0 = a, column 4 = ln rho_nu); p (B, N_K, 8) its p rows
    (3 grhoc, 4 grhob, 6 grho_mnu); k (N_W,). delta_nu=False: the cb term alone."""
    from gravitax.weyl_highk import poisson_weyl
    k = jnp.asarray(k, jnp.float64)

    def one(S1, s1, p1):
        a = s1[:, 0:1].reshape(-1)
        w = poisson_weyl(S1[..., 0], k, a, p1[0, 3] + p1[0, 4])
        if delta_nu:                    # grho_mnu rho_nu(a) / a^2 = (grho_mnu rho_nu(a) / a) / a: poisson_weyl's form, a per-save factor
            w = w + poisson_weyl(S1[..., 3], k, a, p1[0, 6] * jnp.exp(s1[:, 4]) / a)
        return w
    w = jax.vmap(one)(Sw, src, p)
    z = jnp.zeros_like(w)
    return jnp.stack([z, z, z, z, w], -1)


def _weyl_driver(opts, k_nodes, device):
    """TwoLaunch('pk') on the Weyl nodes, one per (options, nodes, device)."""
    key = ("pk_weyl", json.dumps(opts, sort_keys=True), device, np.asarray(k_nodes, np.float64).tobytes(), int(KS.PK_MAX_STEPS))
    if key not in _DRIVERS:
        _DRIVERS[key] = M.TwoLaunch("pk", opts, k_nodes, device=device, max_steps=int(KS.PK_MAX_STEPS))
    return _DRIVERS[key]


def make_weyl_mnu(opts, k_nodes, rtol, atol, t0, device, delta_nu=True):
    """The Weyl modes' runner (block above): wrun(pr) -> the TwoLaunch.run output of the modes (S (B, N_W, NS, 4), statuses,
    attempts, pattern counts, final states) plus rows (B, N_W, NS, 5) (weyl_rows_mnu) and tau_tab0 (B,) (each cosmology's first table
    knot, for the start-time floor check). pr: the C_l pre output, batched (tab, p, src, t_save). opts: the massive-neutrino options
    (a 'nu_ur' key is dropped); k_nodes, rtol, atol, t0 (N_W,); device 'cuda' or 'cpu'. wrun.inputs(p) -> (y0, p rows) of the modes;
    wrun.driver; wrun.check (the record)."""
    opts = {kk: v for kk, v in _lane_opts(opts, "pk").items() if kk != "nu_ur"}
    k = np.asarray(k_nodes, dtype=np.float64)
    drv = _weyl_driver(opts, k, device)
    full = KS.make_flat_mnu("pk", opts["n_q"], opts["l_max_nu"], False)
    tsw = _switch_fn(k, opts)
    kj = jnp.asarray(k)
    t0j = jnp.asarray(np.broadcast_to(np.asarray(t0, dtype=np.float64), k.shape))
    rtj, atj = jnp.asarray(rtol, jnp.float64), jnp.asarray(atol, jnp.float64)
    w0, wa = KS._BG_TAIL[1], KS._BG_TAIL[2]

    def _inputs(p):
        g = p[:, 0, 1:8]                # (grhog, grhornomass, grhoc, grhob, grhov, grho_mnu, amnu), the C_l p rows' densities
        # the P(k) pre's ICs: ics_batch(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu, grho_mnu, w0, wa), grho_rad = grhog +
        # grhornomass + grho_mnu (perturbations.tabulate_perturbation_inputs)
        y0 = jax.vmap(lambda b: full["ics_batch"](kj, t0j, b[1], b[3], b[2], b[0] + b[1] + b[5], b[6], b[5], w0, wa))(g)
        nb, nw = g.shape[0], kj.shape[0]
        pw = jnp.concatenate([jnp.broadcast_to(kj[None, :, None], (nb, nw, 1)), jnp.broadcast_to(g[:, None, :], (nb, nw, 7))], 2)
        return y0, pw
    inputs = jax.jit(_inputs)
    rows = jax.jit(lambda Sw, src, p: weyl_rows_mnu(Sw, src, p, kj, delta_nu))

    def _kernel_inputs(pr, y0, pw):
        t_end = pr["t_save"][:, -1]
        return dict(tab=pr["tab"], p=pw, y0=y0, src_tab=pr["src"], t_save=pr["t_save"], live=None, t0=t0j, t_end=t_end,
                    tau_switch=tsw(t_end), rtol=rtj, atol=atj)

    def wrun(pr):
        y0, pw = inputs(pr["p"])
        o = drv.run(_kernel_inputs(pr, y0, pw))
        o["rows"] = rows(o["S"], pr["src"], pr["p"])
        o["tau_tab0"] = jnp.exp(pr["tab"][:, 0])
        return o
    check = dict(lane="pk", n_nodes=int(k.size), k_first=float(k[0]), k_last=float(k[-1]), options=opts,
                 max_steps=int(KS.PK_MAX_STEPS), delta_nu=bool(delta_nu), kernel=drv.check())
    wrun.inputs, wrun.driver = inputs, drv
    wrun.check = check
    return wrun


class MassiveSpectra:
    """Massive-neutrino lensed C_l and C_L^phiphi for a batch of cosmologies (module docstring).

    num_massive_nu  1 or 3 (static: one object per count; the kernel builds are shared between objects)
    lanes           ('cl',)
    device          'cuda' (default when JAX sees a GPU) or 'cpu' (gradsolve's CPU builds)
    st, post        the C_l statics and post (e2e_kernel.statics / make_post); default E.statics(FID) and
                    E.make_post(st). Pass existing ones to share them with the massless path
    cl_tol_factor   factor on tols_panels149.npz; default the preset's tolerance_factor
    rec             'segscan' or 'gpu'; default e2e_kernel.E2E_REC
    pre_device      'gpu' (the kernel's device) or 'cpu'; default e2e_kernel.E2E_PRE_DEVICE
    rec_device      None (default: e2e_kernel.REC_DEVICE, i.e. E2E_REC_DEVICE) or 'cpu': with rec='gpu', pre_device 'gpu' and
                    pre_batch 'vmap', only the recombination kernel runs on the host (background + rec_params_mnu with the neutrino
                    table on the CPU, gradsolve's CPU build, GRADSOLVE_CPU_THREADS threads when set); its saves move to the card,
                    where rec_post and the pre body run in one jit (make_rec_massive_host).
    kernel_variants None (default: the MNU_KERNEL_* environment, _kernel_variant_options), {} (off) or that function's dict:
                    the forward C_l kernel builds chosen per batch size, B <= layout_bmax: both launches in gradsolve's warp layout
                    (blocks layout_block / layout_block_l2, default 32); else B >= l2_bmin: launch 2 alone in float32 (block l2_block,
                    default 64); else the default build. The variant builds are made at their first call and recorded in
                    check['cl']['kernel_variants']; ms.kernel_used[B] names the build and blocks each batch size took (per-thread
                    variants: launch 1 and / or 2 in float32, launch-1 register cap, L1 / L2 blocks)
    pk_floor_params parameter dicts whose largest first table knot sets the start-time floor of the high-k Weyl modes (the
                    massive P(k) problem; E2E_PP_WEYL=pk); default the five cells (FLOOR_CELLS). It depends on T_cmb and N_eff
                    only: a batch that varies them must pass its rows here (assert_ok checks the floor)
    opts            massive-neutrino options; default preset_mnu.json's
    pre_batch       'vmap' (default: one jit(vmap(pre)) call per lane) or 'loop' (jit(pre) once per cosmology, outputs stacked)
    weyl_delta_nu   read only under e2e_kernel's E2E_PP_WEYL=pk with the C_l lane (the high-k Weyl rows, block above): True keeps
                    the massive neutrinos' delta_nu in the Poisson equation, False drops it; None (default) = True. Recorded in
                    check['cl']['pp_weyl']
    """

    def __init__(self, num_massive_nu, *, lanes=("cl",), device=None, st=None, post=None, cl_tol_factor=None, rec=None,
                 pre_device=None, pk_floor_params=None, opts=None, pre_batch="vmap", rec_device=None, kernel_variants=None,
                 weyl_delta_nu=None):
        from gravitax.gpu import e2e_kernel as E
        from gravitax.solvers import resolve_mnu_options
        self.E = E
        self.nm = int(num_massive_nu)
        if not (self.nm in (1, 3)):
            raise AssertionError("masses: one massive state or three degenerate ones")
        self.lanes = tuple(lanes)
        if not (self.lanes == ("cl",)):
            raise AssertionError(self.lanes)
        if device is None:
            try:
                jax.devices("gpu")
                device = "cuda"
            except RuntimeError:
                device = "cpu"
        if not (device in ("cuda", "cpu")):
            raise AssertionError(device)
        self.device = device
        self.dev = jax.devices("gpu")[0] if device == "cuda" else jax.devices("cpu")[0]
        self.cpu = jax.devices("cpu")[0]
        self.rec = E.E2E_REC if rec is None else rec
        if not (self.rec in ("segscan", "gpu")):
            raise AssertionError(self.rec)
        self.pre_device = E.E2E_PRE_DEVICE if pre_device is None else pre_device
        if not (self.pre_device in ("gpu", "cpu")):
            raise AssertionError(self.pre_device)
        self.pre_dev = self.dev if self.pre_device == "gpu" else self.cpu
        if not (pre_batch in ("vmap", "loop")):
            raise AssertionError(pre_batch)
        self.pre_batch = pre_batch
        self.kvar = _kernel_variant_options() if kernel_variants is None else (dict(kernel_variants) or None)
        _bo = _kernel_build_options()
        self._rsa_bmin = _bo["rsa_bmin"] if (_bo and _bo["rsa"]) else None      # MNU_KERNEL_RSA(_BMIN); None = no launch 3
        self._drv_var, self.kernel_used = {}, {}
        self.rec_device = getattr(E, "REC_DEVICE", None) if rec_device is None else rec_device
        if not (self.rec_device in (None, "cpu")):
            raise AssertionError(self.rec_device)
        if self.rec_device:
            if not (self.rec == "gpu" and self.pre_device == "gpu" and pre_batch == "vmap"):
                raise AssertionError("rec_device='cpu' (E2E_REC_DEVICE=cpu) needs rec='gpu' (E2E_REC=gpu), pre_device 'gpu' (E2E_PRE_DEVICE unset) and pre_batch 'vmap'")
        self._body, self._pre_fn = {}, {}
        self.opts = resolve_mnu_options(preset_options() if opts is None else opts)
        nq, lm = self.opts["n_q"], self.opts["l_max_nu"]
        base = base_params(self.nm)
        self.base = base
        preset = json.load(open(PRESET_JSON))
        chk = dict(num_massive_nu=self.nm, lanes=list(self.lanes), device=device, rec=self.rec,
                   pre_device=self.pre_device, pre_batch=self.pre_batch, options=self.opts, preset_mnu=PRESET_MNU,
                   preset_mnu_sha256=_sha256(PRESET_MNU), engine_commit=getattr(E, "ENGINE_COMMIT", None),
                   e2e_label=getattr(E, "LABEL", None))
        from gravitax.solvers import mnu_lane_lmax_photon
        chk["lmax_photon"] = {ln: mnu_lane_lmax_photon(ln) for ln in self.lanes}     # MNU_LMAX_PHOTON_CL / _PK; unset = 15 / 12
        put = lambda x: jax.device_put(jnp.asarray(x), self.dev)          # noqa: E731
        if self.rec == "gpu":
            self._rec = (make_rec_massive_host(base, E.REC_RTOL, E.REC_ATOL) if self.rec_device == "cpu" else
                         make_rec_massive(base, "cuda" if self.pre_dev.platform == "gpu" else "cpu", E.REC_RTOL, E.REC_ATOL))
            chk["rec_kernel"] = dict(rtol=E.REC_RTOL, atol=E.REC_ATOL, max_steps=50000, block=128,
                                     residual_check=self._rec.handle.residual_check_resolved,
                                     rhs_fingerprint=self._rec.handle.rhs_fingerprint)
            if self.rec_device == "cpu":
                chk["rec_kernel"].update(device="cpu (rec_device)", cpu_threads=self._rec.cpu_threads,
                                         gradsolve_cpu_threads=os.environ.get("GRADSOLVE_CPU_THREADS"))
        if "cl" in self.lanes:
            from gravitax.assembly import _cheb_panel_nodes
            k = np.asarray(_cheb_panel_nodes())
            if not (E.E2E_KNODES == "panels149" and E.LENSED and np.allclose(np.asarray(E.K_NODES), k)):
                raise AssertionError("the C_l lane needs e2e_kernel with E2E_KNODES=panels149 and lensed spectra")
            if not (getattr(E, "CHI_STAR_REF", None) is None):
                raise NotImplementedError("This configuration is not available in this release.")
            fac = float(preset["tolerance_factor"]) if cl_tol_factor is None else float(cl_tol_factor)
            tols_file = cl_tolerance_file(E, k)                             # the preset's; E2E_HIGHL's fifth k panel: its extension
            tv = np.load(tols_file)
            if not (np.allclose(np.asarray(tv["k"]), k, rtol=1e-12, atol=0)):
                raise ValueError("This configuration is not available in this release.")
            rt, at = tv["rtol"] * fac, tv["atol"] * fac                     # preset tolerance
            t0 = np.maximum(np.minimum(0.001 / k, 0.1), 1e-5)               # e2e_kernel.T0's rule
            if st is None:
                st = E.statics(dict(FID))
            if post is None:
                post = E.make_post(st)
            self.st, self.post_cl = st, post
            chi = np.asarray(st["chi"])
            lnr = self.opts.get("lmax_nu_massless")          # opts['lmax_nu_massless']: the massless-neutrino cut of the layouts (None = the lane's 25)
            self._body["cl"] = (M.make_pre_cl(base, k, t0, chi, dead_scale=E.DEAD_SCALE, n_q=nq, l_max_nu=lm, lmaxnr=lnr)
                                if self.rec == "segscan" else
                                make_pre_cl_rd(base, k, t0, chi, dead_scale=E.DEAD_SCALE, n_q=nq, l_max_nu=lm, lmaxnr=lnr))
            self.k_cl, self.rt_cl, self.at_cl = k, rt, at
            self._cl_t0, self._cl_rt, self._cl_at = put(t0), put(rt), put(at)
            self._tsw_cl = _switch_fn(k, self.opts)
            self.drv_cl = _driver("cl", self.opts, k, device)
            chk["cl"] = dict(tols_file=tols_file, tols_sha256=_sha256(tols_file), tol_factor=fac,
                             e2e_tols_file_is_preset=os.path.realpath(str(E.TOLS_FILE)) == os.path.realpath(CL_TOLS),
                             rtol_first=float(rt[0]), atol_first=float(at[0]), n_k=int(k.size),
                             n_save=int(chi.size), dead_scale=float(E.DEAD_SCALE), chi_first=float(chi[0]),
                             kernel=self.drv_cl.check())
            if self.kvar:
                chk["cl"]["kernel_variants"] = dict(options=dict(self.kvar), builds={})
        # E2E_PP_WEYL=pk (block above): the high-k Weyl modes of the C_l post. Off (default): None, and no Weyl code runs
        self._weyl = None
        if "cl" in self.lanes and getattr(E, "PP_WEYL", False):
            self._weyl = self._make_weyl(E, chk, pk_floor_params, weyl_delta_nu)
        for lane, body in self._body.items():
            self._pre_fn[lane] = jax.jit(jax.vmap(body)) if self.pre_batch == "vmap" else jax.jit(body)
        if self.rec == "gpu" and self.pre_batch == "vmap":
            bodies = dict(self._body)

            if self.rec_device == "cpu":
                from gravitax import rec_kernel_spec as R

                def pre_dev(th, rp, saves):   # the card's part: rec_post and the bodies in ONE jit (the host made rp, saves)
                    rd = jax.vmap(R.rec_post)(saves, rp)
                    return {lane: jax.vmap(b)(th, rd) for lane, b in bodies.items()}
                self._pre_dev = jax.jit(pre_dev)
            else:
                def pre_gpu(th):      # e2e_kernel._make_pre_rec's form: recombination kernel, rec_post and the bodies in ONE jit
                    rd, status = self._rec.raw(th)
                    return {lane: jax.vmap(b)(th, rd) for lane, b in bodies.items()}, status
                self._pre_gpu = jax.jit(pre_gpu)
        mk = {kk: os.environ[kk] for kk in sorted(os.environ) if kk.startswith("MNU_KERNEL_")}
        if mk:   # the MNU_KERNEL_* knobs as this process saw them (absent when none is set)
            chk["env_mnu_kernel"] = mk
        if self._rsa_bmin is not None and isinstance(chk.get("cl"), dict):
            chk["cl"]["rsa_bmin"] = self._rsa_bmin
        self.check = chk

    # ------------------------------------------------------------------------------------------------------------------
    def pre(self, th):
        """th (dict of (B,)) -> {lane: pre dict, 'rec_status': (B,) or None}, on the kernel's device."""
        th = jax.device_put({kk: jnp.asarray(v, jnp.float64) for kk, v in th.items()}, self.pre_dev)   # no copy if there
        out = dict(rec_status=None)
        rd = None
        if self.rec_device == "cpu":               # the recombination kernel on the host, the rest of the pre on the card
            rp, saves, status = self._rec(jax.device_put(th, self.cpu))
            out.update(self._pre_dev(th, jax.device_put(rp, self.dev), jax.device_put(saves, self.dev)))
            out["rec_status"] = jax.device_put(status, self.dev)
            return out
        if self.rec == "gpu" and self.pre_batch == "vmap":
            lanes_out, out["rec_status"] = self._pre_gpu(th)
            out.update(lanes_out)
            return jax.device_put(out, self.dev) if self.pre_dev != self.dev else out
        if self.rec == "gpu":
            rd, out["rec_status"] = self._rec(th)
        for lane in self.lanes:
            f = self._pre_fn[lane]
            if self.pre_batch == "vmap":
                out[lane] = f(th) if rd is None else f(th, rd)
                continue
            B = int(np.shape(next(iter(th.values())))[0])                  # one jit call per cosmology
            with jax.default_device(self.pre_dev):
                one = [f({kk: v[i] for kk, v in th.items()}) if rd is None else
                       f({kk: v[i] for kk, v in th.items()}, jax.tree_util.tree_map(lambda x: x[i], rd))
                       for i in range(B)]
                out[lane] = {kk: jnp.stack([q[kk] for q in one]) for kk in one[0]}
        if self.pre_dev != self.dev:
            out = jax.device_put(out, self.dev)
        return out

    def kernel_inputs(self, lane, p):
        """mnu_two_launch.two_launch_inputs' dict from a BATCHED pre output (same values)."""
        t_end = p["t_save"][:, -1]
        t0, rt, at, tsw = self._cl_t0, self._cl_rt, self._cl_at, self._tsw_cl
        return dict(tab=p["tab"], p=p["p"], y0=p["y0"], src_tab=p["src"], t_save=p["t_save"], live=p["live"], t0=t0,
                    t_end=t_end, tau_switch=tsw(t_end), rtol=rt, atol=at)

    def kernel(self, pr):
        """pre output -> {lane: TwoLaunch.run output} (merged S per lane, statuses, attempts, pattern counts)."""
        out = {}
        for lane in self.lanes:
            drv = self._cl_driver(int(pr[lane]["t_save"].shape[0]))
            out[lane] = drv.run(self.kernel_inputs(lane, pr[lane]))
        if getattr(self, "_weyl", None) is not None:     # E2E_PP_WEYL=pk: the high-k Weyl modes at the C_l saves (massive P(k) problem)
            out["weyl"] = self._weyl(pr["cl"])
        return out

    def _cl_driver(self, B):
        """The forward C_l TwoLaunch for a batch of B cosmologies (kernel_variants in the class docstring)."""
        v = self.kvar
        if v and v.get("layout") and B <= v["layout_bmax"]:
            name, variant = "warp", ("warp", v)
        else:
            spec = dict(l1p=bool(v and v.get("l1_precision") and B >= v["l1_bmin"]), l2p=bool(v and v.get("l2_precision") and B >= v["l2_bmin"]),
                        rr=None)
            name = _pt_name(spec)
            variant = ("pt", spec) if name else None
        if name is None:                                          # default build; launch 1's block is a run argument (the driver's 128)
            drv = self.drv_cl
            if v:
                drv.block = TAN_BLOCK_DEFAULT
            self.kernel_used[B] = "default"
            self._rsa_gate(drv, B)
            return drv
        if name not in self._drv_var:
            self._drv_var[name] = _driver("cl", self.opts, self.k_cl, self.device, variant=variant)
            self.check["cl"]["kernel_variants"]["builds"][name] = self._drv_var[name].check()
        drv = self._drv_var[name]
        if name == "warp":                                     # the block is a run argument: one build, any block
            drv.block = _block_for(v["layout_block"], B)
            drv.block2 = _block_for(v["layout_block_l2"], B) if v.get("layout_block_l2") else None   # None: launch 2 at launch 1's block
            self.kernel_used[B] = f"warp:L1block{drv.block}:L2block{drv.block2 or drv.block}"
        else:
            drv.block = TAN_BLOCK_DEFAULT
            tag = name
            if variant[1]["l2p"]:
                drv.block2 = v["l2_block"] if v.get("l2_block") else M.FORWARD_L2_BLOCK                 # default launch-2 block unless named
                tag += f":L2block{drv.block2}"
            self.kernel_used[B] = tag
        self._rsa_gate(drv, B)
        return drv

    def _rsa_gate(self, drv, B):
        """MNU_KERNEL_RSA_BMIN: a driver built with launch 3 runs it only for B >= the threshold (below it, the two launches
        of the same builds run); the batch's choice is in kernel_used. No-op for a driver without launch 3."""
        if getattr(drv, "h3", None) is None:
            return
        drv.rsa_on = B >= (self._rsa_bmin or 1)
        self.kernel_used[B] += ":rsa" if drv.rsa_on else f":rsa_off(B<{self._rsa_bmin})"

    def _make_weyl(self, E, chk, pk_floor_params, delta_nu):
        """E2E_PP_WEYL=pk with the C_l lane (block above make_weyl_mnu): the Weyl modes' runner, its record in check['cl']['pp_weyl']."""
        if getattr(E, "PP_NONLIN", None):
            raise NotImplementedError("This configuration is not available in this release.")
        if not (int(self.k_cl.size) == int(E.N_K)):
            raise AssertionError("the post splits S after e2e_kernel.N_K rows: the C_l lane must have that many nodes")
        if delta_nu is None:
            delta_nu = True
        k = np.asarray(E.WEYL_K, dtype=np.float64)
        floor = PL.t0_floor(floor_params() if pk_floor_params is None else [dict(x) for x in pk_floor_params])
        t0 = PL.pk_t0(k, floor)
        rt, at = np.asarray(E.WEYL_RTOL, dtype=np.float64), np.asarray(E.WEYL_ATOL, dtype=np.float64)
        w = make_weyl_mnu(self.opts, k, rt, at, t0, self.device, delta_nu=bool(delta_nu))
        self.weyl_floor = floor
        self._weyl_args = dict(k=k, rtol=rt, atol=at, t0=t0, delta_nu=bool(delta_nu))
        chk["cl"]["pp_weyl"] = dict(
            k_sw=float(E.PP_WEYL_KSW), k_max=float(E.PP_WEYL_KMAX), spec=[list(x) for x in E.PP_WEYL_SPEC], n_nodes=int(k.size),
            tol_factor=os.environ.get("E2E_PP_WEYL_TOL") or "default (kernel_spec.PK_TOL_HI_FACTOR)", rtol_first=float(rt[0]),
            atol_first=float(at[0]), rtol_last=float(rt[-1]), atol_last=float(at[-1]), t0_floor=float(floor),
            t0_first=float(t0[0]), t0_last=float(t0[-1]), delta_nu=bool(delta_nu),
            poisson="k^2 (Phi + Psi) = -(grho_cb delta_cb / a" + (" + grho_mnu rho_nu(a) delta_nu / a^2)" if delta_nu else ")"),
            problem="massive P(k) lane (mnu_two_launch.TwoLaunch('pk')) at the C_l saves", runner=w.check)
        return w

    def post(self, pr, ko):
        """pre and kernel outputs -> {'cl': 8 D_l arrays, 'diag': device arrays}."""
        res = dict(cl=None)
        diag = dict(rec_status=pr.get("rec_status"))
        if "cl" in self.lanes:
            p, o = pr["cl"], ko["cl"]
            B = int(p["t_save"].shape[0])
            # E2E_LOS_LATE_TAPER: the post reads the scale factor at the saves, column 0 of the pre's source table
            late = getattr(self.E, "LATE_K0", None) is not None
            pc = {kk: p[kk] for kk in CL_POST_KEYS}
            if late:
                pc["src"] = p["src"][..., :1]
            if getattr(self, "_weyl", None) is None:
                res["cl"] = tuple(self.E.post_chunked(self.post_cl, o["S"], pc, B))
            else:   # E2E_PP_WEYL=pk: the N_W Weyl rows after the N_K C_l rows of S (e2e_kernel.make_post's layout)
                ow = ko.get("weyl")
                if ow is None:
                    raise KeyError("This configuration is not available in this release.")
                res["cl"] = tuple(self.E.post_chunked(self.post_cl, jnp.concatenate([o["S"], ow["rows"]], axis=1), pc, B))
                diag["weyl"] = dict(_diag(ow), tau_tab0=ow["tau_tab0"])
            diag["cl"] = _diag(o)
        res["diag"] = diag
        return res

    def __call__(self, th):
        pr = self.pre(th)
        return self.post(pr, self.kernel(pr))

    def summary(self, out):
        """Host summary of one call's diagnostics (mnu_two_launch.summarise per lane) and finiteness of the outputs. Per lane:
        lane_ok (every pattern count 0, finite, start-time floor) and lane_ok_except_tangent_status (the same, except the
        tangent-status count, reported as tangent_status_1_3)."""
        d = out["diag"]
        res = {}
        if d.get("rec_status") is not None:
            st = np.asarray(d["rec_status"])
            res["rec"] = dict(nonzero=int(np.sum(st != 0)), n=int(st.size), ok=bool(np.all(st == 0)))
            if d.get("rec_tstatus") is not None:
                ts_ = np.asarray(d["rec_tstatus"])
                res["rec"]["tangent_bad"] = int(np.sum(~np.isin(ts_, (0, 4))))
        for lane in self.lanes:
            s = M.summarise(d[lane])
            x = out[lane]
            arrs = ((list(x) if lane == "cl" else [x]) if not isinstance(x, dict) else
                    [x["D0" if lane == "cl" else "P0"]] + list(x["J"].values()))
            s["finite"] = bool(all(np.all(np.isfinite(np.asarray(a))) for a in arrs))
            tans = [s[kk]["pattern_bad"] for kk in ("tan1", "tan2", "tan3") if kk in s]
            s["tangent_status_1_3"] = int(sum(pb[1] for pb in tans))
            fwd_ok = all(sum(s[kk]["pattern_bad"]) == 0 for kk in ("launch1", "launch2", "launch3") if kk in s)
            s["lane_ok"] = bool(s["ok"] and s["finite"] and s.get("floor_ok", True))
            s["lane_ok_except_tangent_status"] = bool(fwd_ok and all(pb[0] == 0 and pb[2] == 0 for pb in tans)
                                                      and s["finite"] and s.get("floor_ok", True))
            res[lane] = s
        lanes = [res[lane] for lane in self.lanes]
        if d.get("weyl") is not None:   # E2E_PP_WEYL=pk: the Weyl launch's statuses, patterns and start-time floor (absent otherwise)
            s = M.summarise(d["weyl"])
            tt = float(np.max(np.asarray(d["weyl"]["tau_tab0"])))
            s.update(tau_tab0_max=tt, t0_floor=self.weyl_floor, floor_ok=bool(tt <= self.weyl_floor))
            # tangent mode: the Weyl tangent launches' tstatus and dS patterns, read as the lanes' (tangent status 1-3 separately)
            tans = [s[kk]["pattern_bad"] for kk in ("tan1", "tan2") if kk in s]
            s["tangent_status_1_3"] = int(sum(pb[1] for pb in tans))
            fwd_ok = all(sum(s[kk]["pattern_bad"]) == 0 for kk in ("launch1", "launch2") if kk in s)
            s["lane_ok"] = bool(s["ok"] and s["floor_ok"])
            s["lane_ok_except_tangent_status"] = bool(fwd_ok and all(pb[0] == 0 and pb[2] == 0 for pb in tans) and s["floor_ok"])
            res["weyl"] = s
            lanes.append(s)
        rec_ok = res.get("rec", {}).get("ok", True)
        rec_tan_ok = res.get("rec", {}).get("tangent_bad", 0) == 0
        res["ok"] = bool(rec_ok and rec_tan_ok and all(v["lane_ok"] for v in lanes))
        res["ok_except_tangent_status"] = bool(rec_ok and all(v["lane_ok_except_tangent_status"] for v in lanes))
        return res

    def assert_ok(self, out, allow_tangent_status=False):
        """summary(out) with its checks asserted."""
        s = self.summary(out)
        if "cl" in self.lanes and isinstance(s.get("cl"), dict) and "launch3" in s["cl"]:   # MNU_KERNEL_RSA: the last call's launch 2 and 3 counts go to the check record
            B = int(np.asarray(out["diag"]["cl"]["status1"]).shape[0])
            self.check["cl"]["rsa_last_call"] = dict(B=B, launch2=s["cl"].get("launch2"), launch3=s["cl"]["launch3"])
        ok = s["ok_except_tangent_status"] if allow_tangent_status else s["ok"]
        if not (ok):
            raise AssertionError(f"massive spectra: check not satisfied: {json.dumps(s, default=str)[:2000]}")
        return s


def _diag(o):
    """The keys of a TwoLaunch.run output that mnu_two_launch.summarise reads (statuses, attempts, pattern counts, and
    the tangent statuses of a tangent build)."""
    d = {kk: o.get(kk) for kk in ("status1", "status2", "n_acc1", "n_rej1", "n_acc2", "n_rej2", "pattern",
                                  "tstatus1", "tstatus2", "stats1", "stats2", "bad1", "bad2")}
    if o.get("status3") is not None:             # MNU_KERNEL_RSA: launch 3's statuses and attempts (absent otherwise)
        d.update({kk: o.get(kk) for kk in ("status3", "n_acc3", "n_rej3", "bad3")})
    if o.get("tstatus3") is not None:            # launch 3's tangent statuses of a tangent build (absent otherwise)
        d["tstatus3"] = o["tstatus3"]
    return d


def stack_cl(cl):
    """The 8 D_l arrays -> (B, 8, n_l), the D layout (rows CL_ROWS)."""
    return np.stack([np.asarray(x) for x in cl], axis=1)
