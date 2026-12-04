"""Massive-neutrino spectra on the GPU path: one entry point, one call per batch of B cosmologies.

The module sits beside e2e_kernel.py (the massless path) and mnu_two_launch.py (the two-launch massive-neutrino kernel
driver). Settings that depend on the environment (recombination form, pre-stage device, chi grid, post stage) are
taken from the already-imported e2e_kernel module, so a massive-neutrino call follows the same settings as a massless
call in the same process.

Optional environment variables read by this module (all unset by default):
  E2E_MNU_TAN_BLOCK_L1, E2E_MNU_TAN_BLOCK_L2, E2E_MNU_TAN_MAXRREG_L1   thread blocks and launch-1 register cap of the C_l tangent kernels
  E2E_MNU_TAN_CHECK, _FUSE, _LAYOUT, _WARP_FIELD, _RESIDUAL, _LATE, _START, _SHARED_PRIMAL, _PRECISION_L1, _PRECISION_L2,
  _PRIMAL_L1, _PRIMAL_L2, _ONELAUNCH and E2E_MNU_STAGE_ACCUM   build options of the C_l tangent kernels (_tan_build_options and after)
  MNU_TAN_RSA (with MNU_TAN_RSA_X, _TMIN, _KMIN)   radiation-streaming third launch in the tangent kernels
  MNU_KERNEL_*   build options of the forward C_l kernels (_kernel_variant_options, _kernel_build_options)
  MNU_PK_RESIDUAL   residual check of the P(k) kernels
  E2E_MNU_LATE_SWITCH, MNU_L2_NU_FLUID   fluid-switch time and fluid form of the second launch
  MNU_LMAX_PHOTON_CL, MNU_LMAX_PHOTON_PK   photon hierarchy truncation of the C_l and P(k) lanes
  MNU_PRE_FAST, MNU_PRE_REC_HOST   pre-stage options (loop-free solves; recombination tangent kernel on host threads)
  MNU_WEYL_DELTA_NU   keep (1) or drop (0) the massive-neutrino density contrast in the high-k Weyl rows

WHAT ONE CALL COMPUTES. ms = MassiveSpectra(num_massive_nu); out = ms(th), th = dict of (B,) float64 arrays:
omega_b_h2, omega_c_h2, h, n_s, A_s, tau_reion and mnu (the SUM of the masses, eV; three degenerate states share it
equally). Any further key (T_cmb, Y_He, ...) is merged into the pre stage's parameters.
  out["cl"]  tuple of 8 (B, 2499) arrays, l = 2..2500:
             unlensed TT, EE, TE, C_L^phiphi, then lensed TT, EE, TE, BB;
  out["pk"]  (B, 2, 2, 400) [Mpc^3]: (P_cb, P_m) x (z = 0, 1) x k = geomspace(1e-4, 100, 400) [1/Mpc];
  out["diag"] device arrays for ms.assert_ok / ms.summary (statuses, attempts, pattern counts, the recombination
             kernel's statuses, the P(k) table's first knot). No host synchronisation happens inside the call.

THE PATH, per lane, batched:
  pre     C_l: jit(vmap(mnu_two_launch.make_pre_cl)); P(k): jit(vmap(pk_lane.make_pre_pk)); the fixed parameters are
          kernel_spec._params({}) + the fiducial + mnu + num_massive_nu. With E2E_REC=gpu, one batched call of the
          recombination kernel (massive lane) is shared by both lanes, followed by the same pre bodies with recomb_data,
          all in one jit. pre_batch='loop' instead runs jit(pre) once per cosmology and stacks the outputs.
  kernel  mnu_two_launch.TwoLaunch(lane, preset options): C_l with lu_reciprocal and the forward tuning (launch 1 at
          maxrregcount 168, launch 2 at block 64); P(k) with its massive build. Inputs as mnu_two_launch.two_launch_inputs
          builds them; tau_switch is computed on the device as in solvers.mnu_switch_times. C_l tolerances: the preset's
          tols_panels149.npz times the preset's tolerance_factor; P(k): kernel_spec.pk_tolerances.
          C_l start times follow e2e_kernel.T0's rule; P(k) start times pk_lane.pk_t0 with the floor over the five
          cells (pk_lane.t0_floor), unless pk_floor_params names others.
  post    C_l: e2e_kernel.post_chunked(post, S, pr, B) on the statics' grids; P(k): jit(vmap(pk_lane.make_post_pk's core)).
The massive-neutrino setting (fluid 'dfa', trigger k tau 31, k_fluid 0.05, n_q 4, l_max_nu 20) is read from
gravitax/data/reference_preset/preset_mnu.json; `opts=` overrides it (recorded in ms.check).

Usage:
    from gravitax.gpu import e2e_kernel as E; st = E.statics(rows[0]); post = E.make_post(st)
    ms = MassiveSpectra(1, st=st, post=post, cl_tol_factor=FACTOR)
    out = ms(th); jax.block_until_ready(out)
    ms.assert_ok(out)
or stage by stage: pr = ms.pre(th); ko = ms.kernel(pr); out = ms.post(pr, ko).
Tangents: ms.tangents(th) gives the C_l and P(k) Jacobians along omega_b h^2, omega_c h^2, h, tau_reion, m_nu (through the
kernels' tangent builds) and ln 10^10 A_s, n_s (post only), in the layout described in the tangent-mode block below.
High-k Weyl rows: with e2e_kernel's E2E_PP_WEYL=pk the C_l post reads, after the N_K C_l rows of S, N_W rows of Phi + Psi
above k_sw. The kernel stage then also solves those modes with the massive P(k) problem at the C_l saves and the post
stage appends their rows (make_weyl_mnu, weyl_rows_mnu: the block above MassiveSpectra). The tangent mode carries them
too: kernel_tangents adds the modes' tangent run and post_tangents appends the rows and their tangents after the C_l
rows of S and dS."""
from __future__ import annotations

import hashlib
import json
import os
import sys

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
assert os.environ.get("MNU_PRE_FAST", "0") in ("0", "1"), os.environ.get("MNU_PRE_FAST")
if PRE_FAST:
    from gravitax import thermodynamics as _THF, spline as _SPLF
    _THF._REION_ROOT = "grid_newton"; _THF._REION_LOOPFREE = True; _THF._INTERP_SEARCH = "scan_unrolled"
    _SPLF._SEARCH = "scan_unrolled"; _SPLF._TRIDIAG = "pcr"

# The fiducial parameters
FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}
CL_ROWS = ("tt", "ee", "te", "pp", "tt_lensed", "ee_lensed", "te_lensed", "bb_lensed")
PK_OUTPUTS = ("P_cb", "P_m")
PK_Z_ROWS = (0.0, 1.0)
PK_K_OUT = np.geomspace(1e-4, 100.0, 400)
CL_POST_KEYS = ("t_save", "live", "tau0", "tau_star", "A_s", "n_s", "T_cmb")
# Tangent mode: the directions through the pre stage and the kernels
# (mnu = the sum of the masses), then through the post only: ln(10^10 A_s) and n_s.
KDIRS = ("omega_b_h2", "omega_c_h2", "h", "tau_reion", "mnu")
POST_DIRS = ("lnA", "n_s")
CL_PRD_KEYS = ("t_save", "tau0", "tau_star", "A_s", "n_s")
# The P(k) start-time floor: pk_lane.t0_floor over every cell of its table
FLOOR_CELLS = ((dict(mnu=0.06), 1), (dict(mnu=0.06), 3), (dict(mnu=0.12), 3), (dict(mnu=0.30), 3), (dict(mnu=0.0), 1))
_DRIVERS = {}                               # TwoLaunch per (lane, options, device): the builds do not depend on the masses
_POST_JVP = {}                              # pre_tangents.post_jvp_lensed per statics object (one compile per statics)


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
# Pre-stage bodies with recomb_data (E2E_REC=gpu): variants of mnu_two_launch.make_pre_cl and pk_lane.make_pre_pk whose
# thermodynamics call takes the recombination kernel's rec_post output rd (rd=None gives the standard call), as
# e2e_kernel.pre_one does.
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


def make_pre_pk_rd(base, k_nodes, t0, z_save=None, *, n_q, l_max_nu):
    from gravitax.background import compute_background, conformal_time
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax import perturbations as P
    full = KS.make_flat_mnu("pk", n_q, l_max_nu, False)
    k = jnp.asarray(k_nodes, jnp.float64)
    t0 = jnp.asarray(t0, jnp.float64)
    zs = np.sort(np.asarray(KS.PK_Z if z_save is None else z_save, dtype=np.float64))[::-1].copy()
    a_save = jnp.asarray(1.0 / (1.0 + zs))
    nk = int(k.shape[0])
    gc = PL.grhocrit_h2()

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
        t_save = jnp.atleast_1d(conformal_time(a_save, bg)).at[-1].set(bg["tau0"])
        a_s = g["sp_a"].evaluate(t_save)
        lna = jnp.log(jnp.maximum(a_s, 1e-30))
        src = jnp.stack([a_s, g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save),
                         g["sp_exptau"].evaluate(t_save), g["logrhonu_spline"].evaluate(lna),
                         g["logpnu_spline"].evaluate(lna), g["logpnu_spline"].derivative(lna)], -1)
        f64 = lambda v: jnp.asarray(v, jnp.float64)            # noqa: E731
        om = bg["grho_mnu"] * jnp.exp(g["logrhonu_spline"].evaluate(jnp.asarray(0.0))) / gc
        return dict(tab=tab, p=prow, y0=y0, src=src, t_save=t_save, live=jnp.ones(zs.size, bool), tau0=bg["tau0"],
                    A_s=f64(p["A_s"]), n_s=f64(p["n_s"]), k_pivot=f64(p.get("k_pivot", 0.05)),
                    n_run=f64(p.get("n_run", 0.0)), h=f64(p["h"]), omega_mnu_h2=f64(om), tau_tab0=jnp.exp(U[0]))
    pre.z_save = zs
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


# The kernel directions that move the recombination kernel's inputs (rec_params_mnu, rec_y0 and the neutrino table):
# tau_reion enters after recombination only, so it does not move them.
REC_KDIRS = ("omega_b_h2", "omega_c_h2", "h", "mnu")


def make_rec_massive_tangents(base, device, rtol, atol, rdirs, handle=None):
    """The recombination kernel's massive lane with tangents along rdirs (a subset of REC_KDIRS): the build of
    make_rec_massive plus tangents=len(rdirs). Unjitted, for a caller's jit:
        rec_tan(th) -> (rp (B, 9), ys (B, NSAVE, 3), ys_dot (n, B, NSAVE, 3), status (B,), tstatus (n, B))
    with the inputs' tangents from the tangent of (rec_params_mnu, rec_y0, the neutrino table) along unit vectors of rdirs
    (dparams, dy0, dtab; t0, t1 and the saves do not depend on theta). The tangents do not enter the step control. With rdirs
    empty: the forward build of make_rec_massive (handle), ys_dot (0, B, NSAVE, 3), tstatus (0, B)."""
    from gravitax import rec_kernel_spec as R
    from gravitax.background import compute_background
    from gradsolve.cuda import cuda_rodas5p as C
    rdirs = tuple(rdirs)
    assert set(rdirs) <= set(REC_KDIRS), rdirs
    nt = len(rdirs)
    if nt:
        thr = dict(cpu_threads=True) if device == "cpu" and os.environ.get("GRADSOLVE_CPU_THREADS") else {}
        h = C.build(lambda s, y, p, tab: R.rec_flat_ascending(s, y, p, tab), R.REC_NVAR, len(R.REC_P_NAMES),
                    R.REC_NU_TAB_LEN, controller="gradsolve", device=device, residual_check="componentwise",
                    sources=lambda t_, y, p, s: y, src_row=1, tangents=nt, **thr)
    else:
        assert handle is not None, "no recombination direction: pass the forward build"
        h = handle
    ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64)

    def inputs_one(th1, xx):
        t = dict(th1)
        t.update({d: xx[i] for i, d in enumerate(rdirs)})
        p = dict(base)
        p.update(t)
        bg = compute_background(params=p)
        rp, rt = R.rec_params_mnu(bg, p)
        return rp, R.rec_y0(rp), rt

    def a_one(th1):                                  # make_rec_massive's a_one (the primal, the same arithmetic)
        p = dict(base)
        p.update(th1)
        bg = compute_background(params=p)
        rp, rt = R.rec_params_mnu(bg, p)
        return rp, R.rec_y0(rp), rt

    def tan_one(th1):
        x = jnp.stack([jnp.asarray(th1[d], jnp.float64) for d in rdirs])
        return jax.vmap(lambda e: jax.jvp(lambda xx: inputs_one(th1, xx), (x,), (e,))[1])(jnp.eye(nt))

    def rec_tan(th):
        rp, y0r, rtab = jax.vmap(a_one)(th)
        nb = rp.shape[0]
        kw = dict(t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=rtol, atol=atol, dt0=None,
                  save_times=jnp.broadcast_to(ts, (nb, ts.shape[0])), srctab=jnp.zeros((nb, ts.shape[0]), jnp.float64),
                  order=None, tab=rtab, group=jnp.arange(nb, dtype=jnp.int32))
        if not nt:
            out = C.run(h, C.prepare_device(h, y0r, rp, **kw), max_steps=50000, block=128)
            return (rp, out[4], jnp.zeros((0,) + out[4].shape, jnp.float64), out[3],
                    jnp.zeros((0, nb), jnp.int32))
        rpd, y0d, rtd = jax.vmap(tan_one)(th)                      # (B, n, ...)
        mv = lambda v: jnp.moveaxis(v, 1, 0)                       # noqa: E731  (n, B, ...)
        inp = C.prepare_device(h, y0r, rp, dy0=mv(y0d), dparams=mv(rpd), dtab=mv(rtd), **kw)
        yf, na, nr, st, ys, dyf, dys, tst = C.run(h, inp, max_steps=50000, block=128)
        return rp, ys, dys, st, tst
    rec_tan.handle, rec_tan.rdirs = h, rdirs
    rec_tan.cpu_threads = bool(nt and device == "cpu" and os.environ.get("GRADSOLVE_CPU_THREADS"))
    return rec_tan


def make_pre_tangents_rec(bodies, base, rec_tan, kd):
    """The pre stage's primal and tangents along kd on the recombination kernel (rec == 'gpu'), as two functions for
    two jits:
        primal(th) -> ({lane: primal dict (B, ...)}, ys (B, NSAVE, 3), ys_dot (B, n, NSAVE, 3), status (B,),
                       tstatus (n_rec, B))
        tangent(th, ys, ys_dot) -> {lane: tangent dict (B, n, ...)}
    primal: rec_tan (the inputs' jvp and one batched tangent-kernel call), then the forward pre_gpu: rec_post(ys, rp) and the
    bodies with recomb_data. ys_dot: the kernel's tangents on the recombination directions, zero on the others (tau_reion).
    tangent: per cosmology, the tangent of rec_post + the body along (e_j, ys_dot_j), vmapped over the directions (the layout of
    pre_tangents_cl; the live mask has no tangent)."""
    from gravitax import rec_kernel_spec as R
    from gravitax.background import compute_background
    kd = tuple(kd)
    rdirs = rec_tan.rdirs
    ridx = [kd.index(d) for d in rdirs]

    def primal(th):
        rp, ys, dys, status, tstatus = rec_tan(th)
        rd = jax.vmap(R.rec_post)(ys, rp)
        ysd = jnp.zeros((len(kd),) + ys.shape, jnp.float64)
        if ridx:
            ysd = ysd.at[jnp.asarray(ridx)].set(dys)
        return ({lane: jax.vmap(b)(th, rd) for lane, b in bodies.items()}, ys, jnp.moveaxis(ysd, 0, 1), status,
                tstatus)

    def sub(body, th1, xx, ys1):
        t = dict(th1)
        t.update({d: xx[i] for i, d in enumerate(kd)})
        p = dict(base)
        p.update(t)
        rp, _ = R.rec_params_mnu(compute_background(p), p)
        o = body(t, R.rec_post(ys1, rp))
        return {kk: v for kk, v in o.items() if kk != "live"}

    def tan_one(body, th1, ys1, ysd1):                             # ysd1 (n, NSAVE, 3) on all kd
        x = jnp.stack([jnp.asarray(th1[d], jnp.float64) for d in kd])
        return jax.vmap(lambda e, yd: jax.jvp(lambda xx, yy: sub(body, th1, xx, yy), (x, ys1), (e, yd))[1])(
            jnp.eye(len(kd)), ysd1)

    def tangent(th, ys, ysd):
        return {lane: jax.vmap(lambda t1, y1, yd1, b=b: tan_one(b, t1, y1, yd1))(th, ys, ysd)
                for lane, b in bodies.items()}

    def primal_rest(th, rp, ys, dys):
        """primal without the kernel call, from rec_tan's (rp, ys, dys) computed elsewhere (MNU_PRE_REC_HOST=1: the
        recombination tangent kernel on host threads, this on the card)."""
        rd = jax.vmap(R.rec_post)(ys, rp)
        ysd = jnp.zeros((len(kd),) + ys.shape, jnp.float64)
        if ridx:
            ysd = ysd.at[jnp.asarray(ridx)].set(dys)
        return {lane: jax.vmap(b)(th, rd) for lane, b in bodies.items()}, ys, jnp.moveaxis(ysd, 0, 1)
    primal.rest = primal_rest
    return primal, tangent


def _pre_rec_host(env=None):
    """MNU_PRE_REC_HOST=1: in the tangent mode with rec='gpu', the recombination kernel's tangent build runs on host
    threads (its own CPU build, GRADSOLVE_CPU_THREADS) while the rest of the pre stage (rec_post, the bodies and their jvp)
    stays on the pre device. Unset or 0: everything runs on the pre device."""
    env = os.environ if env is None else env
    v = (env.get("MNU_PRE_REC_HOST") or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"MNU_PRE_REC_HOST must be 1 (or 0 / unset), got {v!r}")
    return v == "1"


HIGHL_TANGENTS_ENV = "MNU_HIGHL_TANGENTS_UNGATED"


def highl_tangent_guard(environ=None):
    """Guard for the E2E_HIGHL setting."""
    env = os.environ if environ is None else environ
    if env.get("E2E_HIGHL") == "1" and env.get(HIGHL_TANGENTS_ENV) != "1":
        raise NotImplementedError(
            "This configuration is not available in this release.")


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


# The default forward C_l build: residual check normwise_cheap on both launches. The tangent and P(k) builds use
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


def _check_cl_build(drv, keys=True, requested=None):
    """Raise unless both launches of a forward C_l TwoLaunch carry the expected residual check and, under GPU JAX with a
    recognised engine at the massive-neutrino setting, that engine's kernel keys (keys=False: the residual check only)."""
    chk = drv.check()
    want = DEFAULT_CL_RESIDUAL_CHECK if requested is None else requested    # requested: the MNU_KERNEL_RESIDUAL override named by the caller (keys are then not compared)
    keys = keys and requested is None
    for name in ("launch0", "launch1", "launch2"):     # launch0: E2E_MNU_L0 only (absent by default)
        if name in chk and chk[name]["residual_check"] != want:
            raise RuntimeError("This configuration is not available in this release.")
    s4 = keys and "nu_ur" not in chk["options"] and all(chk["options"].get(k) == v for k, v in SETTING_4.items())   # nu_ur: another launch-2 layout, another key
    eng = _engine_commit()
    reference_keys = next((v for p, v in REFERENCE_CL_KEYS_BY_ENGINE.items() if eng.startswith(p)), None) if eng else None
    if s4 and jax.default_backend() == "gpu" and reference_keys is not None:
        for name, want in reference_keys.items():
            if name in chk and chk[name]["key"] != want:
                raise RuntimeError("This configuration is not available in this release.")


TAN_BLOCK_DEFAULT = 128                      # TwoLaunch's default block (the engine run()'s), the block the tangent launches use


def _tan_launch_options(env=None):
    """(block_l1, block_l2, maxrreg_l1) of the C_l TANGENT builds, from E2E_MNU_TAN_BLOCK_L1, E2E_MNU_TAN_BLOCK_L2 and
    E2E_MNU_TAN_MAXRREG_L1: each a positive integer or None (unset or empty). Block is the engine's run() argument (thread-block
    size of the launch; the CPU build ignores it), maxrreg the engine's maxrregcount build option of launch 1 (CUDA only).
    Forward builds and the P(k) lane do not use them."""
    env = os.environ if env is None else env
    out = []
    for name in ("E2E_MNU_TAN_BLOCK_L1", "E2E_MNU_TAN_BLOCK_L2", "E2E_MNU_TAN_MAXRREG_L1"):
        raw = (env.get(name) or "").strip()
        if raw and (not raw.isdigit() or int(raw) < 1):
            raise ValueError(f"{name} must be a positive integer, got {raw!r}")
        out.append(int(raw) if raw else None)
    return tuple(out)


WARP_BLOCK = 32                              # the warp layout's launch block (both launches)


TAN_CHECKS = ("off", "last")


def _tan_build_options(env=None):
    """Extra cuda_rodas5p.build keyword arguments of the C_l TANGENT builds ({} when no variable is set):
          E2E_MNU_TAN_CHECK=off|last    tan_check: the residual test of the tangent stage solves on none / stage 8 only
          E2E_MNU_TAN_FUSE=1            fuse_start=True: primal f, J and df/dt of each attempt from one evaluation
          E2E_MNU_TAN_LAYOUT=warp       both launches' tangent builds in gradsolve's warp layout, launch block 32 for both
                                        launches unless E2E_MNU_TAN_BLOCK_L1 / _L2 name one; no register cap
          E2E_MNU_TAN_WARP_FIELD        matvec (default) | code: the warp layout's field form (needs E2E_MNU_TAN_LAYOUT=warp)
          E2E_MNU_TAN_RESIDUAL          residual_check of both launches' C_l tangent builds
        Forward builds and the P(k) lane do not use them."""
    env = os.environ if env is None else env
    g = lambda n: (env.get(n) or "").strip()  # noqa: E731
    out = {}
    chk, fu, lay, fld = g("E2E_MNU_TAN_CHECK"), g("E2E_MNU_TAN_FUSE"), g("E2E_MNU_TAN_LAYOUT"), g("E2E_MNU_TAN_WARP_FIELD")
    if chk:
        if chk not in TAN_CHECKS:
            raise ValueError(f"E2E_MNU_TAN_CHECK must be off or last (or unset), got {chk!r}")
        out["tan_check"] = chk
    if fu not in ("", "0", "1"):
        raise ValueError(f"E2E_MNU_TAN_FUSE must be 1 (or 0 / unset), got {fu!r}")
    if fu == "1":
        out["fuse_start"] = True
    if lay:
        if lay != "warp":
            raise ValueError(f"E2E_MNU_TAN_LAYOUT must be 'warp' (or unset), got {lay!r}")
        if fld not in ("", "matvec", "code"):
            raise ValueError(f"E2E_MNU_TAN_WARP_FIELD must be matvec or code, got {fld!r}")
        out.update(layout="warp", warp_field=fld or "matvec")
    elif fld:
        raise ValueError("E2E_MNU_TAN_WARP_FIELD needs E2E_MNU_TAN_LAYOUT=warp")
    res = g("E2E_MNU_TAN_RESIDUAL")      # residual_check of BOTH launches' C_l tangent builds
    if res:
        if res not in RESIDUAL_CHOICES:
            raise ValueError(f"E2E_MNU_TAN_RESIDUAL must be one of {RESIDUAL_CHOICES} (or unset), got {res!r}")
        out["residual_check"] = res
    if _tan_late_on(env):
        if lay:
            raise ValueError("This configuration is not available in this release.")
        out["tan_late"] = True
    return out


# ---- late-start tangents of the massive C_l tangent builds ----
#   E2E_MNU_TAN_LATE=1     tan_late=True in BOTH launches' C_l tangent builds.
#   E2E_MNU_TAN_START      "dir:a,...", dir in KDIRS: in LAUNCH 1 ONLY, direction dir skips its tangent on accepted steps ending at or before the
#                          conformal time tau(a) of each cosmology and is held at zero there; launch 2 (from the fluid switch)
#                          has full columns from launch 1's end state. Directions the run does not compute are ignored.
#   tau(a) = (-B + sqrt(B^2 + 4 A a)) / (2 A) Mpc, A = (omega_b h^2 + omega_c h^2) / (4 c^2), B = sqrt(4.18e-5) / c, c = 2997.92458
#   (massive neutrinos are not in omega_m).
TAN_C, TAN_OMEGA_R = 2997.92458, 4.18e-5


# ---- shared-primal massive C_l tangent builds ----
#   E2E_MNU_TAN_SHARED_PRIMAL=1 | l1 | l2   shared_primal=True (one work item per trajectory carries all NT directions with ONE
#   primal) on both launches' C_l tangent builds (1), launch 1 only (l1) or launch 2 only (l2). Composes with E2E_MNU_TAN_CHECK /
#   _FUSE / _LATE / _START and E2E_TAB_TAU_END.
def _tan_shared_primal(env=None):
    env = os.environ if env is None else env
    v = (env.get("E2E_MNU_TAN_SHARED_PRIMAL") or "").strip()
    if v in ("", "0"):
        return None
    if v not in ("1", "l1", "l2"):
        raise ValueError(f"E2E_MNU_TAN_SHARED_PRIMAL must be 1, l1 or l2 (or 0 / unset), got {v!r}")
    return "both" if v == "1" else v


TAN_PRECISIONS = ("float64", "mixed", "float32", "float32_dt64")



def _tan_onelaunch(env=None):
    """E2E_MNU_TAN_ONELAUNCH=1: the C_l tangent call's launches 1 and 2 as ONE kernel (mnu_two_launch.OneLaunchTan: per
    (trajectory, direction) launch 1, the projection and its jvp in the kernel, launch 2). With MNU_TAN_RSA=1 the
    radiation-streaming launch 3 runs in the same kernel. Optional E2E_MNU_TAN_ONELAUNCH_BLOCK (threads per block; default
    launch 1's block) and E2E_MNU_TAN_ONELAUNCH_MAXRREG (nvcc register cap; default none). Returns None or dict(block, maxrreg)."""
    env = os.environ if env is None else env
    v = (env.get("E2E_MNU_TAN_ONELAUNCH") or "").strip()
    if v in ("", "0"):
        return None
    if v != "1":
        raise ValueError(f"E2E_MNU_TAN_ONELAUNCH must be 1 (or 0 / unset), got {v!r}")
    b = (env.get("E2E_MNU_TAN_ONELAUNCH_BLOCK") or "").strip()
    r = (env.get("E2E_MNU_TAN_ONELAUNCH_MAXRREG") or "").strip()
    return dict(block=int(b) if b else None, maxrreg=int(r) if r else 0)


_ONELAUNCH_TAN = {}          # (id(base TwoLaunch), block, maxrreg) -> (base, OneLaunchTan): one build per base driver

def _tan_precision(env=None):
    """(l1, l2) tan_precision of the C_l TANGENT builds from E2E_MNU_TAN_PRECISION_L1 / E2E_MNU_TAN_PRECISION_L2
    (unset or float64 = None): mixed = the tangent state, stage algebra, LU solves, dense tangent output and saves in float,
    the tangent pieces in double; float32 = the pieces in float too (use mixed or float32_dt64 for launch 1); float32_dt64 =
    float32 with the time-derivative piece dfdt_dot in double. The primal, its LU and every input / output stay double.
    Needs E2E_MNU_TAN_CHECK=off."""
    env = os.environ if env is None else env
    out = []
    for name in ("E2E_MNU_TAN_PRECISION_L1", "E2E_MNU_TAN_PRECISION_L2"):
        v = (env.get(name) or "").strip()
        if v and v not in TAN_PRECISIONS:
            raise ValueError(f"{name} must be one of {TAN_PRECISIONS} (or unset), got {v!r}")
        out.append(None if v in ("", "float64") else v)
    if out != [None, None]:
        if (env.get("E2E_MNU_TAN_CHECK") or "").strip() != "off":
            raise ValueError("This configuration is not available in this release.")
        if (env.get("E2E_MNU_TAN_LAYOUT") or "").strip() or (env.get("E2E_MNU_TAN_SHARED_PRIMAL") or "").strip() not in ("", "0"):
            raise ValueError("This configuration is not available in this release.")
    return tuple(out)


TAN_PRIMALS = ("float64", "float32")


def _tan_primal(env=None):
    """(l1, l2) primal precision of the C_l TANGENT builds from E2E_MNU_TAN_PRIMAL_L1 / E2E_MNU_TAN_PRIMAL_L2 (unset or
    float64 = None): float32 = that launch's whole kernel (primal, LU, tangents) in single precision, through the engine's
    build argument precision='float32'. Outputs of a float32 launch are cast to float64. Needs E2E_MNU_TAN_CHECK=off; per launch, E2E_MNU_TAN_PRECISION_L<n>:
    launch 1 needs float32_dt64 (every piece in float except dfdt_dot); launch 2 needs it unset or float64."""
    env = os.environ if env is None else env
    out = []
    for name in ("E2E_MNU_TAN_PRIMAL_L1", "E2E_MNU_TAN_PRIMAL_L2"):
        v = (env.get(name) or "").strip()
        if v and v not in TAN_PRIMALS:
            raise ValueError(f"{name} must be one of {TAN_PRIMALS} (or unset), got {v!r}")
        out.append(None if v in ("", "float64") else v)
    if out != [None, None]:
        if (env.get("E2E_MNU_TAN_LAYOUT") or "").strip() or (env.get("E2E_MNU_TAN_SHARED_PRIMAL") or "").strip() not in ("", "0"):
            raise ValueError("This configuration is not available in this release.")
        if (env.get("E2E_MNU_TAN_CHECK") or "").strip() != "off":
            raise ValueError("This configuration is not available in this release.")
        if (env.get("E2E_MNU_TAN_LATE") or "").strip() not in ("", "0"):
            raise ValueError("This configuration is not available in this release.")
        allowed = (("float32_dt64",), ("", "float64"))      # launch 1: dfdt_dot stays double; launch 2: as in the per-thread build
        for i, name in enumerate(("E2E_MNU_TAN_PRECISION_L1", "E2E_MNU_TAN_PRECISION_L2")):
            v = (env.get(name) or "").strip()
            if out[i] and v not in allowed[i]:
                raise ValueError("This configuration is not available in this release.")
    return tuple(out)


def _stage_accum(env=None):
    """(l1, l2) stage_accum of the C_l TANGENT builds from E2E_MNU_STAGE_ACCUM (unset or 0 = off): 1 or both = both
    launches, l1 / l2 = that launch only. stage_accum='running' = incremental Rodas5P stage combinations (each stage reads
    the earlier stage vectors once; stages 7 / 8 and y_next formed incrementally), in the primal attempt and the tangent
    step."""
    env = os.environ if env is None else env
    v = (env.get("E2E_MNU_STAGE_ACCUM") or "").strip()
    if v not in ("", "0", "1", "both", "l1", "l2"):
        raise ValueError(f"E2E_MNU_STAGE_ACCUM must be 0, 1, both, l1 or l2 (or unset), got {v!r}")
    out = (v in ("1", "both", "l1"), v in ("1", "both", "l2"))
    if any(out) and (env.get("E2E_MNU_TAN_LAYOUT") or "").strip() == "warp":
        raise ValueError("This configuration is not available in this release.")
    return out


def _tan_rsa(env=None):
    """MNU_TAN_RSA=1: the C_l TANGENT builds get launch 3, the radiation-streaming approximation after
    tau_rsa(k) = max(X / k, TMIN) for k >= KMIN on launch 2's nodes (gravitax/rsa_mnu.py; mnu_two_launch.TwoLaunch(rsa=True)).
    Optional switch parameters, each needing MNU_TAN_RSA=1 (unset = RSA_X 100, RSA_TMIN 340 Mpc, RSA_KMIN 0.02 / Mpc):
    MNU_TAN_RSA_X (k tau at the switch, > 0), MNU_TAN_RSA_TMIN (earliest switch [Mpc], >= 0), MNU_TAN_RSA_KMIN
    (no RSA below this k [1/Mpc], >= 0). Launch 3 is a per-thread build at block 128.
    Returns None (off) or the dict of the switch parameters that are set."""
    env = os.environ if env is None else env
    g = lambda n: (env.get(n) or "").strip()      # noqa: E731
    v = g("MNU_TAN_RSA")
    if v not in ("", "0", "1"):
        raise ValueError(f"MNU_TAN_RSA must be 1 (or 0 / unset), got {v!r}")
    out = {}
    for key, name, lo_open in (("x", "MNU_TAN_RSA_X", True), ("t_min", "MNU_TAN_RSA_TMIN", False),
                               ("k_min", "MNU_TAN_RSA_KMIN", False)):
        raw = g(name)
        if not raw:
            continue
        if v != "1":
            raise ValueError("This configuration is not available in this release.")
        try:
            x = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
        if not np.isfinite(x) or x < 0 or (lo_open and x == 0):
            raise ValueError(f"{name} must be finite and {'> 0' if lo_open else '>= 0'}, got {raw!r}")
        out[key] = x
    if v != "1":
        return None
    if g("E2E_MNU_TAN_LAYOUT") == "warp":
        raise ValueError("This configuration is not available in this release.")
    return out


TAN_RSA_REFUSED_DIRS = ("mnu", "tau_reion")


def _tan_rsa_dirs_check(kd, env=None):
    """Validate the requested kernel tangent directions kd (C_l lane) for MNU_TAN_RSA=1."""
    if _tan_rsa(env) is None:
        return
    bad = [d for d in kd if d in TAN_RSA_REFUSED_DIRS]
    if bad:
        raise ValueError("This configuration is not available in this release.")


def _tan_late_on(env=None):
    env = os.environ if env is None else env
    v = (env.get("E2E_MNU_TAN_LATE") or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"E2E_MNU_TAN_LATE must be 1 (or 0 / unset), got {v!r}")
    if v != "1" and (env.get("E2E_MNU_TAN_START") or "").strip():
        raise ValueError("This configuration is not available in this release.")
    return v == "1"


def _tan_start_spec(env=None):
    """E2E_MNU_TAN_START parsed: {direction: a_start} ({} when unset)."""
    env = os.environ if env is None else env
    out = {}
    for part in (q.strip() for q in (env.get("E2E_MNU_TAN_START") or "").split(",") if q.strip()):
        d, _, a = part.partition(":")
        d = d.strip()
        if d not in KDIRS:
            raise ValueError(f"E2E_MNU_TAN_START: unknown kernel direction {d!r} (one of {KDIRS})")
        if d in out:
            raise ValueError(f"E2E_MNU_TAN_START names {d} twice")
        a = float(a)
        if not 0.0 < a < 1.0:
            raise ValueError(f"E2E_MNU_TAN_START: a must be in (0, 1), got {a!r} for {d}")
        out[d] = a
    return out


def tan_tau_of_a(a, omega_m):
    om = np.asarray(omega_m, np.float64)
    A, Bc = om / (4.0 * TAN_C ** 2), np.sqrt(TAN_OMEGA_R) / TAN_C
    return (-Bc + np.sqrt(Bc * Bc + 4.0 * A * a)) / (2.0 * A)


def tan_start_launch1(kd, omega_b_h2, omega_c_h2, nk, env=None):
    """Launch 1's tan_start: (len(kd), B * nk) float64 in TwoLaunch's trajectory order (cosmology-major, b * nk + k), -inf for a direction
    without a start; None when E2E_MNU_TAN_START names no direction of kd."""
    spec = {d: a for d, a in _tan_start_spec(env).items() if d in tuple(kd)}
    if not spec:
        return None
    om = np.asarray(omega_b_h2, np.float64).reshape(-1) + np.asarray(omega_c_h2, np.float64).reshape(-1)
    ts = np.full((len(kd), om.size * int(nk)), -np.inf)
    for i, d in enumerate(kd):
        if d in spec:
            ts[i] = np.repeat(tan_tau_of_a(spec[d], om), int(nk))
    return ts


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


RESIDUAL_CHOICES = ("off", "componentwise", "normwise_cheap")


def _kernel_build_options(env=None):
    """MNU_KERNEL_RESIDUAL / MNU_KERNEL_SAFEGUARD_STATS and the options below, for ALL forward C_l kernel builds (default and variants; None when none is set):
          MNU_KERNEL_RESIDUAL=off|componentwise|normwise_cheap   the engine's residual_check of both launches, instead of the default (normwise_cheap)
          MNU_KERNEL_SAFEGUARD_STATS=1    the engine's BUILD option safeguard_stats=True (run() then also returns, per trajectory, the attempts rejected by the
                                          residual test by first failing stage (8 counts), by the pivot test (1) and the time of the first residual rejection).
                                          Counts are kept on the device in out['diag']['cl']['stats1'/'stats2'] and summarised by ms.summary / assert_ok.
          MNU_KERNEL_L3_BLOCK=16:64,512:256   launch 3's block per batch (MNU_KERNEL_LAYOUT_BLOCK's syntax; one integer = every batch)
          MNU_KERNEL_L3_PRECISION=float32     launch 3 built with precision='float32' (needs MNU_KERNEL_RSA=1)
          MNU_KERNEL_JIT_RUN=1                the forward C_l TwoLaunch.run as one jax.jit of its body (mnu_two_launch.TwoLaunch.jit_run)"""
    env = os.environ if env is None else env
    g = lambda n: (env.get(n) or "").strip()      # noqa: E731
    res, sg = g("MNU_KERNEL_RESIDUAL"), g("MNU_KERNEL_SAFEGUARD_STATS")
    # MNU_KERNEL_RSA=1: a third launch with the radiation-streaming approximation after tau_rsa(k) on launch 2's nodes
    # (gravitax/rsa_mnu.py; mnu_two_launch.TwoLaunch(rsa=True)); MNU_KERNEL_L3_BLOCK its run block (default 128). Needs the fluid on.
    rsa, b3 = g("MNU_KERNEL_RSA"), g("MNU_KERNEL_L3_BLOCK")
    if rsa not in ("", "0", "1"):
        raise ValueError(f"MNU_KERNEL_RSA must be 1 (or 0 / unset), got {rsa!r}")
    bmin = g("MNU_KERNEL_RSA_BMIN")       # launch 3 only for batches B >= BMIN (default 1: every batch); a run switch of the same build
    if bmin and (not bmin.isdigit() or int(bmin) < 1 or rsa != "1"):
        raise ValueError(f"MNU_KERNEL_RSA_BMIN must be a positive integer and needs MNU_KERNEL_RSA=1, got {bmin!r}")
    # MNU_KERNEL_L3_BLOCK: one positive integer (every batch), or a per-batch rule BMAX:BLOCK,... in
    # MNU_KERNEL_LAYOUT_BLOCK's syntax, e.g. '16:64,512:256' (block 64 for B <= 16, 256 for B <= 512 and beyond); a run argument
    b3_rule = None
    if b3 and (":" in b3 or "," in b3):
        if rsa != "1":
            raise ValueError(f"MNU_KERNEL_L3_BLOCK needs MNU_KERNEL_RSA=1, got {b3!r}")
        b3_rule = _parse_block_rule(b3)
        if b3_rule[0][0] is None:
            raise ValueError(f"MNU_KERNEL_L3_BLOCK: a rule needs BMAX:BLOCK pairs, got {b3!r}")
    elif b3 and (not b3.isdigit() or int(b3) < 1 or rsa != "1"):
        raise ValueError(f"MNU_KERNEL_L3_BLOCK must be a positive integer or BMAX:BLOCK,... and needs MNU_KERNEL_RSA=1, got {b3!r}")
    # MNU_KERNEL_L3_PRECISION=float32: launch 3 built with precision='float32'
    l3p = g("MNU_KERNEL_L3_PRECISION")
    if l3p not in ("", "float32") or (l3p and rsa != "1"):
        raise ValueError(f"MNU_KERNEL_L3_PRECISION must be 'float32' (or unset) and needs MNU_KERNEL_RSA=1, got {l3p!r}")
    # MNU_KERNEL_JIT_RUN=1: the forward C_l TwoLaunch.run as one jax.jit of its body (mnu_two_launch.TwoLaunch.jit_run)
    jr = g("MNU_KERNEL_JIT_RUN")
    if jr not in ("", "0", "1"):
        raise ValueError(f"MNU_KERNEL_JIT_RUN must be 1 (or 0 / unset), got {jr!r}")
    if res and res not in RESIDUAL_CHOICES:
        raise ValueError(f"MNU_KERNEL_RESIDUAL must be one of {RESIDUAL_CHOICES} (or unset), got {res!r}")
    if sg not in ("", "0", "1"):
        raise ValueError(f"MNU_KERNEL_SAFEGUARD_STATS must be 1 (or 0 / unset), got {sg!r}")
    if not res and sg != "1" and rsa != "1" and jr != "1":
        return None
    out = dict(residual=res or None, safeguard_stats=(sg == "1"), rsa=(rsa == "1"), l3_block=int(b3) if (b3 and b3_rule is None) else 128)
    if rsa == "1":
        out["rsa_bmin"] = int(bmin) if bmin else 1
    if b3_rule is not None:            # new keys only when their knob is set: the dict has them only when set
        out["l3_block_rule"] = b3_rule
    if l3p:
        out["l3_precision"] = l3p
    if jr == "1":
        out["jit_run"] = True
    return out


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
          MNU_KERNEL_L1_BLOCK            launch 1's block of the per-thread builds (default 128)
          MNU_KERNEL_L1_MAXRREG          launch 1's nvcc register cap of the per-thread builds: default 168, '0' = no cap, n = -maxrregcount=n
          MNU_KERNEL_WARP_PRECISION=float32  both warp builds (launches 1 and 2) with precision='float32'; launch 3 keeps its own
          MNU_KERNEL_L1_WARP_MAXRREG=n   launch 1's warp build at nvcc -maxrregcount=n; launch 2's warp build is uncapped
          MNU_KERNEL_WARP_VM=recompute   both warp builds with gradsolve's warp_vm='recompute' (no stored copy of M in shared memory)
          MNU_KERNEL_L1_SAVES_U=local    launch 1's per-thread builds (every batch the warp build does not take) with saves_u='local'
        Forward C_l builds only: the tangent builds and the P(k) lane do not use them."""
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
    rr_raw = g("MNU_KERNEL_L1_MAXRREG")
    if rr_raw and not rr_raw.isdigit():
        raise ValueError(f"MNU_KERNEL_L1_MAXRREG must be a non-negative integer (0 = no cap), got {rr_raw!r}")
    l1_maxrreg = int(rr_raw) if rr_raw else None
    l1_block = posint("MNU_KERNEL_L1_BLOCK", None)
    field = g("MNU_KERNEL_WARP_FIELD") or "matvec"
    if field not in ("matvec", "code"):
        raise ValueError(f"MNU_KERNEL_WARP_FIELD must be 'matvec' or 'code', got {field!r}")
    # The warp builds' precision, launch 1's register cap in the warp build, gradsolve's warp_vm option, and launch 1's saves_u
    # in the per-thread builds
    wp, wvm, su = g("MNU_KERNEL_WARP_PRECISION"), g("MNU_KERNEL_WARP_VM"), g("MNU_KERNEL_L1_SAVES_U")
    wrr = g("MNU_KERNEL_L1_WARP_MAXRREG")
    if wp not in ("", "float32"):
        raise ValueError(f"MNU_KERNEL_WARP_PRECISION must be 'float32' (or unset), got {wp!r}")
    if wvm not in ("", "recompute"):
        raise ValueError(f"MNU_KERNEL_WARP_VM must be 'recompute' (or unset), got {wvm!r}")
    if wrr and (not wrr.isdigit() or int(wrr) < 1):
        raise ValueError(f"MNU_KERNEL_L1_WARP_MAXRREG must be a positive integer, got {wrr!r}")
    if not layout and (wp or wvm or wrr):
        raise ValueError("MNU_KERNEL_WARP_PRECISION / MNU_KERNEL_WARP_VM / MNU_KERNEL_L1_WARP_MAXRREG need MNU_KERNEL_LAYOUT=warp")
    if su not in ("", "local"):
        raise ValueError(f"MNU_KERNEL_L1_SAVES_U must be 'local' (or unset), got {su!r}")
    if not layout and not l2p and not l1p and l1_block is None and l1_maxrreg is None and not su:
        return None
    out = dict(l1_precision=None, l1_bmin=None, l1_block=l1_block, l1_maxrreg=l1_maxrreg)
    if l1p:
        out.update(l1_precision=l1p, l1_bmin=posint("MNU_KERNEL_L1_BMIN", 128))
    if layout:
        out.update(layout=layout, warp_field=field, layout_bmax=posint("MNU_KERNEL_LAYOUT_BMAX", 16),
                   layout_block=_parse_block_rule(g("MNU_KERNEL_LAYOUT_BLOCK") or str(WARP_BLOCK)),
                   layout_block_l2=_parse_block_rule(g("MNU_KERNEL_LAYOUT_BLOCK_L2")) if g("MNU_KERNEL_LAYOUT_BLOCK_L2") else None)
    if l2p:
        out.update(l2_precision=l2p, l2_bmin=posint("MNU_KERNEL_L2_BMIN", 128), l2_block=posint("MNU_KERNEL_L2_BLOCK", None))
    for k, val in (("warp_precision", wp or None), ("warp_vm", wvm or None), ("l1_warp_maxrreg", int(wrr) if wrr else None),
                   ("l1_saves_u", su or None)):
        if val is not None:            # only when set: 
            out[k] = val
    return out


def _with_nu_ur_env(opts, env=None):
    """MNU_L2_NU_FLUID=ufa (environment; unset, empty or 'off' = off): launch 2 of the massive C_l lane carries the massless
    neutrinos as an ultra-relativistic fluid (3 variables instead of the l <= 25 hierarchy). It becomes the option key nu_ur of
    solvers.resolve_mnu_options (and so enters the driver cache key; GX_MNU_OPTS='{"nu_ur": "ufa"}' does the same); a key already
    in opts takes precedence over the environment."""
    env = os.environ if env is None else env
    raw = (env.get("MNU_L2_NU_FLUID") or "").strip()
    if raw not in ("", "off", "ufa"):
        raise ValueError(f"MNU_L2_NU_FLUID must be 'ufa' (or 'off' / unset), got {raw!r}")
    if raw != "ufa" or "nu_ur" in opts:
        return opts
    return dict(opts, nu_ur="ufa")


CL_ONLY_OPTION_KEYS = ("late_switch_tau",)   # option keys of the C_l lane only (solvers.resolve_mnu_options); dropped for the P(k) lane


def _lane_opts(opts, lane):
    """The options a lane's drivers get: for the P(k) lane (and the Weyl modes, which use its layout) without the C_l-only keys
    (CL_ONLY_OPTION_KEYS); for the C_l lane, opts as given."""
    if lane == "cl" or not any(k in opts for k in CL_ONLY_OPTION_KEYS):
        return opts
    return {k: v for k, v in opts.items() if k not in CL_ONLY_OPTION_KEYS}


def _with_late_switch_env(opts, env=None):
    """E2E_MNU_LATE_SWITCH=<tau in Mpc> (environment; unset, empty or 'off' = off): the massive C_l lane's nodes with
    k < k_fluid switch to the fluid layout (launch 2) at that fixed conformal time instead of running the hierarchy to the last
    save. It becomes the option key late_switch_tau of solvers.resolve_mnu_options (and so enters the driver cache key;
    GX_MNU_OPTS='{"late_switch_tau": 2000}' does the same); a key already in opts takes precedence. C_l lane only."""
    env = os.environ if env is None else env
    raw = (env.get("E2E_MNU_LATE_SWITCH") or "").strip()
    if raw in ("", "off") or "late_switch_tau" in opts:
        return opts
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"E2E_MNU_LATE_SWITCH must be a time in Mpc (or 'off' / unset), got {raw!r}") from None
    return dict(opts, late_switch_tau=v)


def _pt_name(spec):
    """Name of a per-thread variant: 'l1f32', 'l2f32', 'l1f32+l2f32', with '+rr<n>' for a launch-1 register cap; None = the default build."""
    parts = [n for n, on in (("l1f32", spec["l1p"]), ("l2f32", spec["l2p"])) if on] + ([f"rr{spec['rr']}"] if spec["rr"] is not None else [])
    if spec.get("su"):
        parts.append(f"su{spec['su']}")
    return "+".join(parts) or None


L0_EPS_MAX = 0.005


def _l0_option(env=None):
    """E2E_MNU_L0 (unset, empty, 0 or off = None): 'tca' or 'tca:<eps>' = the C_l lane's early reduced launch 0 (tight
    coupling, massive q-bins kept) until max(k, 1/tau)/kappa' = eps at the reference cosmology (default mnu_tca_l0.EPS_DEFAULT
    0.001; 0 < eps <= 0.005).
    E2E_MNU_L0_NU (read only with E2E_MNU_L0 set): unset / 'bins' = the massive q-bins carried in launch 0; 'merged' or
    'merged:<a_s>' = no massive block, the massive moments from the massless hierarchy until a_s (default
    mnu_tca_l0.A_S_DEFAULT 5e-5; 0 < a_s <= A_S_MAX 1e-4). Returns dict(eps, massive[, a_s]) or None."""
    env = os.environ if env is None else env
    raw = (env.get("E2E_MNU_L0") or "").strip()
    if raw in ("", "0", "off"):
        return None
    name, _, val = raw.partition(":")
    if name != "tca":
        raise ValueError(f"E2E_MNU_L0 must be 'tca' or 'tca:<eps>' (or unset / 0 / off), got {raw!r}")
    for other in ("E2E_NORM_POL", "E2E_TOLS_NOBAND"):
        if (env.get(other) or "").strip() not in ("", "0", "off"):
            raise ValueError("This configuration is not available in this release.")
    try:
        from gravitax import mnu_tca_l0 as L0
    except ImportError as _e:
        raise ImportError("This configuration is not available in this release.") from _e
    eps = float(val) if val else L0.EPS_DEFAULT
    if not 0.0 < eps <= L0_EPS_MAX:
        raise ValueError(f"E2E_MNU_L0 eps must be in (0, {L0_EPS_MAX}], got {eps}")
    out = dict(eps=eps, massive="bins")
    nu = (env.get("E2E_MNU_L0_NU") or "").strip()
    nm, _, av = nu.partition(":")
    if nm == "merged":
        a_s = float(av) if av else L0.A_S_DEFAULT
        if not 0.0 < a_s <= L0.A_S_MAX:
            raise ValueError(f"E2E_MNU_L0_NU=merged:<a_s> needs 0 < a_s <= {L0.A_S_MAX} (the checked range), got {a_s}")
        out.update(massive="merged", a_s=a_s)
    elif nu not in ("", "bins"):
        raise ValueError(f"E2E_MNU_L0_NU must be 'bins' or 'merged[:<a_s>]' (or unset), got {nu!r}")
    return out


def _engine_build_parameters():
    """Keyword names of the installed gradsolve's cuda_rodas5p.build, or None when gradsolve is not importable."""
    import inspect
    try:
        from gradsolve.cuda import cuda_rodas5p as C
    except ImportError:
        return None
    return set(inspect.signature(C.build).parameters)


def _require_engine_option(name, knob):
    """Raise a ValueError when the installed gradsolve lacks a required build option."""
    params = _engine_build_parameters()
    if params is not None and name not in params:
        raise ValueError("This configuration is not available in this release.")


def _pk_residual(env=None):
    """MNU_PK_RESIDUAL (unset or empty = the P(k) lane's componentwise check): the residual check of the massive P(k) lane's
    builds, forward and tangent (e.g. normwise_cheap, which a raised photon hierarchy MNU_LMAX_PHOTON_PK needs)."""
    env = os.environ if env is None else env
    v = (env.get("MNU_PK_RESIDUAL") or "").strip()
    if v and v not in ("componentwise", "normwise_cheap", "normwise"):
        raise ValueError(f"MNU_PK_RESIDUAL must be componentwise, normwise_cheap or normwise, got {v!r}")
    return v or None


def _driver(lane, opts, k_nodes, device, tangents=0, variant=None):
    """TwoLaunch per (lane, options, device, nodes, tangents[, variant]). variant (forward C_l only): None (the default build), or
    ('warp', options) with options = _kernel_variant_options()'s dict, or ('pt', dict(l1p=bool, l2p=bool, rr=None | int)): the per-thread build with
    launch 1 and / or launch 2 in float32 and / or launch 1's register cap rr (0 = none). ('l2f32', options) = ('pt', l2p only)."""
    tan_opt = _tan_launch_options() if int(tangents) and lane == "cl" else (None, None, None)   # C_l tangent builds only
    tan_bld = _tan_build_options() if int(tangents) and lane == "cl" else {}                   # E2E_MNU_TAN_CHECK / _FUSE / _LAYOUT
    tan_sp = _tan_shared_primal() if int(tangents) and lane == "cl" else None                   # E2E_MNU_TAN_SHARED_PRIMAL
    tan_tp = _tan_precision() if int(tangents) and lane == "cl" else (None, None)               # E2E_MNU_TAN_PRECISION_L1 / _L2
    tan_pp = _tan_primal() if int(tangents) and lane == "cl" else (None, None)                  # E2E_MNU_TAN_PRIMAL_L1 / _L2
    tan_sa = _stage_accum() if int(tangents) and lane == "cl" else (False, False)               # E2E_MNU_STAGE_ACCUM
    tan_rsa = _tan_rsa() if int(tangents) and lane == "cl" else None                            # MNU_TAN_RSA(_X / _TMIN / _KMIN)
    l0_opt = _l0_option() if lane == "cl" else None                                            # E2E_MNU_L0 (forward and tangent builds)
    pk_res = _pk_residual() if lane == "pk" else None                                           # MNU_PK_RESIDUAL (P(k) builds)
    key = (lane, json.dumps(opts, sort_keys=True), device, np.asarray(k_nodes, np.float64).tobytes(), int(tangents))
    if pk_res:
        key += ("pkres", pk_res)
    if l0_opt is not None:
        key += ("l0", tuple(sorted(l0_opt.items())))
    if tan_opt != (None, None, None):
        key += (tan_opt,)
    if tan_bld:
        key += ("tanb", json.dumps(tan_bld, sort_keys=True))
    if tan_sp:
        key += ("tansp", tan_sp)
    if tan_tp != (None, None):
        key += ("tantp", tan_tp)
    if tan_pp != (None, None):
        key += ("tanpp", tan_pp)
    if any(tan_sa):
        key += ("tansa", tan_sa)
    if tan_rsa is not None:
        key += ("tanrsa", json.dumps(tan_rsa, sort_keys=True))
    bopt0 = _kernel_build_options() if lane == "cl" and not int(tangents) else None
    if bopt0:
        key += ("bopt", bopt0["residual"], bopt0["safeguard_stats"]) + (("rsa", bopt0["l3_block"]) if bopt0["rsa"] else ())
        key += tuple((k, bopt0[k]) for k in ("l3_precision", "jit_run") if k in bopt0)          # knobs: in the key only when set
    if variant is not None:
        assert lane == "cl" and not int(tangents), "This configuration is not available in this release."
        if variant[0] == "l2f32":
            variant = ("pt", dict(l1p=False, l2p=True, rr=None))
        if variant[0] == "warp":
            wx = tuple((k, variant[1][k]) for k in ("warp_precision", "warp_vm", "l1_warp_maxrreg") if variant[1].get(k) is not None)
            key += (variant[0], variant[1].get("warp_field") if not wx else (variant[1].get("warp_field"),) + wx)
        else:
            key += (variant[0], tuple(sorted(variant[1].items())))
    if key not in _DRIVERS:
        forward_cl = lane == "cl" and not int(tangents)
        bopt = _kernel_build_options() if forward_cl else None
        build = dict(residual_check=(bopt["residual"] if bopt and bopt["residual"] else DEFAULT_CL_RESIDUAL_CHECK)) if forward_cl else None
        kw = dict(safeguard_stats=True) if bopt and bopt["safeguard_stats"] else {}
        if bopt and bopt["rsa"]:                   # MNU_KERNEL_RSA=1: launch 3 (radiation streaming) on launch 2's nodes
            kw.update(rsa=True, block3=bopt["l3_block"])
            if bopt.get("l3_precision"):           # MNU_KERNEL_L3_PRECISION=float32 
                kw["l3_build"] = dict(precision=bopt["l3_precision"])
        if variant is not None and variant[0] == "warp":
            build.update(layout="warp", warp_field=variant[1]["warp_field"])
            if variant[1].get("warp_precision"):   # MNU_KERNEL_WARP_PRECISION=float32: both warp builds (launch 3 keeps its own)
                build["precision"] = variant[1]["warp_precision"]
            if variant[1].get("warp_vm"):          # MNU_KERNEL_WARP_VM=recompute: gradsolve's warp_vm
                _require_engine_option("warp_vm", "MNU_KERNEL_WARP_VM=recompute")
                build["warp_vm"] = variant[1]["warp_vm"]
            kw.update(block=WARP_BLOCK, forward_tuning=False)
            if variant[1].get("l1_warp_maxrreg"):  # MNU_KERNEL_L1_WARP_MAXRREG=n: launch 1's warp build at -maxrregcount=n
                kw["l1_build"] = dict(maxrregcount=int(variant[1]["l1_warp_maxrreg"]))
        elif variant is not None and variant[0] == "pt":
            sp = variant[1]
            if sp.get("l1p") or sp.get("su"):
                kw["l1_build"] = dict(**(dict(precision="float32") if sp.get("l1p") else {}),
                                      **(dict(saves_u=sp["su"]) if sp.get("su") else {}))
            if sp.get("l2p"):
                kw["l2_build"] = dict(precision="float32")
            if sp.get("rr") is not None:
                kw["forward_maxrreg"] = int(sp["rr"])
        elif variant is not None:
            raise ValueError(variant)
        if tan_opt != (None, None, None):          # when a tangent block or register cap is set
            # each launch gets its own block; the one not named stays at the engine's default 128
            kw = dict(block=tan_opt[0] or TAN_BLOCK_DEFAULT, block2=tan_opt[1] or TAN_BLOCK_DEFAULT, maxrreg_l1=tan_opt[2])
        if tan_bld:                                # tangent build options
            build = dict(build or {}, **tan_bld)
            if tan_bld.get("layout") == "warp":    # whole warps per block; no register cap on the warp build
                kw = dict(block=tan_opt[0] or WARP_BLOCK, block2=tan_opt[1] or WARP_BLOCK)
                if kw["block"] % 32 or kw["block2"] % 32:
                    raise ValueError(f"E2E_MNU_TAN_LAYOUT=warp needs whole warps per block (E2E_MNU_TAN_BLOCK_L1 / _L2 multiples of 32), got {kw}")
        if tan_sp:                                 # shared-primal tangent builds: both launches, or launch 1 / launch 2 only
            if (tan_bld or {}).get("layout") == "warp":
                raise ValueError("This configuration is not available in this release.")
            if tan_sp == "both":
                build = dict(build or {}, shared_primal=True)
            else:
                kw = dict(kw, **{("l1_build" if tan_sp == "l1" else "l2_build"): dict(shared_primal=True)})
        for lk, tp in (("l1_build", tan_tp[0]), ("l2_build", tan_tp[1])):   # float tangent arithmetic, per launch
            if tp:
                kw = dict(kw, **{lk: dict(kw.get(lk) or {}, tan_precision=tp)})
        for lk, pp in (("l1_build", tan_pp[0]), ("l2_build", tan_pp[1])):   # float32 primal of a tangent build, per launch
            if pp:
                kw = dict(kw, **{lk: dict(kw.get(lk) or {}, precision=pp)})
        for lk, on in (("l1_build", tan_sa[0]), ("l2_build", tan_sa[1])):   # incremental stage combinations, per launch
            if on:
                kw = dict(kw, **{lk: dict(kw.get(lk) or {}, stage_accum="running")})
        if tan_rsa is not None:                    # MNU_TAN_RSA=1: launch 3 (radiation streaming) in the tangent builds
            kw = dict(kw, rsa=True, **({"rsa_switch": tan_rsa} if tan_rsa else {}))
        if l0_opt is not None:                     # early launch 0 (E2E_MNU_L0)
            kw = dict(kw, l0=dict(l0_opt))
        if pk_res:                                 # MNU_PK_RESIDUAL: the P(k) lane's residual check (forward and tangent builds)
            build = dict(build or {}, residual_check=pk_res)
        drv = M.TwoLaunch(lane, opts, k_nodes, device=device, tangents=int(tangents), build=build, **kw)
        if bopt and bopt.get("jit_run"):           # MNU_KERNEL_JIT_RUN=1: forward run() through one jit of TwoLaunch._run
            drv.jit_run = True
        if forward_cl:
            _check_cl_build(drv, keys=variant is None, requested=(bopt["residual"] if bopt and bopt["residual"] else None))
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
#   tangents  In the tangent mode (kernel directions KDIRS through the C_l pre; lnA and n_s do not move the rows):
#             TwoLaunch('pk', tangents=n) on the same nodes with the C_l pre's input tangents, the start and switch times fixed,
#             and the rows' tangent by the tangent of weyl_rows_mnu (make_weyl_mnu below).
#   Poisson   the sub-horizon Poisson equation with the massive neutrinos in the matter density, Sigma = 1, grho units
#             (background.grhoa2: 8 pi G a^2 rho_cb = grho_cb / a, 8 pi G a^2 rho_nu = grho_mnu rho_nu(a) / a^2):
#                 k^2 (Phi + Psi) = -8 pi G a^2 (rho_cb delta_cb + rho_nu delta_nu) = -(grho_cb delta_cb / a + grho_mnu rho_nu delta_nu / a^2),
#             grho_cb = grhoc + grhob (p rows 3, 4), grho_mnu (p row 6), rho_nu(a) = exp(save-row column 4) (one massless species
#             = 1), delta_cb and delta_nu = the P(k) lane's sources 0 and 3 (kernel_spec.make_flat_mnu('pk')).
#   dropped   the velocity part of the comoving densities, the photon and massless-neutrino densities, and the anisotropic
#             stress (Phi - Psi), which are small on sub-horizon scales. delta_nu is kept by default; MNU_WEYL_DELTA_NU=0
#             (environment) or weyl_delta_nu=False (constructor) drops it.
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


def weyl_rows_mnu_jvp(Sw, dSw, src, dsrc, p, dp, k, delta_nu=True):
    """(rows (B, N_W, NS, 5), drows (n, B, N_W, NS, 5)): weyl_rows_mnu and its jvp along n directions (leading axis of dSw
    (n, B, N_W, NS, 4), dsrc (n, B, NS, 7), dp (n, B, N_K, 8))."""
    return jax.vmap(lambda a, b, c: jax.jvp(lambda x, y, z: weyl_rows_mnu(x, y, z, k, delta_nu), (Sw, src, p), (a, b, c)),
                    out_axes=(None, 0))(dSw, dsrc, dp)


def _weyl_driver(opts, k_nodes, device, tangents=0):
    """TwoLaunch('pk') on the Weyl nodes, one per (options, nodes, device[, tangents])."""
    key = ("pk_weyl", json.dumps(opts, sort_keys=True), device, np.asarray(k_nodes, np.float64).tobytes(), int(KS.PK_MAX_STEPS))
    if int(tangents):
        key += (int(tangents),)
    if key not in _DRIVERS:
        _DRIVERS[key] = M.TwoLaunch("pk", opts, k_nodes, device=device, max_steps=int(KS.PK_MAX_STEPS),
                                    **(dict(tangents=int(tangents)) if int(tangents) else {}))
    return _DRIVERS[key]


def make_weyl_mnu(opts, k_nodes, rtol, atol, t0, device, delta_nu=True, tangents=0):
    """The Weyl modes' runner (block above): wrun(pr) -> the TwoLaunch.run output of the modes (S (B, N_W, NS, 4), statuses,
    attempts, pattern counts, final states) plus rows (B, N_W, NS, 5) (weyl_rows_mnu) and tau_tab0 (B,) (each cosmology's first table
    knot, for the start-time floor check). pr: the C_l pre output, batched (tab, p, src, t_save). opts: the massive-neutrino options
    (a 'nu_ur' key is dropped); k_nodes, rtol, atol, t0 (N_W,); device 'cuda' or 'cpu'. wrun.inputs(p) -> (y0, p rows) of the modes;
    wrun.driver; wrun.check (the record).
    tangents=nt > 0: the tangent runner instead (MassiveSpectra's tangent mode). wrun_t(pr, T) -> the same output plus dS
    (n, B, N_W, NS, 4), the tangent statuses and patterns of TwoLaunch's tangent builds, and drows (n, B, N_W, NS, 5). T: the C_l
    pre's input tangents with a leading direction axis (MassiveSpectra.pre_tangents' tan['cl']: tab, p, src, t_save). The inputs are
    as in the forward runner; their tangents: dtab, dsrc (the total derivative of the save rows at the moving saves) and dt_save, dy0
    and the p rows' tangent by the tangent of inputs along T['p']. The start times are held fixed and the switch times do not depend on the
    cosmology, so the tangent run carries no jump term. n > nt: the direction groups are extra cosmologies of one call per launch
    (run_split). drows = the tangent of weyl_rows_mnu along (dS, dsrc, dp)."""
    opts = {kk: v for kk, v in _lane_opts(opts, "pk").items() if kk != "nu_ur"}
    k = np.asarray(k_nodes, dtype=np.float64)
    drv = _weyl_driver(opts, k, device, tangents)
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
    if not int(tangents):
        wrun.inputs, wrun.driver = inputs, drv
        wrun.check = check
        return wrun
    # the tangent runner: the inputs' jvp along the p rows' tangent (directions vmapped outside the jvp; the primal is not mapped)
    inputs_t = jax.jit(lambda p, dp: jax.vmap(lambda d: jax.jvp(_inputs, (p,), (d,)), out_axes=(None, 0))(dp))
    rows_t = jax.jit(lambda Sw, dSw, src, dsrc, p, dp: weyl_rows_mnu_jvp(Sw, dSw, src, dsrc, p, dp, kj, delta_nu))

    def wrun_t(pr, T):
        n = int(T["tab"].shape[0])
        (y0, pw), (dy0, dpw) = inputs_t(pr["p"], T["p"])
        inp = _kernel_inputs(pr, y0, pw)
        tin = dict(dtab=T["tab"], dp=dpw, dy0=dy0, dsrc=T["src"], dt_save=T["t_save"])
        o = drv.run(inp, tin) if int(drv.nt) == n else run_split(drv, inp, tin, n)
        o["rows"], o["drows"] = rows_t(o["S"], o["dS"], pr["src"], T["src"], pr["p"], T["p"])
        o["tau_tab0"] = jnp.exp(pr["tab"][:, 0])
        return o
    wrun_t.inputs, wrun_t.inputs_t, wrun_t.driver = inputs, inputs_t, drv
    wrun_t.check = dict(check, tangents=int(tangents), start="fixed per node (no tangent)", switch="trigger / k, fixed (no jump term)")
    return wrun_t


class MassiveSpectra:
    """Massive-neutrino lensed C_l, C_L^phiphi and P_cb, P_m for a batch of cosmologies (module docstring).

    num_massive_nu  1 or 3 (static: one object per count; the kernel builds are shared between objects)
    lanes           ('cl', 'pk'), ('cl',) or ('pk',)
    device          'cuda' (default when JAX sees a GPU) or 'cpu' (gradsolve's CPU builds)
    st, post        the C_l statics and post (e2e_kernel.statics / make_post); default E.statics(FID) and
                    E.make_post(st). Pass existing ones to share them with the massless path
    cl_tol_factor   factor on tols_panels149.npz; default the preset's tolerance_factor
    pk_tol_factor   factor on kernel_spec.pk_tolerances; default 1. A scalar, or an (N_K,) array of
                    per-node factors (tight factors are capped at 1e-2 for k <= 0.01)
    rec             'segscan' or 'gpu'; default e2e_kernel.E2E_REC. Tangents: both; 'gpu' through the recombination kernel's tangent build
                    (make_rec_massive_tangents, pre_batch 'vmap' only)
    pre_device      'gpu' (the kernel's device) or 'cpu'; default e2e_kernel.E2E_PRE_DEVICE (tangents too)
    rec_device      None (default: e2e_kernel.REC_DEVICE, i.e. E2E_REC_DEVICE) or 'cpu': with rec='gpu', pre_device 'gpu' and
                    pre_batch 'vmap', only the recombination kernel runs on the host (background + rec_params_mnu with the neutrino
                    table on the CPU, gradsolve's CPU build, GRADSOLVE_CPU_THREADS threads when set); its saves move to the card,
                    where rec_post and the pre bodies run in one jit (make_rec_massive_host).
    kernel_variants None (default: the MNU_KERNEL_* environment, _kernel_variant_options), {} (off) or that function's dict:
                    the forward C_l kernel builds chosen per batch size, B <= layout_bmax: both launches in gradsolve's warp layout
                    (blocks layout_block / layout_block_l2, default 32); else B >= l2_bmin: launch 2 alone in float32 (block l2_block,
                    default 64); else the default build. The variant builds are made at their first call and recorded in
                    check['cl']['kernel_variants']; ms.kernel_used[B] names the build and blocks each batch size took (per-thread
                    variants: launch 1 and / or 2 in float32, launch-1 register cap, L1 / L2 blocks). The tangent mode and the P(k)
                    lane do not use them
    tangent_post    the C_l post's jvp in the tangent mode: 'massless_row' (default: the massless derivative route's form, with
                    GX_GRAD_POST_CHUNK, GX_GRAD_DIRS_PER_CALL, GX_GRAD_LENS_PALLAS and GX_GRAD_LENS_PASS read from the environment at
                    construction; MasslessRowPostJvp) or 'per_direction' (pre_tangents.post_jvp_lensed, one direction per call).
                    Recorded in check['tangents']: post_form 'massless_row_post_jvp' or 'per_direction_post_lensed', post_settings
    pk_floor_params parameter dicts whose largest first table knot sets the P(k) start-time floor; default the five cells
                    (FLOOR_CELLS). It depends on T_cmb and N_eff only: a batch that varies them must pass its rows here
                    (assert_ok checks the floor)
    opts            massive-neutrino options; default preset_mnu.json's
    pre_tangent_chunk  cosmologies per pre call in the tangent mode (pre_tangents' pre_chunk default); 0 / None = one call
    tangent_split   0 (default: the kernels' tangent builds carry every kernel direction) or 1 / 2: builds with that
                    many tangents, the (cosmology, direction-group) pairs as extra cosmologies of ONE call per launch
                    (run_split), outputs in the same layout
    pre_batch       'vmap' (default: one jit(vmap(pre)) call per lane) or 'loop' (jit(pre) once per cosmology, outputs stacked)
    weyl_delta_nu   read only under e2e_kernel's E2E_PP_WEYL=pk with the C_l lane (the high-k Weyl rows, block above): True keeps
                    the massive neutrinos' delta_nu in the Poisson equation, False drops it; None (default) = the environment's
                    MNU_WEYL_DELTA_NU ('1' or unset: keep; '0': drop). Recorded in check['cl']['pp_weyl']
    """

    def __init__(self, num_massive_nu, *, lanes=("cl", "pk"), device=None, st=None, post=None, cl_tol_factor=None,
                 pk_tol_factor=1.0, rec=None, pre_device=None, pk_floor_params=None, opts=None, pre_batch="vmap",
                 tangent_post="massless_row", pre_tangent_chunk=None, tangent_split=0, rec_device=None, kernel_variants=None,
                 weyl_delta_nu=None):
        from gravitax.gpu import e2e_kernel as E
        from gravitax.solvers import resolve_mnu_options
        self.E = E
        self.nm = int(num_massive_nu)
        assert self.nm in (1, 3), "masses: one massive state or three degenerate ones"
        self.lanes = tuple(lanes)
        assert self.lanes and set(self.lanes) <= {"cl", "pk"}, self.lanes
        if device is None:
            try:
                jax.devices("gpu")
                device = "cuda"
            except RuntimeError:
                device = "cpu"
        assert device in ("cuda", "cpu"), device
        self.device = device
        self.dev = jax.devices("gpu")[0] if device == "cuda" else jax.devices("cpu")[0]
        self.cpu = jax.devices("cpu")[0]
        self.rec = E.E2E_REC if rec is None else rec
        assert self.rec in ("segscan", "gpu"), self.rec
        self.pre_device = E.E2E_PRE_DEVICE if pre_device is None else pre_device
        assert self.pre_device in ("gpu", "cpu"), self.pre_device
        self.pre_dev = self.dev if self.pre_device == "gpu" else self.cpu
        assert pre_batch in ("vmap", "loop"), pre_batch
        self.pre_batch = pre_batch
        self.kvar = _kernel_variant_options() if kernel_variants is None else (dict(kernel_variants) or None)
        _bo = _kernel_build_options()
        self._rsa_bmin = _bo["rsa_bmin"] if (_bo and _bo["rsa"]) else None      # MNU_KERNEL_RSA(_BMIN); None = no launch 3
        self._l3_rule = _bo.get("l3_block_rule") if (_bo and _bo["rsa"]) else None   # MNU_KERNEL_L3_BLOCK as BMAX:BLOCK,... (None: one block)
        self._drv_var, self.kernel_used = {}, {}
        self.rec_device = getattr(E, "REC_DEVICE", None) if rec_device is None else rec_device
        assert self.rec_device in (None, "cpu"), self.rec_device
        if self.rec_device:
            assert self.rec == "gpu" and self.pre_device == "gpu" and pre_batch == "vmap", \
                "rec_device='cpu' (E2E_REC_DEVICE=cpu) needs rec='gpu' (E2E_REC=gpu), pre_device 'gpu' (E2E_PRE_DEVICE unset) and pre_batch 'vmap'"
        self._body, self._pre_fn, self._tan = {}, {}, {}
        assert tangent_post in ("massless_row", "per_direction"), tangent_post
        self.tangent_post = tangent_post
        self.pre_tangent_chunk = int(pre_tangent_chunk or 0)
        self.tangent_split = int(tangent_split or 0)
        assert self.tangent_split in (0, 1, 2), "tangent_split: 0 (all kernel directions in one build), 1 or 2"
        self.grad_post = grad_post_settings()
        self.opts = resolve_mnu_options(_with_late_switch_env(_with_nu_ur_env(preset_options() if opts is None else opts)))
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
            assert E.E2E_KNODES == "panels149" and E.LENSED and np.allclose(np.asarray(E.K_NODES), k), \
                "the C_l lane needs e2e_kernel with E2E_KNODES=panels149 and lensed spectra"
            assert getattr(E, "CHI_STAR_REF", None) is None, \
                "This configuration is not available in this release."
            fac = float(preset["tolerance_factor"]) if cl_tol_factor is None else float(cl_tol_factor)
            tols_file = cl_tolerance_file(E, k)                             # the preset's; E2E_HIGHL's fifth k panel: its extension
            tv = np.load(tols_file)
            assert np.allclose(np.asarray(tv["k"]), k, rtol=1e-12, atol=0), "This configuration is not available in this release."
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
        if "pk" in self.lanes:
            kp = KS.pk_k_nodes()
            rt, at = KS.pk_tolerances(kp)
            if np.ndim(pk_tol_factor) == 0:
                rt, at = rt * float(pk_tol_factor), at * float(pk_tol_factor)   # tolerance scale
            else:                                    # per node (N_K,)
                pf = np.asarray(pk_tol_factor, dtype=np.float64)
                assert pf.shape == kp.shape, (pf.shape, kp.shape)
                rt, at = rt * pf, at * pf
            fp = floor_params() if pk_floor_params is None else [dict(x) for x in pk_floor_params]
            floor = PL.t0_floor(fp)
            t0 = PL.pk_t0(kp, floor)
            self._body["pk"] = (PL.make_pre_pk(base, kp, t0, n_q=nq, l_max_nu=lm) if self.rec == "segscan" else
                                make_pre_pk_rd(base, kp, t0, n_q=nq, l_max_nu=lm))
            zs = np.sort(np.asarray(KS.PK_Z, dtype=np.float64))[::-1].copy()
            core = PL.make_post_pk(kp, zs, PK_Z_ROWS)
            assert np.array_equal(core.k, PK_K_OUT)
            self._core_pk = core
            self._post_pk = jax.jit(jax.vmap(core))
            self.k_pk, self.rt_pk, self.at_pk, self.pk_floor = kp, rt, at, floor
            self._pk_t0, self._pk_rt, self._pk_at = put(t0), put(rt), put(at)
            self._tsw_pk = _switch_fn(kp, _lane_opts(self.opts, "pk"))
            self.drv_pk = _driver("pk", _lane_opts(self.opts, "pk"), kp, device)
            chk["pk"] = dict(tol_factor=np.asarray(pk_tol_factor, dtype=np.float64).tolist(), t0_floor=floor, n_floor_params=len(fp), n_k=int(kp.size),
                             z_rows=list(PK_Z_ROWS), n_k_out=int(PK_K_OUT.size), kernel=self.drv_pk.check())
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
        chk["tangents"] = dict(post_form=("massless_row_post_jvp" if tangent_post == "massless_row" else
                                          "per_direction_post_lensed"),
                               post_settings=dict(self.grad_post, env={x: os.environ.get(x) for x in GRAD_POST_ENV})
                               if tangent_post == "massless_row" else None,
                               pk_post="pk_lane.make_post_pk's jvp, vmapped over cosmologies", builds={})
        mk = {kk: os.environ[kk] for kk in sorted(os.environ) if kk.startswith("MNU_KERNEL_")}
        if mk:   # the MNU_KERNEL_* knobs as this process saw them (absent when none is set)
            chk["env_mnu_kernel"] = mk
        if self._rsa_bmin is not None and isinstance(chk.get("cl"), dict):
            chk["cl"]["rsa_bmin"] = self._rsa_bmin
        self.check = chk

    # ------------------------------------------------------------------------------------------------------------------
    def pre(self, th):
        """th (dict of (B,)) -> {'cl': pre dict, 'pk': pre dict, 'rec_status': (B,) or None}, on the kernel's device."""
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
        if lane == "cl":
            t0, rt, at, tsw = self._cl_t0, self._cl_rt, self._cl_at, self._tsw_cl
        else:
            t0, rt, at, tsw = self._pk_t0, self._pk_rt, self._pk_at, self._tsw_pk
        return dict(tab=p["tab"], p=p["p"], y0=p["y0"], src_tab=p["src"], t_save=p["t_save"], live=p["live"], t0=t0,
                    t_end=t_end, tau_switch=tsw(t_end), rtol=rt, atol=at)

    def kernel(self, pr):
        """pre output -> {lane: TwoLaunch.run output} (merged S per lane, statuses, attempts, pattern counts)."""
        out = {}
        for lane in self.lanes:
            drv = self._cl_driver(int(pr[lane]["t_save"].shape[0])) if lane == "cl" else self.drv_pk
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
                        rr=v.get("l1_maxrreg") if v else None)
            if v and v.get("l1_saves_u"):                  # MNU_KERNEL_L1_SAVES_U : in the spec only when set
                spec["su"] = v["l1_saves_u"]
            name = _pt_name(spec)
            variant = ("pt", spec) if name else None
        l1b = v.get("l1_block") if v else None
        if name is None:                                          # default build; launch 1's block is a run argument (L1_BLOCK or the driver's 128)
            drv = self.drv_cl
            if l1b:
                drv.block = int(l1b)
            elif v:
                drv.block = TAN_BLOCK_DEFAULT
            self.kernel_used[B] = "default" + (f":L1block{drv.block}" if l1b else "")
            self._rsa_gate(drv, B)
            return drv
        if name not in self._drv_var:
            self._drv_var[name] = _driver("cl", self.opts, self.k_cl, self.device, variant=variant)
            self.check["cl"]["kernel_variants"]["builds"][name] = self._drv_var[name].check()
        drv = self._drv_var[name]
        if name == "warp":                                     # the block is a run argument: one build, any block
            drv.block = _block_for(v["layout_block"], B)
            drv.block2 = _block_for(v["layout_block_l2"], B) if v.get("layout_block_l2") else None   # None: launch 2 at launch 1's block
            self.kernel_used[B] = f"warp:L1block{drv.block}:L2block{drv.block2 or drv.block}" + "".join(
                f":{tag}{v[k]}" for k, tag in (("warp_precision", ""), ("warp_vm", "vm"), ("l1_warp_maxrreg", "L1rr")) if v.get(k) is not None)
        else:
            drv.block = int(l1b) if l1b else TAN_BLOCK_DEFAULT
            tag = name + (f":L1block{drv.block}" if l1b else "")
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
        rule = getattr(self, "_l3_rule", None)
        if rule is not None and drv.rsa_on:             # per-batch launch-3 block (a run argument of the same build)
            drv.block3 = _block_for(rule, B)
            self.kernel_used[B] += f":L3block{drv.block3}"

    def _make_weyl(self, E, chk, pk_floor_params, delta_nu):
        """E2E_PP_WEYL=pk with the C_l lane (block above make_weyl_mnu): the Weyl modes' runner, its record in check['cl']['pp_weyl']."""
        if getattr(E, "PP_NONLIN", None):
            raise NotImplementedError("This configuration is not available in this release.")
        assert int(self.k_cl.size) == int(E.N_K), "the post splits S after e2e_kernel.N_K rows: the C_l lane must have that many nodes"
        if delta_nu is None:
            raw = (os.environ.get("MNU_WEYL_DELTA_NU") or "1").strip()
            if raw not in ("0", "1"):
                raise ValueError(f"MNU_WEYL_DELTA_NU must be 1 (keep delta_nu, the default) or 0 (drop it), got {raw!r}")
            delta_nu = raw == "1"
        k = np.asarray(E.WEYL_K, dtype=np.float64)
        if "pk" in self.lanes:
            floor = self.pk_floor
        else:
            floor = PL.t0_floor(floor_params() if pk_floor_params is None else [dict(x) for x in pk_floor_params])
        t0 = PL.pk_t0(k, floor)
        rt, at = np.asarray(E.WEYL_RTOL, dtype=np.float64), np.asarray(E.WEYL_ATOL, dtype=np.float64)
        w = make_weyl_mnu(self.opts, k, rt, at, t0, self.device, delta_nu=bool(delta_nu))
        self.weyl_floor = floor
        self._weyl_args = dict(k=k, rtol=rt, atol=at, t0=t0, delta_nu=bool(delta_nu))     # the tangent mode's runner takes the same
        chk["cl"]["pp_weyl"] = dict(
            k_sw=float(E.PP_WEYL_KSW), k_max=float(E.PP_WEYL_KMAX), spec=[list(x) for x in E.PP_WEYL_SPEC], n_nodes=int(k.size),
            tol_factor=os.environ.get("E2E_PP_WEYL_TOL") or "default (kernel_spec.PK_TOL_HI_FACTOR)", rtol_first=float(rt[0]),
            atol_first=float(at[0]), rtol_last=float(rt[-1]), atol_last=float(at[-1]), t0_floor=float(floor),
            t0_first=float(t0[0]), t0_last=float(t0[-1]), delta_nu=bool(delta_nu), tangent_mode="make_weyl_mnu(..., tangents=n)",
            poisson="k^2 (Phi + Psi) = -(grho_cb delta_cb / a" + (" + grho_mnu rho_nu(a) delta_nu / a^2)" if delta_nu else ")"),
            problem="massive P(k) lane (mnu_two_launch.TwoLaunch('pk')) at the C_l saves", runner=w.check)
        return w

    def post(self, pr, ko):
        """pre and kernel outputs -> {'cl': 8 D_l arrays, 'pk': (B, 2, 2, 400), 'diag': device arrays}."""
        res = dict(cl=None, pk=None)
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
        if "pk" in self.lanes:
            p, o = pr["pk"], ko["pk"]
            res["pk"] = self._post_pk(o["S"], _q_pk(p))
            diag["pk"] = dict(_diag(o), tau_tab0=p["tau_tab0"])
        res["diag"] = diag
        return res

    def __call__(self, th):
        pr = self.pre(th)
        return self.post(pr, self.kernel(pr))

    # ------------------------------------------------------------------------------------------------------------------
    # Tangent mode. The base-point tangent call, batched: tangents through the pre stage
    # (mnu_two_launch.pre_tangents_cl: the tangent of the pre along unit vectors of the selected kernel directions), the kernels'
    # tangent builds (TwoLaunch(tangents=n): the C_l builds with lu_reciprocal) and the post's jvp (C_l: tangent_post, default
    # 'massless_row' = MasslessRowPostJvp, the massless derivative route's form from the GX_GRAD_* settings; 'per_direction' =
    # pre_tangents.post_jvp_lensed one direction per call; P(k): pk_lane.make_post_pk's jvp, vmapped); lnA (d / d ln 10^10 A_s:
    # the A_s tangent is A_s) and n_s through the post only, with zero source tangents. pre_batch='loop' calls
    # pre_tangents_cl once per cosmology on jit(pre); pre_device is followed as in the primal pre. rec='gpu' (pre_batch 'vmap'
    # only): the recombination kernel's tangent build along the kernel directions that move it (REC_KDIRS), one batched call
    # shared by both lanes; then the bodies (the primal in its own jit) and their jvp from rec_post(ys, ys_dot)
    # (make_pre_tangents_rec).
    # dirs: any subset of KDIRS + POST_DIRS with at least one kernel direction; default all seven (tangents=5 build).
    # ('omega_b_h2', 'omega_c_h2', 'h', 'tau_reion', 'lnA', 'n_s') is a tangents=4 build. Directions are put in the canonical
    # order KDIRS + POST_DIRS whatever the order given.
    # post_chunk: cosmologies per C_l post-jvp call, None = the form's own (GX_GRAD_POST_CHUNK for the default form).
    # Options of the massive derivative route:
    #   dirs=("omega_b_h2", "omega_c_h2", "h", "lnA", "n_s")  three kernel directions (a tangents=3 build) instead of the full seven;
    #   tangent_split=1 | 2     the kernels' tangent builds carry that many tangents; the (cosmology, direction-group)
    #       pairs are extra cosmologies of ONE call per launch (run_split), outputs in the same layout (default 0: all);
    #   pre_tangent_chunk=N (constructor) or pre_chunk=N (pre_tangents, tangents): at most N cosmologies per pre call in
    #       the tangent mode, the outputs concatenated (default one call). With rec='gpu', pre_device 'cpu' (host pre:
    #       gradsolve's CPU recombination build, threaded by GRADSOLVE_CPU_THREADS) or 'gpu' (card pre) selects the placement;
    #   E2E_MNU_TAN_BLOCK_L1, E2E_MNU_TAN_BLOCK_L2, E2E_MNU_TAN_MAXRREG_L1 (environment, C_l tangent builds only): thread
    #       block of launch 1 and of launch 2 (default 128 each), and launch 1's register cap (default none);
    #   post_chunk=N (post_tangents, tangents) or GX_GRAD_POST_CHUNK: cosmologies per C_l post-jvp call.
    # Output: {'dirs': tuple, 'cl': {'D0': (B, 8, 2499), 'J': {direction: (B, 8, 2499)}}, 'pk': {'P0': (B, 2, 2, 400),
    # 'J': {...}}, 'diag': ...}; J = the tan_<direction> arrays.
    # With E2E_PP_WEYL=pk, kernel_tangents also runs the high-k Weyl modes' tangent launch (make_weyl_mnu(..., tangents=n), the
    # same tangent count and direction split as the lanes) and returns it as out['weyl']; post_tangents appends its rows
    # (B, N_W, NS, 5) after the N_K C_l rows of S and their tangents (n, B, N_W, NS, 5) after those of dS, so the post jvp
    # (e2e_kernel.make_post's post_one) reads them as on the massless route; the post-only directions get zero row tangents.
    # diag['weyl'] carries the launch's tangent statuses.
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def tangent_dirs(dirs=None):
        """(kernel directions, post-only directions) in canonical order from a selection (default: all seven)."""
        sel = tuple(KDIRS + POST_DIRS) if dirs is None else tuple(dirs)
        bad = sorted(set(sel) - set(KDIRS + POST_DIRS))
        assert not bad, f"unknown tangent directions {bad}; known {KDIRS + POST_DIRS}"
        kd = tuple(d for d in KDIRS if d in sel)
        assert kd, "at least one direction through the kernels: " + ", ".join(KDIRS)
        return kd, tuple(d for d in POST_DIRS if d in sel)

    def _tan_setup(self, kd):
        if "cl" in self.lanes:
            _tan_rsa_dirs_check(kd)
        if kd in self._tan:
            return self._tan[kd]
        t = {}
        if self.rec_device:
            raise NotImplementedError("This configuration is not available in this release.")
        if self.rec == "gpu":                 # the recombination kernel's tangent build, shared by both lanes
            if self.pre_batch != "vmap":
                raise NotImplementedError("This configuration is not available in this release.")
            rk = tuple(d for d in kd if d in REC_KDIRS)
            hyb = _pre_rec_host() and bool(rk)          # MNU_PRE_REC_HOST=1 : the kernel on host threads
            rdev = "cpu" if hyb else ("cuda" if self.pre_dev.platform == "gpu" else "cpu")
            rt_ = make_rec_massive_tangents(self.base, rdev, self.E.REC_RTOL, self.E.REC_ATOL, rk, handle=self._rec.handle)
            f_p, f_t = make_pre_tangents_rec({lane: self._body[lane] for lane in self.lanes}, self.base, rt_, kd)
            t["pre_rec"], t["pre_rec_tan"] = jax.jit(f_p), jax.jit(f_t)
            if hyb:
                t["pre_rec_host"], t["pre_rec_rest"] = jax.jit(rt_), jax.jit(f_p.rest)
            t["rec_check"] = dict(rec_dirs=list(rk), tangents=len(rk), rtol=self.E.REC_RTOL, atol=self.E.REC_ATOL,
                                  device=rdev, **({"rec_host": True} if hyb else {}),
                                  cpu_threads=rt_.cpu_threads, gradsolve_cpu_threads=os.environ.get("GRADSOLVE_CPU_THREADS"),
                                  residual_check=rt_.handle.residual_check_resolved,
                                  rhs_fingerprint=rt_.handle.rhs_fingerprint)
        for lane in self.lanes:
            body = self._body[lane]
            nts = min(self.tangent_split, len(kd)) if self.tangent_split else len(kd)
            t[lane] = dict(drv=_driver(lane, _lane_opts(self.opts, lane), self.k_cl if lane == "cl" else self.k_pk, self.device,
                                       tangents=nts))
            olt = _tan_onelaunch() if lane == "cl" else None
            if olt is not None:                   # E2E_MNU_TAN_ONELAUNCH: launches 1 and 2 of the C_l tangent call in one kernel
                base = t[lane]["drv"]
                ok_ = (id(base), olt["block"], olt["maxrreg"])
                if ok_ not in _ONELAUNCH_TAN:
                    _ONELAUNCH_TAN[ok_] = (base, M.OneLaunchTan(base, block=olt["block"], maxrreg=olt["maxrreg"]))
                t[lane]["drv"] = _ONELAUNCH_TAN[ok_][1]
            if self.rec == "gpu":
                continue                      # t["pre_rec"] covers both lanes
            t[lane]["pre"] = (jax.jit(jax.vmap(lambda th, b=body, kd=kd: M.pre_tangents_cl(b, th, kd)))
                              if self.pre_batch == "vmap" else self._pre_fn[lane])     # loop: jit(pre)
        if "pk" in self.lanes:
            t["pk_jvp"] = jax.jit(jax.vmap(self._core_pk.jvp))
        if getattr(self, "_weyl", None) is not None:   # E2E_PP_WEYL=pk: the Weyl modes' tangent runner (make_weyl_mnu(..., tangents=n))
            nts = min(self.tangent_split, len(kd)) if self.tangent_split else len(kd)
            w = self._weyl_args
            t["weyl"] = make_weyl_mnu(self.opts, w["k"], w["rtol"], w["atol"], w["t0"], self.device, delta_nu=w["delta_nu"],
                                      tangents=nts)
        self.check["tangents"]["builds"][",".join(kd)] = dict(
            kernel_dirs=list(kd), tangent_split=self.tangent_split,
            **{lane: t[lane]["drv"].check() for lane in self.lanes},
            **({"rec_tangent": t["rec_check"]} if "rec_check" in t else {}),
            **({"weyl": t["weyl"].check} if "weyl" in t else {}))
        self._tan[kd] = t
        return t

    def pre_tangents(self, th, dirs=None, pre_chunk=None):
        """th -> (pre outputs {lane: dict}, input tangents {lane: dict with a leading kernel-direction axis (n, B, ...)}).
        pre_chunk: at most this many cosmologies per pre call (None = the constructor's pre_tangent_chunk; 0 or None
        there = one call), the outputs concatenated along B (rec_tstatus along its axis 1), then moved to the
        kernel's device once."""
        highl_tangent_guard()
        kd, _ = self.tangent_dirs(dirs)
        t = self._tan_setup(kd)
        if _tan_late_on() and _tan_start_spec():      # E2E_MNU_TAN_START : this batch's omega_b, omega_c for launch 1's start times
            self._tan_start_th = (np.asarray(th["omega_b_h2"], np.float64).reshape(-1), np.asarray(th["omega_c_h2"], np.float64).reshape(-1))
        th = jax.device_put({kk: jnp.asarray(v, jnp.float64) for kk, v in th.items()}, self.pre_dev)
        c = int((self.pre_tangent_chunk if pre_chunk is None else pre_chunk) or 0)
        B = int(np.shape(next(iter(th.values())))[0])
        if not c or c >= B:
            prim, tan = self._pre_tangents_batch(th, kd, t)
        else:
            parts = [self._pre_tangents_batch({kk: v[lo:lo + c] for kk, v in th.items()}, kd, t)
                     for lo in range(0, B, c)]
            cat = lambda xs, ax: jax.tree_util.tree_map(lambda *a: jnp.concatenate(a, axis=ax), *xs)  # noqa: E731
            prim = dict(rec_status=None if parts[0][0]["rec_status"] is None else
                        jnp.concatenate([q[0]["rec_status"] for q in parts]))
            if "rec_tstatus" in parts[0][0]:
                prim["rec_tstatus"] = jnp.concatenate([q[0]["rec_tstatus"] for q in parts], axis=1)
            tan = {}
            for lane in self.lanes:
                prim[lane] = cat([q[0][lane] for q in parts], 0)
                tan[lane] = cat([q[1][lane] for q in parts], 1)
            del parts
        if self.pre_dev != self.dev:
            prim, tan = jax.device_put((prim, tan), self.dev)
        return prim, tan

    def _pre_tangents_batch(self, th, kd, t):
        """pre_tangents for one batch (th on the pre stage's device), outputs left there."""
        prim, tan = dict(rec_status=None), {}
        if self.rec == "gpu" and "pre_rec_host" in t:   # MNU_PRE_REC_HOST=1: the kernel on host threads, the rest here
            thc = jax.device_put(th, self.cpu)
            with jax.default_device(self.cpu):
                rp, ys, dys, prim["rec_status"], prim["rec_tstatus"] = t["pre_rec_host"](thc)
            rp, ys, dys = jax.device_put((rp, ys, dys), self.pre_dev)
            p_all, ys, ysd = t["pre_rec_rest"](th, rp, ys, dys)
            d_all = t["pre_rec_tan"](th, ys, ysd)
            del ys, ysd
            for lane in self.lanes:
                prim[lane] = p_all[lane]
                tan[lane] = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), d_all[lane])
            return prim, tan
        if self.rec == "gpu":                 # the rec tangent kernel + the bodies (one jit), then their jvp (one jit)
            p_all, ys, ysd, prim["rec_status"], prim["rec_tstatus"] = t["pre_rec"](th)
            d_all = t["pre_rec_tan"](th, ys, ysd)
            del ys, ysd
            for lane in self.lanes:
                prim[lane] = p_all[lane]
                tan[lane] = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), d_all[lane])
            return prim, tan
        for lane in self.lanes:
            if self.pre_batch == "vmap":
                p, d = t[lane]["pre"](th)
                d = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), d)
            else:
                B = int(np.shape(next(iter(th.values())))[0])
                with jax.default_device(self.pre_dev):                    # per cosmology
                    pt = [M.pre_tangents_cl(t[lane]["pre"], {kk: v[i] for kk, v in th.items()}, kd) for i in range(B)]
                    p = {kk: jnp.stack([q[0][kk] for q in pt]) for kk in pt[0][0]}
                    d = {kk: jnp.stack([q[1][kk] for q in pt], axis=1) for kk in pt[0][1]}
            prim[lane], tan[lane] = p, d
        return prim, tan

    def kernel_tangents(self, pr, tan, dirs=None):
        """The tangent builds of both launches (mnu_two_launch.two_launch_inputs' tan layout)."""
        highl_tangent_guard()
        kd, _ = self.tangent_dirs(dirs)
        t = self._tan_setup(kd)
        out = {}
        for lane in self.lanes:
            T = tan[lane]
            assert int(T["tab"].shape[0]) == len(kd), "This configuration is not available in this release."
            tin = dict(dtab=T["tab"], dp=T["p"], dy0=T["y0"], dsrc=T["src"], dt_save=T["t_save"])
            drv = t[lane]["drv"]
            if lane == "cl" and _tan_late_on() and _tan_start_spec():   # late starts, launch 1 of the C_l lane only
                ob, oc = getattr(self, "_tan_start_th", (None, None))
                B = int(np.shape(pr[lane]["t_save"])[0])
                if ob is None or ob.size != B:
                    raise RuntimeError("This configuration is not available in this release.")
                ts1 = tan_start_launch1(kd, ob, oc, drv.n_k)
                if ts1 is not None:
                    tin["tan_start1"] = jnp.asarray(ts1)
            out[lane] = (drv.run(self.kernel_inputs(lane, pr[lane]), tin) if int(drv.nt) == len(kd) else
                         run_split(drv, self.kernel_inputs(lane, pr[lane]), tin, len(kd)))
        if "weyl" in t:                       # E2E_PP_WEYL=pk: the Weyl modes' tangent run from the C_l pre and its tangents
            out["weyl"] = t["weyl"](pr["cl"], tan["cl"])
        return out

    def _post_jvp_cl(self):
        """The C_l post jvp of this object's tangent_post, built at first use (one per statics object and settings)."""
        key = (id(self.st), self.tangent_post, json.dumps(self.grad_post, default=str))
        if key not in _POST_JVP:
            if self.tangent_post == "per_direction":
                from gravitax.gpu import pre_tangents as PT
                f = PT.post_jvp_lensed(self.st)
            else:
                f = MasslessRowPostJvp(self.st, self.E, self.grad_post)
            _POST_JVP[key] = (self.st, f)                                # st kept alive with its key
        return _POST_JVP[key][1]

    def post_tangents(self, pr, tan, ko, dirs=None, post_chunk=None):
        """post_chunk: cosmologies per C_l post-jvp call; None = the form's own (massless_row: GX_GRAD_POST_CHUNK as
        read at construction; per_direction: one call)."""
        kd, pd = self.tangent_dirs(dirs)
        t = self._tan_setup(kd)
        res = dict(dirs=kd + pd, cl=None, pk=None, diag=dict(rec_status=pr.get("rec_status")))
        if pr.get("rec_tstatus") is not None:
            res["diag"]["rec_tstatus"] = pr["rec_tstatus"]
        if "cl" in self.lanes:
            pj = self._post_jvp_cl()
            p, o, T = pr["cl"], ko["cl"], tan["cl"]
            B = int(p["t_save"].shape[0])
            prp = {kk: p[kk] for kk in CL_POST_KEYS}
            if getattr(self.E, "LATE_K0", None) is not None:   # E2E_LOS_LATE_TAPER: the scale factor at the saves, as the forward post (column 0 of src)
                prp["src"] = p["src"][..., :1]
            S_cl, dS_cl = o["S"], o["dS"]
            if "weyl" in t:   # E2E_PP_WEYL=pk: the N_W Weyl rows and their tangents after the N_K C_l rows
                ow = ko.get("weyl")
                if ow is None:
                    raise KeyError("This configuration is not available in this release.")
                S_cl = jnp.concatenate([S_cl, ow["rows"].astype(S_cl.dtype)], axis=1)
                dS_cl = jnp.concatenate([dS_cl, ow["drows"].astype(dS_cl.dtype)], axis=2)
                res["diag"]["weyl"] = dict(_diag(ow), tau_tab0=ow["tau_tab0"])
            if self.tangent_post == "massless_row":
                D0, Dd = pj(S_cl, dS_cl, prp, {kk: T[kk] for kk in ("t_save", "tau0", "tau_star")}, pd, post_chunk)
                J = {d: Dd[i] for i, d in enumerate(kd + pd)}
                res["post_chunk"] = pj.chunk(post_chunk, B)
            else:
                D0 = jnp.stack(self.E.post_chunked(self.post_cl, S_cl, prp, B), axis=1)  # post_b(S, pr)
                J = {}
                for d in kd + pd:
                    if d in kd:
                        j = kd.index(d)
                        prd, Sd = {kk: T[kk][j] for kk in CL_PRD_KEYS}, dS_cl[j]
                    else:
                        prd = {kk: jnp.zeros_like(prp[kk]) for kk in CL_PRD_KEYS}
                        prd = dict(prd, A_s=prp["A_s"]) if d == "lnA" else dict(prd, n_s=jnp.ones_like(prp["n_s"]))
                        Sd = None                                        # zero source tangents (zeros_like(S))
                    J[d] = _pj_chunked(pj, S_cl, Sd, prp, prd, int(post_chunk or 0), B)
            res["cl"] = dict(D0=D0, J=J)
            res["diag"]["cl"] = _diag(o)
        if "pk" in self.lanes:
            p, o, T = pr["pk"], ko["pk"], tan["pk"]
            q = _q_pk(p)
            gc = PL.grhocrit_h2()
            J = {}
            for d in kd + pd:
                if d in kd:                                               # q_of(T) with k_pivot, n_run 0
                    j = kd.index(d)
                    dq = dict(A_s=T["A_s"][j], n_s=T["n_s"][j], k_pivot=jnp.zeros_like(q["k_pivot"]),
                              n_run=jnp.zeros_like(q["n_run"]), oc=T["p"][j][:, 0, 3] / gc, ob=T["p"][j][:, 0, 4] / gc,
                              om=T["omega_mnu_h2"][j])
                    dS = o["dS"][j]
                else:
                    dq = {kk: jnp.zeros_like(v) for kk, v in q.items()}
                    dq = dict(dq, A_s=q["A_s"]) if d == "lnA" else dict(dq, n_s=jnp.ones_like(q["n_s"]))
                    dS = jnp.zeros_like(o["S"])
                J[d] = t["pk_jvp"](o["S"], dS, q, dq)[1]
            res["pk"] = dict(P0=self._post_pk(o["S"], q), J=J)
            res["diag"]["pk"] = dict(_diag(o), tau_tab0=p["tau_tab0"])
        return res

    def tangents(self, th, dirs=None, post_chunk=None, pre_chunk=None):
        pr, tan = self.pre_tangents(th, dirs, pre_chunk)
        return self.post_tangents(pr, tan, self.kernel_tangents(pr, tan, dirs), dirs, post_chunk)

    # ------------------------------------------------------------------------------------------------------------------
    def summary(self, out):
        """Host summary of one call's diagnostics (mnu_two_launch.summarise per lane) and finiteness of the outputs, for a
        forward output (__call__ / post) or a tangent output (tangents / post_tangents: D0 or P0 and every J). Per lane:
        lane_ok (every pattern count 0, finite, P(k) floor) and lane_ok_except_tangent_status (the same, except the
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
            sg = _safeguard_summary(d[lane])
            if sg:
                s["safeguard"] = sg
            if lane == "pk":
                tt = float(np.max(np.asarray(d["pk"]["tau_tab0"])))
                s["tau_tab0_max"], s["t0_floor"], s["floor_ok"] = tt, self.pk_floor, bool(tt <= self.pk_floor)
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
        if "cl" in self.lanes and isinstance(s.get("cl"), dict) and s["cl"].get("safeguard"):      # MNU_KERNEL_SAFEGUARD_STATS: the last call's counts go to the check record
            B = int(np.asarray(out["diag"]["cl"]["status1"]).shape[0])
            self.check["cl"]["safeguard_stats_last_call"] = dict(B=B, **s["cl"]["safeguard"])
        if "cl" in self.lanes and isinstance(s.get("cl"), dict) and "launch3" in s["cl"]:   # MNU_KERNEL_RSA: the last call's launch 2 and 3 counts go to the check record
            B = int(np.asarray(out["diag"]["cl"]["status1"]).shape[0])
            self.check["cl"]["rsa_last_call"] = dict(B=B, launch2=s["cl"].get("launch2"), launch3=s["cl"]["launch3"])
        ok = s["ok_except_tangent_status"] if allow_tangent_status else s["ok"]
        assert ok, f"massive spectra: check not satisfied: {json.dumps(s, default=str)[:2000]}"
        return s

    assert_ok_tangents = assert_ok


GRAD_POST_ENV = ("GX_GRAD_POST_CHUNK", "GX_GRAD_DIRS_PER_CALL", "GX_GRAD_LENS_PALLAS", "GX_GRAD_LENS_PASS")


def grad_post_settings(env=None):
    """The massless derivative route's post settings, read from the environment (defaults when unset): post_chunk = GX_GRAD_POST_CHUNK (0 =
    every cosmology in one call), dirs_per_call = GX_GRAD_DIRS_PER_CALL, lens_pallas = GX_GRAD_LENS_PALLAS as
    (TB, BB, W) or None (the per-cosmology lensing jvp), lens_pass = GX_GRAD_LENS_PASS."""
    env = os.environ if env is None else env
    lp = env.get("GX_GRAD_LENS_PALLAS")
    return dict(post_chunk=int(env.get("GX_GRAD_POST_CHUNK") or 0), dirs_per_call=int(env.get("GX_GRAD_DIRS_PER_CALL") or 6),
                lens_pallas=tuple(int(x) for x in lp.split(",")) if lp else None,
                lens_pass=int(env.get("GX_GRAD_LENS_PASS") or 128))


class MasslessRowPostJvp:
    """The massless derivative route's C_l post jvp (the line-of-sight jvp and the lensing jvp), for any set of directions:
    the line-of-sight jvp of the forward post (pre_tangents.post_jvp_lensed(st).unlensed_jvp) vmapped over
    dirs_per_call directions per call, on slices of post_chunk cosmologies (the post-only directions' zero source
    tangents made per slice), then the lensing jvp one direction after another: the tangent of the batched Pallas lensing
    (gravitax.lensing_jvp.lens_jvp_batched, lens_pass cosmologies per pass, tables hoisted as jit arguments) when
    lens_pallas is set, else post_jvp_lensed's per-cosmology lensing jvp. The value D0 is the lensing jvp's primal. Any
    number of kernel directions is accepted, and T_cmb is taken per cosmology from the pre stage."""

    def __init__(self, st, E, settings):
        from gravitax.gpu import pre_tangents as PT
        self.st, self.cfg = st, dict(settings)
        self.PJ = PT.post_jvp_lensed(st)
        post = E.make_post(st)
        self.stat, self.n_out = post.stat, post.n_out
        # E2E_LOS_LATE_TAPER (follows the environment): post_jvp_lensed's jvp then takes the scale factor at the
        # saves (a_save, per cosmology, no tangent) positionally after T, as pre_tangents.make_los_jvp passes it.
        self.late = getattr(E, "LATE_K0", None) is not None
        self.FU = jax.jit(jax.vmap(self.PJ.unlensed_jvp, in_axes=(None, 0, None, 0, None, 0, None, 0, None, 0, None, 0,
                                                                  None, None) + ((None,) if self.late else ()) + (None,) * len(self.stat)))
        self._FLB = None
        if self.cfg["lens_pallas"]:
            from gravitax.lensing_jvp import lens_jvp_batched
            from gravitax.lensing_pallas import stack_tables
            self._LT = dict(st["lens"], _stack=jax.block_until_ready(stack_tables(st["lens"])))
            lmax = int(np.asarray(st["ells_all"])[-1])
            tb, bb, w = self.cfg["lens_pallas"][:3]
            opts, lpass = dict(TB=tb, BB=bb, num_warps=w), int(self.cfg["lens_pass"])
            self._FLB = jax.jit(lambda u, ud, ea, lt: lens_jvp_batched(u, ud, ea, lt, lmax, lpass, opts))

    def chunk(self, post_chunk, B):
        c = self.cfg["post_chunk"] if post_chunk is None else int(post_chunk)
        return c if c and c < B else 0

    def __call__(self, S, dSk, pr, prd_k, post_dirs, post_chunk=None):
        """S (B, N_K, NS, 5); dSk (nk, B, N_K, NS, 5) the kernel directions' source tangents; pr the forward post's
        inputs (CL_POST_KEYS); prd_k: t_save (nk, B, NS), tau0 and tau_star (nk, B); post_dirs: the post-only
        directions ('lnA', 'n_s'). Returns D0 (B, 8, n_out) and Dd (nk + len(post_dirs), B, 8, n_out)."""
        B, nk, npd = int(S.shape[0]), int(dSk.shape[0]), len(post_dirs)
        nd = nk + npd
        zp = lambda v: jnp.concatenate([v, jnp.zeros((npd,) + v.shape[1:], v.dtype)])    # noqa: E731
        zB, oB = jnp.zeros((B,)), jnp.ones((B,))
        prd = dict(t_save=zp(prd_k["t_save"]), tau0=zp(prd_k["tau0"]), tau_star=zp(prd_k["tau_star"]),
                   A_s=jnp.stack([zB] * nk + [pr["A_s"] if d == "lnA" else zB for d in post_dirs]),
                   n_s=jnp.stack([zB] * nk + [oB if d == "n_s" else zB for d in post_dirs]))
        c = self.chunk(post_chunk, B) or B
        q = int(self.cfg["dirs_per_call"])
        Us, Uds = [], []
        for lo in range(0, B, c):
            hi = min(lo + c, B)
            dSc = zp(dSk[:, lo:hi])
            U, Ud = None, []
            for a in range(0, nd, q):
                b = min(a + q, nd)
                U_, Ud_ = self.FU(S[lo:hi], dSc[a:b], pr["t_save"][lo:hi], prd["t_save"][a:b, lo:hi], pr["tau0"][lo:hi],
                                  prd["tau0"][a:b, lo:hi], pr["tau_star"][lo:hi], prd["tau_star"][a:b, lo:hi],
                                  pr["A_s"][lo:hi], prd["A_s"][a:b, lo:hi], pr["n_s"][lo:hi], prd["n_s"][a:b, lo:hi],
                                  pr["live"][lo:hi], pr["T_cmb"][lo:hi], *((pr["src"][lo:hi, :, 0],) if self.late else ()), *self.stat)
                U = U_[0] if U is None else U
                Ud.append(Ud_)
            del dSc
            Us.append(U)
            Uds.append(jnp.concatenate(Ud))
        U, Ud = jnp.concatenate(Us), jnp.concatenate(Uds, axis=1)
        out, outd = None, []
        for i in range(nd):
            if self._FLB is not None:
                Lm, Ld = self._FLB(U, Ud[i], self.st["ells_all"], self._LT)
            else:
                Lm, Ld = self.PJ.lens_jvp(U, Ud[i], self.st["ells_all"], self.st["lens"])
            if out is None:
                out = jnp.concatenate([U, Lm], axis=1)[..., :self.n_out]
            outd.append(jnp.concatenate([Ud[i], Ld], axis=1)[..., :self.n_out])
        return out, jnp.stack(outd)


def run_split(drv, inp, tan, n):
    """Direction split of a tangent call: drv a TwoLaunch tangent build with drv.nt = ns directions (ns <= n); inp
    TwoLaunch.run's inputs for B cosmologies; tan its tangent inputs with n directions (leading axis). The
    (cosmology, direction-group) pairs are laid out as g = ceil(n / ns) copies of the batch in ONE call (group-major:
    copy j holds directions j ns .. j ns + ns - 1; the last copy zero-padded), outputs reassembled into the n-direction
    layout: the primal fields (S, statuses, attempts, final states) from copy 0, the tangent fields (dS, tstatus1/2,
    dy1, dy20, dy2; with launch 3 also tstatus3, dy30, dy3) from their copies. The pattern counts are summed over the copies."""
    ns = int(drv.nt)
    g = -(-int(n) // ns)
    B = int(np.shape(inp["tab"])[0])
    per_b = ("tab", "p", "y0", "src_tab", "t_save", "live", "t_end", "tau_switch")
    rep = {}
    for kk, v in inp.items():
        a = None if v is None else jnp.asarray(v)
        if kk in per_b and a is not None and a.ndim >= 1 and a.shape[0] == B and not (kk == "t_save" and a.ndim == 1):
            a = jnp.concatenate([a] * g, axis=0)
        elif kk in ("t0", "rtol", "atol") and a is not None and a.ndim == 2:
            a = jnp.concatenate([a] * g, axis=0)
        rep[kk] = a
    pad = g * ns - int(n)
    tg = {}
    for kk, v in tan.items():
        if v is None:
            tg[kk] = None
            continue
        a = jnp.asarray(v)
        if pad:
            a = jnp.concatenate([a, jnp.zeros((pad,) + a.shape[1:], a.dtype)])
        a = a.reshape((g, ns) + a.shape[1:])                      # (g, ns, B, ...)
        tg[kk] = jnp.concatenate([a[j] for j in range(g)], axis=1)  # (ns, g B, ...)
    o = drv.run(rep, tg)

    def first(x):
        return None if x is None else x[:B]

    def tan_back(x):                                              # (ns, g B, ...) -> (n, B, ...)
        if x is None:
            return None
        x = x.reshape((ns, g, B) + x.shape[2:])
        x = jnp.swapaxes(x, 0, 1).reshape((g * ns, B) + x.shape[3:])
        return x[:int(n)]
    out = {}
    for kk, v in o.items():
        if kk == "pattern":
            out[kk] = v
        elif kk in ("dS", "tstatus1", "tstatus2", "dy1", "dy20", "dy2", "tstatus3", "dy30", "dy3"):
            out[kk] = tan_back(v)
        elif kk in ("rec1", "rec2"):
            out[kk] = v
        else:
            out[kk] = first(v)
    return out



def _pj_chunked(pj, S, Sd, prp, prd, c, B):
    """One direction of the C_l post jvp, on slices of c cosmologies (c = 0 or c >= B: one call);
    Sd None = zero source tangents, made per slice."""
    if not c or B <= c:
        return pj(S, jnp.zeros_like(S) if Sd is None else Sd, prp, prd)[1]
    parts = []
    for i in range(0, B, c):
        s_ = S[i:i + c]
        parts.append(pj(s_, jnp.zeros_like(s_) if Sd is None else Sd[i:i + c], {kk: v[i:i + c] for kk, v in prp.items()},
                        {kk: v[i:i + c] for kk, v in prd.items()})[1])
    return jnp.concatenate(parts, axis=0)


def _diag(o):
    """The keys of a TwoLaunch.run output that mnu_two_launch.summarise reads (statuses, attempts, pattern counts, and
    the tangent statuses of a tangent build)."""
    d = {kk: o.get(kk) for kk in ("status1", "status2", "n_acc1", "n_rej1", "n_acc2", "n_rej2", "pattern",
                                  "tstatus1", "tstatus2", "stats1", "stats2")}
    if o.get("status3") is not None:             # MNU_KERNEL_RSA: launch 3's statuses and attempts (absent otherwise)
        d.update({kk: o.get(kk) for kk in ("status3", "n_acc3", "n_rej3")})
    if o.get("tstatus3") is not None:            # MNU_TAN_RSA: launch 3's tangent statuses (absent otherwise)
        d["tstatus3"] = o["tstatus3"]
    return d


def _safeguard_summary(d):
    """Host summary of the engine's safeguard_stats of a lane's diagnostics (MNU_KERNEL_SAFEGUARD_STATS=1), per launch: rejections by
    the residual test (8 totals by stage), rejections by the pivot test, trajectories with any residual rejection, the earliest t of a
    first residual rejection. None when the build had no stats."""
    out = {}
    for i in ("1", "2"):
        s = d.get("stats" + i)
        if s is None:
            continue
        c = np.asarray(s["counts"]); tf = np.asarray(s["t_first"], dtype=np.float64)
        fin = tf[np.isfinite(tf)]
        out["launch" + i] = dict(n=int(c.shape[0]), residual_rejections_by_stage=[int(x) for x in c[:, :8].sum(axis=0)], residual_rejections=int(c[:, :8].sum()),
                                 pivot_rejections=int(c[:, 8].sum()), trajectories_with_residual_rejection=int(np.sum(c[:, :8].sum(axis=1) > 0)),
                                 t_first_residual_min=(float(fin.min()) if fin.size else None))
    return out or None


def _q_pk(p):
    """pk_lane.post_inputs, batched: the P(k) post's q from a batched pre output (or its tangent, the same keys)."""
    gc = PL.grhocrit_h2()
    return dict(A_s=p["A_s"], n_s=p["n_s"], k_pivot=p["k_pivot"], n_run=p["n_run"], oc=p["p"][:, 0, 3] / gc,
                ob=p["p"][:, 0, 4] / gc, om=p["omega_mnu_h2"])


def stack_cl(cl):
    """The 8 D_l arrays -> (B, 8, n_l), the D layout (rows CL_ROWS)."""
    return np.stack([np.asarray(x) for x in cl], axis=1)
