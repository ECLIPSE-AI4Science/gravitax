"""End-to-end batched C_ell computation on a single device.

Stages, each jitted:
  pre(theta)  : per cosmology (vmapped): background, thermodynamics, the perturbation input tables on their own ln-tau
                knots (layout of gravitax.kernel_spec.pack_tab), the per-mode parameter rows (k, background vector),
                initial conditions, the save times tau0_c - chi_j (los_gemm.chi_save_times), the source table
                (a, opacity, visibility, exp(-kappa)) at those times, the live mask, tau0 and tau_star.
  kernel      : gradsolve's batched Rodas5P solver for the perturbations; returns the saved sources S, shape
                (B * n_k, NSAVE, 5), with a per-node tolerance table.
  post(S)     : per cosmology (vmapped): the shared-chi line of sight and assembly of D_l for TT, EE, TE and the
                lensing potential pp on l = 2..2500 (pp without the Limber-hybrid tail above L = PP_LIMBER_L that
                compute_cls adds), with the multipole knots of E2E_ELL_SAMPLING, Chebyshev k interpolation and 6000
                shared fine wave numbers.
Quantities shared by the whole batch (fine k grid, chi grid, Bessel tables, kernel build) are computed once; everything
else is per cosmology.

"""
import json
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax import perturbations as P
from gravitax import kernel_spec as KS
from gravitax.assembly import _cheb_k_nodes, _los_and_assemble_from_sources
from gravitax.grids import place_k_nodes, build_ells_compute
from gravitax.los_integration import _tabulate_jl
from gravitax.los_gemm import chi_save_times, chi_simpson_weights, k_interp_matrix
from gravitax.gpu.cosmo_pool import _normalize_theta, lhs_cosmologies, planck18_fiducial  # noqa: F401

DATA_DIR = __import__("os").environ.get("E2E_POOL_DIR") or "<E2E_POOL_DIR unset>"   # data directory (env variable)


from gravitax._verbose import vprint as _vprint  # noqa: E402


def _need_data_dir(*what):
    """Raise an error naming E2E_POOL_DIR and the files the caller reads under it, when it is unset."""
    if DATA_DIR == "<E2E_POOL_DIR unset>":
        raise RuntimeError("E2E_POOL_DIR is not set: point it at the data directory. "
                           "This function reads under it: " + ", ".join(what))


LABEL = _os_env_label = __import__("os").environ.get("E2E_LABEL") or ("batched C_l route; kernel options dense_prune=True, order='k'")
ENGINE_DIR = __import__("os").environ.get("E2E_ENGINE_DIR") or None


def _engine_commit():
    """Version string of the installed gradsolve."""
    if ENGINE_DIR:
        return open(f"{ENGINE_DIR}/COMMIT").read().strip()
    try:
        from importlib.metadata import version
        return "gradsolve " + version("gradsolve")
    except Exception:
        pass
    try:
        import gradsolve
        return "gradsolve " + str(gradsolve.__version__)
    except Exception:
        return "gradsolve (installed; version unknown)"


ENGINE_COMMIT = _engine_commit()
import os as _os
KOPT_BUILD = dict(dense_prune=True) if _os.environ.get("E2E_KERNEL_OPTS", "1") == "1" else {}
KOPT_PREP = dict(order="k") if _os.environ.get("E2E_KERNEL_OPTS", "1") == "1" else {}
# Kernel options of the massless C_l build (every variable unset gives the default build):
#   E2E_KERNEL_SAVES_U=local   saves_u="local" (stage vectors of the saves in the attempt's frame)
#   E2E_FUSE_START_FWD=1       fuse_start=True (f, J and df/dt at the step start from one primal evaluation)
#   E2E_KERNEL_ORDER=lpt       launch order longest first, by the per-mode attempts in E2E_KERNEL_COST; outputs are
#                              returned in the caller's order
#   E2E_KERNEL_COST            npz file with n_acc and n_rej per k node (optional k, checked against K_NODES); it sets
#                              the launch order only.
FWD_LEVER_KW = {}
if _os.environ.get("E2E_KERNEL_SAVES_U"):
    assert _os.environ["E2E_KERNEL_SAVES_U"] in ("stepper", "local"), _os.environ["E2E_KERNEL_SAVES_U"]
    FWD_LEVER_KW["saves_u"] = _os.environ["E2E_KERNEL_SAVES_U"]
if (_os.environ.get("E2E_FUSE_START_FWD") or "") == "1":
    FWD_LEVER_KW["fuse_start"] = True
KORDER = _os.environ.get("E2E_KERNEL_ORDER") or ""
assert KORDER in ("", "lpt"), f"E2E_KERNEL_ORDER must be lpt (or unset), got {KORDER!r}"


def _kernel_prep_order(B, n_k):
    """KOPT_PREP, or with E2E_KERNEL_ORDER=lpt the longest-first permutation of the B * n_k trajectories (j = b n_k + k)."""
    if not KORDER:
        return KOPT_PREP
    z = np.load(_os.environ["E2E_KERNEL_COST"])
    cost = (np.asarray(z["n_acc"]) + np.asarray(z["n_rej"])).astype(np.float64)
    assert cost.shape == (n_k,), (cost.shape, n_k)
    if "k" in z.files:
        assert np.allclose(np.asarray(z["k"], np.float64), np.asarray(K_NODES, np.float64), rtol=1e-10, atol=0.0), "E2E_KERNEL_COST: k nodes differ"
    b = np.repeat(np.arange(B), n_k); k = np.tile(np.arange(n_k), B)
    return dict(KOPT_PREP, order=jnp.asarray(np.lexsort((b, k, -cost[k])).astype(np.int32)))
# Options (all off by default):
#   E2E_ATOL_WEIGHT="4:1000,5:1000"  the absolute-tolerance weight on Theta_0 and Theta_1
#   E2E_CHUNK=256                    pre and post in chunks of that many cosmologies when B is larger
#   E2E_KFINE_FILE=path.npy          a fixed fine-k grid instead of the default one
#   E2E_REC=gpu                      gradsolve's recombination kernel in the pre stage (one batched call; rec_post +
#                                    compute_thermodynamics(recomb_data=...)) instead of the segmented scan
if _os.environ.get("E2E_ATOL_WEIGHT"):
    KOPT_BUILD["atol_weight"] = {int(a.split(":")[0]): float(a.split(":")[1]) for a in _os.environ["E2E_ATOL_WEIGHT"].split(",")}
E2E_CHUNK = int(_os.environ.get("E2E_CHUNK", "0"))
E2E_KFINE_FILE = _os.environ.get("E2E_KFINE_FILE") or None
E2E_REC = _os.environ.get("E2E_REC", "segscan")
#   E2E_PRE_DEVICE=cpu               the pre stage (background, thermodynamics, tables, initial conditions, save
#                                    times) on CPU; outputs are moved to the kernel device
#   E2E_KERNEL_DEVICE=cpu            the perturbation kernel on gradsolve's threaded CPU route (GRADSOLVE_CPU_THREADS
#                                    sets the thread count)
#   The line of sight always runs on the accelerator.
#   E2E_PP_LIMBER=1                  C_L^pp above L = PP_LIMBER_L from compute_cls's Limber approximation (the
#                                    shared-chi Bessel line of sight is used below that multipole)
PP_LIMBER = _os.environ.get("E2E_PP_LIMBER", "0") == "1"
#   E2E_PP_LIMBER_L                  the multipole of that switch (default 40); the Limber knots start 80 below it
PP_LIMBER_L = float(_os.environ.get("E2E_PP_LIMBER_L") or 40.0)
#   E2E_PP_LIMBER_SPLINE (default 'cubic2'; 'cubic' selects the C1 spline): the spline of the Limber C_L^pp from
#   the multipole knots to every L. 'cubic' is C1 with local slopes; 'cubic2' is C2, global, not-a-knot.
PP_LIMBER_SPLINE = _os.environ.get("E2E_PP_LIMBER_SPLINE") or "cubic2"
assert PP_LIMBER_SPLINE in ("cubic", "cubic2"), PP_LIMBER_SPLINE
assert PP_LIMBER_L >= 2.0, PP_LIMBER_L
#   E2E_PP_WEYL=pk (with E2E_PP_LIMBER=1): the Limber C_L^pp takes its Weyl source above k_sw = E2E_PP_WEYL_KSW
#                                    (default 0.5) from delta_cb of the P(k) problem through the sub-horizon Poisson
#                                    equation (gravitax/weyl_highk.py) up to k_max = E2E_PP_WEYL_KMAX (default 30)
#                                    instead of the power-law tail to 1.4. make_kernel then also launches
#                                    kernel_spec.rhs_flat_pk on the top panels of the P(k) nodes (0.4-5-100, 29 nodes;
#                                    0.4-5, 20 nodes when k_max <= 5), saving at the C_l saves. The rows of S after
#                                    the N_K C_l rows hold those modes (channel 4 = Phi + Psi, channels 0-3 zero) and
#                                    the post reads them.
PP_WEYL = _os.environ.get("E2E_PP_WEYL") == "pk"
PP_WEYL_KSW = float(_os.environ.get("E2E_PP_WEYL_KSW") or 0.5)
PP_WEYL_KMAX = float(_os.environ.get("E2E_PP_WEYL_KMAX") or 30.0)
PP_WEYL_SPEC = ((0.4, 5.0, 100.0), (20, 10)) if PP_WEYL_KMAX > 5.0 else ((0.4, 5.0), (20,))
#   E2E_LENSED=1                     lensed TT/EE/TE and BB from gravitax.lensing.compute_lensed_cls (curved-sky
#                                    correlation-function method): unlensed D_l and C_L^pp are computed to
#                                    ELL_MAX + LENS_HEADROOM (default 300), lmax = that maximum, ntheta =
#                                    E2E_LENS_NTHETA (default gravitax.lensing.default_ntheta(lmax)); the Wigner
#                                    tables are built once with the statics. Every output is cut at ELL_MAX. post
#                                    returns (TT, EE, TE, pp, TT_lensed, EE_lensed, TE_lensed, BB_lensed). Requires
#                                    E2E_PP_LIMBER=1. E2E_LENS_CHUNK = cosmologies per lensing pass (default 16).
#                                    E2E_LENS_HEADROOM (default 300) = multipoles computed beyond ELL_MAX for the
#                                    lensing input.
LENSED = _os.environ.get("E2E_LENSED", "0") == "1"
# LENS_NTHETA None = gravitax.lensing.default_ntheta(lmax); E2E_LENS_NTHETA overrides.
# E2E_ELL_SAMPLING (default 'seg_6_12_20') selects the line-of-sight multipole knots.
LENS_HEADROOM = int(_os.environ.get("E2E_LENS_HEADROOM") or 300)
LENS_NTHETA = int(_os.environ["E2E_LENS_NTHETA"]) if _os.environ.get("E2E_LENS_NTHETA") else None
#   E2E_LENS_BETA_MAX (unset = every Gauss-Legendre node): 'pi/16' or a number [rad]. The lensing sums are
#   lensed-minus-unlensed correlation functions (lensing_corr dxi), which decay with the angle; only the nodes of the
#   full rule with beta <= BETA_MAX are kept, with weights tapered to zero at BETA_MAX (E2E_LENS_TAPER = the fraction of
#   the range the ramp covers, default 0.4; E2E_LENS_TAPER_KIND 'hann' or 'cubic'). The Wigner tables are built on
#   those nodes alone (gravitax.lensing.lensing_tables), the count rounded up to a multiple of E2E_LENS_PAD (32, the
#   lensing theta tile).
_bm = _os.environ.get("E2E_LENS_BETA_MAX") or None
LENS_BETA_MAX = None if _bm is None else (np.pi / float(_bm[3:]) if _bm.startswith("pi/") else float(_bm))
LENS_TAPER = float(_os.environ.get("E2E_LENS_TAPER") or 0.4)
LENS_TAPER_KIND = _os.environ.get("E2E_LENS_TAPER_KIND") or "hann"
LENS_PAD = int(_os.environ.get("E2E_LENS_PAD") or 32)
# E2E_LOS_LATE_TAPER (unset = no taper) = 'K0:ZCUT[:K1]', e.g. '0.02:40': the T and E sources of the fine modes above
# K0 [1/Mpc] are dropped at the saves later than redshift ZCUT (scale factor above 1 / (1 + ZCUT), from the pre stage's
# a(tau) column), through a smooth step in k (sin^2) from K0 to K1 (default 2 K0): modes below K0 keep every source,
# those above K1 lose their late sources. The lensing potential's source is never tapered. The mask is built per
# cosmology from a(tau).
_lt = _os.environ.get("E2E_LOS_LATE_TAPER") or None
LATE_K0 = None if _lt is None else float(_lt.split(":")[0])
LATE_ACUT = None if _lt is None else 1.0 / (1.0 + float(_lt.split(":")[1]))
LATE_K1 = float(_lt.split(":")[2]) if (_lt is not None and len(_lt.split(":")) > 2) else None
# E2E_LOS_LATE_PP=1: the taper also acts on the lensing source (C_L^pp from the Bessel line of sight, L < 40 with
# E2E_PP_LIMBER). With E2E_LOS_GROUPS and the taper, the kernel blocks of the chunks whose modes all lie above K1 are
# built without the late columns (the saves with chi below the taper's cut, a static bound from the donor cosmology
# minus E2E_LOS_LATE_MARGIN Mpc, default 400; every call checks that no cosmology keeps a save beyond it), and their k
# interpolation skips those columns.
# E2E_CHI_STRETCH (unset = every cosmology saves at tau0 - chi_j on the shared chi grid) = 'REF[:SMIN:SMAX]':
# the chi file is a grid in units of the reference last-scattering distance REF [Mpc], and cosmology c saves its
# sources at tau = tau0_c - s_c chi_j with s_c = (tau0_c - tau_*c) / REF, so its recombination sits at the same grid
# point for every c. The projection keeps one set of Bessel kernels because they depend on k chi only: the fine-k grid
# is stretched the other way, its physical wave numbers being k_i / s_c (the interpolation matrix from the ODE nodes,
# P(k) and the lensing weight are per cosmology; the chi weights are s_c times the shared ones). SMIN, SMAX (default
# 0.95, 1.05) bound s_c: the shared fine-k grid is cut to [k_min SMAX, k_max SMIN] so that k_i / s_c stays inside the
# ODE nodes, and every call checks the batch's s_c. Requires E2E_KNODES=panels149 or cheb160 and no E2E_LOS_KRANGE;
# the late taper's K0 is then in the stretched variable.
_cs = _os.environ.get("E2E_CHI_STRETCH") or None
CHI_STAR_REF = None if _cs is None else float(_cs.split(":")[0])
STRETCH_MIN = 0.95 if (_cs is None or len(_cs.split(":")) < 3) else float(_cs.split(":")[1])
STRETCH_MAX = 1.05 if (_cs is None or len(_cs.split(":")) < 3) else float(_cs.split(":")[2])
LATE_PP = _os.environ.get("E2E_LOS_LATE_PP", "0") == "1"
LATE_MARGIN = float(_os.environ.get("E2E_LOS_LATE_MARGIN") or 400.0)
assert LATE_K0 is not None or not LATE_PP, "E2E_LOS_LATE_PP needs E2E_LOS_LATE_TAPER"
# E2E_LOS_LATE_CUT_TE=1: with E2E_LOS_GROUPS, E2E_LOS_LATE_TAPER and E2E_LOS_LATE_PP=0, the late columns (the chi cut
# above) are cut from the T and E kernels only, for the fine-k chunks above K1; the lensing-potential projection of
# those chunks keeps every column (los_gemm.los_kernel_groups phi_full), so C_L^pp from the Bessel line of sight
# (L < 40) is not tapered.
LATE_CUT_TE = _os.environ.get("E2E_LOS_LATE_CUT_TE", "0") == "1"
assert not LATE_CUT_TE or (LATE_K0 is not None and not LATE_PP and int(_os.environ.get("E2E_LOS_GROUPS") or 0)), \
    "E2E_LOS_LATE_CUT_TE needs E2E_LOS_LATE_TAPER and E2E_LOS_GROUPS, and E2E_LOS_LATE_PP=0"
# Default multipole knot set: 'seg_6_12_20' (152 knots, C2 spline). 'mid' (414 knots) is compute_cls's default knot
# set; E2E_ELL_SAMPLING=mid selects it.
ELL_SAMPLING = _os.environ.get("E2E_ELL_SAMPLING") or "seg_6_12_20"
# The knot set can also be given by name per call, statics(..., ell_sampling=NAME); None = ELL_SAMPLING above. NAME is
# any grids.build_ells_compute scheme ('mid': 414 knots at ell_max 2500; 'mid2') or 'seg_A_B_C': knot spacing A below
# l = 100, B from 100 to 500, C from 500 to 2500, plus 2500 ('seg_2_4_8' has 400 knots at ell_max 2500, not the 414 of 'mid'). Above 2500 (only when ell_max > 2500,
# the lensing headroom of E2E_LENSED=1) a seg set takes the knots of 'mid' (spacing 8, ending at ell_max). statics
# records the name it used as st["ell_sampling"].
# Optional low-l head: seg_A_B_C_hHsS = every l below H and spacing S on [H, 100) (gravitax.grids.seg_knots).
# Optional top spacing _uU: above SEG_TOP (only when ell_max > SEG_TOP) the knots are every U multipoles and ell_max,
# in place of the spacing of 8 of 'mid'. Those multipoles only feed the lensing sums, where the smooth damping tail of
# the spectrum is convolved with a kernel; the knots below SEG_TOP are unchanged.
_SEG_KNOTS = __import__("re").compile(r"seg_(\d+)_(\d+)_(\d+)(?:_h(\d+)s(\d+))?(?:_u(\d+))?")
SEG_TOP = 2500


def ell_knots(ell_max, name=None):
    """Line-of-sight multipole knots on [2, ell_max] for the knot-set NAME (see above); None = ELL_SAMPLING."""
    name = ELL_SAMPLING if name is None else name
    m = _SEG_KNOTS.fullmatch(name)
    if m is None:
        return np.asarray(build_ells_compute(ell_max, name))
    a, b, c = (int(x) for x in m.groups()[:3])
    head, s_head = (None, None) if m.group(4) is None else (int(m.group(4)), int(m.group(5)))
    u_top = None if m.group(6) is None else int(m.group(6))
    assert min(a, b, c) >= 1 and (head is None or (2 < head <= 100 and s_head >= 1)) and (u_top is None or u_top >= 1), name
    from gravitax.grids import seg_knots
    e = seg_knots(ell_max, a, b, c, head=head, s_head=s_head, top=SEG_TOP)
    if ell_max > SEG_TOP:
        if u_top is None:
            hi = np.asarray(build_ells_compute(ell_max, "mid"))
            hi = hi[hi > SEG_TOP]
        else:   # every u_top multipoles above SEG_TOP, ending exactly at ell_max
            hi = np.unique(np.concatenate([np.arange(SEG_TOP + u_top, int(ell_max), u_top), [int(ell_max)]]))
        e = np.concatenate([e, hi])
    return e.astype(np.int64)


LENS_CHUNK = int(_os.environ.get("E2E_LENS_CHUNK", "16"))
assert PP_LIMBER or not LENSED, "E2E_LENSED=1 needs E2E_PP_LIMBER=1"
assert PP_LIMBER or not PP_WEYL, "E2E_PP_WEYL=pk needs E2E_PP_LIMBER=1"
#   E2E_KNODES=panels149             the perturbation k-nodes: 'cheb160' (default, 160 global Chebyshev nodes) or
#                                    'panels149' (149 composite Chebyshev nodes, assembly.CHEB_PANELS_DEFAULT, k
#                                    interpolation 'cheb_panels', with the panel tolerance table on that grid)
E2E_KNODES = _os.environ.get("E2E_KNODES", "cheb160")
assert E2E_KNODES in ("cheb160", "panels149"), E2E_KNODES
E2E_PRE_DEVICE = _os.environ.get("E2E_PRE_DEVICE", "gpu")
E2E_KERNEL_DEVICE = _os.environ.get("E2E_KERNEL_DEVICE", "gpu")
assert E2E_PRE_DEVICE in ("gpu", "cpu") and E2E_KERNEL_DEVICE in ("gpu", "cpu"), (E2E_PRE_DEVICE, E2E_KERNEL_DEVICE)
assert E2E_REC in ("segscan", "gpu"), E2E_REC
REC_RTOL, REC_ATOL = float(_os.environ.get("E2E_REC_RTOL", "1e-8")), float(_os.environ.get("E2E_REC_ATOL", "1e-10"))
#   E2E_REC_FUSE_START=1 (unset = the default build): the recombination kernel is built with gradsolve's fuse_start
#   (f, J and df/dt at the step start from one primal evaluation). Reaches every recombination build below.
REC_FUSE_KW = {"fuse_start": True} if _os.environ.get("E2E_REC_FUSE_START") == "1" else {}
#   E2E_SPLINES=fast           spline tables without sequential tridiagonal solves where exact: the uniform ln-tau
#                              tables by Toeplitz convolution (spline._UNIFORM_S = 'toeplitz'), and the splines that
#                              share knots from one solve (thermodynamics / perturbations ._SHARED_KNOT_SPLINES).
#                              The default uses sequential tridiagonal solves.
E2E_SPLINES = _os.environ.get("E2E_SPLINES", "lapack")
assert E2E_SPLINES in ("lapack", "fast"), E2E_SPLINES
if E2E_SPLINES == "fast":
    from gravitax import spline as _SPL, thermodynamics as _TH
    _SPL._UNIFORM_S = "toeplitz"; _TH._SHARED_KNOT_SPLINES = True; P._SHARED_KNOT_SPLINES = True
#   E2E_TRIDIAG=pcr            the tridiagonal solves of the spline tables (spline._TRIDIAG) by parallel cyclic
#                              reduction in array operations instead of jax.lax.linalg.tridiagonal_solve (default
#                              'lax').
E2E_TRIDIAG = _os.environ.get("E2E_TRIDIAG", "lax")
assert E2E_TRIDIAG in ("lax", "pcr"), E2E_TRIDIAG
if E2E_TRIDIAG == "pcr":
    from gravitax import spline as _SPL2
    _SPL2._TRIDIAG = "pcr"
#   E2E_REC_SOLVE=cramer       the 3x3 solve inside each segmented-scan Rodas5 step as a cofactor inverse
#                              (thermodynamics._SEGSCAN_SOLVE); default 'lu'.
E2E_REC_SOLVE = _os.environ.get("E2E_REC_SOLVE", "lu")
assert E2E_REC_SOLVE in ("lu", "cramer"), E2E_REC_SOLVE
if E2E_REC_SOLVE == "cramer":
    from gravitax import thermodynamics as _TH
    _TH._SEGSCAN_SOLVE = "cramer"
#   E2E_REION=fused            the reionization and x_e step of the pre stage without while loops: the z_re root by
#                              a vectorised bracket on 64 points plus 4 Newton steps (thermodynamics._REION_ROOT =
#                              'grid_newton') and every search of the step loop-free with the same indices
#                              (thermodynamics._REION_LOOPFREE). Unset = bisection.
E2E_REION = _os.environ.get("E2E_REION", "")
assert E2E_REION in ("", "fused"), E2E_REION
if E2E_REION == "fused":
    from gravitax import thermodynamics as _TH
    _TH._REION_ROOT = "grid_newton"; _TH._REION_LOOPFREE = True
LABEL = LABEL + "; " + ", ".join(f"{k}={_os.environ[k]}" for k in ("E2E_ATOL_WEIGHT", "E2E_CHUNK", "E2E_KFINE_FILE", "E2E_REC",
                                                                 "E2E_PRE_DEVICE", "E2E_KERNEL_DEVICE", "E2E_PP_LIMBER", "E2E_PP_LIMBER_L", "E2E_PP_LIMBER_SPLINE", "E2E_KNODES", "E2E_SPLINES", "E2E_TRIDIAG", "E2E_REC_SOLVE", "E2E_REION", "E2E_CALL_PIPELINE", "E2E_CALL_PIPELINE_BMIN", "E2E_CALL_PIPELINE_FIRST", "E2E_REC_DEVICE", "E2E_PRE_PIPELINE", "E2E_PRE_PIPELINE_BMIN", "E2E_PRE_BG_DEVICE", "E2E_GLUE_FUSE", "E2E_POST_SPLIT", "E2E_KERNEL_LAYOUT", "E2E_KERNEL_WARP_FIELD", "E2E_KERNEL_PRECISION",
                                                                 "E2E_LENSED", "E2E_LENS_CHUNK", "E2E_LENS_HEADROOM",
                                                                 "E2E_ELL_SAMPLING", "E2E_LENS_NTHETA", "E2E_KFINE_RULE", "E2E_LENS_BETA_MAX", "E2E_LENS_TAPER", "E2E_LENS_TAPER_KIND", "E2E_LOS_LATE_TAPER", "E2E_LOS_LATE_PP", "E2E_LOS_LATE_CUT_TE", "E2E_CHI_STRETCH", "E2E_LOS_LATE_FOLD")
                                 if _os.environ.get(k))
# Post-stage options: fine-k chunk of the shared-chi projection and the float32 projection
# (los_gemm.los_transfer_chi_nodes). Defaults: chunk 250, float64.
LOS_K_CHUNK = int(_os.environ.get("E2E_LOS_K_CHUNK", "250"))
LOS_PROJ = _os.environ.get("E2E_LOS_PROJ", "f64")                 # 'f64' (default) | 'f32'
LOS_PREC = _os.environ.get("E2E_LOS_PREC") or None                # None | 'highest' | 'tf32x3' | 'bf16x3' (with f32)
assert LOS_PROJ in ("f64", "f32"), LOS_PROJ
LOS_KW = dict(los_k_chunk=LOS_K_CHUNK, los_proj_dtype=(jnp.float32 if LOS_PROJ == "f32" else None),
              los_proj_precision=(LOS_PREC if LOS_PROJ == "f32" else None))
LOS_TABLES = _os.environ.get("E2E_LOS_TABLES", "0") == "1"      # precomputed kernels, hoisted with the statics
# Post-stage options (unset = default post):
#   E2E_LOS_CL=1        the k integrals of the C_l summed chunk by chunk inside the line of sight (assembly los_cl_wk =
#                       los_gemm.k_simpson_weights(ln k_fine); los_gemm.los_cl_chi_nodes): the (n_l, n_kf) transfer
#                       functions are not formed
#   E2E_DROP_BESSEL=1   with E2E_LOS_TABLES=1: the Bessel tables are released after the kernel tables are built
#   E2E_LOS_GROUPS=G    with E2E_LOS_CL=1 and E2E_LOS_TABLES=1: the hoisted kernels cut to their non-negligible blocks
#                       (los_gemm.los_kernel_groups: per fine-k chunk, G contiguous multipole groups, each on the chi
#                       columns where a kernel exceeds E2E_LOS_GROUPS_EPS (default 1e-12) of its row maximum); the
#                       dense tables are released
LOS_CL = _os.environ.get("E2E_LOS_CL", "0") == "1"
DROP_BESSEL = _os.environ.get("E2E_DROP_BESSEL", "0") == "1"
LOS_GROUPS = int(_os.environ.get("E2E_LOS_GROUPS") or 0)
LOS_GROUPS_EPS = float(_os.environ.get("E2E_LOS_GROUPS_EPS") or 1e-12)
#   E2E_LOS_KRANGE=1    with E2E_LOS_GROUPS: each fine-k chunk's k interpolation contracts only over the ODE nodes
#                       whose interpolation weights are nonzero for that chunk
LOS_KRANGE = _os.environ.get("E2E_LOS_KRANGE", "0") == "1"
#   E2E_LOS_KSPLIT=1    with E2E_LOS_CL=1: each chunk's k interpolation as five products, one per source (los_gemm
#                       _K_SPLIT)
LOS_KSPLIT = _os.environ.get("E2E_LOS_KSPLIT", "0") == "1"
assert not LOS_KSPLIT or LOS_CL, "E2E_LOS_KSPLIT needs E2E_LOS_CL=1"
#   E2E_LOS_LATE_FOLD=1 with E2E_LOS_LATE_TAPER, E2E_LOS_TABLES=1 (dense, no E2E_LOS_GROUPS) and E2E_LOS_KSPLIT=1: the
#                       taper is folded into the k interpolation of the chunks it covers fully (los_gemm._LATE_FOLD,
#                       late_fold_kinds); the chunk kinds come from the fixed fine-k grid at statics time.
LOS_LATE_FOLD = _os.environ.get("E2E_LOS_LATE_FOLD", "0") == "1"
if LOS_KSPLIT:
    from gravitax import los_gemm as _LG
    _LG._K_SPLIT = True
assert not LOS_KRANGE or LOS_GROUPS, "E2E_LOS_KRANGE needs E2E_LOS_GROUPS"
assert LOS_TABLES or not DROP_BESSEL, "E2E_DROP_BESSEL=1 needs E2E_LOS_TABLES=1"
assert not LOS_GROUPS or (LOS_CL and LOS_TABLES), "E2E_LOS_GROUPS needs E2E_LOS_CL=1 and E2E_LOS_TABLES=1"
POST_TAG = (f"post: k_chunk {LOS_K_CHUNK}, projection {LOS_PROJ}" + (f" precision {LOS_PREC}" if LOS_PROJ == "f32" else "")
            + (", kernel tables precomputed (hoisted)" if LOS_TABLES else "")
            + (", k integrals inside the line of sight (E2E_LOS_CL)" if LOS_CL else "")
            + (", Bessel tables released (E2E_DROP_BESSEL)" if DROP_BESSEL else "")
            + (f", kernel blocks in {LOS_GROUPS} multipole groups, eps {LOS_GROUPS_EPS:g} (E2E_LOS_GROUPS)" if LOS_GROUPS else "")
            + (", k interpolation over each chunk's nonzero nodes (E2E_LOS_KRANGE)" if LOS_KRANGE else "")
            + (", k interpolation per source (E2E_LOS_KSPLIT)" if LOS_KSPLIT else "")
            + (", late taper folded into the k interpolation (E2E_LOS_LATE_FOLD)" if LOS_LATE_FOLD else ""))
LABEL = LABEL + "; " + POST_TAG
# E2E_KFINE_FILE = a fine-k grid fixed for the run; unset = the default grid. E2E_RESIDUAL = the kernel's
# residual_check ("componentwise" | "normwise" | "normwise_cheap"); unset = the engine's own default.
KF_FILE = _os.environ.get("E2E_KFINE_FILE") or None
RESIDUAL = _os.environ.get("E2E_RESIDUAL") or None
# E2E_KFINE_RULE (unset = the fine-k grid and Simpson rule of E2E_KFINE_FILE or the default grid): an alias-free fine-k
# quadrature generated at statics() time: 'trapu:STEP[:K_TURN[:K_MAX]]' = nodes uniform in u = k + K_TURN ln k (K_TURN
# 0.01 /Mpc) with spacing STEP in u, and the trapezoid rule in u (weights in ln k: gravitax.grids.kfine_trapezoid).
# STEP is a number in 1/Mpc, or 'nyqF': F x pi / (the largest distance of the chi grid), or 'nN': exactly N nodes (a
# multiple of E2E_LOS_K_CHUNK pads nothing). Theta_l(k)^2 oscillates in k up to the frequency 2 (chi + r_s + width); a
# trapezoid sum with 2 pi / STEP beyond it cancels that oscillation (Poisson summation). Exclusive with
# E2E_KFINE_FILE. With E2E_LOS_CL=1 the weights replace the Simpson weights of the in-line k sum; without it they go
# to assembly's k_fine_weights.
KFINE_RULE = _os.environ.get("E2E_KFINE_RULE") or None
assert not (KFINE_RULE and KF_FILE), "E2E_KFINE_RULE and E2E_KFINE_FILE are exclusive"
# Kernel options (unset = block 128, no live mask). E2E_KERNEL_BLOCK: threads per block of h.run, "32" at every B, or
# "32:128,128" = 32 while B <= 128, else 128. E2E_KERNEL_LIVE=1: the kernel is built with live=True and receives the
# pre stage's live mask (tau0 - chi >= 1), so dead saves are exact zeros and are not computed.
KBLOCK_RULE = _os.environ.get("E2E_KERNEL_BLOCK") or "128"
KLIVE = _os.environ.get("E2E_KERNEL_LIVE", "0") == "1"
# E2E_LU_RECIPROCAL_FWD: '1' adds lu_reciprocal=True, 'exact' lu_reciprocal='exact', to the two massless builds
# that return sources: the C_l build of make_kernel and the E2E_REC=gpu recombination build
# (_make_pre_rec). Unset = the option is not passed. Not applied to the massive build (E2E_MNU > 0).
LU_RECIP_FWD = _os.environ.get("E2E_LU_RECIPROCAL_FWD") or ""
#   E2E_REC_DEVICE=cpu               with E2E_REC=gpu and the pre stage on the accelerator (massless build), the
#                                    recombination kernel alone runs on the host: background + rec_params on the CPU,
#                                    gradsolve's CPU build (GRADSOLVE_CPU_THREADS threads when set), its saves moved to
#                                    the accelerator, then rec_post + pre_one there.
REC_DEVICE = _os.environ.get("E2E_REC_DEVICE") or None
assert REC_DEVICE in (None, "cpu"), REC_DEVICE
#   E2E_GLUE_FUSE=1                  the glue between the pre, kernel and post stages of the forward C_l call in few
#                                    jits. (1) make_kernel's run: the input arrays (constants tiled once per B),
#                                    gradsolve's prepare_device and the launch's un-permutation in one jit; with
#                                    E2E_KERNEL_PRECISION=float32 it returns S in float32 and the post casts it. (2)
#                                    make_post: the float32 -> float64 cast and the late taper's scale-factor slice move
#                                    into the line-of-sight jit, and the eight output cuts into one jit. (3) the
#                                    host-recombination pre: the transfers and the pre_dev call are issued before the
#                                    recombination status is read. Not with E2E_PP_WEYL / E2E_PP_NONLIN.
GLUE_FUSE = _os.environ.get("E2E_GLUE_FUSE") == "1"
POST_FINITE = _os.environ.get("E2E_POST_FINITE", "1") != "0"
#   E2E_PRE_PIPELINE=n (needs E2E_REC_DEVICE=cpu): the batch in n chunks, chunk i + 1's host step (recombination
#                                    kernel) in a worker thread while the main thread transfers and runs the accelerator
#                                    step of chunk i.
#   E2E_PRE_BG_DEVICE=gpu (needs E2E_REC_DEVICE=cpu): background + rec_params + rec_y0 on the accelerator; only rp and
#                                    y0 (B x 12 doubles) go to the host kernel and the saves come back; the
#                                    accelerator's rp feeds rec_post.
PRE_PIPELINE = int(_os.environ.get("E2E_PRE_PIPELINE") or 0)
PRE_BG_DEVICE = _os.environ.get("E2E_PRE_BG_DEVICE") or None
assert PRE_PIPELINE >= 0 and PRE_BG_DEVICE in (None, "gpu"), (PRE_PIPELINE, PRE_BG_DEVICE)
assert not (PRE_PIPELINE or PRE_BG_DEVICE) or REC_DEVICE == "cpu", "E2E_PRE_PIPELINE / E2E_PRE_BG_DEVICE need E2E_REC_DEVICE=cpu"
#   E2E_PRE_PIPELINE_BMIN=N (default 0 = every batch): E2E_PRE_PIPELINE / E2E_PRE_BG_DEVICE act only for batches of at
#                                    least N cosmologies.
PRE_PIPELINE_BMIN = int(_os.environ.get("E2E_PRE_PIPELINE_BMIN") or 0)
assert PRE_PIPELINE_BMIN >= 0, PRE_PIPELINE_BMIN
#   E2E_CALL_PIPELINE=n (needs E2E_REC_DEVICE=cpu): the forward call for batches of at least E2E_CALL_PIPELINE_BMIN
#                                    (default 128) cosmologies in n chunks: a worker thread runs chunk i + 1's host
#                                    recombination step while the main thread dispatches chunk i's pre, kernel and post
#                                    (call_pipelined below). E2E_CALL_PIPELINE_FIRST=c (default 0 = n equal chunks) makes
#                                    the first chunk c cosmologies and splits the rest in n - 1.
CALL_PIPELINE = int(_os.environ.get("E2E_CALL_PIPELINE") or 0)
CALL_PIPELINE_BMIN = int(_os.environ.get("E2E_CALL_PIPELINE_BMIN") or 128)
CALL_PIPELINE_FIRST = int(_os.environ.get("E2E_CALL_PIPELINE_FIRST") or 0)
assert CALL_PIPELINE >= 0 and CALL_PIPELINE_BMIN >= 1 and CALL_PIPELINE_FIRST >= 0, (CALL_PIPELINE, CALL_PIPELINE_BMIN, CALL_PIPELINE_FIRST)
assert not CALL_PIPELINE or REC_DEVICE == "cpu", "E2E_CALL_PIPELINE needs E2E_REC_DEVICE=cpu (the host recombination step it overlaps)"
#   E2E_SAFEGUARD_STATS=1: the massless C_l build with the engine's BUILD option safeguard_stats=True. E2E_RESIDUAL (any
#                                    string, e.g. "off", "componentwise", "normwise_cheap") goes to C.build unchanged.
SAFEGUARD_STATS = _os.environ.get("E2E_SAFEGUARD_STATS") == "1"
#   E2E_KERNEL_LAYOUT=warp: the massless C_l kernel built with gradsolve's warp layout: C.build(layout='warp',
#                                    warp_field=E2E_KERNEL_WARP_FIELD (default 'matvec')), launched with block
#                                    E2E_KERNEL_LAYOUT_BLOCK (default 32).
KLAYOUT = _os.environ.get("E2E_KERNEL_LAYOUT") or None
assert KLAYOUT in (None, "warp"), KLAYOUT
KLAYOUT_KW = {} if KLAYOUT is None else dict(layout=KLAYOUT, warp_field=_os.environ.get("E2E_KERNEL_WARP_FIELD") or "matvec")
KLAYOUT_BLOCK = int(_os.environ.get("E2E_KERNEL_LAYOUT_BLOCK") or 32)
#   E2E_KERNEL_PRECISION=float32: the massless C_l kernel built with precision='float32'; its saved sources are cast
#                                    to float64 before the line of sight. With E2E_KERNEL_LAYOUT=warp it needs
#                                    E2E_KERNEL_WARP_FIELD=code.
KPREC = _os.environ.get("E2E_KERNEL_PRECISION") or None
assert KPREC in (None, "float32"), KPREC
assert not (KPREC and KLAYOUT) or KLAYOUT_KW.get("warp_field") == "code", "float32 with the warp layout needs E2E_KERNEL_WARP_FIELD=code"
if KPREC:
    KLAYOUT_KW = dict(KLAYOUT_KW, precision=KPREC)
assert LU_RECIP_FWD in ("", "1", "exact"), LU_RECIP_FWD


def kernel_block(B):
    """h.run's threads per block at batch size B under E2E_KERNEL_BLOCK."""
    parts = KBLOCK_RULE.split(",")
    for p in parts[:-1]:
        blk, bmax = (int(x) for x in p.split(":"))
        if B <= bmax:
            return blk
    return int(parts[-1])


kernel_block(1)   # a malformed E2E_KERNEL_BLOCK fails at import
if KF_FILE:   # say which fine-k grid this run uses
    LABEL = LABEL.replace("batched C_l route",
                          "batched C_l route, fixed fine-k envelope")
if KF_FILE or RESIDUAL:
    LABEL = LABEL + f"; fine k {'from ' + KF_FILE if KF_FILE else 'reference row 0'}; residual_check {RESIDUAL or 'engine default'}"
SAVE_DL = _os.environ.get("E2E_SAVE_DL", "0") == "1"
# E2E_POOL_FILE = an npz of cosmology rows with T_cmb, Y_He, N_eff per cosmology;
# E2E_NO_REION=1 sets params['reionization'] = False.
POOL_FILE = _os.environ.get("E2E_POOL_FILE") or None
POOL_EXTRA = ("T_cmb", "Y_He", "N_eff")
from gravitax.data import reference_preset_file as _preset_file  # noqa: E402
CHI_FILE = str(_preset_file("chi_box.npy"))   # E2E_CHI_FILE replaces it
# E2E_MNU = the massive species' mass [eV] (one species, N_eff 3.044 in total): BASE mnu, the massive pre stage (tab_mnu
# with ln rho_nu and ln p_nu, p rows of 8 with amnu, 121-variable ICs, 6-column save-time table) and gradsolve's
# 121-variable kernel (KS.rhs_flat_mnu / KS.sources_flat_mnu; extra C.build options E2E_MNU_BUILD as JSON).
# E2E_CHI_FILE / E2E_TOLS_FILE replace the chi grid and the kernel tolerances.
MNU = float(_os.environ.get("E2E_MNU") or 0.0)
MNU_BUILD = json.loads(_os.environ.get("E2E_MNU_BUILD") or "{}")
CHI_FILE = _os.environ.get("E2E_CHI_FILE") or CHI_FILE
# E2E_NU_LMAX = the massless-neutrino tower's lmax in the massless kernel problem (kernel_spec.make_flat_cl; photons
# and polarisation stay at 12, y[0:28] and the psi-guard indices keep their meaning). Unset = 12.
NU_LMAX = int(_os.environ.get("E2E_NU_LMAX") or KS.LMAX)
# E2E_PHOTON_LMAX: photons and polarisation at that lmax; the psi guard's nu-quadrupole index follows (ix_r + 2; 30 at
# the default). Unset = 12.
PHOTON_LMAX = int(_os.environ.get("E2E_PHOTON_LMAX") or KS.LMAX)
assert (NU_LMAX == KS.LMAX and PHOTON_LMAX == KS.LMAX) or MNU == 0, "This configuration is not available in this release."
_HIER_C, NVAR_C, RHS_C, SRC_C, ICS_C = KS.make_flat_cl(NU_LMAX, PHOTON_LMAX)
PSI_GUARD_C = (0.001, 6, int(_HIER_C['ix_r']) + 2)

# The kernel's LU safety residual check is always passed to gradsolve's build explicitly: 'normwise_cheap' (last stage)
# for the 41-variable massless C_l right-hand side (kernel_spec.rhs_flat, D 41, P 7, L TAB_LEN) with the gravitax
# controller, norm y[0..5], psi guard (0.001, 6, 30), no psi_until, and no atol weight or the atol weight 100 or 1000
# on Theta_0 and Theta_1; 'componentwise' (every stage) otherwise.
LANE_41_ATOL_WEIGHTS = (None, (1.0, 1.0, 1.0, 1.0, 100.0, 100.0), (1.0, 1.0, 1.0, 1.0, 1000.0, 1000.0))


def _norm_atol_weight(atol_weight, norm_idx):
    """gradsolve's normalisation of atol_weight (one float per norm state, in norm_idx order; a dict {state: w} gives
    the unlisted norm states 1.0), or None."""
    if atol_weight is None:
        return None
    idx = [int(i) for i in norm_idx]
    if isinstance(atol_weight, dict):
        w = {int(k): float(v) for k, v in atol_weight.items()}
        return tuple(w.get(i, 1.0) for i in idx)
    return tuple(float(x) for x in np.asarray(atol_weight, dtype=np.float64).reshape(-1))


def registry_residual_check(rhs, nvar, controller, norm_idx, psi_guard, psi_until=None, atol_weight=None, ctrl=None):
    """The residual check for this C_l build: 'normwise_cheap' for the 41-variable
    massless build (block above), 'componentwise' otherwise."""
    lane = (rhs is KS.rhs_flat and int(nvar) == 41 and controller == "gravitax"
            and tuple(int(i) for i in norm_idx) == tuple(range(6)) and psi_guard is not None
            and tuple(float(x) for x in psi_guard) == (0.001, 6.0, 30.0) and psi_until is None and ctrl is None
            and _norm_atol_weight(atol_weight, norm_idx) in LANE_41_ATOL_WEIGHTS)
    return "normwise_cheap" if lane else "componentwise"
if NU_LMAX != KS.LMAX or PHOTON_LMAX != KS.LMAX:
    LABEL = LABEL + f"; massless nu lmax {NU_LMAX}, photon lmax {PHOTON_LMAX} (NVAR {NVAR_C})"
NVAR_K, NP_K, TAB_LEN_K, NSRC_K = ((KS.NVAR_MNU, 8, KS.TAB_MNU_LEN, KS.SRC_ROW_MNU) if MNU > 0 else (NVAR_C, 7, KS.TAB_LEN, 4))
# E2E_DEAD_SCALE = the scale [Mpc] of chi_save_times' map of dead save points (tau0 - chi < 1) to strictly increasing
# early times (default 300; it keeps them above every mode's start time for dead spans up to 690 Mpc).
DEAD_SCALE = float(_os.environ.get("E2E_DEAD_SCALE") or 300.0)
if _os.environ.get("E2E_DEAD_SCALE"):
    LABEL = LABEL + f"; dead-point scale {DEAD_SCALE:g} Mpc"
# Step-count options of the massless kernel build. With E2E_STEP_LANE unset, make_kernel(route='forward') builds with
# psi_until = 1000 Mpc and make_kernel(route='plain') builds without step options.
# E2E_STEP_LANE = a named step option set of gravitax/step_lane.py overrides the route ('base' = no step options; 'rsa' =
# radiation-streaming approximation). The build gets step_lane.kernel_options (psi_until; rsa = the RSA functions and
# norm) and, with the RSA, prepare_device the per-mode switch times (t_switch, tiled like t0; +inf = no switch) and
# 6-column save rows. E2E_MESH_FILE = a per-mode mesh, npz with k (N_K,) = the k-nodes, mesh (N_K, M) = each mode's
# step times from t0 to t_end padded with t_end, n_nodes (N_K,); passed to prepare_device as mesh= / mesh_n= (tiled
# over the batch). Massless build only.
from gravitax import step_lane as _SL  # noqa: E402
STEP_LANE_NAME, STEP_LANE = _SL.lane_from_env("E2E_STEP_LANE")
MESH_FILE = _os.environ.get("E2E_MESH_FILE") or None
assert (STEP_LANE is None and MESH_FILE is None) or MNU == 0, "This configuration is not available in this release."
if STEP_LANE is not None:
    LABEL = LABEL + f"; step lane {STEP_LANE_NAME} {STEP_LANE.describe()}"
if MESH_FILE:
    LABEL = LABEL + f"; frozen mesh {MESH_FILE}"
# With the RSA on, the save table carries 6 columns (gravitax/rsa.py SRC_ROW6); otherwise 4.
SRC6 = STEP_LANE is not None and STEP_LANE.rsa
if SRC6:
    from gravitax import rsa as _RSA  # noqa: E402
    NSRC_K = _RSA.SRC_ROW6
SAMPLED = ("omega_b_h2", "omega_c_h2", "h", "n_s", "A_s", "tau_reion")
REFERENCE_SET_N, REFERENCE_SET_SHA = 1860, "8006095ca7be1c0fa0ebb3a9c9129be19f2fe552d6707a7326e7661045dc1055"
ELL_MAX, BESSEL_DX = 2500, 0.01   # output range l = 2..ELL_MAX; E2E_LENSED computes LENS_HEADROOM more multipoles
if E2E_KNODES == "panels149":
    from gravitax.assembly import _cheb_panel_nodes, CHEB_PANELS_DEFAULT
    assert CHEB_PANELS_DEFAULT == ((1e-5, 1e-4, 7e-4, 8e-3, 0.5), (8, 16, 40, 88)), CHEB_PANELS_DEFAULT
    K_NODES, K_INTERP = jnp.asarray(_cheb_panel_nodes()), "cheb_panels"
    TOLS_FILE = str(_preset_file("tols_panels149.npz"))
else:
    K_NODES, K_INTERP = jnp.asarray(_cheb_k_nodes(160)), "cheb"
    TOLS_FILE = None   # other node sets need E2E_TOLS_FILE
TOLS_FILE = _os.environ.get("E2E_TOLS_FILE") or TOLS_FILE
N_K = int(K_NODES.shape[0])
T0 = jnp.maximum(jnp.minimum(0.001 / K_NODES, 0.1), 1e-5)
BASE = _normalize_theta(planck18_fiducial()); BASE["ell_max"] = ELL_MAX; BASE["mnu"] = MNU   # 0.0 unless E2E_MNU
if MNU > 0:
    assert BASE.get("N_eff", 3.044) == 3.044 and BASE.get("num_massive_nu", 1) == 1, (BASE.get("N_eff"), BASE.get("num_massive_nu"))
    LABEL = LABEL + f"; massive build mnu={MNU} (121 variables), build {MNU_BUILD}, chi {CHI_FILE}, tols {TOLS_FILE}"
if __import__("os").environ.get("E2E_NO_REION") == "1":
    BASE["reionization"] = False
if PP_WEYL:   # E2E_PP_WEYL=pk: the high-k Weyl modes (see the knob above)
    from gravitax.assembly import _cheb_panel_nodes as _cpn
    assert MNU == 0, "This configuration is not available in this release."
    # the node values of the P(k) problem (kernel_spec.pk_k_nodes: panels 0.4-5-100, the last 29 nodes; 0.4-5: 20)
    _kp = KS.pk_k_nodes(); _nw = int(_cpn(PP_WEYL_SPEC).shape[0])
    WEYL_K = jnp.asarray(_kp[-_nw:] if PP_WEYL_KMAX > 5.0 else _kp[-29:-9]); N_W = int(WEYL_K.shape[0])
    assert np.allclose(np.asarray(WEYL_K), _cpn(PP_WEYL_SPEC), rtol=1e-13, atol=0)
    assert 0.4 <= PP_WEYL_KSW <= float(K_NODES[-1]) * (1 + 1e-12) and PP_WEYL_KSW < PP_WEYL_KMAX <= PP_WEYL_SPEC[0][-1], \
        (PP_WEYL_KSW, PP_WEYL_KMAX, PP_WEYL_SPEC)
    WEYL_RTOL, WEYL_ATOL = (jnp.asarray(x) for x in KS.pk_tolerances(
        np.asarray(WEYL_K), float(_os.environ["E2E_PP_WEYL_TOL"]) if _os.environ.get("E2E_PP_WEYL_TOL") else None))
    PP_WEYL_LBATCH = int(_os.environ.get("E2E_PP_WEYL_LBATCH") or 0) or None
    LABEL = LABEL + (f"; E2E_PP_WEYL=pk (Limber Weyl from the P(k) problem above k_sw {PP_WEYL_KSW:g} to k_max "
                     f"{PP_WEYL_KMAX:g}, {N_W} nodes, tolerance factor {_os.environ.get('E2E_PP_WEYL_TOL') or 'default'})")
#   E2E_PP_NONLIN=hmcode2020 | hmcode2016 (needs E2E_PP_WEYL=pk): nonlinear lensing potential. The Weyl launch covers
#                                    all the P(k) nodes (kernel_spec.pk_k_nodes, 1e-4 .. 100 /Mpc) at the C_l saves; post
#                                    builds P_lin on the HMcode grid at z 0 .. E2E_PP_NONLIN_ZMAX (default 10, dz 0.25),
#                                    R = P_nl / P_lin from the HMcode module (E2E_HMCODE2020_FILE / E2E_HMCODE2016_FILE),
#                                    tapered to 1 over [ZMAX - 1, ZMAX]; sqrt(R) multiplies the Weyl source (channel 4) of
#                                    the C_l rows and poisson_weyl(..., ratio_nl=R) gives the high-k rows. log10 T_AGN:
#                                    theta key 'logT_AGN' when passed (traced), else E2E_PP_NONLIN_LOGT (default 7.8).
#                                    E2E_PP_NONLIN_ZGRID=fine: R table at dz 0.05 to z 3.6, then 0.25 (99 nodes; default
#                                    'uniform', dz 0.25, 41 nodes). E2E_PP_NONLIN_ZBATCH: HMcode's z rows per lax.map
#                                    batch (default all).
PP_NONLIN = None
if _os.environ.get("E2E_PP_NONLIN") in ("hmcode2020", "hmcode2016"):
    from gravitax import nonlinear_lensing as _NLM
    PP_NONLIN = _NLM.nonlin_mode()                     # raises unless E2E_PP_WEYL=pk
    assert PP_WEYL and PP_WEYL_KMAX > 5.0, "E2E_PP_NONLIN needs E2E_PP_WEYL=pk with the 5-100 panel (k_max > 5)"
    NL_K = jnp.asarray(KS.pk_k_nodes()); N_NL = int(NL_K.shape[0])
    assert np.array_equal(np.asarray(NL_K[-N_W:]), np.asarray(WEYL_K)), "the Weyl nodes must be the top of the P(k) nodes"
    NL_RTOL, NL_ATOL = (jnp.asarray(x) for x in KS.pk_tolerances(
        np.asarray(NL_K), float(_os.environ["E2E_PP_WEYL_TOL"]) if _os.environ.get("E2E_PP_WEYL_TOL") else None))
    NL_ZMAX = float(_os.environ.get("E2E_PP_NONLIN_ZMAX") or _NLM.Z_MAX_DEFAULT)
    NL_LOGT = float(_os.environ.get("E2E_PP_NONLIN_LOGT") or _NLM.LOGT_DEFAULT)
    NL_ZBATCH = int(_os.environ.get("E2E_PP_NONLIN_ZBATCH") or 0) or None
    NL_ZGRID = _os.environ.get("E2E_PP_NONLIN_ZGRID") or "uniform"   # 'fine': dz 0.05 to z 3.6 (99 nodes, nonlinear_lensing)
    assert NL_ZGRID in _NLM.Z_GRIDS, NL_ZGRID
    # E2E_PP_NONLIN_ZMAX moves the end of the taper; E2E_PP_NONLIN_TAPERW its width (default 1: window [ZMAX - 1, ZMAX]);
    # E2E_PP_NONLIN_DZHI the node step above z = 10 (default: dz, as below 10)
    NL_TAPERW = float(_os.environ.get("E2E_PP_NONLIN_TAPERW") or 1.0)
    NL_DZHI = float(_os.environ["E2E_PP_NONLIN_DZHI"]) if _os.environ.get("E2E_PP_NONLIN_DZHI") else None
    LABEL = LABEL + (f"; E2E_PP_NONLIN={PP_NONLIN} (R table z 0-{NL_ZMAX:g} {NL_ZGRID} grid"
                     + (f", taper width {NL_TAPERW:g}" if NL_TAPERW != 1.0 else "")
                     + (f", dz {NL_DZHI:g} above z 10" if NL_DZHI else "") + f", Weyl launch on all {N_NL} "
                     f"P(k) nodes, logT_AGN default {NL_LOGT:g})")


def weyl_inputs(pr, k=None):
    """E2E_PP_WEYL=pk: (y0 (B, N_W, NVAR_PK), p (B, N_W, 7), t0 (B, N_W)) of the high-k Weyl modes from a pre output: the C_l
    rows' densities (p[:, 0, 1:7] = grhog, grhornomass, grhoc, grhob, grhov, grho_mnu), the P(k) problem's adiabatic ICs and
    start rule (kernel_spec.pk_start_times: floored at each cosmology's first table knot, tab[:, 0] = ln tau).
    k: the modes (default WEYL_K; E2E_PP_NONLIN passes all the P(k) nodes, NL_K)."""
    WEYL_K_ = WEYL_K if k is None else k
    g = pr["p"][:, 0, 1:7]
    t0 = jnp.maximum(jnp.maximum(jnp.minimum(0.001 / WEYL_K_, 0.1), 1e-5)[None, :], jnp.exp(pr["tab"][:, :1]) * (1.0 + 1e-6))
    amnu, w0, wa = KS._BG_TAIL[0], KS._BG_TAIL[1], KS._BG_TAIL[2]   # massless LCDM: the rhs_flat_pk background tail

    def one(b, t):   # grho_rad = grhog + grhornomass + grho_mnu (perturbations.tabulate_perturbation_inputs)
        return KS._ics_batch_pk(WEYL_K_, t, b[1], b[3], b[2], b[0] + b[1] + b[5], amnu, b[5], w0, wa)
    y0 = jax.vmap(one)(g, t0)
    nb, nw = g.shape[0], WEYL_K_.shape[0]
    p = jnp.concatenate([jnp.broadcast_to(WEYL_K_[None, :, None], (nb, nw, 1)), jnp.broadcast_to(g[:, None, :], (nb, nw, 6))], 2)
    return y0, p, t0


def weyl_rows(Sw, pr):
    """E2E_PP_WEYL=pk: the rows appended to run's S, (B, N_W, NS, 5): channel 4 = Phi + Psi from delta_cb (Sw[..., 0]) by the
    Poisson equation (weyl_highk.poisson_weyl; a at the saves = pr['src'][..., 0], grho_m0 = grhoc + grhob), 0-3 zero."""
    from gravitax.weyl_highk import poisson_weyl
    gm = pr["p"][:, 0, 3] + pr["p"][:, 0, 4]
    w = jax.vmap(lambda d, a, g: poisson_weyl(d, WEYL_K, a, g))(Sw[..., 0], pr["src"][..., 0], gm)
    z = jnp.zeros_like(w)
    return jnp.stack([z, z, z, z, w], -1)


def nl_rows(Sw, pr):
    """E2E_PP_NONLIN: the rows appended to run's S for ALL the P(k) nodes NL_K, (B, N_NL, NS, 5): channel 0 = delta_cb
    (the P_lin input of the R table), channel 4 = the LINEAR Poisson Phi + Psi (as weyl_rows), 1-3 zero. post_one applies R."""
    from gravitax.weyl_highk import poisson_weyl
    gm = pr["p"][:, 0, 3] + pr["p"][:, 0, 4]
    d = Sw[..., 0]
    w = jax.vmap(lambda d_, a, g: poisson_weyl(d_, NL_K, a, g))(d, pr["src"][..., 0], gm)
    z = jnp.zeros_like(w)
    return jnp.stack([d, z, z, z, w], -1)


def reference_set_rows():
    """The reference cosmology rows."""
    from gravitax.gpu.cosmo_pool import sample_cosmologies, cosmologies_sha256
    rows = sample_cosmologies(REFERENCE_SET_N, seed=137, n_sigma=2.0)
    assert cosmologies_sha256(rows) == REFERENCE_SET_SHA, "the generated cosmology rows do not match the expected rows"
    return rows


def theta_arrays(rows):
    return {k: jnp.asarray([float(r[k]) for r in rows]) for k in SAMPLED}


def pre_one(th, chi, rd=None):
    p = dict(BASE); p.update(th)
    bg = compute_background(params=p)
    thermo = compute_thermodynamics(bg, p) if rd is None else compute_thermodynamics(bg, p, recomb_data=rd)
    g = P.tabulate_perturbation_inputs(bg, thermo, uniform_interp=True, n_uniform=KS.N_UNIFORM)
    sp = [g["sp_a"]._u, g["sp_opacity"]._u, g["sp_cs2"]._u]
    U = sp[0]._x; n = U.shape[0]
    tab = jnp.concatenate([jnp.stack([U[0], (U[-1] - U[0]) / (n - 1)])] + [x for s in sp for x in (s._y, s._S)])
    bgv = g["bg_vec"]
    s_c = None if CHI_STAR_REF is None else (bg["tau0"] - thermo["tau_star"]) / CHI_STAR_REF      # E2E_CHI_STRETCH
    t_save, live = chi_save_times(bg["tau0"], chi if s_c is None else chi * s_c, scale=DEAD_SCALE)
    if MNU > 0:   # massive build: the layout of kernel_spec.pack_tab_mnu / pack_p_mnu / build_kernel_inputs_mnu
        nu = [jnp.concatenate([jnp.stack([s._x[0], (s._x[-1] - s._x[0]) / (s._x.shape[0] - 1)]), s._y, s._S])
              for s in (g["logrhonu_spline"], g["logpnu_spline"])]
        tab = jnp.concatenate([tab] + nu)
        prow = jnp.concatenate([K_NODES[:, None], jnp.broadcast_to(bgv[:7], (N_K, 7))], axis=1)
        y0 = KS._ics_batch_mnu(K_NODES, T0, bg["grhornomass"], bg["grhob"], bg["grhoc"], g["grho_rad"],
                               bgv[6], bgv[5], bgv[7], bgv[8])
        a_s = g["sp_a"].evaluate(t_save); lna = jnp.log(jnp.maximum(a_s, 1e-30))
        src = jnp.stack([a_s, g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save), g["sp_exptau"].evaluate(t_save),
                         g["logrhonu_spline"].evaluate(lna), g["logpnu_spline"].evaluate(lna)], -1)
    else:
        prow = jnp.concatenate([K_NODES[:, None], jnp.broadcast_to(bgv[:6], (N_K, 6))], axis=1)
        y0 = ICS_C(K_NODES, T0, bg["grhornomass"], bg["grhob"], bg["grhoc"], g["grho_rad"],
                           bgv[6], bgv[5], bgv[7], bgv[8])
        src = jnp.stack([g["sp_a"].evaluate(t_save), g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save),
                         g["sp_exptau"].evaluate(t_save)], -1)
        if SRC6:   # E2E_STEP_LANE with the RSA only: 6-column rows (+ c_s^2, d ln opacity / d tau from the flat table)
            src = jnp.concatenate([src, _RSA.srctab6_extra(tab, t_save)], -1)
    out = dict(tab=tab, p=prow, y0=y0, t_save=t_save, live=live, src=src, tau0=bg["tau0"],
               tau_star=jnp.asarray(thermo["tau_star"], dtype=jnp.float64), A_s=p["A_s"], n_s=p["n_s"],
               T_cmb=jnp.asarray(p["T_cmb"], dtype=jnp.float64),   # per cosmology
               **({} if s_c is None else dict(stretch=jnp.asarray(s_c, dtype=jnp.float64))))
    if PP_NONLIN:   # E2E_PP_NONLIN: the HMcode inputs (log10 T_AGN from theta when given, else the option)
        f8 = lambda x: jnp.asarray(x, dtype=jnp.float64)
        out.update(nl_h=f8(p["h"]), nl_wb=f8(p["omega_b_h2"]), nl_wc=f8(p["omega_c_h2"]),
                   nl_logT=f8(p.get("logT_AGN", NL_LOGT)), nl_neff=f8(p.get("N_eff", 3.044)))
    return out


_pre_segscan = jax.jit(jax.vmap(pre_one, in_axes=(0, None)))
REC_INFO = {}


def _make_pre_rec(device=None):
    """E2E_REC=gpu: (a) vmap background,
    rec_params, rec_y0; (b) ONE batched recombination-kernel call (rec_flat_ascending, saves at -REC_SAVE_Z,
    componentwise residual check); (c) vmap rec_post, then pre_one with recomb_data."""
    from gravitax import rec_kernel_spec as R
    from gravitax import thermodynamics as TH
    from gradsolve.cuda import cuda_rodas5p as C
    if device is None:
        try:
            jax.devices("gpu"); device = "cuda"
        except RuntimeError:
            device = "cpu"
    _thr = dict(cpu_threads=True) if device == "cpu" and _os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    if MNU > 0:   # massive build: H(z) with grho_mnu * rho_nu(a) from a per-cosmology table (rec_params_mnu)
        h = C.build(lambda s, y, p, tab: R.rec_flat_ascending(s, y, p, tab), R.REC_NVAR, len(R.REC_P_NAMES),
                    R.REC_NU_TAB_LEN, controller="gradsolve", device=device, residual_check="componentwise",
                    sources=lambda t_, y, p, s: y, src_row=1, **_thr, **REC_FUSE_KW)
    else:
        h = C.build(lambda s, y, p: R.rec_flat_ascending(s, y, p), R.REC_NVAR, len(R.REC_P_NAMES), 0,
                    controller="gradsolve", device=device, residual_check="componentwise",
                    sources=lambda t_, y, p, s: y, src_row=1, **_thr, **REC_FUSE_KW,
                    **({"lu_reciprocal": True if LU_RECIP_FWD == "1" else "exact"} if LU_RECIP_FWD else {}))   # E2E_LU_RECIPROCAL_FWD
    REC_INFO.update(device=device, cpu_threads=bool(_thr), residual_check=h.residual_check_resolved, rtol=REC_RTOL, atol=REC_ATOL,
                    rhs_fingerprint=h.rhs_fingerprint, tmat_floor_rates_only=bool(TH._TMAT_FLOOR_RATES_ONLY),
                    he_override=str(TH._HE_OVERRIDE))
    ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64); st0 = jnp.zeros((1, ts.shape[0]), jnp.float64)

    def a_one(th):
        p = dict(BASE); p.update(th); bg = compute_background(p)
        if MNU > 0:
            rp, rt = R.rec_params_mnu(bg, p)
            return rp, R.rec_y0(rp), rt
        rp = R.rec_params(bg, p)
        return rp, R.rec_y0(rp)

    @jax.jit
    def pre_rec(th, chi):
        if MNU > 0:
            rp, y0r, rtab = jax.vmap(a_one)(th)
            nb = rp.shape[0]   # with a group per cosmology, save_times and srctab are per group (G, NSAVE)
            inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=REC_RTOL, atol=REC_ATOL, dt0=None,
                                   save_times=jnp.broadcast_to(ts, (nb, ts.shape[0])),
                                   srctab=jnp.zeros((nb, ts.shape[0]), jnp.float64), order=None, tab=rtab,
                                   group=jnp.arange(nb, dtype=jnp.int32))
        else:
            rp, y0r = jax.vmap(a_one)(th)
            inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=REC_RTOL, atol=REC_ATOL, dt0=None,
                                   save_times=ts, srctab=st0, order=None)
        out = C.run(h, inp, max_steps=50000, block=128)
        rd = jax.vmap(R.rec_post)(out[4], rp)
        return jax.vmap(pre_one, in_axes=(0, None, 0))(th, chi, rd), out[3]

    def pre_r(th, chi):
        pr, status = pre_rec(th, chi)
        bad = int(np.sum(np.asarray(status) != 0))
        if bad:
            raise RuntimeError(f"e2e: recombination kernel status != 0 for {bad} cosmologies")
        return pr
    return pre_r


def _make_pre_rec_host(pipeline=None, bg_device=None):
    """E2E_REC_DEVICE=cpu: _make_pre_rec's three steps with step (b), the recombination kernel, on the host CPU and steps (a, c) as
    placed as in _make_pre_rec (a on the host too, since its outputs feed the host kernel; c on the accelerator)."""
    from gravitax import rec_kernel_spec as R
    from gravitax import thermodynamics as TH
    from gradsolve.cuda import cuda_rodas5p as C
    assert E2E_REC == "gpu" and E2E_PRE_DEVICE == "gpu" and MNU == 0, \
        "This configuration is not available in this release."
    cpu = jax.devices("cpu")[0]
    _thr = dict(cpu_threads=True) if _os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    h = C.build(lambda s, y, p: R.rec_flat_ascending(s, y, p), R.REC_NVAR, len(R.REC_P_NAMES), 0,
                controller="gradsolve", device="cpu", residual_check="componentwise",
                sources=lambda t_, y, p, s: y, src_row=1, **_thr, **REC_FUSE_KW,
                **({"lu_reciprocal": True if LU_RECIP_FWD == "1" else "exact"} if LU_RECIP_FWD else {}))   # E2E_LU_RECIPROCAL_FWD
    REC_INFO.update(device="cpu (E2E_REC_DEVICE)", cpu_threads=bool(_thr), residual_check=h.residual_check_resolved, rtol=REC_RTOL,
                    atol=REC_ATOL, rhs_fingerprint=h.rhs_fingerprint, tmat_floor_rates_only=bool(TH._TMAT_FLOOR_RATES_ONLY),
                    he_override=str(TH._HE_OVERRIDE))
    with jax.default_device(cpu):
        ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64); st0 = jnp.zeros((1, ts.shape[0]), jnp.float64)

    def a_one(th):
        p = dict(BASE); p.update(th); bg = compute_background(p)
        rp = R.rec_params(bg, p)
        return rp, R.rec_y0(rp)

    @jax.jit
    def rec_host(th):
        rp, y0r = jax.vmap(a_one)(th)
        inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=REC_RTOL, atol=REC_ATOL, dt0=None,
                               save_times=ts, srctab=st0, order=None)
        out = C.run(h, inp, max_steps=50000, block=128)
        return rp, out[4], out[3]

    @jax.jit
    def pre_dev(th, chi, rp, saves):
        rd = jax.vmap(R.rec_post)(saves, rp)
        return jax.vmap(pre_one, in_axes=(0, None, 0))(th, chi, rd)

    pipeline = PRE_PIPELINE if pipeline is None else pipeline          # E2E_PRE_PIPELINE / E2E_PRE_BG_DEVICE (above); the arguments select the variant
    bg_device = PRE_BG_DEVICE if bg_device is None else (bg_device or None)

    @jax.jit
    def rec_kernel_host(rp, y0r):                                       # E2E_PRE_BG_DEVICE=gpu: the host step from the accelerator's rp, y0
        inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=REC_RTOL, atol=REC_ATOL, dt0=None,
                               save_times=ts, srctab=st0, order=None)
        out = C.run(h, inp, max_steps=50000, block=128)
        return out[4], out[3]
    a_card = jax.jit(jax.vmap(lambda t: (lambda rp: (rp, R.rec_y0(rp)))(R.rec_params(compute_background(dict(BASE, **t)), dict(BASE, **t)))))

    def _check(status):
        bad = int(np.sum(np.asarray(status) != 0))
        if bad:
            raise RuntimeError(f"e2e: recombination kernel (host) status != 0 for {bad} cosmologies")

    def host_step(th_i):
        """(rp, saves): the host recombination of these cosmologies; rp on the host, or on the accelerator with E2E_PRE_BG_DEVICE=gpu."""
        if bg_device:
            rp, y0r = a_card(th_i)
            saves, status = rec_kernel_host(*jax.device_put((rp, y0r), cpu))
        else:
            rp, saves, status = rec_host(jax.device_put(th_i, cpu))
        _check(status)
        return rp, saves

    def pre_r(th, chi):
        g = _gpu_dev()
        if (pipeline or bg_device) and int(next(iter(th.values())).shape[0]) >= PRE_PIPELINE_BMIN:   # E2E_PRE_PIPELINE_BMIN: smaller batches take the path below
            from gravitax.gpu.pre_pipeline import pipelined_pre
            return pipelined_pre(th, chi, max(pipeline, 1), host_step, pre_dev, lambda x: jax.device_put(x, g))
        rp, saves, status = rec_host(jax.device_put(th, cpu))           # default path
        if GLUE_FUSE:   # E2E_GLUE_FUSE: one transfer call, the accelerator's jit queued first, then the status read
            rp, saves = jax.device_put((rp, saves), g)
            pr = pre_dev(th, chi, rp, saves)
            _check(status)
            return pr
        _check(status)
        return pre_dev(th, chi, jax.device_put(rp, g), jax.device_put(saves, g))
    pre_r.rec_host, pre_r.pre_dev, pre_r.cpu, pre_r.host_step = rec_host, pre_dev, cpu, host_step   # exposed as attributes
    return pre_r


if REC_DEVICE == "cpu":
    _pre_core = _make_pre_rec_host()
else:
    _pre_core = (_make_pre_rec("cpu" if E2E_PRE_DEVICE == "cpu" else None) if E2E_REC == "gpu" else _pre_segscan)
CPU_DEV = jax.devices("cpu")[0]


def _gpu_dev():
    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return CPU_DEV


def pre(th, chi):
    """The pre stage on E2E_PRE_DEVICE; its outputs are moved to the kernel's device."""
    if E2E_PRE_DEVICE == "cpu":
        pr = _pre_core(jax.device_put(th, CPU_DEV), jax.device_put(chi, CPU_DEV))
        return pr if E2E_KERNEL_DEVICE == "cpu" else jax.device_put(pr, _gpu_dev())
    pr = _pre_core(th, chi)
    return jax.device_put(pr, CPU_DEV) if E2E_KERNEL_DEVICE == "cpu" else pr


def statics(donor_row, chi=None, ell_max=None, ell_sampling=None):
    """Hoisted, shared by the batch: fine k (cosmology 0's), chi grid, Simpson weights, k-interp
    matrix, Bessel tables (bound from k_fine[-1] * chi_max). E2E_LENSED=1: ell_max defaults to ELL_MAX + LENS_HEADROOM,
    plus the lensing tables (Gauss-Legendre nodes and Wigner d tables to that ell_max) and ell_out = ell_max - 300.
    ell_sampling: the multipole knot set by name (ell_knots); None = ELL_SAMPLING (E2E_ELL_SAMPLING, default
    'seg_6_12_20')."""
    if ell_max is None:
        ell_max = ELL_MAX + (LENS_HEADROOM if LENSED else 0)
    ell_sampling = ELL_SAMPLING if ell_sampling is None else ell_sampling
    p0 = dict(BASE); p0.update({k: float(donor_row[k]) for k in SAMPLED})
    bg0 = compute_background(p0); th0 = compute_thermodynamics(bg0, p0)
    ka = np.asarray(K_NODES)
    chi = jnp.asarray(np.load(CHI_FILE) if chi is None else chi)
    kw = None                                       # E2E_KFINE_RULE: the rule's weights in ln k (None = Simpson on lnk)
    # E2E_CHI_STRETCH: the physical wave numbers are k / s_c, so the shared fine grid is cut to [k_min SMAX, k_max SMIN] (inside the ODE nodes for every s_c)
    k_lo, k_hi = (ka[0], ka[-1]) if CHI_STAR_REF is None else (ka[0] * STRETCH_MAX, ka[-1] * STRETCH_MIN)
    if CHI_STAR_REF is not None:
        assert K_INTERP in ("cheb", "cheb_panels") and not LOS_KRANGE, "E2E_CHI_STRETCH needs cheb / cheb_panels interpolation and no E2E_LOS_KRANGE"
    if KFINE_RULE:
        from gravitax.grids import kfine_from_rule
        kf_np, kw_np = kfine_from_rule(KFINE_RULE, float(jnp.max(chi)), k_lo, k_hi)
        kf, kw = jnp.asarray(kf_np), jnp.asarray(kw_np)
    elif KF_FILE:
        kf = jnp.asarray(np.load(KF_FILE))
        assert bool(jnp.all(jnp.diff(kf) > 0))
        if CHI_STAR_REF is None:
            assert abs(float(kf[0]) / ka[0] - 1) < 1e-12 and abs(float(kf[-1]) / ka[-1] - 1) < 1e-12
        else:
            assert float(kf[0]) >= k_lo * (1 - 1e-12) and float(kf[-1]) <= k_hi * (1 + 1e-12), (float(kf[0]), float(kf[-1]), k_lo, k_hi)
    else:
        kf = jnp.asarray(place_k_nodes(
                purpose="envelope",
                n_nodes=6000,
                bg=bg0,
                thermo=th0,
                params=p0,
                k_range=(k_lo, k_hi)))
    ells = jnp.asarray(ell_knots(ell_max, ell_sampling), dtype=jnp.float64)
    x0, inv_dx, n_x, jl, jl1, djl, djl1, dx = _tabulate_jl(np.asarray(ells), float(kf[-1]) * float(chi[0]) + 2.0, BESSEL_DX)
    assert dx == BESSEL_DX
    st = dict(kf=kf, lnkf=jnp.log(kf), chi=chi, w=chi_simpson_weights(chi),
              Wk=k_interp_matrix(jnp.log(kf), jnp.log(K_NODES), K_INTERP), ells=ells,
              ells_all=jnp.asarray(np.arange(2, ell_max + 1), dtype=jnp.float64),
              tabs=tuple(jnp.asarray(t) for t in (jl, jl1, djl, djl1)), x0=float(x0), inv_dx=float(inv_dx), n_x=int(n_x))
    st["ell_sampling"] = ell_sampling                # the knot-set name used
    st["kw"] = kw                                    # E2E_KFINE_RULE's quadrature weights in ln k, or None
    st["ktab"] = kernel_tables(st) if (LOS_TABLES and not LOS_GROUPS) else None
    if LOS_LATE_FOLD:   # E2E_LOS_LATE_FOLD: the per-chunk taper kinds from the fixed fine-k grid (static for the run)
        assert LATE_K0 is not None and LOS_TABLES and not LOS_GROUPS and LOS_KSPLIT and LOS_CL, \
            "E2E_LOS_LATE_FOLD needs E2E_LOS_LATE_TAPER, E2E_LOS_TABLES=1 (no E2E_LOS_GROUPS), E2E_LOS_CL=1 and E2E_LOS_KSPLIT=1"
        from gravitax import los_gemm as _LGF
        _LGF._LATE_FOLD = _LGF.late_fold_kinds(np.asarray(st["kf"]), LOS_K_CHUNK, LATE_K0, LATE_K1)
        _vprint(f"late taper fold: chunk kinds {_LGF._LATE_FOLD}", flush=True)
    if LOS_CL:
        from gravitax.los_gemm import k_simpson_weights
        st["wk"] = jax.block_until_ready(k_simpson_weights(st["lnkf"]) if kw is None else kw)
    if LOS_GROUPS:   # chunk by chunk: the dense tables never exist at once
        from gravitax.los_gemm import los_kernel_groups
        one, nc = kernel_chunk_fn(st)
        t_max = None
        # E2E_LOS_LATE_TAPER with groups and E2E_LOS_LATE_PP=0: the T/E taper acts on the sources as on every other route,
        # but no columns are cut (the untapered lensing source still needs the late saves).
        if LATE_K0 is not None and (LATE_PP or LATE_CUT_TE):   # E2E_LOS_LATE_TAPER with groups: the late columns of the chunks fully above K1 are cut
            from gravitax.background import conformal_time
            chi_np, kf_np, m = np.asarray(st["chi"]), np.asarray(st["kf"]), LOS_K_CHUNK
            s_d = 1.0 if CHI_STAR_REF is None else (float(bg0["tau0"]) - float(th0["tau_star"])) / CHI_STAR_REF   # E2E_CHI_STRETCH: the grid is in units of chi_*
            chi_cut = (float(bg0["tau0"]) - float(conformal_time(LATE_ACUT, bg0))) / s_d - LATE_MARGIN
            t_cut = int(np.sum(chi_np >= chi_cut))
            k1 = LATE_K1 if LATE_K1 is not None else 2.0 * LATE_K0
            t_max = [int(chi_np.shape[0]) if kf_np[c * m] < k1 else t_cut for c in range(nc)]
            st["late_cut"] = t_cut
            _vprint(f"late taper column cut{' (T and E kernels only, E2E_LOS_LATE_CUT_TE)' if LATE_CUT_TE else ''}: chi cut {chi_cut:.0f} Mpc (donor - {LATE_MARGIN:g}), {t_cut} of {chi_np.shape[0]} saves kept for the "
                  f"{sum(1 for t in t_max if t == t_cut)} of {nc} fine-k chunks above k = {k1:g}", flush=True)
        st["ktab"] = jax.block_until_ready(los_kernel_groups(one, LOS_GROUPS, LOS_GROUPS_EPS, n_chunks=nc, t_max_chunks=t_max, phi_full=LATE_CUT_TE))
        if LOS_KRANGE:   # per chunk, only the ODE nodes its k-interpolation rows use (exact zeros dropped)
            st["ktab"] = st["ktab"].with_k_ranges(st["Wk"], LOS_K_CHUNK)
            _vprint(f"LOS k-interpolation node ranges per chunk: {st['ktab'].k_ranges}", flush=True)
        st["ktab_kept_fraction"] = st["ktab"].kept_fraction(int(st["chi"].shape[0]))
        _vprint(f"LOS kernel groups: {LOS_GROUPS} per chunk, eps {LOS_GROUPS_EPS:g}, kept fraction "
              f"{st['ktab_kept_fraction']:.3f} of the dense tables", flush=True)
    if DROP_BESSEL:   # only the post's kernel tables read them; a one-column placeholder keeps the call signature
        st["tabs"] = tuple(t[:, :1] for t in st["tabs"])
    if LENSED:
        from gravitax.lensing import lensing_tables
        st["lens"] = jax.block_until_ready(lensing_tables(ell_max, LENS_NTHETA)
                                           if LENS_BETA_MAX is None else
                                           lensing_tables(ell_max, LENS_NTHETA, beta_max=LENS_BETA_MAX, taper=LENS_TAPER,
                                                          taper_kind=LENS_TAPER_KIND, pad_to=LENS_PAD))
        st["ell_out"] = ell_max - LENS_HEADROOM
    return st


def make_lens(st):
    """E2E_LENSED: (TT, EE, TE, pp) at ells_all (B, n) -> lensed (TT, EE, TE, BB) at ells_all, per cosmology through
    compute_lensed_cls with the hoisted tables, LENS_CHUNK cosmologies per pass (lax.map)."""
    from gravitax.lensing import compute_lensed_cls
    lmax = int(np.asarray(st["ells_all"])[-1])

    def one(tt, ee, te, pp, ells_all, tabs):
        L = compute_lensed_cls(ells_all, tt, ee, te, pp, lmax=lmax, ntheta=LENS_NTHETA, tables=tabs)
        return L["Dl_TT_lensed"], L["Dl_EE_lensed"], L["Dl_TE_lensed"], L["Dl_BB_lensed"]

    f = jax.jit(lambda tt, ee, te, pp, ells_all, tabs: jax.lax.map(lambda x: one(*x, ells_all, tabs), (tt, ee, te, pp),
                                                                   batch_size=LENS_CHUNK))
    lens = lambda tt, ee, te, pp: f(tt, ee, te, pp, st["ells_all"], st["lens"])
    lens.one = one
    return lens


def kernel_chunk_fn(st):
    """(c -> chunk c's projection kernels (4, n_l, k_chunk, n_chi) in the projection dtype, number of chunks): the same
    values as kernel_tables(st)[c], one chunk at a time (one compiled function for every chunk)."""
    from gravitax.los_gemm import los_kernel_tables
    from gravitax.los_integration import _interp_uniform_table_hermite as _h
    x0, inv_dx, n_x = st["x0"], st["inv_dx"], st["n_x"]
    m = LOS_KW["los_k_chunk"]
    kf = np.asarray(st["kf"]); n_pad = (-kf.shape[0]) % m
    kp = jnp.asarray(np.concatenate([kf, np.full(n_pad, kf[-1])]))

    def _kt(kc, chi, w, ells, t0, t1, t2, t3):
        ev = lambda x, il: (_h(x, x0, inv_dx, n_x, t0[il], t2[il], BESSEL_DX), _h(x, x0, inv_dx, n_x, t1[il], t3[il], BESSEL_DX))
        return los_kernel_tables(kc, chi, w, ells, ev, m, LOS_KW["los_proj_dtype"])[0]
    f = jax.jit(_kt)
    return (lambda c: f(jax.lax.dynamic_slice_in_dim(kp, c * m, m), st["chi"], st["w"], st["ells"], *st["tabs"])), kp.shape[0] // m


def kernel_tables(st):
    """Precomputed projection kernels for the statics' grids (los_gemm.los_kernel_tables), in the projection dtype."""
    from gravitax.los_gemm import los_kernel_tables
    from gravitax.los_integration import _interp_uniform_table_hermite as _h
    x0, inv_dx, n_x = st["x0"], st["inv_dx"], st["n_x"]

    # The Bessel tables are jit arguments, not captured constants.
    def _kt(kf, chi, w, ells, t0, t1, t2, t3):
        ev = lambda x, il: (_h(x, x0, inv_dx, n_x, t0[il], t2[il], BESSEL_DX), _h(x, x0, inv_dx, n_x, t1[il], t3[il], BESSEL_DX))
        return los_kernel_tables(kf, chi, w, ells, ev, LOS_KW["los_k_chunk"], LOS_KW["los_proj_dtype"])
    return jax.block_until_ready(jax.jit(_kt)(st["kf"], st["chi"], st["w"], st["ells"], *st["tabs"]))


def make_post(st):
    assert not (GLUE_FUSE and (PP_WEYL or PP_NONLIN)), "This configuration is not available in this release."
    x0, inv_dx, n_x = st["x0"], st["inv_dx"], st["n_x"]

    if PP_WEYL:   # the high-k table's operator, built outside the trace
        from gravitax import weyl_highk as _WH
        _kg, _M = _WH.hi_table_operator(np.asarray(WEYL_K), PP_WEYL_SPEC, PP_WEYL_KSW, PP_WEYL_KMAX)
        _kg, _M = jnp.asarray(_kg), jnp.asarray(_M)
    if PP_NONLIN:   # the R table's static operators and the HMcode model
        _NL = _NLM.NonlinearLensing(_NLM.load_model(PP_NONLIN, z_batch=NL_ZBATCH), np.asarray(NL_K), KS.PK_PANELS,
                                    np.asarray(K_NODES), np.asarray(WEYL_K), z_max=NL_ZMAX, z_grid=NL_ZGRID,
                                    taper_width=NL_TAPERW, dz_hi=NL_DZHI)

    def post_one(S, t_save, live, tau0, tau_star, A_s, n_s, T_cmb, kf, lnkf, chi, w, Wk, ells, ells_all, tabs, ktab, ells_lim,
                 nl=None, a_save=None, stretch=None):
        if GLUE_FUSE:   # E2E_GLUE_FUSE: the kernel's float32 S is cast here, inside the jit (per chunk); exact, a no-op for float64
            S = S.astype(jnp.float64)
        if POST_FINITE:
            S = jnp.where(jnp.isfinite(S), S, jnp.zeros((), S.dtype))
        if PP_NONLIN:   # run's S: N_K C_l rows, then N_NL rows of all the P(k) nodes (delta_cb in channel 0)
            # nl: per-cosmology a at the saves, grho_m0, and the HMcode inputs (make_post's nl_inputs)
            from gravitax.weyl_highk import poisson_weyl
            d_all = S[N_K:, :, 0]
            prm = dict(h=nl["h"], omega_b_h2=nl["wb"], omega_c_h2=nl["wc"], n_s=n_s, A_s=A_s, T_cmb=T_cmb,
                       logT_AGN=nl["logT"], N_eff=nl["neff"])
            lnR, _ = _NL.table(d_all, nl["a"], prm)
            sq_cl, R_w = _NL.factors(lnR, nl["a"])
            S = S[:N_K]
            S = S.at[..., 4].multiply(sq_cl)        # the kernel's Weyl source x sqrt(R_eff), once (LOS and Limber k <= k_sw)
            S_w = poisson_weyl(d_all[N_NL - N_W:], WEYL_K, nl["a"], nl["gm"], ratio_nl=R_w)
        elif PP_WEYL:   # run's S: N_K C_l rows, then the N_W Weyl rows (channel 4)
            S, S_w = S[:N_K], S[N_K:, :, 4]
        s = [S[..., c] for c in range(5)]
        if stretch is not None:   # E2E_CHI_STRETCH: this cosmology's interpolation matrix to the physical wave numbers k / s
            from gravitax.assembly import _barycentric_interp1d, _panel_barycentric_interp1d
            Wk = (_panel_barycentric_interp1d if K_INTERP == "cheb_panels" else _barycentric_interp1d)(
                lnkf - jnp.log(stretch), jnp.log(K_NODES), jnp.eye(K_NODES.shape[0], dtype=lnkf.dtype))
        out = _los_and_assemble_from_sources(
            *s, K_NODES, t_save, kf, lnkf, tau0, tau_star, tabs[0], tabs[1], tabs[2], tabs[3], ells,
            x0, inv_dx, n_x, BESSEL_DX, A_s, n_s, 0.05, T_cmb, ells_all, ell_loop="vmap_scan", k_interp=K_INTERP,
            los_chi=chi, los_chi_w=w, los_live=live, los_Wk=Wk, los_kernel_tables=ktab, **LOS_KW,
            **({"los_cl_wk": st["wk"]} if LOS_CL else {}),
            **({"k_fine_weights": st["kw"]} if (st.get("kw") is not None and not LOS_CL) else {}),   # E2E_KFINE_RULE
            **({"los_late_k0": LATE_K0, "los_late_k1": LATE_K1, "los_late_pp": LATE_PP, "los_late_keep": jnp.where(a_save < LATE_ACUT, 1.0, 0.0)}
               if (LATE_K0 is not None and a_save is not None) else {}),                         # E2E_LOS_LATE_TAPER
            **({"los_stretch": stretch} if stretch is not None else {}))                         # E2E_CHI_STRETCH
        Dl_pp = out[3]
        if PP_LIMBER:
            # compute_cls's Limber-hybrid C_L^pp above L = PP_LIMBER_L (assembly._compute_cl_pp_limber_jax: weight cut at
            # chi_star, power-law extension to k = 1.4), on the ODE nodes and the save times of this path.
            from gravitax.assembly import _compute_cl_pp_limber_jax
            import interpax
            # only the knots the tail uses (from 80 below the switch: a cubic-spline margin)
            if PP_WEYL:   # the kernel's Weyl source to k_sw, the P(k) problem's Poisson Weyl source above it to k_max
                raw = _WH.cl_pp_limber_split(S[..., 4], K_NODES, t_save, tau0, tau_star, ells_lim, A_s, n_s, 0.05,
                                             _kg, _M @ S_w, PP_WEYL_KSW, l_batch=PP_WEYL_LBATCH)
            else:
                raw = _compute_cl_pp_limber_jax(S[..., 4], K_NODES, t_save, tau0, tau_star, ells_lim, A_s, n_s, 0.05)
            Dl_lim = interpax.interp1d(ells_all, ells_lim, 2.0 * (ells_lim * (ells_lim + 1.0)) ** 2 * raw, method=PP_LIMBER_SPLINE)
            Dl_pp = jnp.where(ells_all >= PP_LIMBER_L, Dl_lim, Dl_pp)
        return out[0], out[1], out[2], Dl_pp

    # T_cmb enters the muK^2 conversion per cosmology
    f = jax.jit(jax.vmap(post_one, in_axes=(0, 0, 0, 0, 0, 0, 0, 0) + (None,) * 10 + ((0,) if PP_NONLIN else ())))
    _el = np.asarray(st["ells"]); ells_lim = jnp.asarray(_el[_el >= max(2.0, PP_LIMBER_L - 80.0)])
    names = [n for n, on in (("a_save", LATE_K0 is not None), ("stretch", CHI_STAR_REF is not None)) if on]
    if PP_NONLIN:
        assert not names, "This configuration is not available in this release."

        def nl_inputs(pr):
            """E2E_PP_NONLIN: post_one's nl argument from a pre output (batched)."""
            return dict(a=pr["src"][..., 0], gm=pr["p"][:, 0, 3] + pr["p"][:, 0, 4], h=pr["nl_h"], wb=pr["nl_wb"],
                        wc=pr["nl_wc"], logT=pr["nl_logT"], neff=pr["nl_neff"])
        base = lambda S, pr: f(S, pr["t_save"], pr["live"], pr["tau0"], pr["tau_star"], pr["A_s"], pr["n_s"], pr["T_cmb"],
                               st["kf"], st["lnkf"], st["chi"], st["w"], st["Wk"], st["ells"], st["ells_all"], st["tabs"],
                               st.get("ktab"), ells_lim, nl_inputs(pr))
    elif not names:
        base = lambda S, pr: f(S, pr["t_save"], pr["live"], pr["tau0"], pr["tau_star"], pr["A_s"], pr["n_s"], pr["T_cmb"],
                               st["kf"], st["lnkf"], st["chi"], st["w"], st["Wk"], st["ells"], st["ells_all"], st["tabs"],
                               st.get("ktab"), ells_lim)
    else:   # the per-cosmology extras, batched: the scale factor at the saves (E2E_LOS_LATE_TAPER), the stretch (E2E_CHI_STRETCH)
        def post_x(*a):
            # E2E_GLUE_FUSE: a_save arrives as the full source table (B, NS, c) and is cut to its column 0 here, inside the jit
            return post_one(*a[:18], **{n: (v[..., 0] if (GLUE_FUSE and n == "a_save") else v) for n, v in zip(names, a[18:])})
        f_x = jax.jit(jax.vmap(post_x, in_axes=(0, 0, 0, 0, 0, 0, 0, 0) + (None,) * 10 + (0,) * len(names)))

        def base(S, pr):
            if st.get("late_cut") is not None:   # check that every cosmology lies inside the column cut
                kept = int(jnp.max(jnp.sum(pr["src"][..., 0] < LATE_ACUT, axis=1)))
                if kept > st["late_cut"]:
                    raise ValueError(f"E2E_LOS_LATE_TAPER column cut: a cosmology keeps {kept} saves before z = {1.0 / LATE_ACUT - 1.0:g}, the "
                                     f"cut allows {st['late_cut']}: raise E2E_LOS_LATE_MARGIN (now {LATE_MARGIN:g} Mpc)")
            if CHI_STAR_REF is not None:         # check that s_c lies in [SMIN, SMAX]
                lo, hi = float(jnp.min(pr["stretch"])), float(jnp.max(pr["stretch"]))
                if lo < STRETCH_MIN or hi > STRETCH_MAX:
                    raise ValueError(f"E2E_CHI_STRETCH: the batch has s_c in [{lo:.4f}, {hi:.4f}], outside [{STRETCH_MIN}, {STRETCH_MAX}]: "
                                     "s_c must lie in the range set by E2E_CHI_STRETCH=REF:SMIN:SMAX")
            extra = [(pr["src"] if GLUE_FUSE else pr["src"][..., 0]) if n == "a_save" else pr["stretch"] for n in names]
            return f_x(S, pr["t_save"], pr["live"], pr["tau0"], pr["tau_star"], pr["A_s"], pr["n_s"], pr["T_cmb"],
                       st["kf"], st["lnkf"], st["chi"], st["w"], st["Wk"], st["ells"], st["ells_all"], st["tabs"],
                       st.get("ktab"), ells_lim, *extra)
    base.post_one, base.stat = post_one, (st["kf"], st["lnkf"], st["chi"], st["w"], st["Wk"], st["ells"], st["ells_all"], st["tabs"],
                                          st.get("ktab"), ells_lim)
    if not LENSED:
        if PP_NONLIN:
            base.nl_inputs, base.nl = nl_inputs, _NL
        return base
    lens, n_out = make_lens(st), int(st["ell_out"]) - 1          # outputs at l = 2 .. ell_out

    _cut = jax.jit(lambda u, L: tuple(x[:, :n_out] for x in u) + tuple(x[:, :n_out] for x in L)) if GLUE_FUSE else None   # E2E_GLUE_FUSE: the eight cuts in one jit

    def post_lensed(S, pr):
        u = base(S, pr)
        if GLUE_FUSE:
            return _cut(tuple(u), tuple(lens(*u)))
        return tuple(x[:, :n_out] for x in u) + tuple(x[:, :n_out] for x in lens(*u))
    # the unlensed post, the lensing step and the output length as attributes
    post_lensed.unlensed, post_lensed.lens, post_lensed.n_out = base, lens, n_out
    post_lensed.post_one, post_lensed.stat = post_one, (st["kf"], st["lnkf"], st["chi"], st["w"], st["Wk"], st["ells"],
                                                        st["ells_all"], st["tabs"], st.get("ktab"), ells_lim)
    if PP_NONLIN:   # post_one(S, ..., *stat, nl) with nl = nl_inputs(pr) sliced to one cosmology
        post_lensed.nl_inputs, post_lensed.nl = nl_inputs, _NL
    return post_lensed


def step_options_for(route):
    """(name, StepOptions) of a build on `route`: E2E_STEP_LANE when set, else the route's default."""
    if STEP_LANE is not None:
        return STEP_LANE_NAME, STEP_LANE
    opts = _SL.default_options(route)
    return ("default:" + route + (":base" if opts.is_base else ":psi1000")), opts


def _step_kernel_options(C, B, route="forward"):
    """(build kwargs, prepare_device kwargs, name) for the step options of `route` and E2E_MESH_FILE; ({}, {}) for the
    base option set without a mesh."""
    import inspect
    name, opts = step_options_for(route)
    if MNU > 0:
        return {}, {}, None
    build, per_mode = _SL.kernel_options(opts, _HIER_C)
    prep = {}
    if per_mode.get("t_switch"):
        prep["t_switch"] = jnp.tile(jnp.asarray(opts.switch_times(np.asarray(K_NODES))), B)
    if MESH_FILE:
        mz = np.load(MESH_FILE)
        assert np.allclose(mz["k"], np.asarray(K_NODES), rtol=1e-12, atol=0), f"{MESH_FILE}: mesh not on the k-nodes"
        prep["mesh"] = jnp.tile(jnp.asarray(mz["mesh"]), (B, 1))
        prep["mesh_n"] = jnp.tile(jnp.asarray(mz["n_nodes"], dtype=jnp.int32), B)
    if not build and not prep:
        return build, prep, name
    for fn, kw in ((C.build, build), (C.prepare_device, prep)):
        missing = [k for k in kw if k not in inspect.signature(fn).parameters]
        if missing:
            raise NotImplementedError(
                "This configuration is not available in this release.")
    return build, prep, name


def make_kernel(B, route="forward"):
    """route: 'forward' (value builds, psi_until = 1000 Mpc by default) or 'plain' (build without step options)."""
    from gradsolve.cuda import cuda_rodas5p as C
    kdev = "cpu" if E2E_KERNEL_DEVICE == "cpu" else "cuda"
    extra = dict(cpu_threads=True) if kdev == "cpu" and _os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    step_build, step_prep, step_name = _step_kernel_options(C, B, route)   # ({}, {}) = default build
    if MNU > 0:   # gradsolve's 121-variable build; options beyond the massless call's from E2E_MNU_BUILD
        assert not KLIVE, "This configuration is not available in this release."
        bkw = dict(controller="gravitax", norm_idx=tuple(range(6)), psi_guard=(0.001, 6, 30)); bkw.update(MNU_BUILD)
        if "residual_check" not in bkw:   # explicit residual check (componentwise by default)
            bkw["residual_check"] = RESIDUAL or "componentwise"
        h = C.build(KS.rhs_flat_mnu, KS.NVAR_MNU, 8, KS.TAB_MNU_LEN, sources=KS.sources_flat_mnu, src_row=KS.SRC_ROW_MNU,
                    device=kdev, **{**KOPT_BUILD, **bkw}, **extra)
        # E2E_MNU_KEYS: comma list of accepted kernel keys; the build must reproduce one of them
        _keys = [x for x in (_os.environ.get("E2E_MNU_KEYS") or "").split(",") if x]
        if _keys:
            assert h.gen.key in _keys, f"massive kernel key {h.gen.key} does not match a reference key {_keys} (build {bkw})"
    else:
        # E2E_RESIDUAL, else registry_residual_check for this build (componentwise for a step option set with more than psi_until)
        residual = RESIDUAL or registry_residual_check(RHS_C if set(step_build) <= {"psi_until"} else None, NVAR_C,
                                                       "gravitax", range(6), PSI_GUARD_C, step_build.get("psi_until"),
                                                       KOPT_BUILD.get("atol_weight"))
        h = C.build(RHS_C, NVAR_C, 7, KS.TAB_LEN, sources=SRC_C, src_row=NSRC_K, controller="gravitax",
                    norm_idx=tuple(range(6)), psi_guard=PSI_GUARD_C, device=kdev, **KOPT_BUILD, **extra,
                    residual_check=residual, **step_build,
                    **({"live": True} if KLIVE else {}),
                    **({"safeguard_stats": True} if SAFEGUARD_STATS else {}),
                    **({"lu_reciprocal": True if LU_RECIP_FWD == "1" else "exact"} if LU_RECIP_FWD else {}),   # E2E_LU_RECIPROCAL_FWD
                    **FWD_LEVER_KW,                                                                           # E2E_KERNEL_SAVES_U / E2E_FUSE_START_FWD
                    **KLAYOUT_KW)                                                                             # E2E_KERNEL_LAYOUT
    assert not ((KLAYOUT or KPREC) and MNU > 0), "This configuration is not available in this release."
    blk_B = KLAYOUT_BLOCK if (KLAYOUT or KPREC) else kernel_block(B)
    wl = make_weyl_kernel(B, kdev=kdev, extra=extra, blk_B=blk_B) if PP_WEYL else None   # E2E_PP_WEYL=pk only
    _kprep = _kernel_prep_order(B, N_K) if MNU <= 0 else KOPT_PREP                       # E2E_KERNEL_ORDER
    tv = np.load(TOLS_FILE); rtol, atol = jnp.asarray(tv["rtol"]), jnp.asarray(tv["atol"])
    assert rtol.shape == (N_K,) and np.allclose(np.asarray(tv["k"]), np.asarray(K_NODES), rtol=1e-12, atol=0), \
        f"{TOLS_FILE}: tolerances are not on the {E2E_KNODES} nodes"

    assert not (GLUE_FUSE and (PP_WEYL or PP_NONLIN)), "This configuration is not available in this release."
    if GLUE_FUSE:   # E2E_GLUE_FUSE: input arrays, prepare_device and the launch in ONE jit; the constants are tiled once per B
        _T0B, _rtB, _atB = jnp.tile(T0, B), jnp.tile(rtol, B), jnp.tile(atol, B)
        _grp = jnp.repeat(jnp.arange(B, dtype=jnp.int32), N_K)

        @jax.jit
        def _kernel_call(y0, p, t_save, src, tab, live):
            inp = C.prepare_device(h, y0.reshape(B * N_K, NVAR_K), p.reshape(B * N_K, NP_K),
                                   t0=_T0B, t1=jnp.repeat(t_save[:, -1], N_K), rtol=_rtB, atol=_atB, tab=tab,
                                   group=_grp, save_times=t_save, srctab=src, **_kprep, **step_prep,
                                   **({"live": live.astype(jnp.int32)} if KLIVE else {}))
            outh = h.run(inp, max_steps=16384, block=blk_B)
            yf, n_acc, n_rej, status, S = outh[:5]
            st = (outh[5], outh[6]) if SAFEGUARD_STATS else ()        # E2E_SAFEGUARD_STATS: the engine's extra outputs leave the fused jit too
            return (S.reshape(B, N_K, -1, 5), status, n_acc, n_rej) + st      # float32 stays float32 here: make_post's jit casts it

    def run(pr):
        if GLUE_FUSE:
            outk = _kernel_call(pr["y0"], pr["p"], pr["t_save"], pr["src"], pr["tab"], pr["live"])
            S, status, n_acc, n_rej = outk[:4]
            if SAFEGUARD_STATS:
                run.last_stats = dict(counts=outk[4], t_first=outk[5])
            if kdev == "cpu":                   # the line of sight runs on the accelerator
                S = jax.device_put(S, _gpu_dev())
            return S, status, n_acc, n_rej
        inp = C.prepare_device(h, pr["y0"].reshape(B * N_K, NVAR_K), pr["p"].reshape(B * N_K, NP_K),
                               t0=jnp.tile(T0, B), t1=jnp.repeat(pr["t_save"][:, -1], N_K),
                               rtol=jnp.tile(rtol, B), atol=jnp.tile(atol, B), tab=pr["tab"],
                               group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), N_K), save_times=pr["t_save"], srctab=pr["src"],
                               **_kprep, **step_prep,
                               **({"live": pr["live"].astype(jnp.int32)} if KLIVE else {}))
        outh = h.run(inp, max_steps=16384, block=blk_B)
        yf, n_acc, n_rej, status, S = outh[:5]
        if SAFEGUARD_STATS:
            run.last_stats = dict(counts=outh[5], t_first=outh[6])
        S = S.reshape(B, N_K, -1, 5)
        if KPREC:                               # E2E_KERNEL_PRECISION=float32: the line of sight stays float64
            S = S.astype(jnp.float64)
        if wl is not None:                      # E2E_PP_WEYL=pk: the Weyl rows after the N_K C_l rows; status of both
            rows_w, status_w = wl(pr)
            S = jnp.concatenate([S, rows_w], axis=1)
            status = jnp.concatenate([jnp.asarray(status).reshape(-1), status_w])
        if kdev == "cpu":                       # the line of sight runs on the accelerator
            S = jax.device_put(S, _gpu_dev())
        return S, status, n_acc, n_rej
    run.check = dict(**({} if not (step_build or step_prep) else dict(step_lane=step_name, step_build=sorted(step_build),
                                                                     psi_until=step_build.get("psi_until"),
                                                                     mesh_file=MESH_FILE)),
                     knodes=E2E_KNODES, n_k=N_K, mnu=MNU, nvar=NVAR_K, kernel_key=getattr(getattr(h, "gen", None), "key", None), tols_file=TOLS_FILE, device=kdev, cpu_threads=bool(extra), residual_check=getattr(h, "residual_check_resolved", None), lane=getattr(h, "lane", None),
                     rhs_fingerprint=getattr(h, "rhs_fingerprint", None), block=blk_B, live_mask=KLIVE, glue_fuse=GLUE_FUSE, safeguard_stats=SAFEGUARD_STATS)
    if wl is not None:
        run.check["pp_weyl"] = wl.check
    return run


# E2E_WEYL_T1_PAD (default 0): end the Weyl / P(k)-node launch this many Mpc after its last save.
WEYL_T1_PAD = float(_os.environ.get("E2E_WEYL_T1_PAD") or 0.0)


def make_weyl_kernel(B, kdev=None, extra=None, blk_B=None, tangents=0):
    """E2E_PP_WEYL=pk only: the high-k Weyl modes as their own launch (the P(k) problem, kernel_spec 'P(k) VARIANT',
    forward build, componentwise residual check). wrun(pr) -> (rows (B, N_W, NS, 5) to append after the N_K C_l rows of S,
    status (B * N_W,)). pr: the C_l pre output of this module (keys p, tab, t_save, src). make_kernel uses it; a caller with
    its own C_l kernel appends the rows to its S before make_post's post stage."""
    assert PP_WEYL, "make_weyl_kernel requires E2E_PP_WEYL=pk"
    from gradsolve.cuda import cuda_rodas5p as C
    if kdev is None:
        kdev = "cpu" if E2E_KERNEL_DEVICE == "cpu" else "cuda"
    if extra is None:
        extra = dict(cpu_threads=True) if kdev == "cpu" and _os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    if blk_B is None:
        blk_B = kernel_block(B)
    hw = C.build(KS.rhs_flat_pk, int(KS.NVAR_PK), 7, int(KS.TAB_LEN), sources=KS.sources_flat_pk, src_row=NSRC_K,
                 controller="gravitax", norm_idx=tuple(int(i) for i in KS.PK_NORM_IDX), device=kdev,
                 residual_check="componentwise", **(dict(tangents=int(tangents)) if tangents else {}), **extra)

    # E2E_PP_NONLIN: all the P(k) nodes (their delta_cb feeds the R table; the top N_W are the Weyl nodes)
    k_l, n_l, rt_l, at_l = (NL_K, N_NL, NL_RTOL, NL_ATOL) if PP_NONLIN else (WEYL_K, N_W, WEYL_RTOL, WEYL_ATOL)

    def wrun(pr):
        y0w, pw, t0w = weyl_inputs(pr, k_l) if PP_NONLIN else weyl_inputs(pr)
        nw = B * n_l
        inpw = C.prepare_device(hw, y0w.reshape(nw, KS.NVAR_PK), pw.reshape(nw, 7), t0=t0w.reshape(nw),
                                t1=jnp.repeat(pr["t_save"][:, -1] + WEYL_T1_PAD, n_l), rtol=jnp.tile(rt_l, B),
                                atol=jnp.tile(at_l, B), tab=pr["tab"],
                                group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), n_l), save_times=pr["t_save"],
                                srctab=pr["src"], **KOPT_PREP)
        _, _, _, status_w, Sw = hw.run(inpw, max_steps=KS.PK_MAX_STEPS, block=blk_B)
        rows = (nl_rows if PP_NONLIN else weyl_rows)(Sw.reshape(B, n_l, -1, KS.PK_NSRC), pr)
        return rows, jnp.asarray(status_w).reshape(-1)
    if tangents:
        # Derivative path: the same launch with NT tangents. Inputs are the derivatives of weyl_inputs through the C_l
        # pre tangents (p_dot, tab_dot, src_dot, t_save_dot), with the start time held fixed.
        # wrun_t(pr, kt) -> rows (B, n_l, NS, 5), drows (NT, B, n_l, NS, 5), status, tstatus.
        def _rows(Sw_, src, p):
            return (nl_rows if PP_NONLIN else weyl_rows)(Sw_, dict(src=src, p=p))

        def wrun_t(pr, kt):
            NT = kt["p_dot"].shape[0]
            nk_c = pr["p"].shape[1]
            p_dot = kt["p_dot"].reshape(NT, B, nk_c, 7)
            _, _, t0w = weyl_inputs(pr, k_l)
            t0w = jax.lax.stop_gradient(t0w)

            def ins(p, tab):   # y0 at the FIXED start t0w: its tangent is the IC's parameter dependence only
                g = p[:, 0, 1:7]
                amnu, w0, wa = KS._BG_TAIL[0], KS._BG_TAIL[1], KS._BG_TAIL[2]
                y0 = jax.vmap(lambda b, t: KS._ics_batch_pk(k_l, t, b[1], b[3], b[2], b[0] + b[1] + b[5], amnu, b[5], w0, wa))(g, t0w)
                nb, nw = g.shape[0], k_l.shape[0]
                pw_ = jnp.concatenate([jnp.broadcast_to(k_l[None, :, None], (nb, nw, 1)),
                                       jnp.broadcast_to(g[:, None, :], (nb, nw, 6))], 2)
                return y0, pw_
            (y0w, pw), (dy0, dpw) = jax.vmap(lambda pd, td: jax.jvp(ins, (pr["p"], pr["tab"]), (pd, td)),
                                             out_axes=(None, 0))(p_dot, kt["tab_dot"])
            nw = B * n_l
            group = jnp.repeat(jnp.arange(B, dtype=jnp.int32), n_l)
            inpw = C.prepare_device(hw, y0w.reshape(nw, KS.NVAR_PK), pw.reshape(nw, 7), t0=t0w.reshape(nw),
                                    t1=jnp.repeat(pr["t_save"][:, -1] + WEYL_T1_PAD, n_l), rtol=jnp.tile(rt_l, B),
                                    atol=jnp.tile(at_l, B), tab=pr["tab"], group=group, save_times=pr["t_save"],
                                    srctab=pr["src"], dy0=dy0.reshape(NT, nw, KS.NVAR_PK), dparams=dpw.reshape(NT, nw, 7),
                                    dtab=kt["tab_dot"], dsrctab=kt["src_dot"], dsave_times=kt["t_save_dot"],
                                    dt1=kt["t_save_dot"][:, group, -1], **KOPT_PREP)
            o = hw.run(inpw, max_steps=KS.PK_MAX_STEPS, block=blk_B)
            # 8 outputs without a live mask (yf nacc nrej status S dyf dS tstatus),
            # 10 with one (yf nacc nrej status S counts t_first dyf dS tstatus)
            assert len(o) in (8, 10), len(o)
            i_ds, i_ts = (6, 7) if len(o) == 8 else (8, 9)
            Sw = jnp.asarray(o[4]).reshape(B, n_l, -1, KS.PK_NSRC)
            dSw = jnp.asarray(o[i_ds]).reshape(NT, B, n_l, -1, KS.PK_NSRC)
            rows, drows = jax.vmap(lambda ds, dsrc, dp: jax.jvp(_rows, (Sw, pr["src"], pr["p"]), (ds, dsrc, dp)),
                                   out_axes=(None, 0))(dSw, kt["src_dot"], p_dot)
            return rows, drows, jnp.asarray(o[3]).reshape(-1), jnp.asarray(o[i_ts])
        wrun_t.check = dict(tangents=int(tangents), kernel_key=getattr(getattr(hw, "gen", None), "key", None))
        if PP_NONLIN:
            wrun_t.check.update(n_launch=n_l, pp_nonlin=PP_NONLIN)
        return wrun_t
    wrun.check = dict(k_sw=PP_WEYL_KSW, k_max=PP_WEYL_KMAX, n_nodes=N_W, spec=PP_WEYL_SPEC,
                      kernel_key=getattr(getattr(hw, "gen", None), "key", None),
                      residual_check=getattr(hw, "residual_check_resolved", None))
    if PP_NONLIN:
        wrun.check.update(n_launch=n_l, pp_nonlin=PP_NONLIN)
    return wrun


def blk(x):
    jax.block_until_ready(x); return x


def pre_chunked(th, chi, B):
    if not E2E_CHUNK or B <= E2E_CHUNK:
        return pre(th, chi)
    parts = [pre({k: v[i:i + E2E_CHUNK] for k, v in th.items()}, chi) for i in range(0, B, E2E_CHUNK)]
    return {k: jnp.concatenate([q[k] for q in parts], axis=0) for k in parts[0]}


def post_chunked(post, S, pr, B):
    if not E2E_CHUNK or B <= E2E_CHUNK:
        return post(S, pr)
    outs = [post(S[i:i + E2E_CHUNK], {k: v[i:i + E2E_CHUNK] for k, v in pr.items()}) for i in range(0, B, E2E_CHUNK)]
    return tuple(jnp.concatenate([o[j] for o in outs], axis=0) for j in range(len(outs[0])))


def call_bounds(B, n, first=0):
    """E2E_CALL_PIPELINE's chunks [(lo, hi), ...]: n equal ones (pre_pipeline.chunk_bounds), or a first chunk of 'first' cosmologies and the rest in n - 1."""
    from gravitax.gpu.pre_pipeline import chunk_bounds
    if first and 0 < first < B and n >= 2:
        return [(0, first)] + [(first + lo, first + hi) for lo, hi in chunk_bounds(B - first, n - 1)]
    return chunk_bounds(B, n)


def call_pipelined(th, chi, B, post, runs, n=None, first=None):
    """E2E_CALL_PIPELINE: the forward call (pre, kernel, post) in chunks, chunk i + 1's host recombination step in a worker thread while the
    main thread dispatches chunk i's transfers, pre, kernel and post. runs: {chunk size: make_kernel(size, route='plain')}. An error of a host step
    is raised by fut.result() in this thread. Returns (S, status, n_acc, n_rej, Dl) concatenated along the cosmology axis (status, n_acc, n_rej
    are per ODE, cosmology-major, as one call's)."""
    from gravitax.gpu.pre_pipeline import _executor
    pre_r = _pre_core
    assert hasattr(pre_r, "host_step"), "E2E_CALL_PIPELINE needs the host-recombination pre (E2E_REC=gpu, E2E_REC_DEVICE=cpu)"
    n = CALL_PIPELINE if n is None else n
    first = CALL_PIPELINE_FIRST if first is None else first
    bounds = call_bounds(B, n, first)
    g = _gpu_dev()
    put = lambda x: jax.device_put(x, g)    # noqa: E731
    ths = [{k: v[lo:hi] for k, v in th.items()} for lo, hi in bounds]
    ex = _executor()
    fut = ex.submit(pre_r.host_step, ths[0])
    outs = []
    for i, (lo, hi) in enumerate(bounds):
        rp, saves = fut.result()                                   # raises the host step's error
        if i + 1 < len(bounds):
            fut = ex.submit(pre_r.host_step, ths[i + 1])           # the next chunk's host step overlaps this chunk's accelerator work
        pr = pre_r.pre_dev(ths[i], chi, put(rp), put(saves))
        S, status, n_acc, n_rej = runs[hi - lo](pr)
        pr_post = jax.device_put(pr, g) if E2E_KERNEL_DEVICE == "cpu" else pr
        outs.append((S, status, n_acc, n_rej, post_chunked(post, S, pr_post, hi - lo)))
    n_chunks = len(outs)
    if n_chunks == 1:
        return outs[0]
    cat = lambda xs: jnp.concatenate([jnp.asarray(x) for x in xs], axis=0)   # noqa: E731
    return (cat([o[0] for o in outs]), cat([jnp.asarray(o[1]).reshape(-1) for o in outs]), cat([jnp.asarray(o[2]).reshape(-1) for o in outs]),
            cat([jnp.asarray(o[3]).reshape(-1) for o in outs]), tuple(cat([o[4][j] for o in outs]) for j in range(len(outs[0][4]))))


def post_chunk_for(B):
    """Cosmologies per post pass (post_chunked's rule); a caller that chunks differently overrides it."""
    return E2E_CHUNK












