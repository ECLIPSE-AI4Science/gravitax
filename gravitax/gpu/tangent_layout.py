"""Opt-in warp layout of the C_l derivative kernel at small batches.

GX_GRAD_KERNEL_LAYOUT=warp (unset: the default build and call are unchanged), with
  GX_GRAD_KERNEL_WARP_FIELD  'matvec' (default) | 'code'   the warp layout's field of the right-hand side (as e2e_kernel's E2E_KERNEL_WARP_FIELD)
  GX_GRAD_KERNEL_BMAX        default 1: the warp build is used for batches B <= BMAX, the default build above it
  GX_GRAD_KERNEL_BLOCK       default 32: threads per block of the warp launch (the default launches use block 128)
Mirrors e2e_kernel.py's KLAYOUT_KW (layout='warp', warp_field=...) and its block.
The build keeps the route's other options (fmad, live, dense_prune, residual check, psi guard, lu_reciprocal, src_dtype); the warp code agrees with the per-thread code (bitwise with fmad off).
"""
import os

import numpy as np


def config(env=None):
    """None when GX_GRAD_KERNEL_LAYOUT is unset; else dict(layout, warp_field, bmax, block)."""
    env = os.environ if env is None else env
    lay = env.get("GX_GRAD_KERNEL_LAYOUT") or ""
    if not lay:
        return None
    if not (lay == "warp"):
        raise AssertionError(f"GX_GRAD_KERNEL_LAYOUT must be 'warp' (or unset), got {lay!r}")
    wf = env.get("GX_GRAD_KERNEL_WARP_FIELD") or "matvec"
    if not (wf in ("matvec", "code")):
        raise AssertionError(wf)
    bmax, block = int(env.get("GX_GRAD_KERNEL_BMAX") or 1), int(env.get("GX_GRAD_KERNEL_BLOCK") or 32)
    if not (bmax >= 1 and block >= 1):
        raise AssertionError((bmax, block))
    return dict(layout=lay, warp_field=wf, bmax=bmax, block=block)


def per_thread_kw(build_kw, env=None):
    """The kwargs of the per-thread (default) tangent C_l build. GX_GRAD_SHARED_PRIMAL=1 (opt-in; unset = build_kw unchanged, the same object): adds shared_primal=True, so that one thread
    carries all NT tangent directions with ONE primal instead of each of the NT threads computing it (the tangents do not enter the step-error norm, tan_errnorm=False, so the
    steps are the primal's either way). Never passed to the warp build (build_warp is given the unmodified build_kw)."""
    env = os.environ if env is None else env
    sp = env.get("GX_GRAD_SHARED_PRIMAL") or ""
    if not (sp in ("", "0", "1")):
        raise AssertionError(f"GX_GRAD_SHARED_PRIMAL must be 1 (or unset), got {sp!r}")
    return build_kw if sp != "1" else dict(build_kw, shared_primal=True)


def build_warp(C, rhs, nv, n_par, tab_len, build_kw, cfg, tan_kw=None):
    """The warp twin of the tangent build: C.build(rhs, nv, n_par, tab_len, **build_kw, layout='warp', warp_field=...). tan_kw (the
    per-thread build's kernel_kw): its tan_check is passed to the warp twin too, when the engine's warp build accepts it (gradsolve
    0.6.1 and later); an engine that refuses tan_check on warp builds (0.6.0: ValueError naming tan_check) gets the build without it.
    tan_check only changes which tangent stage solves are tested, not the values."""
    return with_tan_check(lambda kw: C.build(rhs, nv, n_par, tab_len, **kw, layout=cfg["layout"], warp_field=cfg["warp_field"]),
                          build_kw, tan_kw)


def with_tan_check(build, build_kw, tan_kw):
    """build(kwargs) with the per-thread build's tan_check (tan_kw = kernel_kw()) added to build_kw; when the engine refuses tan_check
    for that build (gradsolve 0.6.0 on the warp layout: a ValueError naming tan_check), build(build_kw) as before. No tan_check in
    tan_kw: build(build_kw). Used by the warp twin (build_warp) and the streaming warp pair (gpu_api_grad, GX_GRAD_STREAM). tan_check
    only changes which tangent stage solves are tested, not the values."""
    if tan_kw and "tan_check" in tan_kw:
        try:
            return build(dict(build_kw, tan_check=tan_kw["tan_check"]))
        except ValueError as e:
            if "tan_check" not in str(e):
                raise
    return build(build_kw)


def choose(h_default, h_warp, cfg, B, default_block=128):
    """(handle, block) of the tangent call at batch B: the warp build (block cfg['block']) when configured and B <= bmax, else the default build and block."""
    if h_warp is not None and cfg is not None and B <= cfg["bmax"]:
        return h_warp, cfg["block"]
    return h_default, default_block


# ---- Kernel levers (opt-in; every variable unset: the default builds, blocks and launch order are unchanged) ----
# GX_GRAD_TAN_CHECK / GX_GRAD_TAN_FUSE need a gradsolve engine that provides tan_check / fuse_start; the others work on any engine.
#   GX_GRAD_TAN_CHECK          off | last: residual test of the tangent stage solves on none / stage 8 only (tan_check; outputs unchanged)
#   GX_GRAD_TAN_FUSE           1: fuse_start=True (primal f, J and df/dt of each attempt from one evaluation; CPU bitwise)
#   GX_GRAD_KERNEL_PT_BLOCK    "B1:blk1,B2:blk2,...": per-thread (and shared-primal) launch block for B <= Bi (first match in
#                              ascending Bi), else 128
#   GX_GRAD_SHARED_PRIMAL_BMIN N: a shared-primal twin of the per-thread build, used at B >= N (GX_GRAD_SHARED_PRIMAL=1 keeps its
#                              meaning: shared primal at every per-thread B)
#   GX_GRAD_KERNEL_ORDER       kdesc | lpt: launch order of the trajectories (prepare_device order=permutation; outputs come back in
#                              the caller's order, bitwise): k descending, or longest first by per-mode attempts from
#   GX_GRAD_KERNEL_COST        an npz with per-mode n_acc and n_rej (length NK, the k nodes in order)
_CHECKS = ("off", "last")


def kernel_kw(env=None):
    """Extra kwargs of the per-thread / shared-primal tangent C_l builds ({} when unset). The warp twin takes their tan_check only
    (build_warp's tan_kw)."""
    env = os.environ if env is None else env
    out = {}
    chk = env.get("GX_GRAD_TAN_CHECK") or ""
    if not (chk in ("",) + _CHECKS):
        raise AssertionError(f"GX_GRAD_TAN_CHECK must be off or last (or unset), got {chk!r}")
    if chk:
        out["tan_check"] = chk
    fu = env.get("GX_GRAD_TAN_FUSE") or ""
    if not (fu in ("", "0", "1")):
        raise AssertionError(f"GX_GRAD_TAN_FUSE must be 1 (or unset), got {fu!r}")
    if fu == "1":
        out["fuse_start"] = True
    if tan_late_on(env):
        out["tan_late"] = True
    return out


# ---- late-start tangents (opt-in; unset = the default builds and calls, bitwise) ----
# Needs a gradsolve engine with tan_late builds and prepare_device(tan_start=).
#   GX_GRAD_TAN_LATE=1       tan_late=True on the per-thread and shared-primal C_l tangent builds (kernel_kw). Alone (no GX_GRAD_TAN_START) every direction starts at -inf: the same numbers as without it.
#   GX_GRAD_TAN_START        "dir:a,dir:a,...": direction dir (one of TAN_LATE_DIRS) skips its tangent on accepted steps ending at or before the
#                            conformal time tau(a) of each cosmology (radiation + matter, below); the others start at -inf. Directions the run does not
#                            compute (e.g. tau_reion with GX_GRAD_DIRS=nt3) are ignored. Starts in use: tau_reion a = 0.02, h a = 5e-5; none for omega_b, omega_c.
#   tau(a) = (-B + sqrt(B^2 + 4 A a)) / (2 A) Mpc, A = omega_m / (4 c^2), B = sqrt(omega_r) / c, c = 2997.92458, omega_r = 4.18e-5 (massless),
#   omega_m = omega_b h^2 + omega_c h^2 of the cosmology (a = A tau^2 + B tau for radiation + matter).
TAN_LATE_DIRS = ("omega_b_h2", "omega_c_h2", "h", "tau_reion")
C_TAU = 2997.92458
OMEGA_R_TAU = 4.18e-5


def tan_late_on(env=None):
    env = os.environ if env is None else env
    v = env.get("GX_GRAD_TAN_LATE") or ""
    if not (v in ("", "0", "1")):
        raise AssertionError(f"GX_GRAD_TAN_LATE must be 1 (or unset), got {v!r}")
    if not (v == "1" or not (env.get("GX_GRAD_TAN_START") or "")):
        raise AssertionError("GX_GRAD_TAN_START needs GX_GRAD_TAN_LATE=1")
    return v == "1"


def tan_start_spec(env=None):
    """GX_GRAD_TAN_START parsed: {direction: a_start} ({} when unset)."""
    env = os.environ if env is None else env
    spec = (env.get("GX_GRAD_TAN_START") or "").strip()
    out = {}
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        d, _, a = part.partition(":")
        d = d.strip()
        if not (d in TAN_LATE_DIRS):
            raise AssertionError(f"GX_GRAD_TAN_START: unknown direction {d!r} (one of {TAN_LATE_DIRS})")
        a = float(a)
        if not (0.0 < a < 1.0):
            raise AssertionError(f"GX_GRAD_TAN_START: a must be in (0, 1), got {a!r} for {d}")
        if not (d not in out):
            raise AssertionError(f"GX_GRAD_TAN_START names {d} twice")
        out[d] = a
    return out


def tau_of_a(a, omega_m, omega_r=OMEGA_R_TAU):
    """Conformal time (Mpc) at scale factor a for radiation + matter (the formula used for the starts)."""
    om = np.asarray(omega_m, np.float64)
    A, Bc = om / (4.0 * C_TAU ** 2), np.sqrt(omega_r) / C_TAU
    return (-Bc + np.sqrt(Bc * Bc + 4.0 * A * a)) / (2.0 * A)


def tan_start(dirs, omega_b_h2, omega_c_h2, nk, env=None):
    """prepare_device's tan_start for the C_l tangent call: (NT, B * nk) float64 in the CALLER's trajectory order (cosmology-major,
    trajectory b * nk + k, as the GPU derivative route's group = repeat(arange(B), nk)); -inf for a direction without a start. None when GX_GRAD_TAN_START names
    no direction of dirs (the call then omits tan_start: the engine's default, every direction from -inf)."""
    spec = {d: a for d, a in tan_start_spec(env).items() if d in tuple(dirs)}
    if not spec:
        return None
    om = np.asarray(omega_b_h2, np.float64) + np.asarray(omega_c_h2, np.float64)
    ts = np.full((len(dirs), om.size * int(nk)), -np.inf)
    for i, d in enumerate(dirs):
        if d in spec:
            ts[i] = np.repeat(tau_of_a(spec[d], om), int(nk))
    return ts


def pt_block(B, env=None, default=128):
    """Launch block of the per-thread / shared-primal tangent call at batch B (GX_GRAD_KERNEL_PT_BLOCK), else default."""
    env = os.environ if env is None else env
    spec = env.get("GX_GRAD_KERNEL_PT_BLOCK") or ""
    if not spec:
        return default
    rules = sorted((int(a), int(b)) for a, b in (r.split(":") for r in spec.split(",") if r))
    if not (all(b >= 1 for _, b in rules)):
        raise AssertionError(spec)
    for bmax, blk in rules:
        if B <= bmax:
            return blk
    return default


def sp_bmin(env=None):
    """GX_GRAD_SHARED_PRIMAL_BMIN as an int, or None when unset."""
    env = os.environ if env is None else env
    v = env.get("GX_GRAD_SHARED_PRIMAL_BMIN") or ""
    if not v:
        return None
    if not ((env.get("GX_GRAD_SHARED_PRIMAL") or "") in ("", "0")):
        raise AssertionError("GX_GRAD_SHARED_PRIMAL_BMIN and GX_GRAD_SHARED_PRIMAL=1 exclude each other")
    if not (int(v) >= 1):
        raise AssertionError(v)
    return int(v)


def choose_pt(h_pt, h_sp, bmin, B):
    """The per-thread handle, or its shared-primal twin at B >= bmin."""
    return h_sp if (h_sp is not None and bmin is not None and B >= bmin) else h_pt


_ORDERS = {}


def launch_order(B, nk, env=None, k_nodes=None):
    """None (keep the route's order) or the int32 permutation of range(B * nk) for prepare_device(order=...);
    trajectory j = b * nk + k as in the GPU derivative route's C_l kernel. Copies of one mode stay adjacent (ties by k, then b). Cached per
    (order, B, nk, cost file). k_nodes (optional; an array or a callable returning it, read on a cache miss only): the
    route's k of each mode, checked against the cost file's "k" when it has one."""
    import numpy as np
    env = os.environ if env is None else env
    kind = env.get("GX_GRAD_KERNEL_ORDER") or ""
    if not kind:
        return None
    if not (kind in ("kdesc", "lpt")):
        raise AssertionError(f"GX_GRAD_KERNEL_ORDER must be kdesc or lpt (or unset), got {kind!r}")
    key = (kind, int(B), int(nk), env.get("GX_GRAD_KERNEL_COST") or "")
    if key not in _ORDERS:
        _ORDERS[key] = _launch_order(kind, B, nk, env, k_nodes)
    return _ORDERS[key]


def _launch_order(kind, B, nk, env, k_nodes):
    import numpy as np
    b = np.repeat(np.arange(B), nk)
    k = np.tile(np.arange(nk), B)
    if kind == "kdesc":
        return np.lexsort((b, -k)).astype(np.int32)
    cost = _cost(env, nk, k_nodes, "GX_GRAD_KERNEL_ORDER=lpt")
    return np.lexsort((b, k, -cost[k])).astype(np.int32)


def _cost(env, nk, k_nodes, who):
    """Per-mode attempts (n_acc + n_rej) of GX_GRAD_KERNEL_COST, length nk; checked against the route's k nodes when the file has "k"."""
    import numpy as np
    path = env.get("GX_GRAD_KERNEL_COST") or ""
    if not (path):
        raise AssertionError(f"{who} needs GX_GRAD_KERNEL_COST (npz with n_acc and n_rej per mode)")
    z = np.load(path)
    cost = (np.asarray(z["n_acc"]) + np.asarray(z["n_rej"])).astype(np.float64)
    if not (cost.shape == (nk,)):
        raise AssertionError((cost.shape, nk))
    if k_nodes is not None and "k" in z.files:
        kn = np.asarray(k_nodes() if callable(k_nodes) else k_nodes, dtype=np.float64).reshape(-1)
        if not (np.allclose(kn, np.asarray(z["k"], np.float64), rtol=1e-10, atol=0.0)):
            raise AssertionError("cost file modes differ from the route's k nodes")
    return cost


# ---- Hybrid layout at small batches (opt-in; unset = nothing here runs, bitwise) ----
# Needs gradsolve.cuda.tan_hybrid; CUDA kernel device only.
#   GX_GRAD_KERNEL_HYBRID       M >= 1: at batches B <= GX_GRAD_KERNEL_HYBRID_BMAX, every cosmology's copy of the M modes with the
#                               most attempts in GX_GRAD_KERNEL_COST runs on the warp layout (one warp per trajectory: the primal
#                               once and every direction, the stage algebra over the lanes) and the other modes on the per-thread
#                               build, in ONE launch (gradsolve.cuda.tan_hybrid: nW = B x M warp blocks first, then the per-thread
#                               (mode, direction) items; block 32). The per-thread modes in LPT order by the same cost file. Each
#                               trajectory runs its own build's code; outputs come back in the caller's order.
#   GX_GRAD_KERNEL_HYBRID_BMAX  default 16
#   The warp role's field: GX_GRAD_KERNEL_WARP_FIELD (matvec by default), as the warp layout. The per-thread role is H_CL (with
#   the tan-kern build options); the warp role is built from the unmodified build kwargs, as build_warp. Needs the per-thread
#   mapping (not GX_GRAD_SHARED_PRIMAL=1); GX_GRAD_SHARED_PRIMAL_BMIN, if set, must exceed the hybrid's BMAX.
_NW_SHIFT = 20      # gradsolve.cuda.tan_hybrid.NW_SHIFT: the run() block attribute is 32 + (nW << 20)


def hybrid_config(env=None):
    """None when GX_GRAD_KERNEL_HYBRID is unset; else dict(m, bmax, warp_field)."""
    env = os.environ if env is None else env
    v = env.get("GX_GRAD_KERNEL_HYBRID") or ""
    if not v:
        return None
    m = int(v)
    if not (m >= 1):
        raise AssertionError(f"GX_GRAD_KERNEL_HYBRID must be a number of modes >= 1 (or unset), got {v!r}")
    if not (env.get("GX_GRAD_KERNEL_COST")):
        raise AssertionError("GX_GRAD_KERNEL_HYBRID needs GX_GRAD_KERNEL_COST (npz with n_acc and n_rej per mode)")
    if not ((env.get("GX_GRAD_SHARED_PRIMAL") or "") in ("", "0")):
        raise AssertionError("GX_GRAD_KERNEL_HYBRID needs the per-thread build (not GX_GRAD_SHARED_PRIMAL=1)")
    bmax = int(env.get("GX_GRAD_KERNEL_HYBRID_BMAX") or 16)
    if not (bmax >= 1):
        raise AssertionError(bmax)
    spb = sp_bmin(env)
    if not (spb is None or spb > bmax):
        raise AssertionError(f"GX_GRAD_SHARED_PRIMAL_BMIN ({spb}) must exceed GX_GRAD_KERNEL_HYBRID_BMAX ({bmax})")
    wf = env.get("GX_GRAD_KERNEL_WARP_FIELD") or "matvec"
    if not (wf in ("matvec", "code")):
        raise AssertionError(wf)
    return dict(m=m, bmax=bmax, warp_field=wf)


def build_hybrid(C, rhs, nv, n_par, tab_len, build_kw, h_pt, cfg):
    """(hybrid handle, its warp-role build): the warp twin C.build(..., **build_kw, layout='warp', warp_field=...) composed with the
    per-thread handle h_pt by gradsolve.cuda.tan_hybrid.build_hybrid (CUDA)."""
    from gradsolve.cuda import tan_hybrid as TH
    if not (TH.NW_SHIFT == _NW_SHIFT):
        raise AssertionError((TH.NW_SHIFT, _NW_SHIFT))
    h_w = C.build(rhs, nv, n_par, tab_len, **build_kw, layout="warp", warp_field=cfg["warp_field"])
    return TH.build_hybrid(h_pt, h_w), h_w


_HYB = {}


def hybrid_launch(B, nk, cfg, env=None, k_nodes=None):
    """None (no hybrid at this B) or (order, block, nW): the int32 permutation of range(B * nk) for prepare_device(order=...)
    (trajectory j = b * nk + k as in the route's C_l kernel; the M slowest modes' trajectories first, mode by mode, then the others
    in LPT order), the run() block attribute and nW = B x M. Cached per (B, nk, M, cost file)."""
    import numpy as np
    if cfg is None or B > cfg["bmax"]:
        return None
    env = os.environ if env is None else env
    key = (int(B), int(nk), cfg["m"], env.get("GX_GRAD_KERNEL_COST") or "")
    if key not in _HYB:
        cost = _cost(env, nk, k_nodes, "GX_GRAD_KERNEL_HYBRID")
        m = cfg["m"]
        if not (m < nk):
            raise AssertionError((m, nk))
        b = np.repeat(np.arange(B), nk)
        k = np.tile(np.arange(nk), B)
        slow = np.argsort(-cost, kind="stable")[:m]
        w = np.asarray([bb * nk + int(kk) for kk in slow for bb in range(B)], dtype=np.int64)
        lpt = np.lexsort((b, k, -cost[k]))
        rest = lpt[~np.isin(lpt, w)]
        perm = np.concatenate([w, rest]).astype(np.int32)
        if not (perm.size == B * nk and np.unique(perm).size == perm.size):
            raise AssertionError
        nw = int(B * m)
        _HYB[key] = (perm, 32 + (nw << _NW_SHIFT), nw)
    return _HYB[key]