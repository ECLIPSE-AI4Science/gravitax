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
    assert lay == "warp", f"GX_GRAD_KERNEL_LAYOUT must be 'warp' (or unset), got {lay!r}"
    wf = env.get("GX_GRAD_KERNEL_WARP_FIELD") or "matvec"
    assert wf in ("matvec", "code"), wf
    bmax, block = int(env.get("GX_GRAD_KERNEL_BMAX") or 1), int(env.get("GX_GRAD_KERNEL_BLOCK") or 32)
    assert bmax >= 1 and block >= 1, (bmax, block)
    return dict(layout=lay, warp_field=wf, bmax=bmax, block=block)


def per_thread_kw(build_kw, env=None):
    """The kwargs of the per-thread (default) tangent C_l build. GX_GRAD_SHARED_PRIMAL=1 (opt-in; unset = build_kw unchanged, the same object): adds shared_primal=True, so that one thread
    carries all NT tangent directions with ONE primal instead of each of the NT threads computing it (the tangents do not enter the step-error norm, tan_errnorm=False, so the
    steps are the primal's either way). Never passed to the warp build (build_warp is given the unmodified build_kw)."""
    env = os.environ if env is None else env
    sp = env.get("GX_GRAD_SHARED_PRIMAL") or ""
    assert sp in ("", "0", "1"), f"GX_GRAD_SHARED_PRIMAL must be 1 (or unset), got {sp!r}"
    return build_kw if sp != "1" else dict(build_kw, shared_primal=True)


def build_warp(C, rhs, nv, n_par, tab_len, build_kw, cfg):
    """The warp twin of the tangent build: C.build(rhs, nv, n_par, tab_len, **build_kw, layout='warp', warp_field=...)."""
    return C.build(rhs, nv, n_par, tab_len, **build_kw, layout=cfg["layout"], warp_field=cfg["warp_field"])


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
    """Extra kwargs of the per-thread / shared-primal tangent C_l builds (never the warp twin): {} when unset."""
    env = os.environ if env is None else env
    out = {}
    chk = env.get("GX_GRAD_TAN_CHECK") or ""
    assert chk in ("",) + _CHECKS, f"GX_GRAD_TAN_CHECK must be off or last (or unset), got {chk!r}"
    if chk:
        out["tan_check"] = chk
    fu = env.get("GX_GRAD_TAN_FUSE") or ""
    assert fu in ("", "0", "1"), f"GX_GRAD_TAN_FUSE must be 1 (or unset), got {fu!r}"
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
    assert v in ("", "0", "1"), f"GX_GRAD_TAN_LATE must be 1 (or unset), got {v!r}"
    assert v == "1" or not (env.get("GX_GRAD_TAN_START") or ""), "GX_GRAD_TAN_START needs GX_GRAD_TAN_LATE=1"
    return v == "1"


def tan_start_spec(env=None):
    """GX_GRAD_TAN_START parsed: {direction: a_start} ({} when unset)."""
    env = os.environ if env is None else env
    spec = (env.get("GX_GRAD_TAN_START") or "").strip()
    out = {}
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        d, _, a = part.partition(":")
        d = d.strip()
        assert d in TAN_LATE_DIRS, f"GX_GRAD_TAN_START: unknown direction {d!r} (one of {TAN_LATE_DIRS})"
        a = float(a)
        assert 0.0 < a < 1.0, f"GX_GRAD_TAN_START: a must be in (0, 1), got {a!r} for {d}"
        assert d not in out, f"GX_GRAD_TAN_START names {d} twice"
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
    assert all(b >= 1 for _, b in rules), spec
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
    assert (env.get("GX_GRAD_SHARED_PRIMAL") or "") in ("", "0"), "GX_GRAD_SHARED_PRIMAL_BMIN and GX_GRAD_SHARED_PRIMAL=1 exclude each other"
    assert int(v) >= 1, v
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
    assert kind in ("kdesc", "lpt"), f"GX_GRAD_KERNEL_ORDER must be kdesc or lpt (or unset), got {kind!r}"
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
    path = env.get("GX_GRAD_KERNEL_COST") or ""
    assert path, "GX_GRAD_KERNEL_ORDER=lpt needs GX_GRAD_KERNEL_COST (npz with n_acc and n_rej per mode)"
    z = np.load(path)
    cost = (np.asarray(z["n_acc"]) + np.asarray(z["n_rej"])).astype(np.float64)
    assert cost.shape == (nk,), (cost.shape, nk)
    if k_nodes is not None and "k" in z.files:
        kn = np.asarray(k_nodes() if callable(k_nodes) else k_nodes, dtype=np.float64).reshape(-1)
        assert np.allclose(kn, np.asarray(z["k"], np.float64), rtol=1e-10, atol=0.0), "cost file modes differ from the route's k nodes"
    return np.lexsort((b, k, -cost[k])).astype(np.int32)
