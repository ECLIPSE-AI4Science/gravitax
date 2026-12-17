"""Late radiation streaming with a switch that depends on k only: the two-phase massless C_l kernel (research, opt-in).

Phase 1 is the full massless system (gravitax.kernel_spec.make_flat_cl). At tau_b(k) the state is mapped by a slice to the four live
states (eta k, delta_c, delta_b, v_b) and phase 2 integrates those four with the radiation densities and velocities filled
algebraically from the metric (gravitax.rsa; Blas, Lesgourgues and Tram 2011). The two phases run as one launch of gradsolve's
two-phase builder (gradsolve.cuda.onelaunch.build_onelaunch): per trajectory phase 1 to t1 = min(tau_b, t_end), the state map,
phase 2 to t_end.

SWITCH RULE. tau_b(k) = max(x / k, t_floor) for k >= k_min, +inf below (no switch). A function of k alone: no cosmology enters, so
the tangents have no jump term and the state map (a slice) has a constant tangent map.

SOURCE RAMP. The saved source of a mode in the window [tau_b - W, tau_b] is
    S = (1 - w) S_full + w S_rsa,      w = smoothstep5((t - tau_b + W) / W),
S_full the full-state formula, S_rsa the RSA formula on the live states. Both are evaluated on the full state in the window (the
full system still runs there). After tau_b the phase-2 source is S_rsa on the four live states, the same function of the same
states, so the saved source is continuous at tau_b. W = 0 is the hard switch (no blend). Before the window (and for k < k_min)
the source is the full-state formula and the saves are bitwise those of the one-phase build.

Why this matters: the save nodes sit at tau0(theta) - chi_j and move with the cosmology; a jump of the saved source at the fixed
tau_b makes C_l(theta) a staircase when a node crosses it (28 Nov record). With the ramp there is no jump to cross.

Save rows have six columns (a, opacity, visibility, exp(-kappa), c_s^2, d ln opacity / d tau): gravitax.rsa.srctab6_extra.

Nothing here is imported by a default path. e2e_kernel reads E2E_STREAM = "t_floor:W" (for example "1000:300") only when it is set.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import jax.numpy as jnp

from gravitax import kernel_spec as K
from gravitax import rsa as R


@dataclass(frozen=True)
class StreamOptions:
    t_floor: float = 1000.0          # earliest switch time [Mpc]
    width: float = 0.0               # source ramp width W [Mpc]; 0 = hard switch
    x: float = R.RSA_X               # k tau at the switch for low k (tau_b = x / k when that is later than the floor)
    k_min: float = R.RSA_KMIN        # no switch below this k [1/Mpc]
    tol2: float = 1.0                # phase 2 runs at the node tolerances times this factor (gradsolve one launch, run(tol2=...))
    ref: bool = False                # reference lane: identity map, phase 2 = the full system (same states and truncation as the lane up to tau_b)

    def __post_init__(self):
        if not (self.width >= 0.0 and self.t_floor > self.width and self.x > 0 and self.k_min > 0 and self.tol2 > 0):
            raise AssertionError(self)

    def switch_times(self, k):
        """Per-mode switch time tau_b: max(x / k, t_floor) for k >= k_min, +inf below. float64, shape of k."""
        k = np.asarray(k, dtype=np.float64)
        return np.where(k >= self.k_min, np.maximum(self.x / k, self.t_floor), np.inf)

    def describe(self):
        return asdict(self)


def parse(spec):
    """'t_floor:W[:x[:k_min[:tol2[:ref]]]]' (for example '1000:300' or '1000:300:200:0.03:0.1') -> StreamOptions; omitted fields keep their
    defaults. ref = 1: the reference lane of the noise-free test (identity state map, full-system phase 2)."""
    a = [float(v) for v in str(spec).split(":")]
    if not (2 <= len(a) <= 6):
        raise AssertionError(f"E2E_STREAM must be t_floor:W[:x[:k_min[:tol2[:ref]]]], got {spec!r}")
    kw = dict(t_floor=a[0], width=a[1])
    if len(a) > 2:
        kw["x"] = a[2]
    if len(a) > 3:
        kw["k_min"] = a[3]
    if len(a) > 4:
        kw["tol2"] = a[4]
    if len(a) > 5:
        kw["ref"] = bool(int(a[5]))
    return StreamOptions(**kw)


def parse_derivative(spec):
    """parse(spec) for the derivative route (GX_GRAD_STREAM): the source ramp is required (W > 0). With W = 0 the saved source jumps at
    tau_b, and a save node tau0(theta) - chi_j crossing tau_b makes C_l(theta) a staircase, whose derivative is not that of the spectra."""
    o = parse(spec)
    if not (o.width > 0.0):
        raise NotImplementedError("This configuration is not available in this release.")
    return o


def smoothstep5(x):
    """x^3 (10 - 15 x + 6 x^2) on [0, 1]: 0 at 0, 1 at 1, zero first and second derivative at both ends."""
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


# THE STATE MAP. Phase 1 (full hierarchy) and phase 2 (four live states) are two primal phases joined by ONE explicit linear map at the
# switch time, a function of k alone: y_stream = phase_map(y_hier) = y_hier[0:4], the matrix [I_4 | 0]. Its tangent is the same map
# (linear, constant), its transpose pads with zeros (what a reverse sweep composes: reverse(phase 2), transpose(map), reverse(phase 1)).
# The stage bodies, the LU, and the attempt and save loop of each phase are gradsolve's, unchanged. Nothing here depends on the state
# or on the cosmological parameters.
N_STREAM = 4


def phase_map(y_hier):
    """The state map at the switch: the four live states (eta k, delta_c, delta_b, v_b) of the full state. Linear and constant."""
    return y_hier[..., :N_STREAM]


def phase_map_tangent(dy_hier):
    """The tangent of phase_map: the same slice (the map is linear and does not depend on the parameters)."""
    return dy_hier[..., :N_STREAM]


def phase_map_transpose(ybar_stream, nvar):
    """The transpose of phase_map: the four cotangents padded with zeros to the full state of length nvar."""
    pad = [(0, 0)] * (jnp.ndim(ybar_stream) - 1) + [(0, int(nvar) - N_STREAM)]
    return jnp.pad(ybar_stream, pad)


_CACHE = {}


def make_streaming(lmaxnr, lmaxg, opts):
    """The functions of the two-phase massless build for make_flat_cl(lmaxnr, lmaxg) (cached).

    ns.sources1(t, y, p, s6)   phase 1's save-row source (six-column rows): the blend in the window, S_full elsewhere
    ns.sources2(t, y4, p, s6)  phase 2's source (rsa.sources6 on the four live states)
    ns.rhs2(t, y4, p, tab)     phase 2's right-hand side (rsa.rhs4)
    ns.remap(t, y, p, tab)     the state map: phase_map(y) = y[0:4] (phase_map_tangent, phase_map_transpose beside it)
    ns.nvar1, ns.nvar2, ns.src_row (6), ns.hier, ns.opts"""
    key = (int(lmaxnr), int(lmaxg), opts)
    if key in _CACHE:
        return _CACHE[key]
    rs = R.make_rsa(lmaxnr, lmaxg)
    hier, nvar, _rhs_bare, src_bare, _ics = K.make_flat_cl(lmaxnr, lmaxg)
    xk, tf, W, km = float(opts.x), float(opts.t_floor), float(opts.width), float(opts.k_min)

    def sources_full6(t, y, p, s6):
        return src_bare(t, y, p, s6[:4])

    def sources_blend6(t, y, p, s6):
        k = p[0]
        tb = jnp.maximum(xk / k, tf)
        w = smoothstep5(jnp.clip((t - (tb - W)) / W, 0.0, 1.0))
        s_full = src_bare(t, y, p, s6[:4])
        s_rsa = rs.sources6(t, y, p, s6)
        use = (k >= km) & (t > tb - W)
        return jnp.where(use, (1.0 - w) * s_full + w * s_rsa, s_full)

    def remap(t, y, p, tab):                 # gradsolve's remap signature; the map itself is phase_map
        return phase_map(y)

    ns = type("StreamNS", (), {})()
    ns.sources1 = sources_full6 if W == 0.0 else sources_blend6
    ns.sources_full6 = sources_full6
    ns.sources2 = rs.sources6
    ns.rhs2 = rs.rhs4
    ns.remap = remap
    ns.nvar1, ns.nvar2, ns.src_row, ns.hier, ns.opts, ns.rsa = nvar, 4, R.SRC_ROW6, hier, opts, rs
    _CACHE[key] = ns
    return ns


def build_phase2(C, ns, *, device, residual_check, lu_reciprocal=None, **extra):
    """The phase-2 kernel handle: four states, the gravitax controller with the norm over all four and no psi guard, live saves,
    six-column rows. residual_check and lu_reciprocal as the phase-1 build's."""
    from gravitax.kernel_spec import TAB_LEN
    kw = dict(controller="gravitax", norm_idx=tuple(range(4)), live=True, dense_prune=True, residual_check=residual_check)
    if lu_reciprocal:
        kw["lu_reciprocal"] = lu_reciprocal
    kw.update(extra)
    return C.build(ns.rhs2, ns.nvar2, 7, TAB_LEN, sources=ns.sources2, src_row=ns.src_row, device=device, **kw)


def combine_status(o):
    """One status per trajectory from the one-launch outputs: phase 1's, else phase 2's (-1 not switched, -2 phase 1 failed -> 0)."""
    import jax.numpy as jnp_
    return jnp_.where(o["status1"] != 0, o["status1"], jnp_.maximum(o["status2"], 0))


# ---- the tangent (derivative) launch ------------------------------------------------------------------------------------------------
def tangent_pair(C, OL, E, KS, nt, build_cl_def, opts, warp_field=None):
    """(onelaunch tangent handle, namespace) for the derivative route: phase 1 = the route's tangent build (its options `build_cl_def`)
    with the blend source and six-column rows, phase 2 = the four live states with the same controller family, one launch
    (gradsolve.cuda.onelaunch.build_onelaunch_tan). warp_field 'matvec' | 'code': both phases on the warp layout (one warp per trajectory,
    every direction; pass the route's warp twin options, gravitax.gpu.tangent_layout.build_warp's build_kw, as build_cl_def). opts.ref:
    identity map and full-system phase 2 (the reference lane of the noise-free test)."""
    ns = make_streaming(E.NU_LMAX, E.PHOTON_LMAX, opts)
    lay = {} if warp_field is None else dict(layout="warp", warp_field=warp_field)
    if warp_field is not None:        # the warp layout takes no cpu_threads (host emulation runs one trajectory per call of its core)
        build_cl_def = {k: v for k, v in build_cl_def.items() if k != "cpu_threads"}
    h1 = C.build(E.RHS_C, E.NVAR_C, 7, KS.TAB_LEN, **dict(build_cl_def, sources=ns.sources1, src_row=ns.src_row), **lay)
    if opts.ref:
        h2, remap = h1, (lambda t, y, p, tab: y)
    else:
        kw2 = dict(controller="gravitax", norm_idx=tuple(range(4)), live=True, dense_prune=True, tangents=nt, sources=ns.sources2,
                   src_row=ns.src_row, device=build_cl_def["device"], residual_check=build_cl_def["residual_check"],
                   lu_reciprocal=build_cl_def.get("lu_reciprocal", True))
        for key in ("tan_check", "fuse_start"):          # as phase 1 (the per-thread route sets both; the warp twin sets neither)
            if key in build_cl_def:
                kw2[key] = build_cl_def[key]
        if build_cl_def.get("cpu_threads"):
            kw2["cpu_threads"] = True
        # phase 2's right-hand side (the algebraic fill and the z fixed point) is not homogeneous linear in y: its warp build takes warp_field='code'
        h2 = C.build(ns.rhs2, 4, 7, KS.TAB_LEN, **kw2, **({} if warp_field is None else dict(layout="warp", warp_field="code")))
        remap = ns.remap
    return OL.build_onelaunch_tan(h1, h2, remap), ns


def extra6(tab, t_save, tab_dot, t_dot):
    """The two extra save-row columns of rsa.srctab6_extra and their tangents along the NT directions: ((B, NS, 2), (NT, B, NS, 2))."""
    import jax
    f = lambda tb, ts: R.srctab6_extra(tb, ts)                                 # noqa: E731
    val = jax.vmap(f)(tab, t_save)
    dval = jax.vmap(lambda td, tsd: jax.vmap(lambda tb, ts, a, b: jax.jvp(f, (tb, ts), (a, b))[1])(tab, t_save, td, tsd))(tab_dot, t_dot)
    return val, dval


def _local_order(order, n, traj):
    """The schedule of one launch: "k" when order is None; else the route's order (an int array over the n flattened trajectories, -1 =
    idle slot) restricted to the launch's trajectories `traj` (None = all n) and renumbered to their positions in it. The schedule does not
    change any trajectory's arithmetic (outputs come back in the caller's order)."""
    if order is None:
        return "k"
    o = np.asarray(order, dtype=np.int64).reshape(-1)
    o = o[o >= 0]
    if traj is None:
        return jnp.asarray(o, jnp.int32)
    loc = np.full(n, -1, dtype=np.int64)
    loc[np.asarray(traj, dtype=np.int64)] = np.arange(len(traj))
    lo = loc[o]
    return jnp.asarray(lo[lo >= 0], jnp.int32)


def _launch_flat(oh, opts, pr, kt, B, *, nk, nv, t0, rtol, atol, k_nodes, block, max_steps, t_end, traj, prep=None, order=None):
    """The launch on the flattened trajectories j = b * nk + k, or on the subset `traj` (an index array): (S (m, NS, 5), dS (NT, m, NS, 5),
    counts dict of (m,) arrays). prep: the cosmology-level arrays shared by the launches of one call (extra6 and its tangent). order: the
    route's launch order over all n trajectories (None: "k"), see _local_order. counts["tflagged"]: per trajectory, the number of tangent
    statuses in {1, 2, 3} over the NT directions and both phases (the default route's tstatus_flagged count)."""
    import jax.numpy as jnp
    n = B * nk
    if prep is None:
        prep = _prep(pr, kt, B, nk)
    sel = jnp.arange(n) if traj is None else jnp.asarray(traj, dtype=jnp.int32)
    group_all = jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk)
    te_all = jnp.repeat(pr["t_save"][:, -1], nk) if t_end is None else jnp.full((n,), float(t_end))
    dt_end_all = kt["t_save_dot"][:, group_all, -1] if t_end is None else jnp.zeros_like(kt["t_save_dot"][:, group_all, -1])
    sw_all = jnp.tile(jnp.asarray(opts.switch_times(np.asarray(k_nodes))), B)
    switching = (sw_all < te_all)[sel]
    te, dt_end = te_all[sel], dt_end_all[:, sel]
    inp = oh.prepare(pr["y0"].reshape(n, nv)[sel], pr["p"].reshape(n, 7)[sel], t0=jnp.tile(jnp.asarray(t0), B)[sel], t_switch=sw_all[sel],
                     t_end=te, rtol=jnp.tile(jnp.asarray(rtol), B)[sel], atol=jnp.tile(jnp.asarray(atol), B)[sel], tab=pr["tab"],
                     group=group_all[sel], save_times=pr["t_save"], srctab=prep["src6"], live=pr["live"].astype(jnp.int32),
                     dy0=kt["y0_dot"][:, sel], dparams=kt["p_dot"][:, sel], dtab=kt["tab_dot"], dsrctab=prep["dsrc6"],
                     dsave_times=kt["t_save_dot"], dt1=jnp.where(switching[None], 0.0, dt_end), dt_end=dt_end,
                     order=_local_order(order, n, traj))
    o = oh.run(inp, max_steps=max_steps, block=block, **({"tol2": opts.tol2} if opts.tol2 != 1.0 else {}))
    cnt = {k: np.asarray(o[k]) for k in ("n_acc1", "n_rej1", "n_acc2", "n_rej2", "status1", "status2")}
    cnt.update(n_acc=cnt["n_acc1"] + np.maximum(cnt["n_acc2"], 0), n_rej=cnt["n_rej1"] + np.maximum(cnt["n_rej2"], 0),
               status=np.where(cnt["status1"] != 0, cnt["status1"], np.maximum(cnt["status2"], 0)),
               tflagged=sum(np.isin(np.asarray(o[k]), (1, 2, 3)).sum(0) for k in ("tstatus1", "tstatus2")).astype(np.int64))
    return jnp.asarray(o["S"]), jnp.asarray(o["dS"]), cnt


def _prep(pr, kt, B, nk):
    import jax.numpy as jnp
    ex, dex = extra6(pr["tab"], pr["t_save"], kt["tab_dot"], kt["t_save_dot"])
    return dict(src6=jnp.concatenate([pr["src"], ex], -1), dsrc6=jnp.concatenate([kt["src_dot"], dex], -1))


def tangent_launch(oh, opts, pr, kt, B, *, nk, nv, t0, rtol, atol, k_nodes, block=64, max_steps=16384, t_end=None, oh_slow=None,
                   slow_traj=None, block_slow=32, order=None):
    """One call of the two-phase tangent kernel for B cosmologies: pr and kt as gravitax.gpu.pre_tangents.kernel_tangents returns them
    (four-column save rows), rtol / atol / t0 per node (nk,), k_nodes (nk,). Returns (S (B, nk, NS, 5), dS (NT, B, nk, NS, 5), counts dict
    of (B, nk) arrays). t_end: a scalar to end every trajectory there instead of at the last save (the attempts-by-era measurement).
    oh_slow, slow_traj: the hybrid split of the derivative route: the trajectories `slow_traj` (flattened indices, the slowest modes) run
    on the handle oh_slow (the warp layout), the others on oh, as two launches one after the other, each trajectory unchanged by the split.
    order: the route's launch order over the B * nk trajectories (gravitax.gpu.tangent_layout.launch_order or the hybrid's order), applied
    to each launch restricted to its trajectories; None: "k". The counts carry "tflagged" (see _launch_flat)."""
    import jax.numpy as jnp
    n = B * nk
    kw = dict(opts=opts, pr=pr, kt=kt, B=B, nk=nk, nv=nv, t0=t0, rtol=rtol, atol=atol, k_nodes=k_nodes, max_steps=max_steps, t_end=t_end,
              order=order)
    prep = _prep(pr, kt, B, nk)
    nt_ = kt["y0_dot"].shape[0]
    if slow_traj is None:
        S, dS, cnt = _launch_flat(oh, block=block, traj=None, prep=prep, **kw)
        return S.reshape(B, nk, -1, 5), dS.reshape(nt_, B, nk, -1, 5), {k: v.reshape(B, nk) for k, v in cnt.items()}
    slow = np.asarray(slow_traj, dtype=np.int64)
    rest = np.setdiff1d(np.arange(n), slow)
    S1, dS1, c1 = _launch_flat(oh_slow, block=block_slow, traj=slow, prep=prep, **kw)
    S2, dS2, c2 = _launch_flat(oh, block=block, traj=rest, prep=prep, **kw)
    S = jnp.zeros((n,) + S2.shape[1:], S2.dtype).at[slow].set(S1).at[rest].set(S2)
    dS = jnp.zeros((nt_, n) + dS2.shape[2:], dS2.dtype).at[:, slow].set(dS1).at[:, rest].set(dS2)
    cnt = {}
    for k in c1:
        v = np.empty(n, dtype=c1[k].dtype); v[slow] = c1[k]; v[rest] = c2[k]; cnt[k] = v.reshape(B, nk)
    return S.reshape(B, nk, -1, 5), dS.reshape(nt_, B, nk, -1, 5), cnt
