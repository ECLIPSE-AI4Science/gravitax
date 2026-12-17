"""Two-launch driver of the massive-neutrino fast path on gradsolve's per-thread Rodas5P kernel (cuda_rodas5p).

Kernel builder (C_l build) of the massive-neutrino fast path.
It sits beside e2e_kernel.py so that the massive path
can be called from there; it reads no environment variable.

THE FLOW (per batch of B cosmologies x N_K k-nodes, one trajectory per (cosmology, node)):
  launch 1  the hierarchy build (kernel_spec.make_flat_mnu(lane, n_q, l_max_nu, fluid=False)) on every trajectory,
            from t0 to t1 = min(tau_sw, t_end) (tau_sw = inf where a node does not switch: kernel_spec
            .build_kernel_inputs_mnu_fast's tau_switch, solvers.mnu_switch_times).
  project   kernel_spec.project_flat on the device (jit, vmapped over cosmologies and nodes): launch 1's final state
            -> the fluid state at t1. Differentiable, for the tangent builds.
  launch 2  the fluid build of opts['fluid'] ('ncdmfa': the standard fluid; 'dfa': the dispersive fluid, same
            layout and inputs) on the trajectories of the nodes that MAY switch, a static set: k >= k_fluid
            (and, for a k-dependent trigger, a finite trigger). From t0 = launch 1's t1 to t_end. A trajectory of that
            set that does not switch for its cosmology (trigger / k >= t_end) gets a zero-length launch 2 (t0 = t1 =
            t_end) and takes every save from launch 1.
SAVES. Both launches take the full save grid. Saves outside a launch's window are masked; the driver checks the mask against the expected window
(live saves after launch 1's t1; live saves before launch 2's t0) and merges the two launches:
S = where(t_save <= launch 1's t1, S1, S2): a save at exactly tau_sw belongs to launch 1, as on the JAX path
(solvers._evolve_single_k_mnu). Dead saves (the live mask) are zeros in both launches.
SPLIT CHECK (split_only=True): launch 2 runs the hierarchy build again from launch 1's end state (no projection), so
the split can be checked against one unsplit launch with the fluid off.

TANGENTS. With tangents=NT both layouts are gradsolve's tangent
builds and run() takes the input tangents (directions first): launch 1 gets them as they are, with dt1 = 0 on a
switching trajectory (tau_sw = trigger / k does not depend on the cosmology) and dt_end otherwise; the projection's jvp
carries (dt1, dy1, dp, dtab) through to launch 2's dy0; launch 2 gets dt1 = dt_end on a switching trajectory and 0 on
a zero-length one (its saves come from launch 1). No jump term: the switch time is fixed.
dS is merged as S.
With rsa=True (opt-in) launch 3 is a tangent build too: launch 2 then gets dt1 = 0 where launch 3
runs (it ends at the fixed tau_rsa(k)), launch 3 gets dy0 = the projection of launch 2's final-state tangent (a slice, so
linear), the save-row tangent of its two extra columns by jax.jvp of rsa_mnu.src_extra along (dtab, dt_save), and dt1 = dt_end
(0 on a zero-length launch 3). Its start tau_rsa(k) does not depend on the cosmology: no start-time term.

The C_l build: make_flat_mnu('cl', ...) (photons and polarisation to l 15, massless neutrinos to l 25, n_q bins x
(l_max_nu + 1) moments; 144 / 63 variables at n_q 4, l_max_nu 20), sources (j0, j1, j2, E, weyl), the 7-column save
row (a, opacity, visibility, exp(-kappa), ln rho_nu, ln p_nu, d ln p_nu / d ln a). The build options are those of the
massless C_l build applied to
the new right-hand sides; the residual check stays the registry default (componentwise at every stage) for a
right-hand side without a registered lane unless the caller names one. The P(k) builder adds 'pk' to LANES.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from gravitax import kernel_spec as KS

PSI_COEF = 0.001
IX_THETA2 = 6                                   # photon quadrupole (the psi guard's first index)

# Build defaults per right-hand side (keyword arguments of cuda_rodas5p.build beyond the right-hand side and the sources).
# 'cl': the massless C_l build (e2e_kernel.make_kernel): gravitax
# controller, error norm over y[0..5], psi guard (0.001, Theta_2, N_2) with psi_until 1000 Mpc (psi1000),
# atol weight 1000 on Theta_0 and Theta_1 (E2E_ATOL_WEIGHT=4:1000,5:1000), dense output pruned to the states the
# sources read, live mask over the saves (E2E_KERNEL_LIVE=1).
LANES = {
    "cl": dict(nsrc=5, src_row=KS.SRC_ROW_MNU_FAST, n_params=8,
               build=dict(controller="gravitax", norm_idx=tuple(KS.NORM_IDX), psi_until=1000.0,
                          atol_weight={4: 1000.0, 5: 1000.0}, live=True, dense_prune=True, lu_reciprocal=True)),
    # 'pk' (P(k) builder): the massless P(k) build (the forward call of gradsolve's P(k) tangent setup) applied to
    # make_flat_mnu('pk', ...): gravitax controller, error norm over y[0..3] (matter only), no psi guard, no atol weight,
    # every save live, no dense pruning. Sources (delta_cb, delta_c, delta_b, delta_nu); delta_nu is outside the norm.
    "pk": dict(nsrc=KS.PK_NSRC_MNU, src_row=KS.SRC_ROW_MNU_FAST, n_params=8,
               build=dict(controller="gravitax", norm_idx=tuple(KS.PK_NORM_IDX))),
}


# C_l lane build choice: lu_reciprocal=True on every C_l build (forward, tangent, record; LANES above).
# Forward builds only (TwoLaunch without tangents, lane 'cl'): launch 1 at -maxrregcount=168 and launch 2 at block 64.
# Both leave the arithmetic unchanged. forward_tuning=False restores launch 1's registers and
# the single block.
FORWARD_L1_BUILD = dict(maxrregcount=168)
FORWARD_L2_BLOCK = 64


def build_kwargs(lane, fluid, n_q, l_max_nu, *, lmaxnr=None, nr_fluid=False, **overrides):
    """cuda_rodas5p.build keyword arguments of one layout (the lane's defaults, then `overrides`). nr_fluid: the layout with the
    massless neutrinos as the UFA fluid (launch 2 of opts['nu_ur'] == 'ufa'); the psi guard's indices are the same."""
    L = LANES[lane]
    kw = dict(L["build"])
    if lane == "cl":
        hier = KS.make_flat_mnu(lane, n_q, l_max_nu, fluid, lmaxnr, nr_fluid=nr_fluid)["hier"]
        kw["psi_guard"] = (PSI_COEF, IX_THETA2, int(hier["ix_r"]) + 2)
    kw.update(overrides)
    if kw.get("psi_guard") is None:
        kw.pop("psi_until", None)
    return kw


def describe_build_kwargs(lane, fluid, n_q=4, l_max_nu=20, *, lmaxnr=None, nr_fluid=False, **overrides):
    kw = build_kwargs(lane, fluid, n_q, l_max_nu, lmaxnr=lmaxnr, nr_fluid=nr_fluid, **overrides)
    return {k: (list(v) if isinstance(v, tuple) else ({str(a): b for a, b in v.items()} if isinstance(v, dict) else v))
            for k, v in kw.items()}


def build_layout(lane, n_q, l_max_nu, fluid, *, device="cuda", residual_check=None, tangents=0, lmaxnr=None, nr_fluid=False, **overrides):
    """The kernel handle of one layout (hierarchy: fluid False or 'off'; fluid: True or 'ncdmfa' (the standard fluid), or
    'dfa' (the dispersive fluid)) with its sources. nr_fluid (opt-in, fluid layouts): the massless neutrinos are the UFA fluid too."""
    from gradsolve.cuda import cuda_rodas5p as C
    f = KS.make_flat_mnu(lane, n_q, l_max_nu, fluid, lmaxnr, nr_fluid=nr_fluid)
    kw = build_kwargs(lane, fluid, n_q, l_max_nu, lmaxnr=lmaxnr, nr_fluid=nr_fluid, **overrides)
    if residual_check is not None:
        kw["residual_check"] = residual_check
    # The residual check is passed explicitly ('componentwise' at every stage by default).
    kw.setdefault("residual_check", "componentwise")
    if tangents:
        kw["tangents"] = int(tangents)
    L = LANES[lane]
    return C.build(f["rhs"], f["nvar"], L["n_params"], KS.TAB_MNU_LEN, sources=f["sources"], src_row=L["src_row"],
                   device=device, **kw)


def build_rsa_layout(ns, *, device="cuda", residual_check="componentwise", **overrides):
    """The kernel handle of launch 3 (opt-in RSA, gravitax/rsa_mnu.py): 7 states, norm over the first four, no psi guard,
    9-column save rows, the C_l lane's controller and live mask. overrides: other cuda_rodas5p.build keyword arguments
    (e.g. cpu_threads, precision)."""
    from gradsolve.cuda import cuda_rodas5p as C
    kw = dict(controller="gravitax", norm_idx=tuple(ns.norm_idx), live=True, dense_prune=True, lu_reciprocal=True,
              residual_check=residual_check)
    kw.update(overrides)
    L = LANES["cl"]
    return C.build(ns.rhs, ns.nvar, L["n_params"], KS.TAB_MNU_LEN, sources=ns.sources, src_row=ns.src_row, device=device, **kw)


def switch_set(k_nodes, opts):
    """Static indices of the nodes that may switch (launch 2's nodes): k >= k_fluid and a finite trigger. Empty with
    the fluid off; the same set for every fluid kind ('ncdmfa', 'dfa'). With the opt-in late_switch_tau also every node with
    k < k_fluid (solvers.mnu_switch_times switches them at that fixed time); without it, unchanged."""
    k = np.asarray(k_nodes, dtype=np.float64)
    if opts["fluid"] == "off":
        return np.zeros(0, dtype=np.int64)
    trig = opts["trigger_ktau"]
    if isinstance(trig, float):
        finite = np.ones(k.shape, bool)
    else:
        finite = k >= float(trig[0][0])
    sel = (k >= opts["k_fluid"]) & finite
    if opts.get("late_switch_tau") is not None:
        sel = sel | (k < opts["k_fluid"])
    return np.nonzero(sel)[0]


def _project_batch(lane, n_q, l_max_nu, lmaxnr=None, nr_fluid=False):
    """jit(vmap over cosmologies (tab per cosmology) of vmap over nodes) of kernel_spec.project_flat."""
    one = lambda t, y, p, tab: KS.project_flat(t, y, p, tab, lane, n_q, l_max_nu, lmaxnr, nr_fluid)   # noqa: E731
    return jax.jit(jax.vmap(jax.vmap(one, in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, 0)))


def _is_f32(h):
    """True when the kernel handle was built with precision='float32'."""
    return getattr(h, "precision", "float64") == "float32"


@partial(jax.jit, static_argnames="f32")
def _expected_nan(t_save, t0, t1, live, f32=False):
    """(n, NS) bool: the live saves outside [t0, t1] of each trajectory (t_save (n, NS), t0 / t1 (n,), live (n, NS)).
    f32: the launch was built with precision='float32', whose kernel compares the times after the cast to float32 (gradsolve
    casts every float64 input), so a save that is a few float64 ulps beyond t1 but equals t1 in float32 is written, finite, and
    is inside the window the kernel sees. The window is then compared as the kernel sees it; f32=False (default) is unchanged."""
    if f32:
        t_save, t0, t1 = (jnp.asarray(x).astype(jnp.float32) for x in (t_save, t0, t1))
    out = (t_save < t0[:, None]) | (t_save > t1[:, None])
    return out & live


@partial(jax.jit, static_argnames="f32")
def _pattern(S, t_save, t0, t1, live, status, f32=False):
    """Window-consistency counts of one launch."""
    exp = _expected_nan(t_save, t0, t1, live, f32)
    nan = jnp.any(jnp.isnan(S), axis=-1)
    bad_pattern = jnp.any(nan != exp, axis=1)
    want = jnp.where(jnp.any(exp, axis=1), 4, 0)
    bad_status = status != want
    inside = (~exp)[..., None] & ~jnp.isfinite(S)
    bad_finite = jnp.any(inside, axis=(1, 2))
    return jnp.stack([jnp.sum(bad_pattern), jnp.sum(bad_status), jnp.sum(bad_finite)])


@partial(jax.jit, static_argnames="f32")
def _pattern_rows(S, t_save, t0, t1, live, status, f32=False):
    """_pattern's three checks per mode: (n,) True where the mode's saves, status or finiteness disagree with its window
    (the sums over modes are _pattern's counts, up to modes failing more than one check)."""
    exp = _expected_nan(t_save, t0, t1, live, f32)
    nan = jnp.any(jnp.isnan(S), axis=-1)
    want = jnp.where(jnp.any(exp, axis=1), 4, 0)
    inside = (~exp)[..., None] & ~jnp.isfinite(S)
    return jnp.any(nan != exp, axis=1) | (status != want) | jnp.any(inside, axis=(1, 2))


@partial(jax.jit, static_argnames="f32")
def _pattern_tan(dS, t_save, t0, t1, live, tst, f32=False):
    """Window-consistency counts of the tangents of one launch.
    f32: the launch's primal was built with precision='float32' (opt-in E2E_MNU_TAN_PRIMAL_*): the window as that kernel sees
    it, as in _pattern; f32=False (default) is unchanged."""
    exp = _expected_nan(t_save, t0, t1, live, f32)
    nan = jnp.any(jnp.isnan(dS), axis=(0, -1))
    bad_pattern = jnp.any(nan != exp, axis=1)
    bad_t = (tst >= 1) & (tst <= 3)
    inside = (~exp)[None, ..., None] & ~jnp.isfinite(dS)
    return jnp.stack([jnp.sum(bad_pattern), jnp.sum(bad_t), jnp.sum(jnp.any(inside, axis=(2, 3)))])


def _project_jvp_batch(lane, n_q, l_max_nu, lmaxnr=None, nr_fluid=False):
    """jit: primal and per-direction tangents of the batched projection. Tangent args carry a leading NT axis."""
    f = _project_batch(lane, n_q, l_max_nu, lmaxnr, nr_fluid)

    def one(t, y, p, tab, dt, dy, dp, dtab):
        return jax.jvp(f, (t, y, p, tab), (dt, dy, dp, dtab))
    return jax.jit(lambda t, y, p, tab, dt, dy, dp, dtab: jax.vmap(
        lambda a, b, c, d: one(t, y, p, tab, a, b, c, d)[1])(dt, dy, dp, dtab))


def build_l0_layout(lane, f0, *, device="cuda", residual_check=None, tangents=0, **overrides):
    """The kernel handle of the opt-in early launch 0 (gravitax/mnu_tca_l0.make_l0's dict f0): the lane's build defaults, the psi
    guard on N_2 only with half the coefficient (Theta_2 is not a state; = launch 1's guard term with err(Theta_2) = 0), then
    `overrides` (launch 1's build options, as TwoLaunch passes them)."""
    from gradsolve.cuda import cuda_rodas5p as C
    L = LANES[lane]
    kw = dict(L["build"])
    kw["psi_guard"] = (PSI_COEF / 2.0, int(f0["ix_n2"]), int(f0["ix_n2"]))
    kw.update(overrides)
    if kw.get("psi_guard") is None:
        kw.pop("psi_until", None)
    if residual_check is not None:
        kw["residual_check"] = residual_check
    kw.setdefault("residual_check", "componentwise")
    if tangents:
        kw["tangents"] = int(tangents)
    return C.build(f0["rhs"], f0["nvar"], L["n_params"], KS.TAB_MNU_LEN, sources=f0["sources"], src_row=L["src_row"],
                   device=device, **kw)


def _embed_batch(f0):
    """jit(vmap over cosmologies of vmap over nodes) of mnu_tca_l0's embed (launch 0 -> launch 1 state at tau_0)."""
    return jax.jit(jax.vmap(jax.vmap(f0["embed"], in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, 0)))


def _embed_jvp_batch(f0):
    """jit: per-direction tangents of the batched embedding (tangent args with a leading NT axis)."""
    f = jax.vmap(jax.vmap(f0["embed"], in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, 0))

    def one(t, y, p, tab, dt, dy, dp, dtab):
        return jax.jvp(f, (t, y, p, tab), (dt, dy, dp, dtab))[1]
    return jax.jit(lambda t, y, p, tab, dt, dy, dp, dtab: jax.vmap(
        lambda a, b, c, d: one(t, y, p, tab, a, b, c, d))(dt, dy, dp, dtab))


class TwoLaunch:
    """The two launches for one lane, layout options and node grid. Handles are built once (compiled once).

    lane      'cl'
    opts      massive-neutrino options (solvers.resolve_mnu_options): fluid, trigger_ktau, k_fluid, n_q, l_max_nu
    k_nodes   (N_K,) the k-nodes (the same for every cosmology of a batch)
    device    'cuda' or 'cpu' (gradsolve's CPU build)
    split_only  launch 2 = the hierarchy build from launch 1's end state, on the nodes that would switch with the fluid
              on (opts['fluid'] must be 'ncdmfa' or 'dfa' to name them); the save-split check
    build     extra cuda_rodas5p.build keyword arguments for both layouts (e.g. residual_check, cpu_threads)
    tangents  NT > 0: tangent builds of both layouts (run() then takes `tan`, see _run)
    block2    tangent builds only (opt-in; E2E_MNU_TAN_BLOCK_L2): the thread-block size of launch 2's run
              call; None = launch 2 runs at `block` (launch 1's). Not a build option: the engine's run()
              argument. With forward builds the forward tuning's block 64 applies and block2 must stay None
    l1_build  extra cuda_rodas5p.build keyword arguments for launch 1's build ONLY (opt-in; MNU_KERNEL_L1_PRECISION=float32 passes precision='float32');
              None = none. Launch 1's saves and final state then come back in that precision (_run casts them to float64)
    forward_maxrreg  forward builds only (opt-in; MNU_KERNEL_L1_MAXRREG): launch 1's compiler register cap instead of the default 168; 0 = no cap;
              None = 168
    l2_build  extra cuda_rodas5p.build keyword arguments for launch 2's build ONLY (opt-in; MNU_KERNEL_L2_PRECISION=float32 passes
              precision='float32'); None = none. Launch 2's saves then come back in that precision (the merge
              promotes them to float64)
    maxrreg_l1  tangent builds only (opt-in; E2E_MNU_TAN_MAXRREG_L1): launch 1's compiler register cap, the
              engine's existing maxrregcount build option (CUDA builds; the CPU build ignores it); None = no cap. Launch 2's build is untouched
    l0        opt-in early reduced launch 0 (gravitax/mnu_tca_l0.py; E2E_MNU_L0): dict(eps=..., massive='bins' | 'merged',
              a_s=...) or None (default).
              Launch 0 = tight coupling with the massive q-bins kept, t0 -> tau_0(k) = min(TCA end at the reference
              cosmology, 0.9 tau_sw), embedded into launch 1's layout; launch 1 starts at tau_0; saves at or before tau_0 from launch 0
    record    with tangents: gradsolve's record builds (same arithmetic), which also return each launch's accepted
              steps and save-to-step assignment as out['rec1'] / out['rec2'] (rt, rh, rtn [MAXREC, n], sstep
              [NSAVE, n], nrec); run in the caller's order (the JAX replay)
    """

    def __init__(self, lane, opts, k_nodes, *, device="cuda", split_only=False, build=None, max_steps=16384,
                 block=128, tangents=0, record=False, forward_tuning=True, block2=None, maxrreg_l1=None, l2_build=None, l1_build=None,
                 forward_maxrreg=None, safeguard_stats=False, rsa=False, l3_build=None, block3=128, rsa_switch=None, l0=None):
        from gravitax.solvers import resolve_mnu_options
        self.lane, self.opts = lane, resolve_mnu_options(opts)
        if lane != "cl" and self.opts.get("late_switch_tau") is not None:
            raise ValueError("This configuration is not available in this release.")
        self.k = np.asarray(k_nodes, dtype=np.float64)
        self.nu_ur = self.opts.get("nu_ur") == "ufa"   # launch 2's massless neutrinos are the UFA fluid (opt-in; absent = the default layout)
        if not (not self.nu_ur or lane == "cl"):
            raise NotImplementedError("This configuration is not available in this release.")
        self.n_k = int(self.k.size)
        self.device, self.split_only = device, bool(split_only)
        self.max_steps, self.block = int(max_steps), int(block)
        nq, lm = self.opts["n_q"], self.opts["l_max_nu"]
        lnr = self.opts.get("lmax_nu_massless") if lane == "cl" else None     # the option's massless-neutrino cut (None = the lane's): both launches
        self.lmaxnr = lnr
        bkw = dict(build or {})
        self.nt = int(tangents)
        if self.nt:
            bkw["tangents"] = self.nt
        self.safeguard_stats = bool(safeguard_stats)
        if self.safeguard_stats:              # forward builds only: the engine's build option safeguard_stats; run() then appends counts (n, 9) and t_first (n,) after S
            if not (not self.nt and not record):
                raise AssertionError("safeguard_stats: forward builds")
            bkw["safeguard_stats"] = True
        self.record = bool(record)
        if self.record:                       # gradsolve's record mode: tangent builds only, caller's order
            if not (self.nt):
                raise AssertionError("record=True needs tangents")
            bkw["record"] = True
        self.tuned = bool(forward_tuning) and lane == "cl" and not self.nt
        if not ((block2 is None and maxrreg_l1 is None) or self.nt):
            raise AssertionError("block2 and maxrreg_l1 are options of the tangent builds")
        self.block2 = FORWARD_L2_BLOCK if self.tuned else (None if block2 is None else int(block2))   # None: self.block
        self.maxrreg_l1 = None if maxrreg_l1 is None else int(maxrreg_l1)
        self.l1_build = dict(l1_build or {})
        if not (forward_maxrreg is None or (self.tuned and int(forward_maxrreg) >= 0)):
            raise AssertionError("forward_maxrreg: forward tuned C_l builds only, >= 0")
        self.forward_maxrreg = None if forward_maxrreg is None else int(forward_maxrreg)
        if self.tuned and self.forward_maxrreg is not None:
            fwd = {} if self.forward_maxrreg == 0 else dict(maxrregcount=self.forward_maxrreg)
        else:
            fwd = FORWARD_L1_BUILD
        bkw1 = dict(bkw, **self.l1_build)
        self.h1 = build_layout(lane, nq, lm, False, device=device, lmaxnr=lnr,
                               **(dict(bkw1, **fwd) if self.tuned else
                                  dict(bkw1, maxrregcount=self.maxrreg_l1) if self.maxrreg_l1 is not None else bkw1))
        # l0 (opt-in, gravitax/mnu_tca_l0.py; E2E_MNU_L0): an early reduced launch 0 (tight coupling, massive q-bins kept)
        # from t0 to tau_0(k), embedded into launch 1's layout; launch 1 then starts at tau_0. Its build takes launch 1's build options.
        # None (default): the default launches, nothing below runs.
        self.l0, self.h0 = None, None
        if l0 is not None:
            if not (lane == "cl" and not self.split_only and not self.record and not self.safeguard_stats):
                raise NotImplementedError("This configuration is not available in this release.")
            try:
                from gravitax import mnu_tca_l0 as L0
            except ImportError as _e:
                raise ImportError("This configuration is not available in this release.") from _e
            from gravitax.solvers import mnu_switch_times
            eps = float(dict(l0).get("eps", L0.EPS_DEFAULT))
            massive = dict(l0).get("massive", "bins")                     # 'merged': no massive block in launch 0 (mnu_tca_l0)
            a_s = float(dict(l0).get("a_s", L0.A_S_DEFAULT)) if massive == "merged" else None
            f0 = L0.make_l0(lane, nq, lm, lnr, massive=massive)
            kw0 = (dict(bkw1, **fwd) if self.tuned else
                   dict(bkw1, maxrregcount=self.maxrreg_l1) if self.maxrreg_l1 is not None else bkw1)
            self.h0 = build_l0_layout(lane, f0, device=device, **kw0)
            self.t_l0 = np.minimum(L0.tca_end_times(self.k, eps), 0.9 * mnu_switch_times(self.k, np.inf, self.opts))   # (N_K,), k only
            if a_s is not None:
                self.t_l0 = np.minimum(self.t_l0, L0.tau_of_a_ref(a_s))
            self.l0 = dict(eps=eps, keep=np.asarray(f0["keep"]), nvar=int(f0["nvar"]), massive=massive, a_s=a_s)
            self._embed = _embed_batch(f0)
            self._embed_jvp = _embed_jvp_batch(f0) if self.nt else None
        self.l2_build = dict(l2_build or {})
        self.engine_build_options = {k: bkw[k] for k in ("layout", "warp_field", "precision") if k in bkw}   # provenance only
        self.sw = switch_set(self.k, self.opts)
        self.h2 = None
        if self.sw.size:
            if not (not (self.split_only and self.l2_build)):
                raise AssertionError("l2_build needs launch 2's own build (not split_only)")
            ur = self.nu_ur and not self.split_only      # opt-in massless-neutrino fluid in launch 2: passed only then (the default calls are unchanged)
            self.h2 = self.h1 if self.split_only else build_layout(lane, nq, lm, self.opts["fluid"], device=device, lmaxnr=lnr,
                                                                   **dict(bkw, **self.l2_build, **(dict(nr_fluid=True) if ur else {})))
            self._project = None if self.split_only else _project_batch(lane, nq, lm, lnr, bool(ur))
            self._project_jvp = None if (self.split_only or not self.nt) else _project_jvp_batch(lane, nq, lm, lnr, bool(ur))
        self.nvar1 = int(self.h1.D)
        self.nvar2 = int(self.h2.D) if self.h2 is not None else 0
        # rsa=True (opt-in): launch 3 = the radiation-streaming layout (gravitax/rsa_mnu.py) after
        # tau_rsa(k) on launch 2's nodes; launch 2 then ends at t2 = max(t1, min(tau_rsa, t_end)). Forward builds, and since
        # tangent builds (per-thread layout; launch 3 then also takes build='s tangents, tan_check and fuse_start).
        # l3_build: extra build keyword arguments of launch 3 (only residual_check / cpu_threads of build= carry over);
        # block3: its run block. rsa_switch (opt-in): dict of rsa_mnu switch_times keywords x / t_min / k_min (None = rsa.py's
        # RSA_X, RSA_TMIN, RSA_KMIN). rsa=False: nothing changes.
        self.h3, self.rsa_ns, self.block3 = None, None, int(block3)
        self.rsa_on = True   # run switch of a build with launch 3 (MNU_KERNEL_RSA_BMIN sets it per batch): False = the two launches
        # jit_run (opt-in, MNU_KERNEL_JIT_RUN=1): forward run() calls ONE jax.jit of _run (every glue
        # op, the kernel calls and the projections in one XLA program), one executable per (rsa_on, blocks). False = eager _run.
        self.jit_run, self._jit_runs = False, {}
        if not (rsa_switch is None or rsa):
            raise AssertionError("rsa_switch needs rsa=True")
        self.rsa_switch = dict(rsa_switch or {})
        if not (set(self.rsa_switch) <= {"x", "t_min", "k_min"}):
            raise AssertionError(f"rsa_switch keys: x, t_min, k_min; got {sorted(self.rsa_switch)}")
        if rsa and self.h2 is not None:
            if not (not self.split_only and not self.record):
                raise NotImplementedError("This configuration is not available in this release.")
            if not (not self.nt or bkw.get("layout", "thread") == "thread"):
                raise NotImplementedError("This configuration is not available in this release.")
            from gravitax import rsa_mnu as RM
            self.rsa_ns = RM.make_rsa_mnu(lane, nq, lm, self.opts["fluid"], lmaxnr=lnr, nr_fluid=self.opts.get("nu_ur") == "ufa")
            if not (int(self.rsa_ns.nvar2) == self.nvar2):
                raise AssertionError((self.rsa_ns.nvar2, self.nvar2))
            kw3 = {k: bkw[k] for k in ("residual_check", "cpu_threads") if k in bkw}
            if self.nt:      # tangent builds: launch 3 carries the same directions and the tangent options shared by both launches
                kw3.update({k: bkw[k] for k in ("tangents", "tan_check", "fuse_start") if k in bkw})
            kw3.update(l3_build or {})
            self.h3 = build_rsa_layout(self.rsa_ns, device=device, **kw3)
            self._tr = np.asarray(self.rsa_ns.switch_times(self.k[self.sw], **self.rsa_switch), dtype=np.float64)   # (N_SW,), k only
            self._extra = jax.jit(jax.vmap(self.rsa_ns.src_extra))                                     # (B, NS, 2)
            self._proj3 = jax.jit(self.rsa_ns.project)
            if self.nt:      # (NT, B, NS, 2): total derivative of the two extra save-row columns along (dtab, dt_save)
                ex = jax.vmap(self.rsa_ns.src_extra)
                self._extra_jvp = jax.jit(lambda tab, ts, dtab, dts: jax.vmap(
                    lambda a, b: jax.jvp(ex, (tab, ts), (a, b))[1])(dtab, dts))

    def check(self):
        """Provenance of the two builds (keys, residual checks, sizes)."""
        out = dict(lane=self.lane, options=self.opts, n_k=self.n_k, switch_nodes=self.sw.tolist(),
                   split_only=self.split_only, device=self.device, max_steps=self.max_steps, block=self.block,
                   block2=self.block2, forward_tuning=self.tuned, maxrreg_l1=self.maxrreg_l1)
        if self.safeguard_stats:
            out["safeguard_stats"] = True
        if self.nu_ur:
            out["nu_ur"] = dict(kind="ufa", nvar_launch1=self.nvar1, nvar_launch2=self.nvar2)
        if self.l2_build:
            out["l2_build"] = dict(self.l2_build)
        if self.l1_build:
            out["l1_build"] = dict(self.l1_build)
        if self.forward_maxrreg is not None:
            out["forward_maxrreg"] = self.forward_maxrreg
        if self.h0 is not None:                # opt-in l0 only: the default check dict is unchanged
            out["l0"] = dict(eps=self.l0["eps"], nvar_launch0=self.l0["nvar"], t_l0_min=float(np.min(self.t_l0)),
                             t_l0_max=float(np.max(self.t_l0)), massive=self.l0["massive"], a_s=self.l0["a_s"])
            out["launch0"] = dict(D=int(self.h0.D), key=self.h0.gen.key, n_slot=int(self.h0.n_slot),
                                  residual_check=self.h0.residual_check_resolved, lane=self.h0.lane,
                                  rhs_fingerprint=self.h0.rhs_fingerprint, nt=int(self.h0.nt), live=bool(self.h0.live))
        if self.engine_build_options:
            out["engine_build_options"] = dict(self.engine_build_options)
        for name, h in (("launch1", self.h1), ("launch2", self.h2), ("launch3", getattr(self, "h3", None))):
            if h is not None:
                out[name] = dict(D=int(h.D), key=h.gen.key, n_slot=int(h.n_slot), residual_check=h.residual_check_resolved,
                                 lane=h.lane, rhs_fingerprint=h.rhs_fingerprint, nt=int(h.nt), live=bool(h.live))
        if getattr(self, "h3", None) is not None:   # MNU_KERNEL_RSA (opt-in): only then; the default check dict is unchanged
            out["rsa"] = dict(on=True, block3=self.block3, switch_nodes=int(self.sw.size), reio_sign=float(self.rsa_ns.reio_sign),
                              tau_rsa_min=float(np.min(self._tr)), tau_rsa_max=float(np.max(self._tr)))
            if self.rsa_switch:     # opt-in switch parameters: only when set (the record of rsa.py's switch is unchanged)
                out["rsa"]["switch"] = dict(self.rsa_switch)
        return out

    def _prep(self, h, y0, p, t0, t1, rtol, atol, tab, group, t_save, src, live, tan=None):
        from gradsolve.cuda import cuda_rodas5p as C
        kw = dict(live=live) if h.live else {}
        if tan is not None:
            kw.update(tan)
        return C.prepare_device(h, y0, p, t0=t0, t1=t1, rtol=rtol, atol=atol, tab=tab, group=group, save_times=t_save,
                                srctab=src, order=None if self.record else "k", **kw)

    def _launch(self, h, inputs):
        block = self.block2 if (self.block2 is not None and h is self.h2 and h is not self.h1) else self.block
        if h is not None and h is getattr(self, "h3", None):
            block = self.block3
        if self.record:
            return h.run(inputs, max_steps=self.max_steps, block=block, max_rec=self.max_steps)
        return h.run(inputs, max_steps=self.max_steps, block=block)

    def run(self, inp, tan=None):
        """The two launches (see _run). A CPU build runs with JAX's default device set to the CPU, so the inputs and
        the projection live where the CPU kernel reads them."""
        if self.device == "cpu":
            with jax.default_device(jax.devices("cpu")[0]):
                return self._dispatch(inp, tan)
        return self._dispatch(inp, tan)

    def _dispatch(self, inp, tan=None):
        """_run, or with jit_run (forward builds, no tangent input) its jit: the same operations as one program; the run blocks
        and rsa_on are read at trace time, so they key the cached executables. Every input is a jit argument (no constant
        folding of closed-over arrays)."""
        if not (self.jit_run and tan is None and not self.nt and not self.record):
            return self._run(inp, tan)
        key = (bool(self.rsa_on), self.block, self.block2, self.block3)
        f = self._jit_runs.get(key)
        if f is None:
            f = self._jit_runs[key] = jax.jit(lambda x: self._run(x))
        return f(dict(inp))

    def _run(self, inp, tan=None):
        """inp (device or host arrays; build_kernel_inputs_mnu_fast's names):
          tab (B, TAB_MNU_LEN), p (B, N_K, 8), y0 (B, N_K, nvar1), src_tab (B, NS, 7),
          t_save (B, NS) or (NS,) (C_l: tau_out), live (B, NS) bool or None (every save live),
          t0 (N_K,) or (B, N_K), t_end (B,), tau_switch (B, N_K) (inf = no switch), rtol, atol (N_K,) or (B, N_K).
        Returns dict: S (B, N_K, NS, NSRC) merged; status1 (B, N_K), status2 (B, N_SW) (None without launch 2);
        n_acc / n_rej per launch; t1 (B, N_K) = launch 1's end; y1 (B, N_K, nvar1) launch 1's final state;
        y2 (B, N_SW, nvar2) launch 2's final state; pattern = dict(launch1=[mask check, status check],
        launch2=[...]) (device arrays; all zero when both launches are consistent).
        tan (tangent builds only; directions first, NT): dtab (NT, B, TAB_MNU_LEN), dp (NT, B, N_K, 8),
          dy0 (NT, B, N_K, nvar1), dsrc (NT, B, NS, 7) (the TOTAL derivative of the save rows at the moving saves, as
          pre_tangents), dt_save (NT, B, NS) or None (fixed saves). Adds dS (NT, B, N_K, NS, NSRC) merged,
          tstatus1 (NT, B, N_K), tstatus2 (NT, B, N_SW), dy1, dy20, and pattern 'tan1' / 'tan2' (dS pattern,
          tangent status 1-3). With launch 3 (rsa, opt-in) also tstatus3 (NT, B, N_SW), dy30,
          dy3 (NT, B, N_SW, 7) and pattern 'tan3'."""
        f64 = jnp.float64
        tab = jnp.asarray(inp["tab"], f64)
        B = int(tab.shape[0])
        nk, n = self.n_k, B * self.n_k
        p = jnp.asarray(inp["p"], f64).reshape(B, nk, -1)
        y0 = jnp.asarray(inp["y0"], f64).reshape(B, nk, self.nvar1)
        src = jnp.asarray(inp["src_tab"], f64)
        ts = jnp.asarray(inp["t_save"], f64)
        ts = jnp.broadcast_to(ts, (B, ts.shape[-1])) if ts.ndim == 1 else ts
        NS = int(ts.shape[1])
        live = jnp.ones((B, NS), bool) if inp.get("live") is None else jnp.asarray(inp["live"], bool)
        t0 = jnp.broadcast_to(jnp.asarray(inp["t0"], f64), (B, nk))
        t_end = jnp.asarray(inp["t_end"], f64).reshape(B)
        tsw = jnp.asarray(inp["tau_switch"], f64).reshape(B, nk)
        rtol = jnp.broadcast_to(jnp.asarray(inp["rtol"], f64), (B, nk))
        atol = jnp.broadcast_to(jnp.asarray(inp["atol"], f64), (B, nk))
        t1 = jnp.minimum(tsw, t_end[:, None])
        group = jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk)
        NT = self.nt
        if NT:
            if not (tan is not None):
                raise AssertionError("a tangent build needs tan=...")
            bad = sorted(k for k in tan if k.startswith("tan_start") and k != "tan_start1")
            if bad:   # late starts are for LAUNCH 1 only: launch 2 starts each column from launch 1's dyf incl. the switch-time term
                raise ValueError(f"TwoLaunch: tangent start times are accepted for launch 1 only (tan_start1); refused {bad}")
            dtab = jnp.asarray(tan["dtab"], f64).reshape(NT, B, -1)
            dp = jnp.asarray(tan["dp"], f64).reshape(NT, B, nk, -1)
            dy0 = jnp.asarray(tan["dy0"], f64).reshape(NT, B, nk, self.nvar1)
            dsrc = jnp.asarray(tan["dsrc"], f64).reshape(NT, B, NS, -1)
            dts = (jnp.zeros((NT, B, NS), f64) if tan.get("dt_save") is None
                   else jnp.broadcast_to(jnp.asarray(tan["dt_save"], f64), (NT, B, NS)))
            dt_end = dts[:, :, -1]                                   # t_end = the last save (C_l lane)
            switching = tsw < t_end[:, None]                         # (B, N_K)
            dt1 = jnp.where(switching[None], 0.0, dt_end[:, :, None])  # (NT, B, N_K)
            tan1 = dict(dy0=dy0.reshape(NT, n, -1), dparams=dp.reshape(NT, n, -1), dtab=dtab, dsrctab=dsrc,
                        dsave_times=dts, dt1=dt1.reshape(NT, n))
            if tan.get("tan_start1") is not None:     # opt-in (E2E_MNU_TAN_START): late starts in LAUNCH 1 only (a tan_late build)
                tan1["tan_start"] = jnp.asarray(tan["tan_start1"], f64).reshape(NT, n)
        else:
            tan1 = None
        l0out = None
        if self.h0 is not None:                  # opt-in early launch 0 (l0): t0 -> tau_0, then launch 1 from tau_0
            if NT and tan1.get("tan_start") is not None:
                raise ValueError("This configuration is not available in this release.")
            keep = jnp.asarray(self.l0["keep"])
            rep0 = lambda x: jnp.repeat(x, nk, axis=0)                                          # noqa: E731
            tl0 = jnp.maximum(jnp.minimum(jnp.asarray(self.t_l0, f64)[None, :], 0.9 * t1), 2.0 * t0)   # (B, N_K); k only in practice
            tan0 = None
            if NT:
                tan0 = dict(dy0=dy0[..., keep].reshape(NT, n, -1), dparams=dp.reshape(NT, n, -1), dtab=dtab, dsrctab=dsrc,
                            dsave_times=dts, dt1=jnp.zeros((NT, n), f64))
            in0 = self._prep(self.h0, y0[..., keep].reshape(n, -1), p.reshape(n, -1), t0.reshape(n), tl0.reshape(n),
                             rtol.reshape(n), atol.reshape(n), tab, group, ts, src, live, tan0)
            o0 = self._launch(self.h0, in0)
            yf0, na0, nr0, st0, S0 = o0[:5]
            l0out = dict(t_l0=tl0, status0=st0.reshape(B, nk), n_acc0=na0.reshape(B, nk), n_rej0=nr0.reshape(B, nk),
                         pattern0=_pattern(S0, rep0(ts), t0.reshape(n), tl0.reshape(n), rep0(live), st0, f32=_is_f32(self.h0)))
            yf0 = yf0.astype(f64) if yf0.dtype != f64 else yf0
            y0L = yf0.T.reshape(B, nk, -1)
            S0 = S0.reshape(B, nk, NS, -1)
            l0out["S0"] = S0.astype(f64) if S0.dtype != f64 else S0
            y0 = self._embed(tl0, y0L, p, tab)                                                   # (B, N_K, nvar1)
            if NT:
                dyf0, dS0, tst0 = o0[5], o0[6], o0[7]
                l0out["pattern_tan0"] = _pattern_tan(dS0, rep0(ts), t0.reshape(n), tl0.reshape(n), rep0(live), tst0, f32=_is_f32(self.h0))
                l0out["tstatus0"] = tst0.reshape(NT, B, nk)
                dyf0 = dyf0.astype(f64) if dyf0.dtype != f64 else dyf0
                dS0 = dS0.astype(f64) if dS0.dtype != f64 else dS0
                l0out["dS0"] = dS0.reshape(NT, B, nk, NS, -1)
                dy1s = self._embed_jvp(tl0, y0L, p, tab, jnp.zeros((NT, B, nk), f64), dyf0.reshape(NT, B, nk, -1), dp, dtab)
                tan1 = dict(tan1, dy0=dy1s.reshape(NT, n, -1))
            t0 = tl0
        in1 = self._prep(self.h1, y0.reshape(n, -1), p.reshape(n, -1), t0.reshape(n), t1.reshape(n), rtol.reshape(n),
                         atol.reshape(n), tab, group, ts, src, live, tan1)
        o1 = self._launch(self.h1, in1)
        yf1, na1, nr1, st1, S1 = o1[:5]
        stats1 = dict(counts=o1[5], t_first=o1[6]) if self.safeguard_stats else None
        rep = lambda x: jnp.repeat(x, nk, axis=0)            # (B, NS) -> (n, NS)  # noqa: E731
        pat1 = _pattern(S1, rep(ts), t0.reshape(n), t1.reshape(n), rep(live), st1, f32=_is_f32(self.h1))
        if yf1.dtype != f64:                                  # launch 1 built in float32 (l1_build): everything downstream is float64
            yf1 = yf1.astype(f64)
        out = dict(t1=t1, y1=yf1.T.reshape(B, nk, -1), status1=st1.reshape(B, nk), n_acc1=na1.reshape(B, nk),
                   n_rej1=nr1.reshape(B, nk), status2=None, n_acc2=None, n_rej2=None, y2=None,
                   pattern=dict(launch1=pat1),
                   bad1=_pattern_rows(S1, rep(ts), t0.reshape(n), t1.reshape(n), rep(live), st1, f32=_is_f32(self.h1)).reshape(B, nk))
        if stats1 is not None:
            out["stats1"] = stats1
        S1 = S1.reshape(B, nk, NS, -1)
        if S1.dtype != f64:
            S1 = S1.astype(f64)
        if l0out is not None:                    # opt-in l0: saves at or before tau_0 from launch 0
            S1 = jnp.where((ts[:, None, :] <= l0out["t_l0"][:, :, None])[..., None], l0out.pop("S0"), S1)
            out["pattern"]["launch0"] = l0out.pop("pattern0")
            if NT:
                out["pattern"]["tan0"] = l0out.pop("pattern_tan0")
            out.update({kk: v for kk, v in l0out.items() if kk != "dS0"})
        if NT:
            dyf1, dS1, tst1 = o1[5], o1[6], o1[7]                    # (NT, n, D1), (NT, n, NS, NSRC), (NT, n)
            out["pattern"]["tan1"] = _pattern_tan(dS1, rep(ts), t0.reshape(n), t1.reshape(n), rep(live), tst1, f32=_is_f32(self.h1))
            dyf1 = dyf1.astype(f64) if dyf1.dtype != f64 else dyf1   # a float32-primal tangent build (opt-in): float64 downstream
            dS1 = dS1.astype(f64) if dS1.dtype != f64 else dS1
            out.update(dy1=dyf1.reshape(NT, B, nk, -1), tstatus1=tst1.reshape(NT, B, nk), tstatus2=None)
            if self.record:
                out["rec1"] = o1[-1]
            dS1 = dS1.reshape(NT, B, nk, NS, -1)
            if l0out is not None:                # opt-in l0: tangent saves at or before tau_0 from launch 0
                dS1 = jnp.where((ts[:, None, :] <= l0out["t_l0"][:, :, None])[None, ..., None], l0out.pop("dS0"), dS1)
        if self.h2 is None:
            out["S"] = S1
            if NT:
                out["dS"] = dS1
            return out
        sw = jnp.asarray(self.sw)
        nsw = int(self.sw.size)
        y1s = out["y1"][:, sw]                                   # (B, N_SW, nvar1)
        t1s = t1[:, sw]
        ps = p[:, sw]
        y20 = y1s if self.split_only else self._project(t1s, y1s, ps, tab)
        n2 = B * nsw
        t_end2 = jnp.broadcast_to(t_end[:, None], (B, nsw))
        group2 = jnp.repeat(jnp.arange(B, dtype=jnp.int32), nsw)
        tan2 = None
        if NT:
            dt1s = dt1[:, :, sw]
            dy1s = out["dy1"][:, :, sw]
            dps = dp[:, :, sw]
            dy20 = dy1s if self.split_only else self._project_jvp(t1s, y1s, ps, tab, dt1s, dy1s, dps, dtab)
            out["dy20"] = dy20
            sws = switching[:, sw]                                   # (B, N_SW): a zero-length launch 2 where False
            dt1_2 = jnp.where(sws[None], dt_end[:, :, None], 0.0)
            tan2 = dict(dy0=dy20.reshape(NT, n2, -1), dparams=dps.reshape(NT, n2, -1), dtab=dtab, dsrctab=dsrc,
                        dsave_times=dts, dt1=dt1_2.reshape(NT, n2))
        t_stop2 = t_end2
        if self.h3 is not None and self.rsa_on:   # rsa: launch 2 stops at the radiation-streaming switch (never before its own start)
            t_stop2 = jnp.maximum(t1s, jnp.minimum(jnp.asarray(self._tr)[None, :], t_end2))
        l3_on = self.h3 is not None and self.rsa_on                 # launch 3 runs in this call
        run3 = (t_stop2 < t_end2) if l3_on else None                # (B, N_SW): launch 3 has nonzero length
        if l3_on and tan2 is not None:   # tangents: where launch 3 runs, launch 2 ends at the fixed tau_rsa (no end-time term)
            tan2["dt1"] = jnp.where((sws & ~run3)[None], dt_end[:, :, None], 0.0).reshape(NT, n2)
        if tan2 is not None and "tan_start" in tan2:   # never: a start later than launch 2's t0 would drop the carried t1 term
            raise ValueError("This configuration is not available in this release.")
        in2 = self._prep(self.h2, y20.reshape(n2, -1), ps.reshape(n2, -1), t1s.reshape(n2), t_stop2.reshape(n2),
                         rtol[:, sw].reshape(n2), atol[:, sw].reshape(n2), tab, group2, ts, src, live, tan2)
        o2 = self._launch(self.h2, in2)
        yf2, na2, nr2, st2, S2 = o2[:5]
        if self.safeguard_stats:
            out["stats2"] = dict(counts=o2[5], t_first=o2[6])
        rep2 = lambda x: jnp.repeat(x, nsw, axis=0)          # noqa: E731
        out["pattern"]["launch2"] = _pattern(S2, rep2(ts), t1s.reshape(n2), t_stop2.reshape(n2), rep2(live), st2, f32=_is_f32(self.h2))
        out["bad2"] = _pattern_rows(S2, rep2(ts), t1s.reshape(n2), t_stop2.reshape(n2), rep2(live), st2, f32=_is_f32(self.h2)).reshape(B, nsw)
        out.update(status2=st2.reshape(B, nsw), n_acc2=na2.reshape(B, nsw), n_rej2=nr2.reshape(B, nsw),
                   y2=yf2.T.reshape(B, nsw, -1), y20=y20)
        S2 = S2.reshape(B, nsw, NS, -1)
        if self.h3 is not None and self.rsa_on:   # launch 3: the 7 live states from launch 2's end to t_end, saves through the fill
            S2 = S2.astype(f64) if S2.dtype != f64 else S2
            y2f = out["y2"].astype(f64) if out["y2"].dtype != f64 else out["y2"]
            y30 = self._proj3(y2f)                                                    # (B, N_SW, 7)
            src9 = jnp.concatenate([src, self._extra(tab, ts)], axis=-1)              # (B, NS, 9)
            tan3 = None
            if NT:   # launch 3's tangent inputs (module docstring): dy0 from launch 2's final-state tangent, 9-column row tangent
                dyf2_ = o2[5].astype(f64) if o2[5].dtype != f64 else o2[5]
                dy30 = self._proj3(dyf2_.reshape(NT, B, nsw, -1))                    # (NT, B, N_SW, 7)
                dsrc9 = jnp.concatenate([dsrc, self._extra_jvp(tab, ts, dtab, dts)], axis=-1)   # (NT, B, NS, 9)
                tan3 = dict(dy0=dy30.reshape(NT, n2, -1), dparams=dps.reshape(NT, n2, -1), dtab=dtab, dsrctab=dsrc9,
                            dsave_times=dts, dt1=jnp.where(run3[None], dt_end[:, :, None], 0.0).reshape(NT, n2))
                out["dy30"] = dy30
            in3 = self._prep(self.h3, y30.reshape(n2, -1), ps.reshape(n2, -1), t_stop2.reshape(n2), t_end2.reshape(n2),
                             rtol[:, sw].reshape(n2), atol[:, sw].reshape(n2), tab, group2, ts, src9, live, tan3)
            o3 = self._launch(self.h3, in3)
            yf3, na3, nr3, st3, S3 = o3[:5]
            out["pattern"]["launch3"] = _pattern(S3, rep2(ts), t_stop2.reshape(n2), t_end2.reshape(n2), rep2(live), st3, f32=_is_f32(self.h3))
            out["bad3"] = _pattern_rows(S3, rep2(ts), t_stop2.reshape(n2), t_end2.reshape(n2), rep2(live), st3, f32=_is_f32(self.h3)).reshape(B, nsw)
            out.update(t2=t_stop2, status3=st3.reshape(B, nsw), n_acc3=na3.reshape(B, nsw), n_rej3=nr3.reshape(B, nsw),
                       y3=yf3.T.reshape(B, nsw, -1))
            S3 = S3.reshape(B, nsw, NS, -1)
            S3 = S3.astype(f64) if S3.dtype != f64 else S3
            S2 = jnp.where((ts[:, None, :] <= t_stop2[:, :, None])[..., None], S2, S3)
        out["S"] = _merge(S1, S2, ts, t1s, sw)
        if NT:
            dyf2, dS2, tst2 = o2[5], o2[6], o2[7]
            # A zero-length launch 2 (a node of the switch set that does not switch for this cosmology: t0 = t1 =
            # t_end, 0 steps) gets an EMPTY expected tangent window: gradsolve's tangent kernel
            # dS at a zero-length launch is taken from launch 1.
            # The merge takes every save of
            # such a trajectory from launch 1, so dS is unaffected.
            t0_tan2 = jnp.where(switching[:, sw], t1s, jnp.inf).reshape(n2)
            t1_tan2 = t_end2
            if l3_on:   # launch 2 ends at t_stop2; a zero-length launch 2 (t_stop2 = t1s) gets an empty window, as above
                t0_tan2 = jnp.where(switching[:, sw] & (t_stop2 > t1s), t1s, jnp.inf).reshape(n2)
                t1_tan2 = t_stop2
            out["pattern"]["tan2"] = _pattern_tan(dS2, rep2(ts), t0_tan2, t1_tan2.reshape(n2), rep2(live), tst2, f32=_is_f32(self.h2))
            dyf2 = dyf2.astype(f64) if dyf2.dtype != f64 else dyf2   # a float32-primal tangent build (opt-in): float64 downstream
            dS2 = dS2.astype(f64) if dS2.dtype != f64 else dS2
            out.update(dy2=dyf2.reshape(NT, B, nsw, -1), tstatus2=tst2.reshape(NT, B, nsw))
            if self.record:
                out["rec2"] = o2[-1]
            dS2 = dS2.reshape(NT, B, nsw, NS, -1)
            if l3_on:   # launch 3's tangents: its window [t_stop2, t_end] (empty on a zero-length launch 3), merged as S
                dyf3, dS3, tst3 = o3[5], o3[6], o3[7]
                t0_tan3 = jnp.where(run3, t_stop2, jnp.inf).reshape(n2)
                out["pattern"]["tan3"] = _pattern_tan(dS3, rep2(ts), t0_tan3, t_end2.reshape(n2), rep2(live), tst3, f32=_is_f32(self.h3))
                dyf3 = dyf3.astype(f64) if dyf3.dtype != f64 else dyf3
                dS3 = dS3.astype(f64) if dS3.dtype != f64 else dS3
                out.update(dy3=dyf3.reshape(NT, B, nsw, -1), tstatus3=tst3.reshape(NT, B, nsw))
                dS3 = dS3.reshape(NT, B, nsw, NS, -1)
                dS2 = jnp.where((ts[:, None, :] <= t_stop2[:, :, None])[None, ..., None], dS2, dS3)
            out["dS"] = jax.vmap(lambda a, b: _merge(a, b, ts, t1s, sw))(dS1, dS2)
        return out


class OneLaunchTan:
    """Tangent C_l launches 1 and 2 (and, with a launch-3 RSA tangent build, launch 3) of a TwoLaunch as ONE kernel (opt-in:
    E2E_MNU_TAN_ONELAUNCH=1). Needs a gradsolve engine with
    gradsolve.cuda.onelaunch.build_onelaunch_tan and, for a base with launch 3
    (MNU_TAN_RSA=1), build_onelaunch_tan3; imported only here.

    Per (trajectory, direction) the kernel runs launch 1's tangent build from t0 to t1 = min(tau_switch, t_end), the
    projection project_flat (the same call as _project_batch) and its jvp at t1 translated to C (the jvp's t tangent is
    launch 1's dt1, 0 on switching nodes as in _run), then launch 2's tangent build from t1 to t_end with the end-time
    tangent dt_end (_run's launch-2 dt1); no launch boundary, no JAX projection jvp, no merges. The builds are base's own
    (h1, h2: the same keys, tangent precisions, fuse_start, tan_check), so phase 1's steps, saves and tangent saves equal
    launch 1's, and phase 2 equals a launch 2 started from the same projected state and tangents up to the
    projection's round-off.
    With launch 3 (base.h3, run when base.rsa_on; three-phase kernel): phase 2 ends at t2 = max(t1, min(tau_rsa(k), t_end))
    (_run's t_stop2) with the end-time tangent only where t2 = t_end, then launch 3's tangent build (base.h3) runs from t2 to
    t_end on rsa_mnu.project of phase 2's end state and tangent (an index selection, exact in the kernel) with the 9-column
    save rows src9 / dsrc9 (base._extra, base._extra_jvp, as _run) and dt_end. base.rsa_on False: the two-phase kernel.
    With the opt-in early launch 0 (base.h0; E2E_MNU_L0): launch 0 stays its own launch, run as _run runs it (base._prep /
    base._launch on base.h0 from t0 to tau_0, base._embed and base._embed_jvp into launch 1's layout); the one launch then starts at
    tau_0 from the embedded state and tangents (its phases unchanged: launch 1 from tau_0, launch 2, launch 3), and the saves at or
    before tau_0 come from launch 0, as in _run. So the call is two launches instead of four.

    run(inp, tan) returns _run's tangent dict in one jitted call: S (B, N_K, NS, NSRC), dS (NT, B, N_K, NS, NSRC); t1;
    status1 / n_acc1 / n_rej1 (B, N_K) (status1 0 where _run's launch 1 returns 4); status2 / n_acc2 / n_rej2 (B, N_SW)
    (0 on a node that does not switch for that cosmology); tstatus1 (NT, B, N_K), tstatus2 (NT, B, N_SW) (0 where no
    phase 2); y20 / dy20 (the in-kernel projection and its jvp on launch 2's nodes; masked where there is no phase 2). With launch 3
    also t2 (B, N_SW) (_run's t_stop2), status3 / n_acc3 / n_rej3 (B, N_SW) and tstatus3 (NT, B, N_SW) (0 where phase 3
    has zero length). pattern: launch1 = [trajectories whose save mask over
    [t0, t_end] in the final S differs from the live saves, phase-1 status != 0], launch2 =
    [0, switching trajectories with phase-2 status != 0, 0], tan1 = _pattern_tan of the final dS over [t0, t_end] with
    phase 1's tangent statuses, tan2 = [0, switching (trajectory, direction) pairs with a phase-2 tangent status 1-3, 0];
    with launch 3 also launch3 = [0, nodes where phase 3 runs with status3 != 0, 0] and tan3 = [0, those (node, direction)
    pairs with a phase-3 tangent status 1-3, 0]: summarise / assert_ok / the post read them as _run's. With launch 0 also _run's
    t_l0, status0 / n_acc0 / n_rej0 (B, N_K), tstatus0 (NT, B, N_K) and patterns launch0 / tan0; then t0 of the launch1 / tan1
    patterns is tau_0, as in _run."""

    def __init__(self, base, *, block=None, maxrreg=0):
        if base.lane != "cl" or base.h2 is None or base.split_only or not base.nt or base.record:
            raise ValueError("tangent one launch: a tangent C_l TwoLaunch with launch 2's own build is needed")
        if getattr(base, "tan_wk", None) is not None:      # E2E_MNU_TAN_WEIGHT_BAND: the per-trajectory tan_weight run input is not passed
            raise ValueError("This configuration is not available in this release.")
        h3 = getattr(base, "h3", None)
        try:
            from gradsolve.cuda import onelaunch as OL
            OL.build_onelaunch_tan
            if h3 is not None:
                OL.build_onelaunch_tan3
        except (ImportError, AttributeError) as e:
            raise ImportError("This configuration is not available in this release.") from e
        self.base, self._OL = base, OL
        nq, lm, lnr, nr = base.opts["n_q"], base.opts["l_max_nu"], base.lmaxnr, bool(base.nu_ur)
        self._proj = lambda t, y, p, tab: KS.project_flat(t, y, p, tab, base.lane, nq, lm, lnr, nr)   # noqa: E731   (_project_batch's call)
        self.maxrreg = int(maxrreg or 0)
        self._flags = (f"-maxrregcount={self.maxrreg}",) if (self.maxrreg and base.device != "cpu") else ()
        self.block = int(block) if block else int(base.block)
        self.nt, self.n_k, self.sw, self.max_steps, self.device = int(base.nt), base.n_k, np.asarray(base.sw), base.max_steps, base.device
        self.lane, self.k = base.lane, base.k
        self.nvar1, self.nvar2 = int(base.h1.D), int(base.h2.D)
        self._ol, self._jit = {}, {}            # False: the two-phase kernel, True: the three-phase kernel (built on first use)
        self._l3 = h3 is not None
        self._l0 = getattr(base, "h0", None) is not None     # opt-in early launch 0 (E2E_MNU_L0): its own launch before the one launch
        if self._l0 and (getattr(base, "_embed_jvp", None) is None or getattr(base, "t_l0", None) is None):
            raise ValueError("This configuration is not available in this release.")
        if self._l0 and not getattr(OL, "TAN_START_AFTER_SAVES", False):
            raise ImportError("This configuration is not available in this release.")
        if self._l3:
            ns = base.rsa_ns
            nv2 = int(ns.nvar2)
            idx = np.asarray(ns.project(jnp.arange(nv2, dtype=jnp.float64)))
            sel = tuple(int(i) for i in np.rint(idx))
            yr = np.random.default_rng(0).standard_normal(nv2)
            if (len(sel) != int(h3.D) or not np.array_equal(idx, np.asarray(sel, np.float64))
                    or not np.array_equal(np.asarray(ns.project(jnp.asarray(yr))), yr[list(sel)])):
                raise ValueError("This configuration is not available in this release.")
            self.sel = sel
            tr = np.full(self.n_k, np.inf)
            tr[self.sw] = np.asarray(base._tr, np.float64)
            self._tr_nodes = tr                 # (N_K,): tau_rsa(k) on launch 2's nodes, inf elsewhere (no phase 2 there)
        self._get(self._use3())                 # build now the kernel base's current rsa_on selects

    def _use3(self):
        return bool(self._l3 and self.base.rsa_on)

    def _get(self, l3):
        if l3 not in self._ol:
            b = self.base
            if l3:
                self._ol[l3] = self._OL.build_onelaunch_tan3(b.h1, b.h2, b.h3, self._proj, self.sel, extra_flags=self._flags)
            else:
                self._ol[l3] = self._OL.build_onelaunch_tan(b.h1, b.h2, self._proj, extra_flags=self._flags)
        return self._ol[l3]

    @property
    def ol(self):
        return self._get(self._use3())

    def describe(self):
        return dict(self.ol.describe(), block=self.block, maxrreg=self.maxrreg)

    def check(self):
        out = self.base.check()            # launch1 / launch2 (/ rsa) = the phase builds (keys, residual checks)
        out["onelaunch_tan"] = self.describe()
        return out

    def run(self, inp, tan=None):
        if not (tan is not None):
            raise AssertionError("the tangent one launch needs tan=...")
        bad = sorted(k for k in tan if k.startswith("tan_start"))
        if bad:
            raise ValueError("This configuration is not available in this release.")
        if self.device == "cpu":
            with jax.default_device(jax.devices("cpu")[0]):
                return self._call(inp, tan)
        return self._call(inp, tan)

    def _norm(self, inp, tan):
        f64 = jnp.float64
        tab = jnp.asarray(inp["tab"], f64)
        B = int(tab.shape[0])
        ts = jnp.asarray(inp["t_save"], f64)
        ts = jnp.broadcast_to(ts, (B, ts.shape[-1])) if ts.ndim == 1 else ts
        NS = int(ts.shape[1])
        live = jnp.ones(ts.shape, bool) if inp.get("live") is None else jnp.asarray(inp["live"], bool)
        NT = self.nt
        dts = (jnp.zeros((NT, B, NS), f64) if tan.get("dt_save") is None
               else jnp.broadcast_to(jnp.asarray(tan["dt_save"], f64), (NT, B, NS)))
        return dict(tab=tab, p=jnp.asarray(inp["p"], f64), y0=jnp.asarray(inp["y0"], f64), src=jnp.asarray(inp["src_tab"], f64),
                    ts=ts, live=live, t0=jnp.asarray(inp["t0"], f64), t_end=jnp.asarray(inp["t_end"], f64).reshape(B),
                    tsw=jnp.asarray(inp["tau_switch"], f64), rtol=jnp.asarray(inp["rtol"], f64), atol=jnp.asarray(inp["atol"], f64),
                    dtab=jnp.asarray(tan["dtab"], f64), dp=jnp.asarray(tan["dp"], f64), dy0=jnp.asarray(tan["dy0"], f64),
                    dsrc=jnp.asarray(tan["dsrc"], f64), dts=dts)

    def _call(self, inp, tan):
        l3 = self._use3()
        self._get(l3)
        if l3 not in self._jit:
            self._jit[l3] = jax.jit(partial(self._run_traced, l3=l3))
        a = self._norm(inp, tan)
        l0o = None
        if self._l0:            # launch 0 and the embedding outside the jit, as _run calls them
            a, l0o = self._launch0(a)
        return self._jit[l3](a, l0o)

    def _prep(self, a, l3):
        NT = self.nt
        B, nk = int(a["tab"].shape[0]), self.n_k
        n = B * nk
        bk = lambda x: jnp.broadcast_to(x, (B, nk)).reshape(n)          # noqa: E731
        t_end = a["t_end"]
        tsw = a["tsw"].reshape(B, nk)
        switching = jnp.minimum(tsw, t_end[:, None]) < t_end[:, None]   # (B, N_K)
        dt_end = a["dts"][:, :, -1]                                     # t_end = the last save (C_l lane), as _run
        dt1 = jnp.where(switching[None], 0.0, dt_end[:, :, None])       # (NT, B, N_K): _run's launch-1 dt1
        dte = jnp.broadcast_to(dt_end[:, :, None], (NT, B, nk))          # launch 2's (or 3's) dt1 on switching nodes
        kw = dict(t0=bk(a["t0"]), t_switch=tsw.reshape(n), t_end=jnp.repeat(t_end, nk), rtol=bk(a["rtol"]), atol=bk(a["atol"]), tab=a["tab"],
                  group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk), save_times=a["ts"], srctab=a["src"], live=a["live"],
                  dy0=a["dy0"].reshape(NT, n, self.nvar1), dparams=a["dp"].reshape(NT, n, -1), dtab=a["dtab"].reshape(NT, B, -1),
                  dsrctab=a["dsrc"].reshape(NT, B, -1), dsave_times=a["dts"], dt1=dt1.reshape(NT, n), dt_end=dte.reshape(NT, n), order="k")
        if not l3:
            return self._get(False).prepare(a["y0"].reshape(n, self.nvar1), a["p"].reshape(n, -1), **kw)
        b = self.base
        NS = int(a["ts"].shape[1])
        src9 = jnp.concatenate([a["src"].reshape(B, NS, -1), b._extra(a["tab"], a["ts"])], axis=-1)                    # (B, NS, 9)
        dsrc9 = jnp.concatenate([a["dsrc"].reshape(NT, B, NS, -1), b._extra_jvp(a["tab"], a["ts"], a["dtab"].reshape(NT, B, -1),
                                                                                a["dts"])], axis=-1)                   # (NT, B, NS, 9)
        tst2 = jnp.broadcast_to(jnp.asarray(self._tr_nodes)[None, :], (B, nk)).reshape(n)
        return self._get(True).prepare(a["y0"].reshape(n, self.nvar1), a["p"].reshape(n, -1), t_stop2=tst2, srctab3=src9, dsrctab3=dsrc9,
                                       **kw)

    def kernel_only(self, inp, tan):
        """Helper returning (prepared inputs, a function running the one-launch kernel on them)."""
        l3 = self._use3()
        ol = self._get(l3)
        a = self._norm(inp, tan)
        if self._l0:            # launch 0 and the embedding first, as _call
            a, _ = self._launch0(a)
        oin = jax.block_until_ready(jax.jit(partial(self._prep, l3=l3))(a))
        return oin, (lambda: ol.run(oin, max_steps=self.max_steps, block=self.block))

    def _launch0(self, a):
        """Launch 0 (base.h0) as TwoLaunch._run runs it (eagerly, the same calls), on _norm's inputs: its tangent build from t0 to tau_0 = max(min(t_l0(k),
        0.9 t1), 2 t0), end-time tangent 0 (tau_0 depends on k only), then the embedding into launch 1's layout and its jvp.
        Returns (the inputs with t0 = tau_0 (B, N_K), y0 / dy0 = the embedded state and tangents, the rest unchanged; launch 0's
        outputs: t_l0, statuses, attempts, tangent statuses, patterns, S0 / dS0)."""
        b, f64, NT = self.base, jnp.float64, self.nt
        B, nk = int(a["tab"].shape[0]), self.n_k
        n = B * nk
        NS = int(a["ts"].shape[1])
        tab, ts, src, live, dts = a["tab"], a["ts"], a["src"], a["live"], a["dts"]
        p = a["p"].reshape(B, nk, -1)
        y0 = a["y0"].reshape(B, nk, self.nvar1)
        dp = a["dp"].reshape(NT, B, nk, -1)
        dy0 = a["dy0"].reshape(NT, B, nk, self.nvar1)
        dtab = a["dtab"].reshape(NT, B, -1)
        dsrc = a["dsrc"].reshape(NT, B, NS, -1)
        t0 = jnp.broadcast_to(a["t0"], (B, nk))
        t1 = jnp.minimum(a["tsw"].reshape(B, nk), a["t_end"][:, None])
        rtol = jnp.broadcast_to(a["rtol"], (B, nk))
        atol = jnp.broadcast_to(a["atol"], (B, nk))
        group = jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk)
        keep = jnp.asarray(b.l0["keep"])
        rep0 = lambda x: jnp.repeat(x, nk, axis=0)                                          # noqa: E731
        tl0 = jnp.maximum(jnp.minimum(jnp.asarray(b.t_l0, f64)[None, :], 0.9 * t1), 2.0 * t0)   # (B, N_K), as _run
        tan0 = dict(dy0=dy0[..., keep].reshape(NT, n, -1), dparams=dp.reshape(NT, n, -1), dtab=dtab, dsrctab=dsrc,
                    dsave_times=dts, dt1=jnp.zeros((NT, n), f64))
        in0 = b._prep(b.h0, y0[..., keep].reshape(n, -1), p.reshape(n, -1), t0.reshape(n), tl0.reshape(n), rtol.reshape(n),
                      atol.reshape(n), tab, group, ts, src, live, tan0)
        o0 = b._launch(b.h0, in0)
        yf0, na0, nr0, st0, S0, dyf0, dS0, tst0 = o0[:8]
        f32 = _is_f32(b.h0)
        l0o = dict(t_l0=tl0, status0=st0.reshape(B, nk), n_acc0=na0.reshape(B, nk), n_rej0=nr0.reshape(B, nk),
                   tstatus0=tst0.reshape(NT, B, nk),
                   pattern0=_pattern(S0, rep0(ts), t0.reshape(n), tl0.reshape(n), rep0(live), st0, f32=f32),
                   pattern_tan0=_pattern_tan(dS0, rep0(ts), t0.reshape(n), tl0.reshape(n), rep0(live), tst0, f32=f32))
        yf0 = yf0.astype(f64) if yf0.dtype != f64 else yf0
        dyf0 = dyf0.astype(f64) if dyf0.dtype != f64 else dyf0
        S0 = S0.reshape(B, nk, NS, -1)
        dS0 = dS0.astype(f64) if dS0.dtype != f64 else dS0
        l0o["S0"] = S0.astype(f64) if S0.dtype != f64 else S0
        l0o["dS0"] = dS0.reshape(NT, B, nk, NS, -1)
        y0L = yf0.T.reshape(B, nk, -1)
        y1 = b._embed(tl0, y0L, p, tab)                                                     # (B, N_K, nvar1)
        dy1 = b._embed_jvp(tl0, y0L, p, tab, jnp.zeros((NT, B, nk), f64), dyf0.reshape(NT, B, nk, -1), dp, dtab)
        return dict(a, t0=tl0, y0=y1, dy0=dy1), l0o

    def _run_traced(self, a, l0o=None, l3=False):
        # l0o: launch 0's outputs (_launch0, run by _call before this jit; a then starts at tau_0) or None
        NT = self.nt
        B, nk = int(a["tab"].shape[0]), self.n_k
        n = B * nk
        NS = int(a["ts"].shape[1])
        ts, live, t_end = a["ts"], a["live"], a["t_end"]
        t0 = jnp.broadcast_to(a["t0"], (B, nk))
        t1 = jnp.minimum(a["tsw"].reshape(B, nk), t_end[:, None])
        o = self._get(l3).run(self._prep(a, l3), max_steps=self.max_steps, block=self.block)
        nsrc = int(o["S"].shape[-1])
        S = o["S"].reshape(B, nk, NS, nsrc).astype(jnp.float64)          # float32 phases (E2E_MNU_TAN_PRIMAL_*): widened, as _run
        dS = o["dS"].reshape(NT, B, nk, NS, nsrc).astype(jnp.float64)
        sw = jnp.asarray(self.sw)
        switching = t1 < t_end[:, None]
        sw2 = switching[:, sw]
        cnt = {k: o[k].reshape(B, nk) for k in ("status1", "n_acc1", "n_rej1", "status2", "n_acc2", "n_rej2")}
        if l0o is not None:     # launch 0 owns the saves before tau_0: phase 1 returns 4 there, as _run's launch 1 (0 here, as on switching nodes)
            cnt["status1"] = jnp.where(cnt["status1"] == 4, 0, cnt["status1"])
        tst1 = o["tstatus1"].reshape(NT, B, nk)
        tst2 = jnp.where(sw2[None], o["tstatus2"].reshape(NT, B, nk)[:, :, sw], 0)
        y20 = o["y20"].T.reshape(B, nk, -1)[:, sw]
        dy20 = o["dy20"].reshape(NT, B, nk, -1)[:, :, sw]
        out = dict(t1=t1, y1=None, S=S, dS=dS, status1=cnt["status1"], n_acc1=cnt["n_acc1"], n_rej1=cnt["n_rej1"],
                   status2=jnp.where(sw2, cnt["status2"][:, sw], 0), n_acc2=jnp.where(sw2, cnt["n_acc2"][:, sw], 0),
                   n_rej2=jnp.where(sw2, cnt["n_rej2"][:, sw], 0), tstatus1=tst1, tstatus2=tst2, y20=y20, dy20=dy20)
        rep = lambda x: jnp.repeat(x, nk, axis=0)                       # noqa: E731
        Sn = S.reshape(n, NS, nsrc)
        exp = _expected_nan(rep(ts), t0.reshape(n), jnp.repeat(t_end, nk), rep(live), f32=_is_f32(self.base.h1))
        bad_pattern = jnp.any(jnp.any(jnp.isnan(Sn), axis=-1) != exp, axis=1)
        bad_finite = jnp.any((~exp)[..., None] & ~jnp.isfinite(Sn), axis=(1, 2))
        i32 = lambda x: jnp.sum(x).astype(jnp.int32)                    # noqa: E731
        z = jnp.zeros((), jnp.int32)
        pattern = dict(launch1=jnp.stack([i32(bad_pattern), i32(cnt["status1"] != 0), i32(bad_finite)]),
                       launch2=jnp.stack([z, i32(sw2 & (out["status2"] != 0)), z]),
                       tan1=_pattern_tan(dS.reshape(NT, n, NS, nsrc), rep(ts), t0.reshape(n), jnp.repeat(t_end, nk), rep(live),
                                         tst1.reshape(NT, n)),
                       tan2=jnp.stack([z, i32(sw2[None] & (tst2 >= 1) & (tst2 <= 3)), z]))
        if l3:   # launch 3 (three-phase kernel): t2 = _run's t_stop2 on launch 2's nodes; phase 3 ran where sw2 and t2 < t_end
            t2 = jnp.maximum(t1, jnp.minimum(jnp.asarray(self._tr_nodes)[None, :], t_end[:, None]))[:, sw]
            run3 = sw2 & (t2 < t_end[:, None])
            c3 = {k: o[k].reshape(B, nk)[:, sw] for k in ("status3", "n_acc3", "n_rej3")}
            tst3 = jnp.where(run3[None], o["tstatus3"].reshape(NT, B, nk)[:, :, sw], 0)
            out.update(t2=t2, status3=jnp.where(run3, c3["status3"], 0), n_acc3=jnp.where(run3, c3["n_acc3"], 0),
                       n_rej3=jnp.where(run3, c3["n_rej3"], 0), tstatus3=tst3)
            pattern.update(launch3=jnp.stack([z, i32(run3 & (out["status3"] != 0)), z]),
                           tan3=jnp.stack([z, i32(run3[None] & (tst3 >= 1) & (tst3 <= 3)), z]))
        if l0o is not None:     # launch 0: the saves at or before tau_0 from launch 0, as _run (patterns above: the one launch's own window)
            m0 = ts[:, None, :] <= l0o["t_l0"][:, :, None]                    # (B, N_K, NS)
            out["S"] = jnp.where(m0[..., None], l0o["S0"], S)
            out["dS"] = jnp.where(m0[None, ..., None], l0o["dS0"], dS)
            pattern.update(launch0=l0o["pattern0"], tan0=l0o["pattern_tan0"])
            out.update({k: l0o[k] for k in ("t_l0", "status0", "n_acc0", "n_rej0", "tstatus0")})
        out["pattern"] = pattern
        return out


@jax.jit
def _merge_tail(S1s, S2, ts, t1s):
    m = (ts[:, None, :] <= t1s[:, :, None])[..., None]      # (B, N_SW, NS, 1): saves of launch 1
    return jnp.where(m, S1s, S2)


def _merge(S1, S2, ts, t1s, sw):
    """S1 (B, N_K, NS, NSRC) with the switch nodes' saves after launch 1's t1 taken from S2 (B, N_SW, NS, NSRC)."""
    sw = jnp.asarray(sw)
    return S1.at[:, sw].set(_merge_tail(S1[:, sw], S2, ts, t1s))


# ------------------------------------------------------------------------------------------------------------------
# Pre stage of the C_l lane in the form of e2e_kernel.pre_one's massive branch, for the fast path's layouts):
# per cosmology, on the device, traceable and jvp-able. Saves on the shared chi grid (los_gemm.chi_save_times: tau0 - chi
# on live points, so they move with tau0), 7-column save rows, hierarchy-layout initial states; t_end = the last save.
# ------------------------------------------------------------------------------------------------------------------
def make_pre_cl(base, k_nodes, t0, chi, *, dead_scale=300.0, n_q=4, l_max_nu=20, lmaxnr=None):
    """pre(th) -> dict(tab, p, y0, src, t_save, live, tau0, tau_star, A_s, n_s, T_cmb) for ONE cosmology; th = dict of
    the varied inputs (merged over `base`, which must carry mnu > 0 and num_massive_nu). k_nodes, t0 (N_K,), chi
    (NS,): fixed per run. jax.jvp(pre, ...) gives the input tangents (pre_tangents_cl)."""
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax import perturbations as P
    from gravitax.los_gemm import chi_save_times
    full = KS.make_flat_mnu("cl", n_q, l_max_nu, False, lmaxnr)
    k = jnp.asarray(k_nodes, jnp.float64)
    t0 = jnp.asarray(t0, jnp.float64)
    chi = jnp.asarray(chi, jnp.float64)
    nk = int(k.shape[0])

    def pre(th):
        p = dict(base)
        p.update(th)
        bg = compute_background(params=p)
        thermo = compute_thermodynamics(bg=bg, params=p)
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


def pre_tangents_cl(pre, th, dirs):
    """Primal of pre(th) and its tangents along each name in `dirs` (unit vectors in those inputs): (primal dict,
    tangent dict with a leading direction axis). The live mask has no tangent."""
    x = jnp.stack([jnp.asarray(th[d], jnp.float64) for d in dirs])

    def f(xx):
        t = dict(th)
        t.update({d: xx[i] for i, d in enumerate(dirs)})
        o = pre(t)
        return {kk: v for kk, v in o.items() if kk != "live"}, o["live"]
    prim, live = f(x)
    tan = jax.vmap(lambda e: jax.jvp(lambda xx: f(xx)[0], (x,), (e,))[1])(jnp.eye(len(dirs)))
    prim = dict(prim, live=live)
    return prim, tan


def two_launch_inputs(prims, tans=None, *, opts, k_nodes, rtol, atol, t0):
    """Batch (lists over cosmologies) of make_pre_cl / pre_tangents_cl outputs -> (inp, tan) for TwoLaunch.run:
    t_end = the last save; tau_switch from solvers.mnu_switch_times per cosmology (host)."""
    from gravitax.solvers import resolve_mnu_options, mnu_switch_times
    opts = resolve_mnu_options(opts)
    st = lambda key: jnp.stack([q[key] for q in prims])        # noqa: E731
    t_save = st("t_save")
    t_end = t_save[:, -1]
    tsw = np.stack([mnu_switch_times(np.asarray(k_nodes), float(te), opts) for te in np.asarray(t_end)])
    inp = dict(tab=st("tab"), p=st("p"), y0=st("y0"), src_tab=st("src"), t_save=t_save, live=st("live"),
               t0=jnp.asarray(t0), t_end=t_end, tau_switch=jnp.asarray(tsw), rtol=jnp.asarray(rtol),
               atol=jnp.asarray(atol))
    if tans is None:
        return inp, None
    sd = lambda key: jnp.stack([q[key] for q in tans], axis=1)   # (NT, B, ...)  # noqa: E731
    tan = dict(dtab=sd("tab"), dp=sd("p"), dy0=sd("y0"), dsrc=sd("src"), dt_save=sd("t_save"))
    return inp, tan



def summarise(out):
    """Host summary of a run: status counts per launch, pattern counts, attempts (a summary of the run)."""
    res = {}
    for i in ("0", "1", "2", "3"):              # "0": opt-in l0 only (absent by default)
        st = out.get("status" + i)
        if st is None:
            continue
        s = np.asarray(st).ravel()
        na, nr = np.asarray(out["n_acc" + i]).ravel(), np.asarray(out["n_rej" + i]).ravel()
        vals, cnt = np.unique(s, return_counts=True)
        res["launch" + i] = dict(status={int(v): int(c) for v, c in zip(vals, cnt)},
                                 pattern_bad=[int(x) for x in np.asarray(out["pattern"]["launch" + i])],
                                 attempts_sum=int(na.sum() + nr.sum()), attempts_max=int((na + nr).max()),
                                 n=int(s.size))
    for key in ("tan0", "tan1", "tan2", "tan3"):
        if key in out.get("pattern", {}):
            res[key] = dict(pattern_bad=[int(x) for x in np.asarray(out["pattern"][key])])
            ts_ = out.get("tstatus" + key[-1])
            if ts_ is not None:
                v, c = np.unique(np.asarray(ts_).ravel(), return_counts=True)
                res[key]["tstatus"] = {int(a): int(b) for a, b in zip(v, c)}
    res["ok"] = all(sum(v["pattern_bad"]) == 0 for v in res.values() if isinstance(v, dict))
    return res
