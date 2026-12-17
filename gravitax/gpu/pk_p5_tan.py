"""Five-phase reduced-state P(k) kernel with sensitivities (tangents).

For every wavenumber node, the P(k) lane integrates the 79-variable hierarchy from the first step to tau0, with the tangents of the
requested directions, and saves delta_cb, delta_c and delta_b at the save times. This module runs the five phases of
gravitax/gpu/pk_p5.py (neutrino fluid after k tau = 40, photon hierarchy cut after decoupling, a smaller state in every phase), each as
its own tangent build, with the phase rules, lane sets, hand-over gathers and step-size hand-over of the five-phase kernel (pk_p5.P5,
which this class extends).

Additions to pk_p5.P5:
  * every phase is a tangent build (C.build(..., tangents=NT)); the tangent state is handed from phase to phase with the same static
    gather as the state (the map is linear), so the sensitivities are those of the five-phase discrete solve;
  * the phase end times are k-only constants (X / k, TAU_A, TAU_S) except where they are clipped at tau0: there the end time moves with
    tau0, and the build gets dt1 = d tau0 (a zero-length lane, whose start and end both sit at tau0, gets dt1 = 0: its state does not
    change);
  * the saves. Every save time lies after TAU_S = 600 Mpc, so only the phases that can run beyond it carry saves: phase 2 (the modes
    whose neutrino hierarchy runs to X / k > 600: k < 0.0667) and phase 5. A phase that carries saves is given all save times; saves
    outside a lane's interval of that phase are masked (marked in the status array), and for every (mode, save) the value of the phase
    whose interval (t0, t1] holds it is kept. The merged arrays are checked finite (status 3 otherwise).

Outputs: S (B, nk, n_save, 3), dS (NT, B, nk, n_save, 3), and a dict with the flat status and tangent-status arrays.
"""
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np

from gradsolve.cuda import cuda_rodas5p as C
from gravitax import kernel_spec as KS
from gravitax.gpu import pk_p5 as P5

# phases (0-based) that carry the saves: 2 and 5 of the five (module docstring)
SAVE_PHASES = (1, 4)


def default_build_kw(device="cuda"):
    """The build options of the P(k) tangent phases: the componentwise residual check at every stage, the gravitax step-size controller
    on the first four variables, fused multiply-add; device 'cuda' or 'cpu' (threaded)."""
    kw = dict(controller="gravitax", norm_idx=tuple(int(i) for i in KS.PK_NORM_IDX), device=device, fmad=True, residual_check="componentwise")
    if device == "cpu":
        kw["cpu_threads"] = True
    return kw


def build_phases_tan(build_kw, nt, cfg=None, save_phases=SAVE_PHASES, log=None):
    """One tangent build per phase. Returns [(handle, hier, phase dict)] and the build time of each phase in seconds. Phases in
    save_phases get the P(k) sources (delta_cb, delta_c, delta_b); saves outside a lane's interval are masked. The others are built
    without saves."""
    kw = {k: v for k, v in build_kw.items() if k not in ("sources", "src_row", "tangents", "live", "layout", "warp_field", "safeguard_stats")}
    out, secs = [], []
    for j, ph in enumerate(P5.phase_list(cfg)):
        hier = P5.hier_cfg(ph["g"], ph["p"], ph["L"])
        f = functools.partial(P5.rhs_gen, hier=hier, nu=ph["nu"], closure="ufa")
        extra = dict(sources=KS.sources_flat_pk, src_row=4) if j in save_phases else {}
        t = time.perf_counter()
        H = C.build(f, int(hier["nvar"]), 7, int(KS.TAB_LEN), tangents=int(nt), **kw, **extra)
        secs.append(time.perf_counter() - t)
        out.append((H, hier, ph))
        if log:
            log("p5tan build phase %d nvar %d %s g %d p %d%s: %.1f s" % (j + 1, hier["nvar"], ph["nu"], ph["g"], ph["p"], " +saves" if extra else "", secs[-1]))
    return out, secs


class P5Tan(P5.P5):
    """The five-phase solve with tangents for one node set (nodes: ascending numpy k; t0n: their start times). built: build_phases_tan's output.
    solve_tan(pr, dpr, ...) returns S, dS and the status arrays. The lane plan, layouts and the hand-over gather are P5.P5's."""

    def __init__(self, nodes, t0n, built, nt, save_phases=SAVE_PHASES):
        super().__init__(nodes, t0n, built)
        self.nt = int(nt)
        self.save_phases = tuple(save_phases)
        for j, (H, _, _) in enumerate(built):
            if not (int(H.nt) == self.nt):
                raise AssertionError((j, H.nt, nt))
            if not (bool(H.has_saves) == (j in self.save_phases)):
                raise AssertionError((j, H.has_saves))
        # the latest end time of the phases built without saves, over their lanes: every save must lie after it (checked at run time through the
        # finite test of the merged saves, and by the caller's t_save[:, 0] > no_save_until)
        nos = [self.plan[j]["rule"][self.plan[j]["rule"] < P5.TAU0_HI] for j in range(len(built)) if j not in self.save_phases]
        self.no_save_until = float(max((x.max() for x in nos if x.size), default=0.0))
        self._tfns = {}

    # ---- the jitted glue of one (B, block) ----------------------------------------------------------------------------------
    def _tan_fns(self, B, built):
        key = (B, id(built))
        if key in self._tfns:
            return self._tfns[key]
        NT, nk, nph = self.nt, self.K.size, len(built)
        fns = []
        for j, (H, hier, ph) in enumerate(built):
            pl = self.plan[j]
            nodes, src, rule = pl["nodes"], pl["src"], pl["rule"]
            n = int(nodes.size)
            has_saves = j in self.save_phases

            def prep(store, dstore, tcur, dtc, p_all, dp_all, tab, dtab, rt, at, tau0, dtau0, ts, dts, srct, dsrct,
                     _H=H, _hier=hier, _nodes=nodes, _src=src, _rule=rule, _n=n, _j=j, _sv=has_saves):
                y0 = self._gather(store, _src, _nodes, _hier)                                       # (B, n, D_j)
                dy0 = self._gather({s: v.reshape((NT * B,) + v.shape[2:]) for s, v in dstore.items()}, _src, _nodes, _hier)
                dy0 = dy0.reshape(NT, B * _n, -1)
                t0 = tcur[:, _nodes]
                r = jnp.maximum(jnp.asarray(_rule)[None, :], t0 * (1 + 1e-9))
                t1 = jnp.minimum(r, tau0[:, None])
                # the end time moves with tau0 only where it is clipped at tau0 and the lane has length; a zero-length lane (t0 = tau0) keeps its state
                moves = (r >= tau0[:, None]) & (t0 < tau0[:, None])
                dt1 = jnp.where(moves[None], dtau0[:, :, None], 0.0).reshape(NT, B * _n)
                kw = dict(t0=t0.reshape(-1), t1=t1.reshape(-1), rtol=jnp.tile(rt[_nodes], B), atol=jnp.tile(at[_nodes], B),
                          dt0=None if _j == 0 else dtc[:, _nodes].reshape(-1), tab=tab,
                          group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), _n), order="k",
                          dy0=dy0, dparams=dp_all[:, :, _nodes].reshape(NT, B * _n, 7), dtab=dtab, dt1=dt1)
                if _sv:
                    kw.update(save_times=ts, srctab=srct, dsave_times=dts, dsrctab=dsrct)
                inp = C.prepare_device(_H, y0.reshape(B * _n, -1), p_all[:, _nodes].reshape(B * _n, 7), **kw)
                return inp, t0, t1

            def post(yf, dyf, na, nr, st, tst, t0, t1, tcur, dtc, acc, rej, _nodes=nodes, _n=n):
                y = yf.astype(jnp.float64).T.reshape(B, _n, -1)
                dy = dyf.astype(jnp.float64).reshape(NT, B, _n, -1)
                dt = (t1 - t0) / jnp.maximum(na.reshape(B, _n), 1)
                return (y, dy, tcur.at[:, _nodes].set(t1), dtc.at[:, _nodes].set(dt), acc.at[:, _nodes].add(na.reshape(B, _n)),
                        rej.at[:, _nodes].add(nr.reshape(B, _n)))

            def take_saves(S, dS, t0, t1, ts, outS, outdS, _nodes=nodes, _n=n):
                """Merge this phase's saves into the (B, nk, n_save, 3) arrays: the entry (mode, save) comes from the phase whose (t0, t1] holds the save time."""
                S = S.reshape(B, _n, ts.shape[1], -1)
                dS = dS.reshape(NT, B, _n, ts.shape[1], -1)
                m = (ts[:, None, :] > t0[:, :, None]) & (ts[:, None, :] <= t1[:, :, None])             # (B, n, n_save)
                outS = outS.at[:, _nodes].set(jnp.where(m[..., None], S, outS[:, _nodes]))
                outdS = outdS.at[:, :, _nodes].set(jnp.where(m[None, ..., None], dS, outdS[:, :, _nodes]))
                return outS, outdS
            fns.append((jax.jit(prep), jax.jit(post), jax.jit(take_saves) if has_saves else None))
        self._tfns[key] = fns
        return fns

    def solve_tan(self, pr, dpr, rt, at, t0s, block=128, max_steps=None):
        """pr: dict p (B, >=nk, 7), y0 (B, >=nk, 79), tab (B, TAB_LEN), t_save (B, n_save), src (B, n_save, 4) (the P(k) pre stage; the first nk
        nodes are used). dpr: dict p_dot (NT, B, >=nk, 7), y0_dot (NT, B, >=nk, 79), tab_dot (NT, B, TAB_LEN), t_save_dot (NT, B, n_save),
        src_dot (NT, B, n_save, 4). rt, at: per-node tolerances (jax arrays, nk); t0s: per-node start times (nk).
        Returns (S (B, nk, n_save, 3), dS (NT, B, nk, n_save, 3), info)."""
        NT, nk, nph = self.nt, self.K.size, len(self.built)
        B = int(pr["tab"].shape[0])
        built = self.built
        ms = int(KS.PK_MAX_STEPS if max_steps is None else max_steps)
        fns = self._tan_fns(B, built)
        p_all, dp_all = pr["p"][:, :nk], dpr["p_dot"][:, :, :nk]
        tab, dtab, tau0, dtau0 = pr["tab"], dpr["tab_dot"], pr["t_save"][:, -1], dpr["t_save_dot"][:, :, -1]
        ts, dts, srct, dsrct = pr["t_save"], dpr["t_save_dot"], pr["src"], dpr["src_dot"]
        nsave = int(ts.shape[1])
        store, dstore = {-1: pr["y0"][:, :nk]}, {-1: dpr["y0_dot"][:, :, :nk]}
        tcur = jnp.tile(jnp.asarray(t0s)[None, :], (B, 1))
        dtc = jnp.full((B, nk), 0.1)
        acc, rej = jnp.zeros((B, nk), jnp.int32), jnp.zeros((B, nk), jnp.int32)
        outS = jnp.full((B, nk, nsave, 3), jnp.nan)
        outdS = jnp.full((NT, B, nk, nsave, 3), jnp.nan)
        stat, tstat, per = [], [], []
        for j, (H, hier, ph) in enumerate(built):
            prep, post, take = fns[j]
            inp, t0, t1 = prep(store, dstore, tcur, dtc, p_all, dp_all, tab, dtab, rt, at, tau0, dtau0, ts, dts, srct, dsrct)
            o = H.run(inp, max_steps=ms, block=block)
            if j in self.save_phases:
                yf, na, nr, st, S, dyf, dS, tst = o
                outS, outdS = take(S, dS, t0, t1, ts, outS, outdS)
            else:
                yf, na, nr, st, dyf, tst = o
            store[j], dstore[j], tcur, dtc, acc, rej = post(yf, dyf, na, nr, st, tst, t0, t1, tcur, dtc, acc, rej)
            stat.append(st); tstat.append(tst); per.append((na, nr))
        self.steps = [(na, nr, st) for (na, nr), st in zip(per, stat)]
        return outS, outdS, dict(stat=stat, tstat=tstat, n_acc=acc, n_rej=rej)

    def lane_status(self, B, info, outS, outdS):
        """Host status arrays: status (B * nk,) and tstatus (NT * B * nk,), nonzero (1-3) for a flagged trajectory (status 4 of a save
        phase, 'save outside [t0, t1]', counts as 0); a mode whose merged arrays are not finite gets status 3."""
        NT, nk = self.nt, self.K.size
        status = np.zeros((B, nk), np.int32)
        tstatus = np.zeros((NT, B, nk), np.int32)
        for j, (st, tst) in enumerate(zip(info["stat"], info["tstat"])):
            nodes = self.plan[j]["nodes"]
            st = np.asarray(st).reshape(B, nodes.size)
            tst = np.asarray(tst).reshape(NT, B, nodes.size)
            bad = np.isin(st, (1, 2, 3)) | ((st == 4) & (j not in self.save_phases))
            status[:, nodes] = np.maximum(status[:, nodes], np.where(bad, np.where(st == 4, 3, st), 0))
            tstatus[:, :, nodes] = np.maximum(tstatus[:, :, nodes], np.where(np.isin(tst, (1, 2, 3)), tst, 0))
        fin = np.asarray(jnp.isfinite(outS).all(axis=(2, 3)) & jnp.isfinite(outdS).all(axis=(0, 3, 4)).reshape(B, nk))
        status = np.where(fin, status, 3)
        return status.reshape(-1), tstatus.reshape(-1)
