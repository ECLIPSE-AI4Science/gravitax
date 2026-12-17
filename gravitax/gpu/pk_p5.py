"""Five-phase reduced-state P(k) kernel. gpu_pk_derivatives (gravitax.gpu_api_pk, setting default_pk_derivatives) runs it,
through gravitax/gpu/pk_p5_tan.py and, with warp_bmax set, directly.

Design: the right-hand sides rhs_gen and hier_cfg below are the phase right-hand sides. Per mode, five phases that
depend on k only (and on tau0 only through the clip of an end time to tau0):
    1  neutrino hierarchy l 25, photons l 4, polarisation l 6      t0 -> min(X / k, TAU_A)
    2  neutrino hierarchy l 25, photons l 24, polarisation l 6     -> X / k                  (modes with X / k > TAU_A)
    3  neutrino fluid (delta_r, q_r, pi_r), photons l 4, pol l 6   -> TAU_A                  (modes with X / k < TAU_A)
    4  neutrino fluid, photons l 24, polarisation l 6              -> max(X / k, TAU_S)
    5  neutrino fluid, photons l 4, polarisation l 4               -> tau0
X = 40, TAU_A = 180 Mpc, TAU_S = 600 Mpc (CFG). Zero-length phases of a mode are skipped; a mode whose end time exceeds tau0 ends at tau0.
Engine: one C.build per phase (its own NVAR and rhs, norm indices PK_NORM_IDX = the first four variables, valid for every
layout), prepare_device with per-trajectory t0 / t1 / dt0 vectors, the state remapped between launches in JAX (blocks cut or zero-padded; new photon
moments start at zero), no saves anywhere: delta_c and delta_b are read from the final state of the mode's last phase (z = 0 is its end), as in the save-free path.
The mode set of a phase is static (a numpy index array over the configuration's nodes, the same for every cosmology and batch): modes inactive by their k alone are left
out; a mode whose end time may exceed tau0 (X / k within TAU0_HI) stays in the later phases with t0 = t1 = tau0 (zero-length mode). TAU0_HI = 20000 Mpc
bounds tau0 of the prior box (checked by the driver at every call it reads tau0).
Between launches the state of a mode is gathered from the phase where the mode last ran (a static map) and put in the new layout with one index gather
(the sentinel column is zero). dt0 of a phase = (t1 - t0) / max(accepted, 1) of the mode's previous phase; phase 1 uses the engine default.
The glue of every phase (gather, times, prepare_device) and the post-processing after it are two jitted functions per phase; the launch H.run is eager.
"""
import jax.numpy as jnp
from gravitax import kernel_spec as KS
from gravitax import perturbations as P
from gravitax import modified_gravity as _mg  # flat Lambda: mg_present(bgv) is False

IX_G = P.IX_G


def hier_cfg(lmaxg=12, lmaxpol=12, lmaxnr=50):
    """lmaxpol = 0: no polarisation tower (E_l dropped; E_2 = 0 in the photon quadrupole source), the layout of
    make_hierarchy_config(drop_polarization=True)."""
    return P.make_hierarchy_config(lmaxnu=0, nqmax=0, lmaxg=lmaxg, lmaxpol=max(lmaxpol, 3), lmaxnr=lmaxnr, drop_polarization=(lmaxpol == 0))


def rhs_gen(t, y, p, tab, hier, nu="hier", closure="ufa"):
    lmaxg, lmaxpol, lmaxnr, ix_pol, ix_r = hier["lmaxg"], hier["lmaxpol"], hier["lmaxnr"], hier["ix_pol"], hier["ix_r"]
    u = jnp.log(t)
    a = KS._lookup_flat(tab, 0, u)
    opacity_in = KS._lookup_flat(tab, 1, u)
    cs2_in = KS._lookup_flat(tab, 2, u)
    bgv = jnp.concatenate([p[1:7], jnp.asarray(KS._BG_TAIL, dtype=p.dtype)])
    if not (not _mg.mg_present(bgv)):
        raise AssertionError
    k = p[0]
    mt = P._common_terms_from_a(a, y, k, bgv, KS._ZERO, ix_r=ix_r, ix_nu=hier["ix_nu"], nqmax=0, de_dynamical=False,
                                ix_fld=None, de_model="fluid", curved=False, mg_ok=True, nu_scalar=False,
                                logpnu_spline=None, nu_fluid=False)
    clxb, vb = mt.clxb, mt.vb
    clxg, qg, pig = mt.clxg, mt.qg, mt.pig
    clxr, qr, pir = mt.clxr, mt.qr, mt.pir
    dgq, z, sigma = mt.dgq, mt.z, mt.sigma
    a, adotoa = mt.a, mt.adotoa
    grhob_t, grhog_t = mt.grhob_t, mt.grhog_t
    opacity = jnp.maximum(opacity_in, 1e-30)
    cs2_b = jnp.maximum(cs2_in, 0.0)
    # photon-to-baryon density ratio, its 4/3 multiple, and the baryon pressure perturbation
    rho_ratio_gb = grhog_t / grhob_t
    rho_ratio_gb43 = 4.0 / 3.0 * rho_ratio_gb
    dp_baryon = cs2_b * clxb
    has_pol = hier.get("has_pol", True)
    E2 = y[ix_pol] if has_pol else 0.0
    cothxor = 1.0 / jnp.maximum(t, 1e-30)
    etak_src = 0.5 * dgq
    eta_block = jnp.array([etak_src])
    clxc_block = jnp.array([-k * z])
    clxb_block = jnp.array([-k * (z + vb)])
    slip_vq = 4.0 / 3.0 * vb - qg
    drag_b = rho_ratio_gb * opacity * slip_vq
    vbdot_full = -adotoa * vb + k * dp_baryon - drag_b
    vb_block = jnp.array([vbdot_full])
    quad_pol = 9.0 / 15.0 * E2
    polter = pig / 10.0 + quad_pol
    div_term_g = 4.0 / 3.0 * z + qg
    clxgdot_full = -k * div_term_g
    c_qg = 2.0 * k / 3.0
    c_pig = 3.0 * k / 5.0
    qgdot_full = (4.0 / 3.0 * (-vbdot_full - adotoa * vb + k * dp_baryon) / rho_ratio_gb43 + k / 3.0 * clxg - c_qg * pig)
    Theta3 = y[IX_G + 3]
    pigdot_full = (2.0 * k / 5.0 * qg - c_pig * Theta3 - opacity * (pig - polter) + 8.0 / 15.0 * k * sigma)
    ell_g = jnp.arange(3, lmaxg)
    up_g = k * (ell_g + 1) / (2 * ell_g + 1)
    higher_g = (k * ell_g / (2 * ell_g + 1) * y[IX_G + ell_g - 1] - up_g * y[IX_G + ell_g + 1] - opacity * y[IX_G + ell_g])
    g_lmax = (k * y[IX_G + lmaxg - 1] - (lmaxg + 1) * cothxor * y[IX_G + lmaxg] - opacity * y[IX_G + lmaxg])
    photon_block = jnp.concatenate([jnp.array([clxgdot_full, qgdot_full, pigdot_full]), higher_g, jnp.array([g_lmax])])
    if has_pol:
        idx_pol_next = ix_pol + 1
        pol_next = y[idx_pol_next]
        c_pol_next = k / 3.0
        E2dot_full = -opacity * (E2 - polter) - c_pol_next * pol_next
        ell_pol = jnp.arange(3, lmaxpol)
        idx_pol = ix_pol + ell_pol - 2
        pol_num = (ell_pol + 3) * (ell_pol - 1)
        polfac = pol_num / (ell_pol + 1)
        up_pol = polfac * k / (2 * ell_pol + 1)
        higher_pol = (-opacity * y[idx_pol] + k * ell_pol / (2 * ell_pol + 1) * y[idx_pol - 1] - up_pol * y[idx_pol + 1])
        idx_last = ix_pol + lmaxpol - 2
        poltruncfac_k = k * lmaxpol / jnp.maximum(lmaxpol - 2.0, 1.0)
        pol_last = (-opacity * y[idx_last] + poltruncfac_k * y[idx_last - 1] - (lmaxpol + 3) * cothxor * y[idx_last])
        pol_block = jnp.concatenate([jnp.array([E2dot_full]), higher_pol, jnp.array([pol_last])])
    else:
        pol_block = jnp.zeros((0,))
    div_term_r = 4.0 / 3.0 * z + qr
    nr0 = -k * div_term_r
    nr1 = k / 3.0 * (clxr - 2.0 * pir)
    if nu == "hier":
        N3 = y[ix_r + 3]
        c_nr2 = 3.0 * k / 5.0
        up_nr = k * (jnp.arange(3, lmaxnr) + 1) / (2 * jnp.arange(3, lmaxnr) + 1)
        nr2 = 2.0 * k / 5.0 * qr - c_nr2 * N3 + 8.0 / 15.0 * k * sigma
        ell_nr = jnp.arange(3, lmaxnr)
        higher_nr = (k * ell_nr / (2 * ell_nr + 1) * y[ix_r + ell_nr - 1] - up_nr * y[ix_r + ell_nr + 1])
        nr_lmax = (k * y[ix_r + lmaxnr - 1] - (lmaxnr + 1) * cothxor * y[ix_r + lmaxnr])
        nu_block = jnp.concatenate([jnp.array([nr0, nr1, nr2]), higher_nr, jnp.array([nr_lmax])])
    else:
        if not (nu == "fluid" and lmaxnr == 2):
            raise AssertionError
        if closure == "ufa":
            nr2 = P._ufa_pi_rate(k, z, qr, pir, cot=cothxor)      # the closure of the blend and of the fluid right-hand side
        elif closure == "frozen":
            nr2 = 0.0 * pir            # the shear is held at its value at the switch
        else:
            raise ValueError(closure)
        nu_block = jnp.array([nr0, nr1, nr2])
    return jnp.concatenate([eta_block, clxc_block, clxb_block, vb_block, photon_block, pol_block, nu_block])


# ---------------------------------------------------------------- the five-phase driver
import functools
import numpy as np
import jax
from gradsolve.cuda import cuda_rodas5p as C
import os
# PKO_P5_FUSE=1 (opt-in; unset = the per-phase glue below, unchanged): the same operations in 6 jitted calls per solve instead
# of 11 jitted + 8 eager ones. start = the setup (slices, tile, full, zeros) + prep of phase 1; mid_j = post of phase j + prep of phase j + 1;
# end = post of the last phase + finish. The launches H.run stay eager between them. Same arithmetic.
FUSE = os.environ.get("PKO_P5_FUSE") == "1"
# PKO_P5_JIT=1 (opt-in; unset = FUSE / the per-phase glue): the whole solve (the setup, the five launches, the
# glue between them and the finish) as ONE jitted call per (B, blocks): FUSE's start / mid_j / end and the launches traced together, so the host
# dispatches one executable instead of 6 jitted calls + 5 launches. Same operations (P_cb checked against the per-phase glue on the CPU).
JIT = os.environ.get("PKO_P5_JIT") == "1"
# PKO_P5_MERGE23=1 (opt-in; unset = the five launches): in the JIT solve with the warp phases, phases 2 and 3 run
# in ONE launch (gradsolve.cuda.parlaunch.build_parallel: needs a gradsolve engine with parlaunch). Their mode sets are disjoint and both start from
# phase 1's end state, so phase 3's inputs are prepared before phase 2's post (which writes phase-2 modes only) and each mode runs its own
# phase's warp solver: steps and states equal the two launches'. The GPU waits for the slower of the two mode sets instead of both in
# turn. Other modes and the per-thread layout (B > PKO_LAYOUT_BMAX) keep the five launches.
MERGE23 = os.environ.get("PKO_P5_MERGE23") == "1"
# PKO_P5_ONE=1 (opt-in; unset = the five launches): in the JIT solve with the warp phases, every
# mode runs its whole chain of phases in ONE launch (gradsolve.cuda.parlaunch.build_chain: needs a gradsolve engine with parlaunch.build_chain). The kernel hands
# the state on with the same gathers as _gather (copies of the previous phase's end state, zeros for new moments) and the same time rule as
# prep (t1 = min(max(rule, t0 (1 + 1e-9)), tau0); dt0 = the previous phase's (t1 - t0) / max(accepted, 1)), so each phase's steps and state
# equal the five launches'. The GPU waits for the longest single chain instead of the sum of every phase's slowest mode.
# PKO_P5_ONE_MAXRREG=r (optional): register cap r for that kernel. Takes precedence over PKO_P5_MERGE23.
ONE = os.environ.get("PKO_P5_ONE") == "1"
ONE_MAXRREG = int(os.environ.get("PKO_P5_ONE_MAXRREG") or 0)

CFG = dict(X=40.0, L=25, g_lo=4, g=24, p=6, tau_a=180.0, tau_s=600.0, g_end=4, p_end=4)
TAU0_HI = 20000.0


def phase_list(cfg=None):
    """The five phases: dicts nu ('hier' | 'fluid'), L (neutrino l_max, hier only), g, p, end (rule)."""
    c = dict(CFG, **(cfg or {}))
    gl = min(c["g_lo"], c["g"])
    return [dict(nu="hier", L=c["L"], g=gl, p=c["p"], end=("min", c["X"], c["tau_a"])),
            dict(nu="hier", L=c["L"], g=c["g"], p=c["p"], end=("kt", c["X"])),
            dict(nu="fluid", L=2, g=gl, p=c["p"], end=("tau", c["tau_a"])),
            dict(nu="fluid", L=2, g=c["g"], p=c["p"], end=("max", c["X"], c["tau_s"])),
            dict(nu="fluid", L=2, g=c["g_end"], p=c["p_end"], end=None)]


def _end(rule, K, none_value):
    if rule is None:
        return np.full(K.size, none_value)
    if rule[0] == "kt":
        return rule[1] / K
    if rule[0] == "tau":
        return np.full(K.size, float(rule[1]))
    if rule[0] == "max":
        return np.maximum(rule[1] / K, float(rule[2]))
    if rule[0] == "min":
        return np.minimum(rule[1] / K, float(rule[2]))
    raise ValueError(rule)


H79 = hier_cfg(12, 12, 50)


def _blocks(h):
    npol = (h["lmaxpol"] - 1) if h["has_pol"] else 0
    return [(0, 4), (4, h["lmaxg"] + 1), (h["ix_pol"], npol), (h["ix_r"], h["nvar"] - h["ix_r"])]


def remap_index(h_from, h_to):
    """Source index of every state of the target layout; padded states point at index D_from (a zero column is appended before the gather)."""
    idx = np.full(h_to["nvar"], h_from["nvar"], dtype=np.int32)
    for (a, na), (b, nb) in zip(_blocks(h_from), _blocks(h_to)):
        m = min(na, nb)
        idx[b:b + m] = a + np.arange(m)
    return idx


def build_phases(build_kw, cfg=None, log=None, fields=None):
    """One C.build per phase: the P(k) driver's options without saves. Returns ([(handle, hier, phase dict)], list).
    Phases whose right-hand side is not homogeneous linear in y are
    built with warp_field='code'. fields (a list, appended to) gets one dict per phase: requested, used and the build message."""
    import time
    out, secs = [], []
    kw = {k: v for k, v in build_kw.items() if k not in ("sources", "src_row")}
    for ph in phase_list(cfg):
        hier = hier_cfg(ph["g"], ph["p"], ph["L"])
        f = functools.partial(rhs_gen, hier=hier, nu=ph["nu"], closure="ufa")
        t = time.perf_counter()
        rec = dict(phase=len(out) + 1, nvar=int(hier["nvar"]), requested=kw.get("warp_field"), used=kw.get("warp_field"), refusal=None)
        try:
            H = C.build(f, int(hier["nvar"]), 7, int(KS.TAB_LEN), **kw)
        except Exception as e:
            if kw.get("layout") != "warp" or kw.get("warp_field") != "matvec":
                raise
            rec.update(used="code", refusal="%s: %s" % (type(e).__name__, str(e)[:300]))
            H = C.build(f, int(hier["nvar"]), 7, int(KS.TAB_LEN), **dict(kw, warp_field="code"))
        if fields is not None:
            fields.append(rec)
        secs.append(time.perf_counter() - t)
        out.append((H, hier, ph))
        if log:
            log("p5 build nvar %d %s g %d p %d" % (hier["nvar"], ph["nu"], ph["g"], ph["p"]))
    return out, secs


class P5:
    """The five-phase solve for one node set. nodes: the configuration's k nodes (numpy, ascending); t0n: their start times (numpy);
    built: build_phases' output. solve(pr, B, rt, at, t0s, block) mirrors the driver's (gravitax/gpu/pk_route.py) solve, _ns path: (S (B, nk, 1, 3), status, n_acc, n_rej).
    built_w (optional, PKO_LAYOUT=warp): the same five phases built with the warp layout; used at B <= bmax with launch block warp_block, as the default kernel does
    (the driver's kernel_for). The state of a float32 build (PKO_PRECISION) is cast to float64 right after each launch, before the remap and the post.
    warp_block: one launch block for every warp phase, or one per phase (a sequence of len(built); PKO_WARP_BLOCK=b1,b2,...). mode: None (the module's
    JIT / FUSE switches) or 'jit' / 'fuse' / 'plain' for this object."""

    def __init__(self, nodes, t0n, built, built_w=None, bmax=0, warp_block=32, mode=None, merge23=None, one=None, one_maxrreg=None):
        self.K = np.asarray(nodes, dtype=np.float64)
        n = self.K.size
        wb = (int(warp_block),) * len(built) if np.ndim(warp_block) == 0 else tuple(int(b) for b in warp_block)
        if not (len(wb) == len(built)):
            raise AssertionError(f"warp_block: one block or one per phase ({len(built)}), got {warp_block}")
        if not (mode in (None, "jit", "fuse", "plain")):
            raise AssertionError(mode)
        self.built, self.built_w, self.bmax, self.warp_blocks, self.used = built, built_w, int(bmax), wb, "thread"
        self.warp_block, self.mode = wb[0], mode
        if not (built_w is None or [h["nvar"] for _, h, _ in built_w] == [h["nvar"] for _, h, _ in built]):
            raise AssertionError
        self.layouts = [H79] + [h for _, h, _ in built]                  # layout index s + 1 for phase s, 0 = the pre's y0
        tcur = np.asarray(t0n, dtype=np.float64).copy()
        done = np.zeros(n, bool)
        last = np.full(n, -1)
        self.plan = []
        for j, (_, hier, ph) in enumerate(built):
            r = _end(ph["end"], self.K, TAU0_HI)
            act = (~done) & (r > tcur * (1 + 1e-9))
            nodes_j = np.where(act)[0]
            self.plan.append(dict(nodes=nodes_j, src=last[nodes_j].copy(), rule=_end(ph["end"], self.K, np.inf)[nodes_j]))
            tcur[act] = np.minimum(r[act], TAU0_HI)
            done |= act & (r >= TAU0_HI)
            last[nodes_j] = j
        if not (np.all(last >= 0)):
            raise AssertionError("a mode is in no phase")
        self.last = last
        self.steps = None
        self._fns = {}
        self.merge23 = MERGE23 if merge23 is None else bool(merge23)     # PKO_P5_MERGE23 (see MERGE23)
        self._par = {}
        self.one = ONE if one is None else bool(one)                    # PKO_P5_ONE (see ONE)
        self.one_maxrreg = ONE_MAXRREG if one_maxrreg is None else int(one_maxrreg)
        self._chain = {}

    # ---- static gather: states (dict source-phase -> (B, n_s, D_s)) of the modes 'sel' (positions in 'nodes') into layout 'lay_to'
    def _gather(self, store, src, nodes, lay_to_h):
        B = next(iter(store.values())).shape[0]
        pieces, order = [], []
        for s in np.unique(src):
            lanes = np.where(src == s)[0]
            pos = np.searchsorted(self.plan[s]["nodes"], nodes[lanes]) if s >= 0 else nodes[lanes]
            y = store[int(s)][:, pos, :]
            y = jnp.concatenate([y, jnp.zeros(y.shape[:2] + (1,), y.dtype)], axis=2)
            lay_from = H79 if s < 0 else self.layouts[s + 1]
            pieces.append(y[:, :, remap_index(lay_from, lay_to_h)])
            order.append(lanes)
        y = jnp.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
        inv = np.argsort(np.concatenate(order), kind="stable")
        return y[:, inv, :]

    def _fns_for(self, B, block, built):
        key = (B, block, id(built))          # block: the per-phase launch blocks (a tuple); the glue does not read it
        if key in self._fns:
            return self._fns[key]
        fns = []
        for j, (H, hier, ph) in enumerate(built):
            pl = self.plan[j]
            nodes, src, rule = pl["nodes"], pl["src"], pl["rule"]
            n = int(nodes.size)

            def prep(store, tcur, dtc, p_all, tab, rt, at, tau0, _H=H, _hier=hier, _nodes=nodes, _src=src, _rule=rule, _n=n, _j=j):
                y0 = self._gather(store, _src, _nodes, _hier)
                t0 = tcur[:, _nodes]
                t1 = jnp.minimum(jnp.maximum(jnp.asarray(_rule)[None, :], t0 * (1 + 1e-9)), tau0[:, None])
                dt0 = None if _j == 0 else dtc[:, _nodes].reshape(-1)
                inp = C.prepare_device(_H, y0.reshape(B * _n, -1), p_all[:, _nodes].reshape(B * _n, 7), t0=t0.reshape(-1), t1=t1.reshape(-1),
                                       rtol=jnp.tile(rt[_nodes], B), atol=jnp.tile(at[_nodes], B), dt0=dt0, tab=tab,
                                       group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), _n), order="k")
                return inp, t0, t1

            def post(yf, na, nr, st, t0, t1, tcur, dtc, acc, rej, stt, _nodes=nodes, _n=n):
                y = yf.astype(jnp.float64).T.reshape(B, _n, -1)      # a float32 kernel: the state, the remap and the post stay float64
                dt = (t1 - t0) / jnp.maximum(na.reshape(B, _n), 1)
                return (y, tcur.at[:, _nodes].set(t1), dtc.at[:, _nodes].set(dt), acc.at[:, _nodes].add(na.reshape(B, _n)),
                        rej.at[:, _nodes].add(nr.reshape(B, _n)), stt.at[:, _nodes].max(st.reshape(B, _n)))
            fns.append((jax.jit(prep), jax.jit(post)))

        last = self.last

        def finish(store, p_all):
            """delta_cb, delta_c, delta_b at the end of every mode's last phase: (B, nk, 1, 3), as the _ns path of the driver's solve."""
            pieces, order = [], []
            for s in np.unique(last):
                lanes = np.where(last == s)[0]
                pos = np.searchsorted(self.plan[s]["nodes"], lanes)
                pieces.append(store[int(s)][:, pos, 1:3])
                order.append(lanes)
            yy = jnp.concatenate(pieces, axis=1)[:, np.argsort(np.concatenate(order), kind="stable"), :]
            yc, yb = yy[..., 0], yy[..., 1]
            return jnp.stack([(p_all[..., 3] * yc + p_all[..., 4] * yb) / (p_all[..., 3] + p_all[..., 4]), yc, yb], -1)[:, :, None, :]
        self._fns[key] = (fns, jax.jit(finish))
        return self._fns[key]

    def _fused_for(self, B, block, built):
        """PKO_P5_FUSE: start / mid_j / end as described at FUSE; they call the per-phase prep / post / finish of _fns_for inside one jit each."""
        key = ("fused", B, block, id(built))
        if key in self._fns:
            return self._fns[key]
        fns, finish = self._fns_for(B, block, built)
        nk, nph = self.K.size, len(built)

        def start(p_full, tab, t_save, y0_full, t0s, rt, at):
            p_all, tau0 = p_full[:, :nk], t_save[:, -1]
            store = {-1: y0_full[:, :nk]}
            tcur = jnp.tile(t0s[None, :], (B, 1))
            dtc = jnp.full((B, nk), 0.1)
            acc = jnp.zeros((B, nk), jnp.int32); rej = jnp.zeros((B, nk), jnp.int32); stt = jnp.zeros((B, nk), jnp.int32)
            inp, t0, t1 = fns[0][0](store, tcur, dtc, p_all, tab, rt, at, tau0)
            return (inp, t0, t1), (store, tcur, dtc, acc, rej, stt, p_all, tau0)

        def make_mid(j):
            def mid(yf, na, nr, st, t0, t1, state, tab, rt, at):
                store, tcur, dtc, acc, rej, stt, p_all, tau0 = state
                y, tcur, dtc, acc, rej, stt = fns[j][1](yf, na, nr, st, t0, t1, tcur, dtc, acc, rej, stt)
                store = dict(store); store[j] = y
                inp, t0n, t1n = fns[j + 1][0](store, tcur, dtc, p_all, tab, rt, at, tau0)
                return (inp, t0n, t1n), (store, tcur, dtc, acc, rej, stt, p_all, tau0)
            return mid

        def end(yf, na, nr, st, t0, t1, state):
            store, tcur, dtc, acc, rej, stt, p_all, tau0 = state
            y, tcur, dtc, acc, rej, stt = fns[nph - 1][1](yf, na, nr, st, t0, t1, tcur, dtc, acc, rej, stt)
            store = dict(store); store[nph - 1] = y
            S = finish({k: v for k, v in store.items() if k >= 0}, p_all)
            return S, stt.reshape(-1), acc.reshape(-1), rej.reshape(-1)

        self._fns[key] = (jax.jit(start), [jax.jit(make_mid(j)) for j in range(nph - 1)], jax.jit(end))
        return self._fns[key]

    def _solve_fused(self, pr, B, rt, at, t0s, block, built):
        start, mids, end = self._fused_for(B, block, built)
        (inp, t0, t1), state = start(pr["p"], pr["tab"], pr["t_save"], pr["y0"], t0s, rt, at)
        per = []
        for j, (H, hier, ph) in enumerate(built):
            yf, na, nr, st = H.run(inp, max_steps=int(KS.PK_MAX_STEPS), block=block[j])
            per.append((na, nr, st))
            if j < len(built) - 1:
                (inp, t0, t1), state = mids[j](yf, na, nr, st, t0, t1, state, pr["tab"], rt, at)
        self.steps = per
        return end(yf, na, nr, st, t0, t1, state)

    def merge23_applies(self, built):
        """PKO_P5_MERGE23 applies to this phase set: five warp phases, phases 2 and 3 on disjoint modes that both come from phase 1."""
        if not self.merge23 or built is not self.built_w or len(built) != 5:
            return False
        p2, p3 = self.plan[1], self.plan[2]
        return (not np.intersect1d(p2["nodes"], p3["nodes"]).size) and bool(np.all(p2["src"] == 0)) and bool(np.all(p3["src"] == 0))

    def _par_for(self, built):
        if id(built) not in self._par:
            from gradsolve.cuda import parlaunch as PL      # needs a gradsolve engine with parlaunch
            self._par[id(built)] = PL.build_parallel([built[1][0], built[2][0]])
        return self._par[id(built)]

    def one_applies(self, built):
        """PKO_P5_ONE applies to this phase set: the warp phases (B <= PKO_LAYOUT_BMAX)."""
        return bool(self.one) and built is self.built_w

    def _chain_for(self, built):
        """build_chain of the phases (cached per phase set and register cap) and its static tables: act, rule [nph, nk], the gather table."""
        key = (id(built), self.one_maxrreg)
        if key not in self._chain:
            from gradsolve.cuda import parlaunch as PL      # needs a gradsolve engine with parlaunch.build_chain
            fl = ("-maxrregcount=%d" % self.one_maxrreg,) if self.one_maxrreg else ()
            ch = PL.build_chain([b[0] for b in built], extra_flags=fl)
            nk, nph = self.K.size, len(built)
            act = np.zeros((nph, nk), np.int32)
            rule = np.full((nph, nk), np.inf)
            idx = {}
            for j, (_, hier, _) in enumerate(built):
                pl = self.plan[j]
                act[j, pl["nodes"]] = 1
                rule[j, pl["nodes"]] = pl["rule"]
                for s in np.unique(pl["src"]):
                    lay = H79 if s < 0 else self.layouts[s + 1]
                    ri = remap_index(lay, hier)
                    idx[(int(s), j)] = np.where(ri >= lay["nvar"], -1, ri)        # remap_index's padding column = zero
            self._chain[key] = (ch, act, rule, ch.gather_table(idx))
        return self._chain[key]

    def _jit_for(self, B, block, built):
        """PKO_P5_JIT: start, the five launches and mid_j, end in one jit (the jitted pieces of _fused_for inline into it).
        With PKO_P5_MERGE23 (merge23_applies): phases 2 and 3 in one parallel launch, phase 3 prepared from the state after phase 1.
        With PKO_P5_ONE (one_applies): every mode's chain of phases in one launch (build_chain); the finish is _fns_for's."""
        one = self.one_applies(built)
        merge = (not one) and self.merge23_applies(built)
        key = ("jit", B, block, id(built), merge, one, self.one_maxrreg if one else 0)
        if key in self._fns:
            return self._fns[key]
        nph = len(built)
        if one:
            _, finish = self._fns_for(B, block, built)
            CH, act, rule, gidx = self._chain_for(built)
            nk = self.K.size
            n = B * nk
            ms = int(KS.PK_MAX_STEPS)
            lanes = [(np.arange(B)[:, None] * nk + self.plan[j]["nodes"][None, :]).reshape(-1) for j in range(nph)]
            lastp = [(int(s), self.plan[int(s)]["nodes"]) for s in np.unique(self.last)]

            def whole_one(p_full, tab, t_save, y0_full, t0s, rt, at):
                p_all, tau0 = p_full[:, :nk], t_save[:, -1]
                p = p_all.reshape(n, -1).T
                yl, cnt = CH.run(y0=y0_full[:, :nk].reshape(n, -1).T, p=p, t0=jnp.tile(t0s, B), tend=jnp.repeat(tau0, nk),
                                 dt0=jnp.full((n,), 0.1), rtol=jnp.tile(rt, B), atol=jnp.tile(at, B), tab=tab,
                                 group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk), node=jnp.tile(jnp.arange(nk, dtype=jnp.int32), B),
                                 act=act, rule=rule, gidx=gidx, tmap=jnp.argsort(p[0], stable=True).astype(jnp.int32),
                                 max_steps=ms, block=block[0])
                Y = yl.T.reshape(B, nk, -1)
                S = finish({s: Y[:, nodes, :] for s, nodes in lastp}, p_all)
                acc = sum(cnt[3 * j] for j in range(nph)); rej = sum(cnt[3 * j + 1] for j in range(nph))
                stt = jnp.zeros((n,), jnp.int32)
                for j in range(nph):
                    stt = jnp.maximum(stt, cnt[3 * j + 2])
                per = tuple((cnt[3 * j][lanes[j]], cnt[3 * j + 1][lanes[j]], cnt[3 * j + 2][lanes[j]]) for j in range(nph))
                return (S, stt, acc, rej), per
            self._fns[key] = jax.jit(whole_one)
            return self._fns[key]
        start, mids, end = self._fused_for(B, block, built)
        if merge:
            fns, _ = self._fns_for(B, block, built)
            PH = self._par_for(built)
            ms = int(KS.PK_MAX_STEPS)

            def whole_m(p_full, tab, t_save, y0_full, t0s, rt, at):
                (inp, t0, t1), state = start(p_full, tab, t_save, y0_full, t0s, rt, at)
                yf, na, nr, st = built[0][0].run(inp, max_steps=ms, block=block[0])
                per = [(na, nr, st)]
                (inp2, t02, t12), state = mids[0](yf, na, nr, st, t0, t1, state, tab, rt, at)          # post 1 + prep 2
                store, tcur, dtc, acc, rej, stt, p_all, tau0 = state
                inp3, t03, t13 = fns[2][0](store, tcur, dtc, p_all, tab, rt, at, tau0)                 # prep 3: phase-3 modes are phase 1's
                o2, o3 = PH.run([inp2, inp3], max_steps=ms, block=block[1])
                per += [tuple(o2[1:]), tuple(o3[1:])]
                y, tcur, dtc, acc, rej, stt = fns[1][1](*o2, t02, t12, tcur, dtc, acc, rej, stt)        # post 2 (phase-2 modes only)
                store = dict(store); store[1] = y
                state = (store, tcur, dtc, acc, rej, stt, p_all, tau0)
                (inp, t0, t1), state = mids[2](*o3, t03, t13, state, tab, rt, at)                      # post 3 + prep 4
                for j in (3, 4):
                    yf, na, nr, st = built[j][0].run(inp, max_steps=ms, block=block[j])
                    per.append((na, nr, st))
                    if j < nph - 1:
                        (inp, t0, t1), state = mids[j](yf, na, nr, st, t0, t1, state, tab, rt, at)
                return end(yf, na, nr, st, t0, t1, state), tuple(per)
            self._fns[key] = jax.jit(whole_m)
            return self._fns[key]

        def whole(p_full, tab, t_save, y0_full, t0s, rt, at):
            (inp, t0, t1), state = start(p_full, tab, t_save, y0_full, t0s, rt, at)
            per = []
            for j, (H, hier, ph) in enumerate(built):
                yf, na, nr, st = H.run(inp, max_steps=int(KS.PK_MAX_STEPS), block=block[j])
                per.append((na, nr, st))
                if j < nph - 1:
                    (inp, t0, t1), state = mids[j](yf, na, nr, st, t0, t1, state, tab, rt, at)
            return end(yf, na, nr, st, t0, t1, state), tuple(per)
        self._fns[key] = jax.jit(whole)
        return self._fns[key]

    def _solve_jit(self, pr, B, rt, at, t0s, block, built):
        out, per = self._jit_for(B, block, built)(pr["p"], pr["tab"], pr["t_save"], pr["y0"], t0s, rt, at)
        self.steps = list(per)
        return out

    def solve(self, pr, B, rt, at, t0s, block):
        """rt, at: per-node tolerances (jax, on the kernel's device), t0s: per-node start times (jax). pr: the pre's outputs (nodes first nk)."""
        nk = self.K.size
        warp = self.built_w is not None and B <= self.bmax
        built, block = (self.built_w, self.warp_blocks) if warp else (self.built, (int(block),) * len(self.built))
        self.used = "warp" if warp else "thread"
        mode = self.mode or ("jit" if JIT else "fuse" if FUSE else "plain")
        if mode == "jit":
            return self._solve_jit(pr, B, rt, at, t0s, block, built)
        if mode == "fuse":
            return self._solve_fused(pr, B, rt, at, t0s, block, built)
        fns, finish = self._fns_for(B, block, built)
        p_all, tab, tau0 = pr["p"][:, :nk], pr["tab"], pr["t_save"][:, -1]
        store = {-1: pr["y0"][:, :nk]}
        tcur = jnp.tile(t0s[None, :], (B, 1))
        dtc = jnp.full((B, nk), 0.1)
        acc = jnp.zeros((B, nk), jnp.int32); rej = jnp.zeros((B, nk), jnp.int32); stt = jnp.zeros((B, nk), jnp.int32)
        per = []
        for j, (H, hier, ph) in enumerate(built):
            prep, post = fns[j]
            inp, t0, t1 = prep(store, tcur, dtc, p_all, tab, rt, at, tau0)
            yf, na, nr, st = H.run(inp, max_steps=int(KS.PK_MAX_STEPS), block=block[j])
            store[j], tcur, dtc, acc, rej, stt = post(yf, na, nr, st, t0, t1, tcur, dtc, acc, rej, stt)
            per.append((na, nr, st))
        self.steps = per
        S = finish({k: v for k, v in store.items() if k >= 0}, p_all)
        return S, stt.reshape(-1), acc.reshape(-1), rej.reshape(-1)

    def steps_summary(self):
        """Attempts (accepted + rejected) and statuses of the last solve, per phase: modes, nvar, total, max per mode, status counts."""
        out = []
        for j, (na, nr, st) in enumerate(self.steps):
            na, nr, st = (np.asarray(jax.device_get(x)) for x in (na, nr, st))
            tot = na + nr
            out.append(dict(phase=j + 1, kernel=self.used, nu=self.built[j][2]["nu"], nvar=int(self.layouts[j + 1]["nvar"]), lanes_per_cosmology=int(self.plan[j]["nodes"].size),
                            attempts_total=int(tot.sum()), attempts_max_lane=int(tot.max()) if tot.size else 0,
                            status=dict(zip(*(x.tolist() for x in np.unique(st, return_counts=True))))))
        return out
