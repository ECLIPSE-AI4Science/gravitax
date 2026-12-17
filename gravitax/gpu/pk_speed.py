"""Alternative pre stages for the P(k) route.

    pre_one_v(th, rd=None, nodes=None, take=None)   a copy of pk_d1_problem.pre_one with three opt-in arguments: rd = a (z_arr,
        x_e, T_mat) recombination history (None: compute_thermodynamics' own segscan, as there); nodes = (k_nodes, t0) of
        another node set (None: the 106 nodes of pk_d1_problem); take = indices into the 79-variable layout (None: all).
    make_pre(nodes_np=None, take=None)              jit(vmap(pre_one_v)); (None, None) returns pk_d1_problem's own jitted pre.
    make_pre_rec(device, nodes_np, take, ...)       the pre stage with gradsolve's recombination kernel: the C_ell route's
        E2E_REC=gpu (gravitax/gpu/e2e_kernel.py _make_pre_rec, massless case) with this P(k) pre in place of its C_ell pre.
    hier_variant(lmaxg, lmaxpol, lmaxnr)            a lower photon / polarisation / massless-neutrino truncation: its right-hand
        side, NVAR and the indices ('take') that map the 79-variable initial condition onto it.
    nodes_for(k_nodes_np)                           (k_nodes, t0) for a node set, pk_d1_problem's start-time rule."""
import functools, os, time
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from gravitax.gpu import e2e_kernel as E  # noqa: E402
from gravitax.gpu import pk_d1_problem as PK  # noqa: E402
from gravitax import kernel_spec as KS  # noqa: E402
from gravitax import perturbations as P  # noqa: E402
from gravitax.background import compute_background, conformal_time  # noqa: E402
from gravitax.thermodynamics import compute_thermodynamics  # noqa: E402


def nodes_for(k_nodes_np):
    """(k_nodes, t0) jnp arrays of a node set: pk_d1_problem's start-time rule (the C_ell rule floored at the tables' first knot)."""
    k = np.asarray(k_nodes_np, dtype=np.float64)
    t0 = np.maximum(np.maximum(np.minimum(0.001 / k, 0.1), 1e-5), PK.T0_FLOOR)
    return jnp.asarray(k), jnp.asarray(t0)


# PKO_PRE_LEAN=1 (opt-in, read here by make_pre / make_pre_rec; unset or 0 = the default path): the pre stage
# drops the work the P(k) kernel and post never read: visibility, exp(-kappa), the derivative splines, drag depth / z_drag, z_star / tau_star /
# r_s / k_D / delta_tau_*, age, tau_eq, the massive-neutrino tables at m_nu = 0 (a one-point fill of the same 512-knot tables) and the source
# rows (zeros of the same shape; the kernel ignores them for P(k), kernel_spec.sources_flat_pk).
PRE_LEAN = os.environ.get("PKO_PRE_LEAN", "0") == "1"
# PKO_PRE_LOOPFREE=1 (opt-in, applied at import): every search of the P(k) pre without a
# sequential while loop, each with the SAME index as jnp.searchsorted, so the same values: the reionization block's lookups (thermodynamics._REION_LOOPFREE:
# fixed-window indices from numpy, the x_e lookup by a bucket table, the ln rho_nu lookup in the optical-depth quadrature by its uniform knots), the
# remaining jnp.interp of the thermodynamics grid constants (thermodynamics._INTERP_SEARCH) and every spline lookup (spline._SEARCH) by the unrolled
# binary search ('scan_unrolled'). Pair with PKO_REION_ROOT=grid_newton.
PRE_LOOPFREE = os.environ.get("PKO_PRE_LOOPFREE", "0") == "1"
# PKO_PRE_OVERLAP=1 (opt-in, read by make_pre_rec with the host recombination; unset or 0 = the default): the card's background
# (the recombination-independent start of pre_one_v) is its own jit, dispatched BEFORE the host recombination so the card computes it while the
# host threads integrate; the rest of the card part then takes that background, and the recombination status is checked after the card work is
# queued (not before). Same operations; a different jit boundary.
PRE_OVERLAP = (os.environ.get("PKO_PRE_OVERLAP") or "0") == "1"
if not ((os.environ.get("PKO_PRE_OVERLAP") or "0") in ("0", "1")):
    raise AssertionError(os.environ.get("PKO_PRE_OVERLAP"))
if not (os.environ.get("PKO_PRE_LOOPFREE", "0") in ("0", "1")):
    raise AssertionError(os.environ.get("PKO_PRE_LOOPFREE"))
if PRE_LOOPFREE:
    from gravitax import thermodynamics as _THL, spline as _SPL
    _THL._REION_LOOPFREE = True; _THL._INTERP_SEARCH = "scan_unrolled"; _SPL._SEARCH = "scan_unrolled"


def _lean_params(p, th):
    """p with the lean flags (Python bools; read by compute_background / compute_thermodynamics). m_nu = 0 tables only if m_nu is fixed at 0."""
    p["_pk_lean"] = True
    if float(E.BASE.get("mnu", 0.0)) == 0.0 and "mnu" not in th:
        p["_pk_lean_nu0"] = True
    return p


def pre_one_v(th, rd=None, nodes=None, take=None, lean=False, bg=None):
    """pk_d1_problem.pre_one (one cosmology; th: dict of scalars over E.SAMPLED) with the opt-in rd, nodes, take (module docstring)
    and lean (PKO_PRE_LEAN above; False = the default). bg: the background already computed (PKO_PRE_OVERLAP); None = computed here."""
    p = dict(E.BASE); p.update(th)
    if lean:
        _lean_params(p, th)
    if bg is None:
        bg = compute_background(params=p)
    thermo = compute_thermodynamics(bg, p) if rd is None else compute_thermodynamics(bg, p, recomb_data=rd)
    kn, t0n = (PK.K_NODES, PK.T0) if nodes is None else nodes
    g = P.tabulate_perturbation_inputs(bg, thermo, uniform_interp=True, n_uniform=KS.N_UNIFORM)
    sp = [g["sp_a"]._u, g["sp_opacity"]._u, g["sp_cs2"]._u]
    U = sp[0]._x; n = U.shape[0]
    tab = jnp.concatenate([jnp.stack([U[0], (U[-1] - U[0]) / (n - 1)])] + [x for s in sp for x in (s._y, s._S)])
    bgv = g["bg_vec"]
    prow = jnp.concatenate([kn[:, None], jnp.broadcast_to(bgv[:6], (kn.shape[0], 6))], axis=1)
    y0 = KS._ics_batch_pk(kn, t0n, bg["grhornomass"], bg["grhob"], bg["grhoc"], g["grho_rad"],
                          bgv[6], bgv[5], bgv[7], bgv[8])
    if take is not None:                                # another hierarchy: the ICs set only Theta_0, Theta_1 and N_0..N_3
        if np.all(take >= 0):                           # lower: the kept variables of the 79
            y0 = y0[:, take]
        else:                                           # higher: -1 = a variable above the 79-variable layout, zero at the start
            y0 = jnp.where(jnp.asarray(take >= 0)[None, :], y0[:, np.maximum(take, 0)], 0.0)
    t_save = conformal_time(jnp.asarray(1.0 / (1.0 + PK.Z_SAVE)), bg)
    t_save = t_save.at[-1].set(bg["tau0"])
    if lean:
        src = jnp.zeros((t_save.shape[0], 4), jnp.float64)   # same shape, no work: the P(k) sources ignore these rows
    else:
        src = jnp.stack([g["sp_a"].evaluate(t_save), g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save),
                         g["sp_exptau"].evaluate(t_save)], -1)
    f64 = lambda v: jnp.asarray(v, dtype=jnp.float64)   # noqa: E731
    return dict(tab=tab, p=prow, y0=y0, t0=t0n, t_save=t_save, src=src, tau0=bg["tau0"], A_s=f64(p["A_s"]),
                n_s=f64(p["n_s"]), k_pivot=f64(p.get("k_pivot", 0.05)), n_run=f64(p.get("n_run", 0.0)), h=f64(p["h"]),
                tau_tab0=jnp.exp(U[0]))


def make_pre(nodes_np=None, take=None, lean=None):
    """The jitted vmap(pre_one_v) for a node set (None = the 106 nodes) and a hierarchy take (None = 79 variables);
    (None, None) is pk_d1_problem's own jitted pre. lean: None = PRE_LEAN (env PKO_PRE_LEAN)."""
    lean = PRE_LEAN if lean is None else bool(lean)
    if nodes_np is None and take is None and not lean:
        return PK._pre
    nodes = None if nodes_np is None else nodes_for(nodes_np)
    tk = None if take is None else np.asarray(take)
    return jax.jit(jax.vmap(functools.partial(pre_one_v, nodes=nodes, take=tk, lean=lean)))


def make_pre_rec(device=None, nodes_np=None, take=None, rtol=None, atol=None, he_fit=False, rec_device=None, lean=None, overlap=None):
    """OPT-IN pre stage with gradsolve's recombination kernel (the C_ell route's E2E_REC=gpu, e2e_kernel._make_pre_rec,
    massless case): (a) vmap background, rec_params, rec_y0; (b) ONE batched kernel call (rec_flat_ascending, saves at
    -REC_SAVE_Z, componentwise residual check, rtol / atol = e2e_kernel.REC_RTOL / REC_ATOL, env E2E_REC_RTOL / E2E_REC_ATOL);
    (c) vmap rec_post (rec_stitch), then pre_one_v(rd=...).    he_fit=True: the kernel integrates recfast_rhs_point(..., he_fit=True), the RECFAST variant with the refitted helium
    rates (selected by recombination='recfast_he_fit'). The C_ell route's rec_kernel_spec.rec_flat uses plain RECFAST instead.
    Both feed rec_post / rec_stitch the same way.
    Returns pre_r(th) -> pr (the dict of pre; one jit, the status check after it) with
        pre_r.parts(th) -> (rd, status, pr, times): the recombination part (background to rec_post) and pre_one_v(rd) each its
        own jit, synchronised between; pre_r.info = the kernel handle's fields."""
    lean = PRE_LEAN if lean is None else bool(lean)     # PKO_PRE_LEAN (above); the recombination part's background is lean too
    overlap = PRE_OVERLAP if overlap is None else bool(overlap)     # PKO_PRE_OVERLAP (above): host recombination only
    from gravitax import rec_kernel_spec as R
    from gradsolve.cuda import cuda_rodas5p as C
    rtol = E.REC_RTOL if rtol is None else rtol
    atol = E.REC_ATOL if atol is None else atol
    if device is None:
        try:
            jax.devices("gpu"); device = "cuda"
        except RuntimeError:
            device = "cpu"
    # rec_device='cpu' (opt-in; None = the default): with the pre on the card, ONLY the recombination kernel (and the
    # background + rec_params feeding it) runs on the host (gradsolve CPU build, GRADSOLVE_CPU_THREADS threads); rp and the saves go to the
    # card, where rec_post and pre_one_v run there.
    if not (rec_device in (None, "cpu")):
        raise AssertionError(rec_device)
    host_rec = rec_device == "cpu"          # also on a CPU-only host (both parts on the CPU, split jit)
    kdev_rec = "cpu" if host_rec else device
    thr = dict(cpu_threads=True) if kdev_rec == "cpu" and os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    if he_fit:
        from gravitax import thermodynamics as TH

        def rhs(s, y, p):                          # rec_flat_ascending with the he_fit switch
            z = -s
            g = lambda a: p[6] + p[7] * a + p[8] * a**4   # noqa: E731  (rec_kernel_spec._grhoa2)
            return -TH.recfast_rhs_point(z, y, p[0], p[1], p[2], p[3], p[4], p[5], g, R.REC_Z1, R.REC_Z0, he_fit=True)
    else:
        rhs = lambda s, y, p: R.rec_flat_ascending(s, y, p)   # noqa: E731
    h = C.build(rhs, R.REC_NVAR, len(R.REC_P_NAMES), 0, controller="gradsolve", device=kdev_rec, residual_check="componentwise",
                sources=lambda t_, y, p, s: y, src_row=1, **thr, **E.REC_FUSE_KW)
    _cpu = jax.devices("cpu")[0]
    if host_rec:
        with jax.default_device(_cpu):
            ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64); st0 = jnp.zeros((1, ts.shape[0]), jnp.float64)
    else:
        ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64); st0 = jnp.zeros((1, ts.shape[0]), jnp.float64)
    nodes = None if nodes_np is None else nodes_for(nodes_np)
    tk = None if take is None else np.asarray(take)

    def a_one(th):
        p = dict(E.BASE); p.update(th)
        if lean:
            _lean_params(p, th)
        bg = compute_background(params=p)
        rp = R.rec_params(bg, p)
        return rp, R.rec_y0(rp)

    def rec_part(th):
        rp, y0r = jax.vmap(a_one)(th)
        inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=rtol, atol=atol, dt0=None,
                               save_times=ts, srctab=st0, order=None)
        out = C.run(h, inp, max_steps=50000, block=128)
        return jax.vmap(R.rec_post)(out[4], rp), out[3]

    one = functools.partial(pre_one_v, nodes=nodes, take=tk, lean=lean)
    rec_jit = jax.jit(rec_part)
    rest_jit = jax.jit(jax.vmap(one))

    @jax.jit
    def pre_rec(th):
        rd, status = rec_part(th)
        return jax.vmap(one)(th, rd), status

    def _check(status):
        bad = int(np.sum(np.asarray(status) != 0))
        if bad:
            raise RuntimeError(f"pk_speed: pre stage not completed for {bad} cosmologies")

    def pre_r(th):
        pr, status = pre_rec(th)
        _check(status)
        return pr

    def parts(th):
        t0 = time.perf_counter()
        rd, status = jax.block_until_ready(rec_jit(th))
        t1 = time.perf_counter()
        _check(status)
        pr = jax.block_until_ready(rest_jit(th, rd))
        return rd, status, pr, dict(rec=t1 - t0, rest=time.perf_counter() - t1)
    if host_rec:
        def rec_host(th):
            rp, y0r = jax.vmap(a_one)(th)
            inp = C.prepare_device(h, y0r, rp, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=rtol, atol=atol, dt0=None,
                                   save_times=ts, srctab=st0, order=None)
            out = C.run(h, inp, max_steps=50000, block=128)
            return rp, out[4], out[3]
        rec_host_jit = jax.jit(rec_host)

        @jax.jit
        def rest_dev(th, rp, saves):
            recomb_out = jax.vmap(R.rec_post)(saves, rp)
            return jax.vmap(one)(th, recomb_out)

        def pre_r(th):  # noqa: F811
            rp, saves, status = rec_host_jit(jax.device_put(th, _cpu))
            _check(status)
            g = list(th.values())[0].devices().pop() if hasattr(list(th.values())[0], "devices") else None
            return rest_dev(th, jax.device_put(rp, g), jax.device_put(saves, g))

        def parts(th):  # noqa: F811
            t0 = time.perf_counter()
            rp, saves, status = jax.block_until_ready(rec_host_jit(jax.device_put(th, _cpu)))
            t1 = time.perf_counter()
            _check(status)
            g = list(th.values())[0].devices().pop()
            pr = jax.block_until_ready(rest_dev(th, jax.device_put(rp, g), jax.device_put(saves, g)))
            return None, status, pr, dict(rec=t1 - t0, rest=time.perf_counter() - t1)
        if overlap:
            def _bg_one(t):
                p = dict(E.BASE); p.update(t)
                if lean:
                    _lean_params(p, t)
                return compute_background(p)
            _ov = {}

            def _ov_fns(th):
                """bg_dev / rest_dev_bg for th's structure. The background's leaves that are Python values in a trace (they do not depend
                on th) stay out of the jit boundary and are put back as they are; every traced leaf crosses it."""
                key = tuple(sorted(th))
                if key in _ov:
                    return _ov[key]
                probe = {}

                def _probe(t):
                    bg = _bg_one(t)
                    leaves, probe["def"] = jax.tree_util.tree_flatten(bg)
                    probe["dyn"] = [isinstance(x, jax.core.Tracer) for x in leaves]
                    probe["const"] = [None if d else x for x, d in zip(leaves, probe["dyn"])]
                    return jnp.zeros(())
                jax.eval_shape(jax.vmap(_probe), {k: jax.ShapeDtypeStruct((2,), jnp.float64) for k in th})
                dyn_mask, consts, tdef = probe["dyn"], probe["const"], probe["def"]

                def _bg_dyn(t):
                    return [x for x, d in zip(jax.tree_util.tree_leaves(_bg_one(t)), dyn_mask) if d]

                def _rebuild(dyn):
                    it = iter(dyn)
                    return jax.tree_util.tree_unflatten(tdef, [next(it) if d else c for c, d in zip(consts, dyn_mask)])

                def _one(t, dyn, rd):
                    return pre_one_v(t, rd, nodes=nodes, take=tk, lean=lean, bg=_rebuild(dyn))

                bgf = jax.jit(jax.vmap(_bg_dyn))
                restf = jax.jit(lambda th_, dyn, rp, saves: jax.vmap(_one)(th_, dyn, jax.vmap(R.rec_post)(saves, rp)))
                _ov[key] = (bgf, restf)
                return _ov[key]

            def pre_r(th):  # noqa: F811
                bg_dev, rest_dev_bg = _ov_fns(th)
                dyn = bg_dev(th)                                                 # the card starts (async) ...
                rp, saves, status = rec_host_jit(jax.device_put(th, _cpu))       # ... while the host integrates the recombination
                g = list(th.values())[0].devices().pop() if hasattr(list(th.values())[0], "devices") else None
                pr = rest_dev_bg(th, dyn, jax.device_put(rp, g), jax.device_put(saves, g))
                _check(status)                                                   # after the card work is queued
                return pr

            def parts(th):  # noqa: F811
                bg_dev, rest_dev_bg = _ov_fns(th)
                t0 = time.perf_counter()
                dyn = bg_dev(th)
                rp, saves, status = jax.block_until_ready(rec_host_jit(jax.device_put(th, _cpu)))
                t1 = time.perf_counter()
                _check(status)
                g = list(th.values())[0].devices().pop()
                pr = jax.block_until_ready(rest_dev_bg(th, dyn, jax.device_put(rp, g), jax.device_put(saves, g)))
                return None, status, pr, dict(rec=t1 - t0, rest=time.perf_counter() - t1)
    pre_r.parts = parts
    pre_r.info = dict(device=device, rec_device=kdev_rec, cpu_threads=bool(thr), residual_check=h.residual_check_resolved, rtol=rtol, atol=atol,
                      **({"overlap": True} if (overlap and host_rec) else {}),
                      rhs_fingerprint=h.rhs_fingerprint, he_fit=bool(he_fit))
    return pre_r


def hier_variant(lmaxg=12, lmaxpol=12, lmaxnr=50):
    """Other hierarchy truncation for the P(k) kernel, lower or higher (the default is 12 / 12 / 50 = rhs_flat_pk,
    NVAR_PK = 79; e.g. 12 / 12 / 100 raises the massless-neutrino tower to l = 100: NVAR 129).
    Layout of kernel_spec.HIER_PK: y[0:4] = (etak, delta_c, delta_b, v_b); photons Theta_0..Theta_lmaxg (lmaxg + 1);
    polarisation E_2..E_lmaxpol (lmaxpol - 1); massless neutrinos N_0..N_lmaxnr (lmaxnr + 1): NVAR = lmaxg + lmaxpol + lmaxnr + 5
    (12 / 12 / 50: 79; 12 / 12 / 12: 41, the C_ell kernel). Returns dict(hier, nvar, rhs, take): rhs = rhs_flat_pk's body on
    this layout, take = for each variable of this layout its index in the 79-variable layout, or -1 for a variable the 79
    layout does not have (a multipole above 12 / 12 / 50), so that y0_variant = y0_full[..., take] (zero where take is -1) is the
    variant's own initial condition (initial_state_adiabatic sets only Theta_0, Theta_1, N_0..N_3, the rest zero). Sources, norm (y[0:4]) and tolerances are the default's."""
    if not (min(lmaxg, lmaxpol, lmaxnr) >= 3):
        raise AssertionError((lmaxg, lmaxpol, lmaxnr))
    hier = P.make_hierarchy_config(lmaxnu=0, nqmax=0, lmaxg=lmaxg, lmaxpol=lmaxpol, lmaxnr=lmaxnr)
    nvar = int(hier["nvar"])
    if not (nvar == lmaxg + lmaxpol + lmaxnr + 5):
        raise AssertionError((nvar, lmaxg, lmaxpol, lmaxnr))
    full = KS.HIER_PK
    def block(n, start, n_full):                        # indices of n consecutive variables, -1 above the full layout's block
        j = np.arange(n)
        return np.where(j < n_full, start + j, -1)
    take = np.concatenate([np.arange(4), block(lmaxg + 1, full["ix_g"], full["lmaxg"] + 1),
                           block(lmaxpol - 1, full["ix_pol"], full["lmaxpol"] - 1),
                           block(lmaxnr + 1, full["ix_r"], full["lmaxnr"] + 1)]).astype(np.int64)
    if not (take.size == nvar and take.max() < KS.NVAR_PK and np.all(np.diff(take[take >= 0]) > 0)):
        raise AssertionError

    def rhs(t, y, p, tab):
        u = jnp.log(t)
        a = KS._lookup_flat(tab, 0, u)
        opac = KS._lookup_flat(tab, 1, u)
        cs2 = KS._lookup_flat(tab, 2, u)
        bgv = jnp.concatenate([p[1:7], jnp.asarray(KS._BG_TAIL, dtype=p.dtype)])
        dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], bgv, logrhonu_spline=KS._ZERO, nvar=nvar, hier=hier)
        return dy
    return dict(hier=hier, nvar=nvar, rhs=rhs, take=take)