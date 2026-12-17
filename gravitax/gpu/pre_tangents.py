"""Tangent inputs for gradsolve's in-kernel sensitivities, and the line-of-sight derivative.

pre_tangents(theta_batch, chi) -> (primal, tangent): the derivative of the e2e pre stage (e2e_kernel.py pre_one: background, thermodynamics, the uniform ln-tau tables, ICs, save times, source tables) in
the four Boltzmann directions DIRS = (omega_b_h2, omega_c_h2, h, tau_reion). Shapes, B cosmologies, NT = 4:
    tab    (B, NT, TAB_LEN)        all entries, tab[0:2] = (u0, du) included: the knots move with tau0(theta)
    p      (B, NT, N_K, 7)         column 0 (k) has zero tangent
    y0     (B, NT, N_K, NVAR)      adiabatic ICs depend on theta through the densities
    t_save (B, NT, NSAVE)          save times move: tau_j = tau0(theta) - chi_j on live points
    src    (B, NT, NSAVE, 4)       TOTAL derivative of (a, opacity, visibility, exp(-kappa)) at the MOVING save
                                   times (includes d/dtau * t_save-dot); the kernel adds only the EXPLICIT-t term
                                   of the source function and f(y, t) * t_save-dot to y-dot
    tau0   (B, NT)                 = t_save-dot on live points
    tau_star, A_s, n_s (B, NT)     for the line of sight (A_s, n_s tangents are zero in these directions)
t0(k) is theta-independent. The k nodes, chi grid, fine k and Bessel tables are theta-independent (fixed per run).

post_jvp(st)(S, Sdot, pr, prdot) -> (Dl, Dl_dot): the derivative of the shared-chi line of sight + assembly for ONE
direction (S, Sdot: (B, N_K, NSAVE, 5)); loop over directions to keep one Sdot on the device at a time.
post_jvp_lensed(st): the same for the e2e post AS RUN plus the lensing step (E2E_LENSED=1).
post_jvp_batched(st): the same unlensed derivative with the sources' tangents projected as extra columns of ONE
batched projection (gravitax/los_batched.py), all directions in one call. Switched on by GX_GRAD_LOS_BATCHED=1.

Split at the recombination. gradsolve's recombination tangent kernel is ONE batched call.
pre_tangents runs three stages:
    (a) rec_inputs_jvp(th)  derivative of (rec_params, rec_y0) along the D_REC = 3 directions that move them (omega_b_h2,
                            omega_c_h2, h; tau_reion gives exact zeros) -> p (B,9), y0 (B,3), p_dot (B,3,9),
                            y0_dot (B,3,3)
    (b) REC_TANGENTS(p, y0, p_dot, y0_dot) -> ys (B,11201,3), ys_dot (B,3,11201,3), status (B,), tstatus (B,3);
                            status 0 = ok, tstatus 0 or 4 = ok. The default is rec_tangents_jax: the
                            segscan on rec_flat and its derivative (the associative-scan tangent,
                            thermodynamics._SEGSCAN_TANGENT = 'assoc'; Cramer's rule for the 3x3 solve in each
                            Rodas5 step, REC_SOLVE). With PRE_REC=kernel, gradsolve's
                            kernel is used for this stage.
    (c) derivative of rec_post + the rest of pre_one along (e_k, ys_dot[:, k]), vmapped over the 4 directions.
    PRE_REC=kernel: gradsolve's recombination tangent kernel is (b) (make_rec_tangents_kernel).
pre_tangents_onepass is the single-pass route (derivative of pre_one with the recombination inside)."""
import os, sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from gravitax.gpu import e2e_kernel as E  # noqa: E402
from gravitax import rec_kernel_spec as R  # noqa: E402
from gravitax import thermodynamics as TH  # noqa: E402
from gravitax.export_cache import cached_jit  # noqa: E402

DIRS = ("omega_b_h2", "omega_c_h2", "h", "tau_reion")
LEAVES = ("tab", "p", "y0", "t_save", "src", "tau0", "tau_star", "A_s", "n_s")
if E.PP_NONLIN:   # post_one's nl inputs (pre_one adds them under E2E_PP_NONLIN) travel with their tangents
    LEAVES = LEAVES + ("nl_h", "nl_wb", "nl_wc", "nl_logT", "nl_neff")


def _pre_sub(th, chi, x):
    t = dict(th); t.update(zip(DIRS, [x[i] for i in range(len(DIRS))]))
    out = E.pre_one(t, chi)
    return {k: out[k] for k in LEAVES}, out["live"]


def _live(th, chi, primal):
    """The live mask of the primal save times (a cheap mask from tau0 alone). With E2E_CHI_STRETCH the saves sit at tau0 - s chi_j, s from the
    primal's own tau0 and tau_* (the same expression as pre_one)."""
    if E.CHI_STAR_REF is not None:
        s = (primal["tau0"] - primal["tau_star"]) / E.CHI_STAR_REF
        return E.chi_save_times(primal["tau0"], chi * s)[1]
    p = dict(E.BASE); p.update(th)
    return E.chi_save_times(E.compute_background(p)["tau0"], chi)[1]


def pre_tangents_one(th, chi):
    x = jnp.stack([th[d] for d in DIRS])
    # One pass: the primal comes out of the jvp itself (unbatched under the vmap over directions, out_axes None),
    # instead of a second full pre-stage evaluation. live is a cheap mask from tau0 alone.
    primal, tan = jax.vmap(lambda e: jax.jvp(lambda xx: _pre_sub(th, chi, xx)[0], (x,), (e,)),
                           out_axes=(None, 0))(jnp.eye(len(DIRS)))
    live = _live(th, chi, primal)
    # Set tangents below 1e-200 to zero.
    tan = jax.tree_util.tree_map(lambda v: jnp.where(jnp.abs(v) < 1e-200, jnp.zeros_like(v), v), tan)
    return dict(primal, live=live), tan


pre_tangents_onepass = jax.jit(jax.vmap(pre_tangents_one, in_axes=(0, None)))


def _flush(tan):
    # Set tangents below 1e-200 to zero.
    return jax.tree_util.tree_map(lambda v: jnp.where(jnp.abs(v) < 1e-200, jnp.zeros_like(v), v), tan)


D_REC = 3                                                            # omega_b_h2, omega_c_h2, h move rec_params
REC_TANGENT_ROUTE = "assoc"                                          # route of the JAX tangent: the associative scan
# 3x3 solver inside every Rodas5 step of the JAX tangent, primal scan and tangent (thermodynamics._solve3).
REC_SOLVE = "cramer"


def _with_dirs(th, x):
    t = dict(th); t.update(zip(DIRS, [x[i] for i in range(len(DIRS))]))
    p = dict(E.BASE); p.update(t)
    return t, p


def _rec_in(th, x):
    _, p = _with_dirs(th, x)
    rp = R.rec_params(E.compute_background(p), p)
    return rp, R.rec_y0(rp)


def _rec_inputs_one(th):
    x = jnp.stack([th[d] for d in DIRS])
    (rp, y0), (rpd, y0d) = jax.vmap(lambda e: jax.jvp(lambda xx: _rec_in(th, xx), (x,), (e,)),
                                    out_axes=(None, 0))(jnp.eye(len(DIRS))[:D_REC])
    return rp, y0, rpd, y0d


rec_inputs_jvp = cached_jit(jax.vmap(_rec_inputs_one), name="pre_tangents.rec_inputs_jvp")


def _rec_tangents_jax(p, y0, p_dot, y0_dot):
    old = TH._SEGSCAN_TANGENT, TH._SEGSCAN_SOLVE, TH._SEGSCAN_ASSOC_SOLVE
    TH._SEGSCAN_TANGENT, TH._SEGSCAN_SOLVE, TH._SEGSCAN_ASSOC_SOLVE = REC_TANGENT_ROUTE, REC_SOLVE, REC_SOLVE  # trace time
    try:
        def one(pp, yy, pd, yd):
            return jax.vmap(lambda a, b: jax.jvp(lambda q, y: R.rec_segscan(q, y0=y), (pp, yy), (a, b)),
                            out_axes=(None, 0))(pd, yd)
        if p.shape[0] == 1:                                          # B = 1: no vmap (no size-1 vmap)
            ys, ysd = jax.tree_util.tree_map(lambda v: v[None], one(p[0], y0[0], p_dot[0], y0_dot[0]))
        else:
            ys, ysd = jax.vmap(one)(p, y0, p_dot, y0_dot)
    finally:
        TH._SEGSCAN_TANGENT, TH._SEGSCAN_SOLVE, TH._SEGSCAN_ASSOC_SOLVE = old
    B, D = p_dot.shape[:2]
    return ys, ysd, jnp.zeros((B,), jnp.int32), jnp.zeros((B, D), jnp.int32)


rec_tangents_jax = cached_jit(_rec_tangents_jax, name="pre_tangents.rec_tangents_jax")

# PRE_REC=kernel: gradsolve's recombination tangent kernel
# (gravitax/gpu/rec_tangents.py): cuda_rodas5p on rec_flat_ascending with
# tangents = D_REC; the primal is the forward recombination kernel's (E2E_REC=gpu) and the tangent the exact derivative
# of that discrete solve. ONE batched call. The tangent driver is gravitax/gpu/rec_tangents.py. Device as _make_pre_rec.
PRE_REC = os.environ.get("PRE_REC", "jax")                           # 'jax' (rec_tangents_jax) | 'kernel'
if not (PRE_REC in ("jax", "kernel")):
    raise AssertionError(PRE_REC)
REC_KERNEL_INFO = {}


def make_rec_tangents_kernel(device=None):
    eng = E.ENGINE_DIR
    if os.environ.get("E2E_ENGINE_DIR") and eng not in sys.path:
        sys.path.insert(0, eng)
    from gravitax.gpu import rec_tangents as RT
    if device is None:
        try:
            jax.devices("gpu"); device = "cuda"
        except RuntimeError:
            device = "cpu"
    # Tolerances: the forward kernel's (E2E_REC_RTOL / E2E_REC_ATOL).
    REC_KERNEL_INFO.update(engine_dir=eng, engine_commit=E.ENGINE_COMMIT, device=device, nt=D_REC,
                           cpu_threads=os.environ.get("GRADSOLVE_CPU_THREADS"), rtol=E.REC_RTOL, atol=E.REC_ATOL,
                           tmat_floor_rates_only=True, he_override='none')
    return RT.make_rec_tangents(R, nt=D_REC, device=device, rtol=E.REC_RTOL, atol=E.REC_ATOL)


# Device as e2e_kernel._make_pre_rec: the pre stage on the CPU (E2E_PRE_DEVICE=cpu) needs the CPU build even
# when a GPU is visible (device=None would pick "cuda").
REC_TANGENTS = (make_rec_tangents_kernel("cpu" if E.E2E_PRE_DEVICE == "cpu" else None) if PRE_REC == "kernel"
                else rec_tangents_jax)


def _pre_sub_rec(th, chi, x, ys):
    t, p = _with_dirs(th, x)
    rp = R.rec_params(E.compute_background(p), p)
    out = E.pre_one(t, chi, rd=R.rec_post(ys, rp))
    return {k: out[k] for k in LEAVES}


def _post_rec_one(th, chi, ys, ysd):
    x = jnp.stack([th[d] for d in DIRS])
    ysd4 = jnp.concatenate([ysd, jnp.zeros((len(DIRS) - ysd.shape[0],) + ysd.shape[1:], ysd.dtype)])
    primal, tan = jax.vmap(lambda e, yd: jax.jvp(lambda xx, yy: _pre_sub_rec(th, chi, xx, yy), (x, ys), (e, yd)),
                           out_axes=(None, 0))(jnp.eye(len(DIRS)), ysd4)
    live = _live(th, chi, primal)
    return dict(primal, live=live), _flush(tan)


def _post_rec(th, chi, ys, ysd):
    if ys.shape[0] == 1:                                             # B = 1: no vmap (as in _rec_tangents_jax)
        out = _post_rec_one({k: v[0] for k, v in th.items()}, chi, ys[0], ysd[0])
        return jax.tree_util.tree_map(lambda v: v[None], out)
    return jax.vmap(_post_rec_one, in_axes=(0, None, 0, 0))(th, chi, ys, ysd)


post_rec_jvp = cached_jit(_post_rec, name="pre_tangents.post_rec_jvp")


def pre_tangents(th, chi, rest_device=None):
    """Batched pre-stage primal + tangents through the split (a) -> (b) -> (c). Same outputs as pre_tangents_onepass.
    rest_device (opt-in, kernel_tangents' GX_GRAD_PRE_REST=gpu): stage (c) runs on that device: (a) and (b) stay where th is (the host,
    gradsolve's CPU build), the status checks run there, then th, chi and the recombination history ys, ys-dot are put on rest_device and the jitted
    post_rec_jvp runs there; its outputs stay there."""
    rp, y0, rpd, y0d = rec_inputs_jvp(th)
    ys, ysd, status, tstatus = REC_TANGENTS(rp, y0, rpd, y0d)
    status, tstatus = np.asarray(status), np.asarray(tstatus)
    bad, tbad = int(np.sum(status != 0)), int(np.sum(~np.isin(tstatus, (0, 4))))
    if bad or tbad:
        raise RuntimeError(f"pre_tangents: recombination status != 0 for {bad} cosmologies, "
                           f"tangent status not in (0, 4) for {tbad} (cosmology, direction) pairs")
    if rest_device is not None:
        th, chi, ys, ysd = jax.device_put((th, chi, ys, ysd), rest_device)
    return post_rec_jvp(th, chi, ys, ysd)


def _no_late_taper(who):
    if E.LATE_K0 is not None:
        raise NotImplementedError("This configuration is not available in this release.")


def post_jvp(st):
    if E.CHI_STAR_REF is not None:
        raise NotImplementedError("This configuration is not available in this release.")
    _no_late_taper("post_jvp")
    x0, inv_dx, n_x = st["x0"], st["inv_dx"], st["n_x"]

    # The statics (Bessel tables, k-interpolation matrix, grids) are jit arguments.
    def core(S, t_save, tau0, tau_star, A_s, n_s, live, T_cmb, kf, lnkf, chi, w, Wk, ells, ells_all, tabs):
        s = [S[..., c] for c in range(5)]
        out = E._los_and_assemble_from_sources(
            *s, E.K_NODES, t_save, kf, lnkf, tau0, tau_star, tabs[0], tabs[1], tabs[2], tabs[3], ells,
            x0, inv_dx, n_x, E.BESSEL_DX, A_s, n_s, 0.05, T_cmb, ells_all,
            ell_loop="vmap_scan", k_interp="cheb", los_chi=chi, los_chi_w=w, los_live=live, los_Wk=Wk, los_k_chunk=250)
        return jnp.stack(out[:4])

    def one(S, Sd, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, *stat):
        return jax.jvp(lambda a, b, c, d, e, f: core(a, b, c, d, e, f, live, T, *stat), (S, t, tau0, ts, A, n),
                       (Sd, td, tau0d, tsd, Ad, nd))
    f = jax.jit(jax.vmap(one, in_axes=(0,) * 14 + (None,) * 8))   # T_cmb per cosmology, not differentiated (as e2e post)
    stat = (st["kf"], st["lnkf"], st["chi"], st["w"], st["Wk"], st["ells"], st["ells_all"], st["tabs"])
    return lambda S, Sd, pr, prd: f(S, Sd, pr["t_save"], prd["t_save"], pr["tau0"], prd["tau0"], pr["tau_star"],
                                    prd["tau_star"], pr["A_s"], prd["A_s"], pr["n_s"], prd["n_s"], pr["live"],
                                    pr.get("T_cmb", jnp.full_like(pr["tau0"], 2.7255)), *stat)


def post_jvp_lensed(st):
    """E2E_LENSED=1: jvp of the e2e post stage AS RUN, then of the lensing step,
    for ONE direction. This differentiates e2e_kernel.make_post's own post_one, so E2E_KNODES, the line-of-sight knobs and E2E_PP_LIMBER
    are those of the forward run, and then compute_lensed_cls (hoisted tables, LENS_CHUNK cosmologies per pass).
    (S, Sdot, pr, prdot) as post_jvp -> (Dl, Dl_dot), each (B, 8, ell_out - 1): unlensed TT, EE, TE, pp and lensed TT,
    EE, TE, BB at l = 2 .. ell_out (the forward post's outputs, in that order)."""
    if not (E.LENSED):
        raise AssertionError("post_jvp_lensed needs E2E_LENSED=1")
    # E2E_LOS_LATE_TAPER, T and E only: the taper is a fixed 0/1 mask on the T/E sources, jnp.where(a_save < 1/(1 + ZCUT), ...), with a_save
    # = the scale factor at the saves (pr["src"][..., 0]). The mask is held constant (stop_gradient): the tangent of the sources
    # themselves is in S-dot, the taper only multiplies them by the same mask.
    if not (not E.LATE_PP):
        raise NotImplementedError("This configuration is not available in this release.")
    _late = E.LATE_K0 is not None
    if E.LOS_PROJ == "f32" and E.LOS_PREC == "bf16x3":
        # opt-in: the float32 projection's per-contraction rule (los_gemm) reaches this jvp through make_post's LOS_KW.
        from gravitax import los_gemm as _LG
        _c = int(os.environ.get("GX_GRAD_POST_CHUNK") or 0)
        _q = int(os.environ.get("GX_GRAD_DIRS_PER_CALL") or 6)
        _LG.check_bf16x3_chi_sum_jvp((2,) + ((_c,) if _c else ()), n_dirs=_q,
                                     shape=(int(np.asarray(st["ells"]).shape[0]), E.LOS_K_CHUNK, int(np.asarray(st["chi"]).shape[0])))
    post = E.make_post(st)
    post_one, stat, n_out, lens_one = post.post_one, post.stat, post.n_out, post.lens.one

    def un(S, t, tau0, ts, A, n, live, T, a_save, *stat_):
        # E2E_CHI_STRETCH: the stretch is a function of (tau0, tau_*), so its tangent (the k / s grid, the interpolation matrix, P(k), the
        # lensing weight, the chi weights) follows from the tangents of tau0 and tau_*; the sources' own dependence is in S-dot and t-dot
        kw = {} if E.CHI_STAR_REF is None else dict(stretch=(tau0 - ts) / E.CHI_STAR_REF)
        if _late:
            kw["a_save"] = jax.lax.stop_gradient(a_save)
        return jnp.stack(post_one(S, t, live, tau0, ts, A, n, T, *stat_, **kw))

    # E2E_LOS_LATE_TAPER: a_save is a positional argument after T (per cosmology, axis 0).
    def one_u(S, Sd, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, *rest):
        a_save, stat_ = (rest[0], rest[1:]) if _late else (None, rest)
        return jax.jvp(lambda a, b, c, d, e, f: un(a, b, c, d, e, f, live, T, a_save, *stat_), (S, t, tau0, ts, A, n),
                       (Sd, td, tau0d, tsd, Ad, nd))
    fu = jax.jit(jax.vmap(one_u, in_axes=(0,) * (15 if _late else 14) + (None,) * len(stat)))
    if E.PP_NONLIN:
        # E2E_PP_NONLIN: post_one takes the nl dict (a at the saves, grho_m0, the HMcode inputs) after stat; it is
        # differentiated too, so the R table's dependence on the cosmology enters the tangent. S carries the N_NL rows of the
        # P(k) nodes after the N_K C_l rows (e2e_kernel.make_weyl_kernel(..., tangents=NT) gives them and their tangents).
        # Signature: one_u(S, Sd, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, nl, nld, *stat).
        def un_nl(S, t, tau0, ts, A, n, nl, live, T, *stat_):
            return jnp.stack(post_one(S, t, live, tau0, ts, A, n, T, *stat_, nl))

        def one_u(S, Sd, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, nl, nld, *stat_):  # noqa: F811
            return jax.jvp(lambda a, b, c, d, e, f, g: un_nl(a, b, c, d, e, f, g, live, T, *stat_),
                           (S, t, tau0, ts, A, n, nl), (Sd, td, tau0d, tsd, Ad, nd, nld))
        fu = jax.jit(jax.vmap(one_u, in_axes=(0,) * 16 + (None,) * len(stat)))

    def lens_jvp(U, Ud, ells_all, tabs):
        one = lambda x: jax.jvp(lambda v: jnp.stack(lens_one(v[0], v[1], v[2], v[3], ells_all, tabs)), (x[0],), (x[1],))
        return jax.lax.map(one, (U, Ud), batch_size=E.LENS_CHUNK)
    fl = cached_jit(lens_jvp, name="pre_tangents.lens_jvp")

    def run(S, Sd, pr, prd):
        nlx = (post.nl_inputs(pr), prd["nl"]) if E.PP_NONLIN else ()
        U, Ud = fu(S, Sd, pr["t_save"], prd["t_save"], pr["tau0"], prd["tau0"], pr["tau_star"], prd["tau_star"],
                   pr["A_s"], prd["A_s"], pr["n_s"], prd["n_s"], pr["live"],
                   pr.get("T_cmb", jnp.full_like(pr["tau0"], 2.7255)), *(((pr["src"][..., 0],) if _late else ())), *nlx, *stat)
        L, Ld = fl(U, Ud, st["ells_all"], st["lens"])
        return jnp.concatenate([U, L], axis=1)[..., :n_out], jnp.concatenate([Ud, Ld], axis=1)[..., :n_out]
    run.unlensed_jvp, run.lens_jvp = fu, fl
    if E.PP_NONLIN:
        run.nl_inputs = post.nl_inputs
    return run


def make_los_jvp(PJ, stat, NT, NP, dirs_per_call, PJB=None):
    """The gradient driver's line-of-sight jvp: the unlensed post and its jvp in the NP
    directions (the NT Boltzmann ones + ln A_s, n_s), dirs_per_call directions per call of an OUTER vmap over directions around PJ.unlensed_jvp's vmap over
    cosmologies, c cosmologies per call (0 = all). Returns los_jvp(S4, dS4, pr, kt, B, c) -> U (B, 4, n_all), Ud (NP, B, 4, n_all), and sets .fu.
    Per-cosmology arguments that carry no tangent (E2E_LOS_LATE_TAPER's a_save) are positional with in_axes None at the direction level.
    PJB (post_jvp_batched's object): los_jvp(..., batched=None) then runs the batched projection route by default (all directions in
    one call per cosmology chunk; the late-taper a_save is passed positionally after T as for the jvp route); batched=False forces the jvp route."""
    late = E.LATE_K0 is not None
    fu = jax.jit(jax.vmap(PJ.unlensed_jvp, in_axes=(None, 0, None, 0, None, 0, None, 0, None, 0, None, 0, None, None)
                          + ((None,) if late else ()) + ((None, 0) if E.PP_NONLIN else ()) + (None,) * len(stat)))

    def los_batched(S4, dS4, pr, kt, B, c):
        """post_jvp_batched.unlensed_jvp over cosmology chunks of c: the NT Boltzmann directions carry source tangents, the two primordial ones only move
        A_s and n_s (zero S, tau0, tau_star tangents there); E2E_PP_NONLIN: every direction needs a source tangent (zeros padded)."""
        z2 = lambda v: jnp.concatenate([v, jnp.zeros((2,) + v.shape[1:], v.dtype)])  # noqa: E731
        zB, oB = jnp.zeros((B,)), jnp.ones((B,))
        prd = dict(t_save=z2(kt["t_save_dot"]), tau0=z2(kt["tau0_dot"]), tau_star=z2(kt["tau_star_dot"]),
                   A_s=jnp.stack([zB] * NT + [pr["A_s"], zB]), n_s=jnp.stack([zB] * (NT + 1) + [oB]))
        T = jnp.full((B,), 2.7255)
        if E.PP_NONLIN:
            NLV = PJ.nl_inputs(pr)
            NLD = {k: z2(v) for k, v in nl_tangent(kt, B).items()}
        c = c or B
        f = PJB.unlensed_jvp
        if f.times is not None:
            f.times = {}
        if f.memory is not None:
            f.memory = {}
        Us, Uds = [], []
        for lo in range(0, B, c):
            hi = min(lo + c, B)
            dS_ = z2(dS4[:, lo:hi]) if E.PP_NONLIN else dS4[:, lo:hi]
            U, Ud = f(S4[lo:hi], dS_, pr["t_save"][lo:hi], prd["t_save"][:, lo:hi], pr["tau0"][lo:hi], prd["tau0"][:, lo:hi],
                      pr["tau_star"][lo:hi], prd["tau_star"][:, lo:hi], pr["A_s"][lo:hi], prd["A_s"][:, lo:hi], pr["n_s"][lo:hi],
                      prd["n_s"][:, lo:hi], pr["live"][lo:hi], T[lo:hi],
                      *((pr["src"][lo:hi, :, 0],) if late else ()),
                      *(({k: v[lo:hi] for k, v in NLV.items()}, {k: v[:, lo:hi] for k, v in NLD.items()}) if E.PP_NONLIN else ()), *stat)
            Us.append(U); Uds.append(Ud)
        return jax.block_until_ready((jnp.concatenate(Us), jnp.concatenate(Uds, axis=1)))

    def los_jvp(S4, dS4, pr, kt, B, c, batched=None):
        if (PJB is not None) if batched is None else batched:
            return los_batched(S4, dS4, pr, kt, B, c)
        z2 = lambda v: jnp.concatenate([v, jnp.zeros((2,) + v.shape[1:], v.dtype)])  # noqa: E731
        zB, oB = jnp.zeros((B,)), jnp.ones((B,))
        prd = dict(t_save=z2(kt["t_save_dot"]), tau0=z2(kt["tau0_dot"]), tau_star=z2(kt["tau_star_dot"]),
                   A_s=jnp.stack([zB] * NT + [pr["A_s"], zB]), n_s=jnp.stack([zB] * (NT + 1) + [oB]))
        T = jnp.full((B,), 2.7255)
        if E.PP_NONLIN:   # post_one's nl argument and its tangent; the two primordial directions have none (zeros)
            NLV = PJ.nl_inputs(pr)
            NLD = {k: z2(v) for k, v in nl_tangent(kt, B).items()}
        c = c or B
        q = dirs_per_call
        Us, Uds = [], []
        for lo in range(0, B, c):
            hi = min(lo + c, B)
            dS6 = z2(dS4[:, lo:hi].astype(jnp.float64))     # no-op for float64 (the default); GX_GRAD_SRC_DTYPE=float32 stores float32, cast per chunk
            S4c = S4[lo:hi].astype(jnp.float64)
            U, Ud = None, []
            for a in range(0, NP, q):
                b = min(a + q, NP)
                U_, Ud_ = fu(S4c, dS6[a:b], pr["t_save"][lo:hi], prd["t_save"][a:b, lo:hi], pr["tau0"][lo:hi],
                             prd["tau0"][a:b, lo:hi], pr["tau_star"][lo:hi], prd["tau_star"][a:b, lo:hi], pr["A_s"][lo:hi],
                             prd["A_s"][a:b, lo:hi], pr["n_s"][lo:hi], prd["n_s"][a:b, lo:hi], pr["live"][lo:hi], T[lo:hi],
                             *((pr["src"][lo:hi, :, 0],) if late else ()),      # E2E_LOS_LATE_TAPER (T/E, no column cut): the constant mask's input
                             *(({k: v[lo:hi] for k, v in NLV.items()}, {k: v[a:b, lo:hi] for k, v in NLD.items()})
                               if E.PP_NONLIN else ()), *stat)
                U = U_[0] if U is None else U
                Ud.append(Ud_)
            del dS6, S4c
            Us.append(U); Uds.append(jnp.concatenate(Ud))
        return jax.block_until_ready((jnp.concatenate(Us), jnp.concatenate(Uds, axis=1)))
    los_jvp.fu, los_jvp.batched = fu, los_batched
    return los_jvp

def post_jvp_batched(st, k_chunk=None, proj_dtype="forward", proj_precision="forward", limber_lbatch=None):
    """The line-of-sight jvp of the post as run, with the sources' tangents projected as extra columns of ONE batched
    projection (gravitax/los_batched.py has the mathematics). The result equals post_jvp_lensed's
    unlensed_jvp (one direction at a time, jax.jvp through the whole post).

    Three jitted stages:
      prep     per cosmology, jax.jvp (the directions vmapped, the primal once) of everything before the projection: the
               nonlinear-lensing factor (E2E_PP_NONLIN), the dead-point mask and the lensing weight (tau0, tau_star) -> the
               sources at the ODE nodes on the chi grid and their tangents;
      project  los_batched.los_cl_chi_nodes_jvp: primal + tangent sources as columns of one projection, k integrals summed
               in each chunk of fine k (the transfer functions are never formed) -> I (B, 4, n_l), dI (B, n_dir, 4, n_l);
      fin      per cosmology, jax.jvp (directions vmapped) of the rest: the norm factors, the interpolation to every l, the
               Limber C_L^pp tail (E2E_PP_LIMBER; tangents in S, the save times, tau0, tau_star, A_s, n_s), the merge.
    The save times t_save enter only the Limber tail: the shared-chi line of sight reads the sources on the fixed chi grid.
    limber_lbatch (default None = every multipole at once): the Limber tail evaluated lbatch multipoles at a
    time (jax.lax.map over chunks of ells_lim, the last chunk padded with its own last multipole). With E2E_PP_WEYL it is the l_batch of
    weyl_highk.cl_pp_limber_split (default E2E_PP_WEYL_LBATCH).

    unlensed_jvp(S, Sd, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, [nl, nld,] *stat) -> (U, Ud): the arguments of
    post_jvp_lensed's unlensed_jvp (t = t_save, ts = tau_star, A = A_s, n = n_s, stat = make_post(st).stat) with these
    shapes: S (B, N, n_chi, 5); Sd (n_t, B, N, n_chi, 5); every other tangent has n_dir >= n_t leading directions
    ((n_dir, B) or (n_dir, B, n_chi)). In directions n_t .. n_dir - 1 the tangents of S, tau0 and
    tau_star are zero (the primordial directions ln A_s and n_s of the gradient row: only A and n move); they cost no
    projection. E2E_PP_NONLIN needs n_t == n_dir (A_s and n_s move the nonlinear factor). U (B, 4, n_all) is the unlensed
    (TT, EE, TE, pp) at l = 2 .. ell_max, Ud (n_dir, B, 4, n_all) their derivatives."""
    import time
    import interpax
    from gravitax import assembly as A_
    from gravitax import los_batched as LB
    from gravitax.los_integration import _interp_uniform_table_hermite as _h
    from gravitax.primordial import primordial_pk
    if not (E.LENSED):
        raise AssertionError("post_jvp_batched needs E2E_LENSED=1")
    post = E.make_post(st)
    kc = E.LOS_KW["los_k_chunk"] if k_chunk is None else int(k_chunk)
    pdt = E.LOS_KW["los_proj_dtype"] if proj_dtype == "forward" else proj_dtype
    ppr = E.LOS_KW["los_proj_precision"] if proj_precision == "forward" else proj_precision
    x0, inv_dx, n_x = st["x0"], st["inv_dx"], st["n_x"]
    N_K = E.N_K
    NL = post.nl if E.PP_NONLIN else None
    if E.PP_WEYL:   # the high-k table's operator, as make_post builds it
        from gravitax import weyl_highk as WH
        _kg, _M = WH.hi_table_operator(np.asarray(E.WEYL_K), E.PP_WEYL_SPEC, E.PP_WEYL_KSW, E.PP_WEYL_KMAX)
        _kg, _M = jnp.asarray(_kg), jnp.asarray(_M)

    def _prep(S, tau0, tau_star, A_s, n_s, nl, live, T_cmb, chi):
        """post_one's code before the projection (e2e_kernel.make_post) -> sources (5, N_K, n_chi) with channels (j0, lens,
        j1, j2, E), the Weyl channel (N_K, n_chi) and the high-k Weyl rows (E2E_PP_WEYL) or None."""
        S_w = None
        if E.PP_NONLIN:
            from gravitax.weyl_highk import poisson_weyl
            d_all = S[N_K:, :, 0]
            prm = dict(h=nl["h"], omega_b_h2=nl["wb"], omega_c_h2=nl["wc"], n_s=n_s, A_s=A_s, T_cmb=T_cmb,
                       logT_AGN=nl["logT"], N_eff=nl["neff"])
            lnR, _ = NL.table(d_all, nl["a"], prm)
            sq_cl, R_w = NL.factors(lnR, nl["a"])
            S = S[:N_K]
            S = S.at[..., 4].multiply(sq_cl)
            S_w = poisson_weyl(d_all[E.N_NL - E.N_W:], E.WEYL_K, nl["a"], nl["gm"], ratio_nl=R_w)
        elif E.PP_WEYL:
            S, S_w = S[:N_K], S[N_K:, :, 4]
        chi_star = tau0 - tau_star                                # assembly._los_and_assemble_from_sources, los_chi branch
        s_c = None if E.CHI_STAR_REF is None else chi_star / E.CHI_STAR_REF      # E2E_CHI_STRETCH: the saves' physical distances are s chi
        chi_p = chi if s_c is None else chi * s_c
        lens_w = jnp.where(chi_p > 1e-10, (chi_star - chi_p) / (chi_star * chi_p), 0.0)
        lens_w = jnp.where(chi_p < chi_star, lens_w, 0.0)          # cut at chi_star, as assembly's shared-chi line of sight
        zero, lv = jnp.zeros((), S.dtype), live[None, :]
        s_nodes = jnp.stack([jnp.where(lv, S[..., 0], zero), jnp.where(lv, S[..., 4] * lens_w[None, :], zero),
                             jnp.where(lv, S[..., 1], zero), jnp.where(lv, S[..., 2], zero), jnp.where(lv, S[..., 3], zero)])
        if s_c is not None:
            s_nodes = s_nodes * s_c                                # the chi weights are s times the shared grid's (assembly)
        return s_nodes, S[..., 4], S_w

    def _fin(I, S4, S_w, t_save, tau0, tau_star, A_s, n_s, T_cmb, ells, ells_all, ells_lim):
        """The rest of _los_and_assemble_from_sources (norms, interpolation to every l) and of post_one (Limber tail, merge)."""
        two_pi = 2.0 * jnp.pi
        norm = 4.0 * jnp.pi * ells * (ells + 1) / two_pi
        ell_sq_m1 = ells ** 2 - 1.0
        ctnorm = ell_sq_m1 * (ells + 2) * ells
        T0 = (T_cmb * 1e6) ** 2
        ell_fac = ells * (ells + 1.0)
        Cl = (I[0] * norm * T0, I[1] * norm * ctnorm * T0, I[2] * norm * jnp.sqrt(ctnorm) * T0, 2.0 * ell_fac ** 2 * I[3])
        Dl = [A_._interp_cl_to_all_ell(ells_all, ells, c) for c in Cl]     # looked up at trace time (E2E_HIGHL replaces it)
        Dl_pp = Dl[3]
        if E.PP_LIMBER:
            if E.PP_WEYL:
                raw = WH.cl_pp_limber_split(S4, E.K_NODES, t_save, tau0, tau_star, ells_lim, A_s, n_s, 0.05, _kg, _M @ S_w,
                                            E.PP_WEYL_KSW, l_batch=limber_lbatch or E.PP_WEYL_LBATCH)
            elif limber_lbatch and limber_lbatch < ells_lim.shape[0]:   # looked up at trace time (E2E_HIGHL replaces it)
                n_L = ells_lim.shape[0]
                el = jnp.concatenate([ells_lim, jnp.full((-n_L % limber_lbatch,), ells_lim[-1], ells_lim.dtype)])
                raw = jax.lax.map(lambda e: A_._compute_cl_pp_limber_jax(S4, E.K_NODES, t_save, tau0, tau_star, e, A_s, n_s, 0.05),
                                  el.reshape(-1, limber_lbatch)).reshape(-1)[:n_L]
            else:
                raw = A_._compute_cl_pp_limber_jax(S4, E.K_NODES, t_save, tau0, tau_star, ells_lim, A_s, n_s, 0.05)
            Dl_lim = interpax.interp1d(ells_all, ells_lim, 2.0 * (ells_lim * (ells_lim + 1.0)) ** 2 * raw, method=E.PP_LIMBER_SPLINE)
            Dl_pp = jnp.where(ells_all >= E.PP_LIMBER_L, Dl_lim, Dl_pp)
        return jnp.stack([Dl[0], Dl[1], Dl[2], Dl_pp])

    # ---- stage 1: prep (per cosmology; the directions vmapped, the primal once) ----------------------------------------
    def prep_one(S, dS, tau0, dtau0, ts, dts, A, dA, n, dn, live, T, nl, dnl, chi):
        if E.PP_NONLIN:
            f = lambda S_, tau0_, ts_, A_s, n_s, nl_: _prep(S_, tau0_, ts_, A_s, n_s, nl_, live, T, chi)
            prim, tans = (S, tau0, ts, A, n, nl), (dS, dtau0, dts, dA, dn, dnl)
        else:
            f = lambda S_, tau0_, ts_: _prep(S_, tau0_, ts_, None, None, None, live, T, chi)
            prim, tans = (S, tau0, ts), (dS, dtau0, dts)
        return jax.vmap(lambda *tg: jax.jvp(f, prim, tg), out_axes=(None, 0))(*tans)

    prep_axes = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, None)
    prep_jit = cached_jit(jax.vmap(prep_one, in_axes=prep_axes, out_axes=0), name="pre_tangents.prep")

    # ---- stage 2: project (the batch of cosmologies explicit; statics are jit arguments, never constants) --------------
    # The k-integral weights of E2E_KFINE_RULE (st["kw"], ln k weights, as the plain post's st["wk"] under E2E_LOS_CL), the late T/E taper
    # (E2E_LOS_LATE_TAPER, no column cut; keep (B, n_chi) = 1 at the kept saves, constant) and E2E_CHI_STRETCH (per-cosmology interpolation to k / s, P(k / s))
    kw_fixed = st.get("kw")
    late = None if E.LATE_K0 is None else (E.LATE_K0, E.LATE_K1, E.LATE_PP)
    stretched = E.CHI_STAR_REF is not None
    if stretched:
        from gravitax.assembly import _barycentric_interp1d, _panel_barycentric_interp1d
        _ifn = _panel_barycentric_interp1d if E.K_INTERP == "cheb_panels" else _barycentric_interp1d
        _eye = jnp.eye(E.K_NODES.shape[0])
        _interp = lambda lnk_new: _ifn(lnk_new, jnp.log(E.K_NODES), _eye)

    def project(s_nodes, ds_nodes, A, dA, n, dn, kf, lnkf, chi, w, Wk, ells, tabs, ktab, keep, s_c, ds_c):
        wk = LB.simpson_weights(lnkf) if kw_fixed is None else kw_fixed
        pk = lambda A_s, n_s, s_: wk * primordial_pk(A_s, n_s, 0.05, 0.0, kf / s_)
        one = jnp.ones_like(A)
        sB = one if s_c is None else s_c
        q = jax.vmap(pk)(A, n, sB)
        dsB = jnp.zeros(dA.shape, dA.dtype) if ds_c is None else ds_c
        dq = jax.vmap(lambda A_s, n_s, s_, dA_, dn_, ds_: jax.vmap(lambda a, b, c: jax.jvp(pk, (A_s, n_s, s_), (a, b, c))[1])(dA_, dn_, ds_))(
            A, n, sB, dA, dn, dsB)
        bessel = lambda x, il: (_h(x, x0, inv_dx, n_x, tabs[0][il], tabs[2][il], E.BESSEL_DX),
                                _h(x, x0, inv_dx, n_x, tabs[1][il], tabs[3][il], E.BESSEL_DX))
        stretch = None if not stretched else dict(s=s_c, ds=ds_c[:, :ds_nodes.shape[1]], interp=_interp)
        return LB.los_cl_chi_nodes_jvp(s_nodes, ds_nodes, Wk, kf, chi, w, ells, bessel, q, dq, kc, pdt, ppr, ktab, late=late, keep=keep, stretch=stretch)
    project_jit = cached_jit(project, name="pre_tangents.project")

    # ---- stage 3: fin (per cosmology; the directions vmapped, the primal once) -----------------------------------------
    def fin_one(I, dI, S4, dS4, S_w, dS_w, t, dt, tau0, dtau0, ts, dts, A, dA, n, dn, T, ells, ells_all, ells_lim):
        n_dir = dI.shape[0]
        pad = lambda d: d if d.shape[0] == n_dir else jnp.concatenate([d, jnp.zeros((n_dir - d.shape[0],) + d.shape[1:], d.dtype)])
        if E.PP_WEYL:
            f = lambda I_, S4_, Sw_, t_, tau0_, ts_, A_s, n_s: _fin(I_, S4_, Sw_, t_, tau0_, ts_, A_s, n_s, T, ells, ells_all, ells_lim)
            prim, tans = (I, S4, S_w, t, tau0, ts, A, n), (dI, pad(dS4), pad(dS_w), dt, dtau0, dts, dA, dn)
        else:
            f = lambda I_, S4_, t_, tau0_, ts_, A_s, n_s: _fin(I_, S4_, None, t_, tau0_, ts_, A_s, n_s, T, ells, ells_all, ells_lim)
            prim, tans = (I, S4, t, tau0, ts, A, n), (dI, pad(dS4), dt, dtau0, dts, dA, dn)
        return jax.vmap(lambda *tg: jax.jvp(f, prim, tg), out_axes=(None, 0))(*tans)

    fin_axes = (0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, None, None, None)
    fin_jit = cached_jit(jax.vmap(fin_one, in_axes=fin_axes, out_axes=(0, 1)), name="pre_tangents.fin")

    def unlensed_jvp(S, Sd, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, *rest):
        a_save, rest = (rest[0], rest[1:]) if late is not None else (None, rest)   # E2E_LOS_LATE_TAPER: a_save (B, n_chi) positional after T (and before nl)
        nlx = rest[:2] if E.PP_NONLIN else ()
        kf, lnkf, chi, w, Wk, ells, ells_all, tabs, ktab, ells_lim = rest[len(nlx):]
        keep = None if late is None else jnp.where(a_save < E.LATE_ACUT, 1.0, 0.0)
        s_c = ds_c = None
        if stretched:   # s = (tau0 - tau_*) / REF and its tangent per direction (zero in the primordial directions)
            s_c = (tau0 - ts) / E.CHI_STAR_REF
            ds_c = jnp.moveaxis((tau0d - tsd) / E.CHI_STAR_REF, 0, 1)                                                      # (B, n_dir)
        n_t, n_dir = Sd.shape[0], td.shape[0]
        if n_t < 1 or n_t > n_dir:
            raise ValueError(f"post_jvp_batched: {n_t} source directions, {n_dir} directions")
        if E.PP_NONLIN and n_t != n_dir:
            raise ValueError("post_jvp_batched with E2E_PP_NONLIN: every direction needs its source tangent")
        if ktab is not None and hasattr(ktab, "blocks"):   # KernelGroups also has a .shape: test for its blocks
            raise NotImplementedError("This configuration is not available in this release.")
        tm, mem = unlensed_jvp.times, unlensed_jvp.memory
        sync = (lambda x: jax.block_until_ready(x)) if tm is not None else (lambda x: x)
        dims = dict(B=int(S.shape[0]), n_t=int(n_t), n_dir=int(n_dir))

        def stage(name, jit, *args):
            if mem is not None:
                ma = jit.lower(*args).compile().memory_analysis()
                if ma is not None and (name not in mem or ma.temp_size_in_bytes > mem[name]["temp_bytes"]):
                    mem[name] = dict(temp_bytes=int(ma.temp_size_in_bytes), argument_bytes=int(ma.argument_size_in_bytes),
                                     output_bytes=int(ma.output_size_in_bytes), **dims)
            return jit(*args)
        t0 = time.perf_counter()
        if E.PP_NONLIN:
            nl, dnl = nlx
            out = stage("prep", prep_jit, S, Sd, tau0, tau0d, ts, tsd, A, Ad, n, nd, live, T, nl, dnl, chi)
        else:   # A, n and nl do not enter the sources: no tangents are passed for them
            out = stage("prep", prep_jit, S, Sd, tau0, tau0d[:n_t], ts, tsd[:n_t], None, None, None, None, live, T, None, None, chi)
        (s_nodes, S4, S_w), (ds_nodes, dS4, dS_w) = sync(out)
        t1 = time.perf_counter()
        I, dI = sync(stage("project", project_jit, s_nodes, ds_nodes, A, jnp.moveaxis(Ad, 0, 1), n, jnp.moveaxis(nd, 0, 1), kf,
                           lnkf, chi, w, Wk, ells, tabs, ktab, keep, s_c, ds_c))
        t2 = time.perf_counter()
        U, Ud = sync(stage("fin", fin_jit, I, dI, S4, dS4, S_w, dS_w, t, td, tau0, tau0d, ts, tsd, A, Ad, n, nd, T, ells, ells_all,
                           ells_lim))
        if tm is not None:
            for k, v in (("los_prep", t1 - t0), ("los_project", t2 - t1), ("los_fin", time.perf_counter() - t2)):
                tm[k] = tm.get(k, 0.0) + v
        return U, Ud
    unlensed_jvp.times = None
    unlensed_jvp.memory = None

    class _Batched:
        pass
    run = _Batched()
    run.unlensed_jvp, run.stat, run.n_out = unlensed_jvp, post.stat, post.n_out
    run.stages = dict(prep=prep_jit, project=project_jit, fin=fin_jit)
    run.k_chunk, run.proj_dtype, run.proj_precision, run.limber_lbatch = kc, pdt, ppr, limber_lbatch
    # the stage bodies, for the reverse mode of the post (gravitax/gpu/post_vjp.py); reading them changes nothing here
    run.parts = dict(prep=_prep, fin=_fin, late=late, kw_fixed=kw_fixed, stretched=stretched)
    if E.PP_NONLIN:
        run.nl_inputs = post.nl_inputs
    return run


def nl_tangent(kt, B, d=None):
    """E2E_PP_NONLIN: the tangent of post_one's nl argument in the NT Boltzmann directions, from kernel_tangents'
    output: a at the saves (src channel 0), grho_m0 = grhoc + grhob (p[1:7] of the first mode: indices 3 and 4), and the
    HMcode inputs h, omega_b h^2, omega_c h^2, log T_AGN, N_eff. d: one direction index (dicts (B, ...)); None: all (NT, B, ...)."""
    NT = kt["src_dot"].shape[0]
    p0 = kt["p_dot"].reshape(NT, B, -1, kt["p_dot"].shape[-1])[:, :, 0]
    t = dict(a=kt["src_dot"][..., 0], gm=p0[..., 3] + p0[..., 4], h=kt["nl_h_dot"], wb=kt["nl_wb_dot"], wc=kt["nl_wc_dot"],
             logT=kt["nl_logT_dot"], neff=kt["nl_neff_dot"])
    return t if d is None else {k: v[d] for k, v in t.items()}


# GX_GRAD_PRE_REST=gpu (opt-in): the gradient route's pre-stage jvp with E2E_PRE_DEVICE=cpu and PRE_REC=kernel
# runs stage (a) rec_inputs_jvp and (b) the recombination tangent kernel on the host (gradsolve's CPU build, GRADSOLVE_CPU_THREADS threads) and, from a batch of
# GX_GRAD_PRE_REST_BMIN (default 16) cosmologies, stage (c) post_rec_jvp (jvp of rec_post and the rest of pre_one, splines on the knots) on the card
# instead of the host, with the host recombination history moved there; its outputs are already on the card (the later transfer disappears).
PRE_REST = os.environ.get("GX_GRAD_PRE_REST") or None
if not (PRE_REST in (None, "gpu")):
    raise AssertionError(f"GX_GRAD_PRE_REST must be 'gpu' (or unset), got {PRE_REST!r}")
PRE_REST_BMIN = int(os.environ.get("GX_GRAD_PRE_REST_BMIN") or 16)
if not (PRE_REST_BMIN >= 1):
    raise AssertionError(PRE_REST_BMIN)
REST_INFO = {}


def kernel_tangents(th, chi):
    """gradsolve's layout: direction-major, trajectories flattened cosmology-major (n = B * N_K, the
    order of e2e_kernel.make_kernel's reshape). Returns (primal pre dict, tangents dict):
      p_dot (NT, n, 7), tab_dot (NT, B, TAB_LEN), src_dot (NT, B, NSAVE, 4), y0_dot (NT, n, NVAR),
      tau0_dot (NT, B), t_save_dot (NT, B, NSAVE), tau_star_dot (NT, B)."""
    # Device placement follows e2e_kernel's E2E_PRE_DEVICE / E2E_KERNEL_DEVICE: with E2E_PRE_DEVICE=cpu the jvp
    # of the pre stage runs on CPU cores, and
    # the results move to the kernel's device. The primal and tangent come from the split pre_tangents: REC_TANGENTS
    # (JAX route: the segscan on rec_flat with its exact discrete tangent) + the jvp of rec_post and the rest of
    # pre_one, the exact derivative of that primal; the forward value path may use the recombination kernel
    # (E2E_REC=gpu).
    rest = None
    if PRE_REST == "gpu":
        if E.E2E_PRE_DEVICE != "cpu":
            raise ValueError("GX_GRAD_PRE_REST=gpu moves stage (c) from the host to the card: it needs E2E_PRE_DEVICE=cpu (and PRE_REC=kernel)")
        nb = int(next(iter(th.values())).shape[0])
        if nb >= PRE_REST_BMIN and E.E2E_KERNEL_DEVICE != "cpu":
            rest = E._gpu_dev()
        REST_INFO.update(B=nb, bmin=PRE_REST_BMIN, rest_device=None if rest is None else str(rest))
    if E.E2E_PRE_DEVICE == "cpu":
        th, chi = jax.device_put(th, E.CPU_DEV), jax.device_put(chi, E.CPU_DEV)
    pr, tan = pre_tangents(th, chi) if rest is None else pre_tangents(th, chi, rest_device=rest)
    target = E.CPU_DEV if E.E2E_KERNEL_DEVICE == "cpu" else E._gpu_dev()
    pr, tan = jax.device_put(pr, target), jax.device_put(tan, target)
    B = pr["p"].shape[0]; NT = len(DIRS)
    mv = lambda x: jnp.moveaxis(x, 1, 0)                                   # (B, NT, ...) -> (NT, B, ...)
    out = dict(p_dot=mv(tan["p"]).reshape(NT, B * E.N_K, -1), tab_dot=mv(tan["tab"]), src_dot=mv(tan["src"]),
               y0_dot=mv(tan["y0"]).reshape(NT, B * E.N_K, -1), tau0_dot=mv(tan["tau0"]),
               t_save_dot=mv(tan["t_save"]), tau_star_dot=mv(tan["tau_star"]))
    if "nl_h" in tan:   # E2E_PP_NONLIN: the HMcode inputs of post_one's nl argument, (NT, B) each
        out.update({f"{k}_dot": mv(tan[k]) for k in ("nl_h", "nl_wb", "nl_wc", "nl_logT", "nl_neff")})
    return pr, out


def check_los_jvp(S, pr, st, eps=1e-6):
    """Compare post_jvp on given sources with the quadratic form of C_l in S and with a central finite difference in tau0."""
    post = E.make_post(st); pj = post_jvp(st)
    zero = {k: jnp.zeros_like(v) for k, v in pr.items() if k in ("t_save", "tau0", "tau_star", "A_s", "n_s")}
    C, dC = pj(S, S, pr, zero)
    e1 = float(jnp.max(jnp.abs(dC[:, :3] - 2 * C[:, :3])) / jnp.max(jnp.abs(C[:, :3])))
    live = pr["live"].astype(S.dtype)
    td = dict(zero, tau0=jnp.ones_like(pr["tau0"]), t_save=live)
    _, dC2 = pj(S, jnp.zeros_like(S), pr, td)
    h = eps * float(jnp.max(pr["tau0"]))
    prp = dict(pr, tau0=pr["tau0"] + h, t_save=pr["t_save"] + h * live)
    prm = dict(pr, tau0=pr["tau0"] - h, t_save=pr["t_save"] - h * live)
    fd = (jnp.stack(post(S, prp)) - jnp.stack(post(S, prm))) / (2 * h)
    fd = jnp.moveaxis(fd, 0, 1)
    # On the shared-chi path TT/EE/TE carry no explicit tau0 dependence (sources sit on fixed chi nodes): both
    # sides must be exactly zero there. tau0 enters only through the lensing weight, i.e. C_L^pp (index 3).
    z_tt = float(jnp.max(jnp.abs(dC2[:, :3])))
    e2 = float(jnp.max(jnp.abs(dC2[:, 3] - fd[:, 3])) / jnp.max(jnp.abs(fd[:, 3])))
    return e1, e2, z_tt


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    # Central finite differences at relative steps 1e-3, 1e-4, 1e-5 per direction; points with zero line-of-sight weight are masked.
    chi = jnp.asarray(np.load(E.CHI_FILE))
    rows = E.reference_set_rows()[:2]
    th = E.theta_arrays(rows)
    pr, tan = pre_tangents(th, chi)
    live = np.asarray(pr["live"])
    f = jax.jit(jax.vmap(lambda t: _pre_sub(t, chi, jnp.stack([t[q] for q in DIRS]))[0]))
    summary = {}
    for i, d in enumerate(DIRS):
        scale = float(np.max(np.abs(np.asarray(th[d])))) if d != "tau_reion" else 0.05
        errs = {k: [] for k in LEAVES}
        for rel in (1e-3, 1e-4, 1e-5):
            h = rel * scale
            thp = dict(th); thp[d] = th[d] + h; thm = dict(th); thm[d] = th[d] - h
            op, om = f(thp), f(thm)
            for k in LEAVES:
                fd = (np.asarray(op[k]) - np.asarray(om[k])) / (2 * h); ad = np.asarray(tan[k])[:, i]
                if k == "src":
                    fd, ad = fd * live[:, :, None], ad * live[:, :, None]
                if k == "t_save":
                    fd, ad = fd * live, ad * live
                sc = max(np.max(np.abs(fd)), np.max(np.abs(ad)))
                errs[k].append(float(np.max(np.abs(fd - ad)) / sc) if sc > 0 else 0.0)
        summary[d] = errs
        print(d, {k: "/".join(f"{e:.0e}" for e in v) for k, v in errs.items()}, flush=True)
    best = max(min(v) for e in summary.values() for v in e.values())
    print(f"worst over leaves of min over steps |AD - FD| / max: {best:.2e}", flush=True)
