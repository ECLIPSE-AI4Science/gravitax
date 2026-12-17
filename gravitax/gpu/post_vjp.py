"""Reverse mode of the derivative route's post stage: the gradient path of gravitax.gpu_function on gpu_derivatives (one reverse
pass through the line of sight and the lensing step, contracted with the tangent kernel's source derivatives).

make_post_vjp(st, PJB) -> vjp(S, pr, g, U) for the post as gpu_api_grad runs it with GX_GRAD_LOS_BATCHED=1 (PJB =
pre_tangents.post_jvp_batched(st, ...), with the route's k chunk and projection precision). The forward map is

    (S, t_save, tau0, tau_star, A_s, n_s)  ->  Dl (B, 8, n_out) = unlensed TT, EE, TE, pp and lensed TT, EE, TE, BB at l = 2 .. ell_out,

S (B, N_K, n_chi, 5) the kernel's sources at the saves, pr the pre stage's outputs. Given the cotangent g of Dl and the forward's
unlensed spectra U (B, 4, n_all) (los_jvp's primal output), vjp returns S_bar (B, N_K, n_chi, 5) and the bars of t_save, tau0,
tau_star, A_s and n_s. live and T_cmb are not differentiated (as in the forward route).

Stages in reverse (names as in post_jvp_batched):
  lensing  jax.vjp of make_lens's one per cosmology on the hoisted tables (lax.map, LENS_CHUNK cosmologies per pass)
  fin      jax.vjp of post_jvp_batched's _fin (norm factors, the spline to every l, the Limber C_L^pp tail). _fin is linear in the
           k integrals I, so its pullback is taken at I = 0 and the forward's I is never needed
  project  los_batched_vjp.los_cl_chi_nodes_vjp: the transfer functions recomputed chunk by chunk, no residuals
  q        jax.vjp of wk P_R(A_s, n_s, k)
  prep     jax.vjp of _prep (dead-point mask, lensing weight in tau0 and tau_star)
E2E_PP_NONLIN, E2E_PP_WEYL and E2E_CHI_STRETCH raise."""
import jax
import jax.numpy as jnp

from gravitax.export_cache import cached_jit
from gravitax.gpu import e2e_kernel as E


def _unsupported():
    if E.PP_NONLIN or E.PP_WEYL or E.CHI_STAR_REF is not None:
        raise NotImplementedError("This configuration is not available in this release.")


def make_unlensed_vjp(st, PJB):
    """vjp(S, t, tau0, ts, A, n, live, T, a_save, gU, *stat) -> (S_bar, bars): the reverse of PJB.unlensed_jvp's primal map
    (S, t, tau0, ts, A, n) -> U (B, 4, n_all), for the cotangent gU of U. stat = PJB.stat; a_save (B, n_chi) only with the late
    taper (else None)."""
    _unsupported()
    from gravitax import los_batched as LB
    from gravitax.los_batched_vjp import los_cl_chi_nodes_vjp
    from gravitax.los_integration import _interp_uniform_table_hermite as _h
    from gravitax.primordial import primordial_pk
    P = PJB.parts
    _prep, _fin, late, kw_fixed = P["prep"], P["fin"], P["late"], P["kw_fixed"]
    if not (not P["stretched"]):
        raise AssertionError
    kc, pdt, ppr = PJB.k_chunk, PJB.proj_dtype, PJB.proj_precision
    x0, inv_dx, n_x = st["x0"], st["inv_dx"], st["n_x"]

    def prep_one(S, tau0, ts, live, T, chi):
        s_nodes, S4, _ = _prep(S, tau0, ts, None, None, None, live, T, chi)
        return s_nodes, S4
    prep_fwd = cached_jit(jax.vmap(prep_one, in_axes=(0, 0, 0, 0, 0, None)), name="post_vjp.prep_fwd")

    def prep_bwd_one(S, tau0, ts, live, T, chi, sb, s4b):
        _, pull = jax.vjp(lambda a, b, c: prep_one(a, b, c, live, T, chi), S, tau0, ts)
        return pull((sb, s4b))
    prep_bwd = cached_jit(jax.vmap(prep_bwd_one, in_axes=(0, 0, 0, 0, 0, None, 0, 0)), name="post_vjp.prep_bwd")

    def fin_bwd_one(S4, t, tau0, ts, A, n, T, gU, ells, ells_all, ells_lim):
        I0 = jnp.zeros((4, ells.shape[0]), S4.dtype)
        f = lambda I_, S4_, t_, tau0_, ts_, A_, n_: _fin(I_, S4_, None, t_, tau0_, ts_, A_, n_, T, ells, ells_all, ells_lim)  # noqa: E731
        _, pull = jax.vjp(f, I0, S4, t, tau0, ts, A, n)
        return pull(gU)
    fin_bwd = cached_jit(jax.vmap(fin_bwd_one, in_axes=(0,) * 8 + (None,) * 3), name="post_vjp.fin_bwd")

    def project_bwd(s_nodes, Ib, A, n, keep, kf, lnkf, chi, w, Wk, ells, tabs, ktab):
        wk = LB.simpson_weights(lnkf) if kw_fixed is None else kw_fixed
        pk = lambda A_s, n_s: wk * primordial_pk(A_s, n_s, 0.05, 0.0, kf / jnp.ones_like(A_s))   # noqa: E731  (as project: kf / s, s = 1)
        q, q_pull = jax.vjp(jax.vmap(pk), A, n)
        bessel = lambda x, il: (_h(x, x0, inv_dx, n_x, tabs[0][il], tabs[2][il], E.BESSEL_DX),   # noqa: E731
                                _h(x, x0, inv_dx, n_x, tabs[1][il], tabs[3][il], E.BESSEL_DX))
        sb, qb = los_cl_chi_nodes_vjp(s_nodes, Ib, Wk, kf, chi, w, ells, bessel, q, kc, pdt, ppr, ktab, late=late, keep=keep)
        Ab, nb = q_pull(qb)
        return sb, Ab, nb
    project_bwd_jit = cached_jit(project_bwd, name="post_vjp.project_bwd")

    from gravitax.los_batched_vjp import los_cl_chi_nodes_fwd

    def fin_one(I, S4, t, tau0, ts, A, n, T, ells, ells_all, ells_lim):
        return _fin(I, S4, None, t, tau0, ts, A, n, T, ells, ells_all, ells_lim)
    fin_val = cached_jit(jax.vmap(fin_one, in_axes=(0,) * 8 + (None,) * 3), name="post_vjp.fin_val")

    def project_fwd(s_nodes, A, n, keep, kf, lnkf, chi, w, Wk, ells, tabs, ktab):
        wk = LB.simpson_weights(lnkf) if kw_fixed is None else kw_fixed
        pk = lambda A_s, n_s: wk * primordial_pk(A_s, n_s, 0.05, 0.0, kf / jnp.ones_like(A_s))   # noqa: E731
        q = jax.vmap(pk)(A, n)
        bessel = lambda x, il: (_h(x, x0, inv_dx, n_x, tabs[0][il], tabs[2][il], E.BESSEL_DX),   # noqa: E731
                                _h(x, x0, inv_dx, n_x, tabs[1][il], tabs[3][il], E.BESSEL_DX))
        return los_cl_chi_nodes_fwd(s_nodes, Wk, kf, chi, w, ells, bessel, q, kc, pdt, ppr, ktab, late=late, keep=keep)
    project_fwd_jit = cached_jit(project_fwd, name="post_vjp.project_fwd")

    def project_bwd_t(s_nodes, Ib, A, n, keep, trans, kf, lnkf, chi, w, Wk, ells, tabs, ktab):
        wk = LB.simpson_weights(lnkf) if kw_fixed is None else kw_fixed
        pk = lambda A_s, n_s: wk * primordial_pk(A_s, n_s, 0.05, 0.0, kf / jnp.ones_like(A_s))   # noqa: E731
        q, q_pull = jax.vjp(jax.vmap(pk), A, n)
        bessel = lambda x, il: (_h(x, x0, inv_dx, n_x, tabs[0][il], tabs[2][il], E.BESSEL_DX),   # noqa: E731
                                _h(x, x0, inv_dx, n_x, tabs[1][il], tabs[3][il], E.BESSEL_DX))
        sb, qb = los_cl_chi_nodes_vjp(s_nodes, Ib, Wk, kf, chi, w, ells, bessel, q, kc, pdt, ppr, ktab, late=late, keep=keep,
                                      transfers=trans)
        Ab, nb = q_pull(qb)
        return sb, Ab, nb
    project_bwd_t_jit = cached_jit(project_bwd_t, name="post_vjp.project_bwd_t")

    def forward(S, t, tau0, ts, A, n, live, T, a_save, *stat):
        """(U (B, 4, n_all), res): the unlensed post's value from the batched projection (PJB's precision), with the transfer
        functions kept for backward (about B n_l n_kf 3 words in the projection dtype)."""
        kf, lnkf, chi, w, Wk, ells, ells_all, tabs, ktab, ells_lim = stat
        keep = None if late is None else jnp.where(a_save < E.LATE_ACUT, 1.0, 0.0)
        s_nodes, S4 = prep_fwd(S, tau0, ts, live, T, chi)
        I, trans = project_fwd_jit(s_nodes, A, n, keep, kf, lnkf, chi, w, Wk, ells, tabs, ktab)
        U = fin_val(I, S4, t, tau0, ts, A, n, T, ells, ells_all, ells_lim)
        return U, (S, t, tau0, ts, A, n, live, T, keep, s_nodes, S4, trans, stat)

    def backward(res, gU):
        """(S_bar, bars) from forward's residuals and the cotangent gU of U: no primal projection."""
        S, t, tau0, ts, A, n, live, T, keep, s_nodes, S4, trans, stat = res
        kf, lnkf, chi, w, Wk, ells, ells_all, tabs, ktab, ells_lim = stat
        Ib, S4b, tb, tau0b, tsb, Ab, nb = fin_bwd(S4, t, tau0, ts, A, n, T, gU, ells, ells_all, ells_lim)
        sb, Ab2, nb2 = project_bwd_t_jit(s_nodes, Ib, A, n, keep, trans, kf, lnkf, chi, w, Wk, ells, tabs, ktab)
        Sb, tau0b2, tsb2 = prep_bwd(S, tau0, ts, live, T, chi, sb, S4b)
        return Sb, dict(t_save=tb, tau0=tau0b + tau0b2, tau_star=tsb + tsb2, A_s=Ab + Ab2, n_s=nb + nb2)

    def vjp(S, t, tau0, ts, A, n, live, T, a_save, gU, *stat):
        kf, lnkf, chi, w, Wk, ells, ells_all, tabs, ktab, ells_lim = stat
        if ktab is not None and hasattr(ktab, "blocks"):
            raise NotImplementedError("This configuration is not available in this release.")
        keep = None if late is None else jnp.where(a_save < E.LATE_ACUT, 1.0, 0.0)
        s_nodes, S4 = prep_fwd(S, tau0, ts, live, T, chi)
        Ib, S4b, tb, tau0b, tsb, Ab, nb = fin_bwd(S4, t, tau0, ts, A, n, T, gU, ells, ells_all, ells_lim)
        sb, Ab2, nb2 = project_bwd_jit(s_nodes, Ib, A, n, keep, kf, lnkf, chi, w, Wk, ells, tabs, ktab)
        Sb, tau0b2, tsb2 = prep_bwd(S, tau0, ts, live, T, chi, sb, S4b)
        return Sb, dict(t_save=tb, tau0=tau0b + tau0b2, tau_star=tsb + tsb2, A_s=Ab + Ab2, n_s=nb + nb2)
    vjp.forward, vjp.backward = forward, backward
    return vjp


def make_lens_vjp(st):
    """lens_vjp(U, gL) -> U_bar: the reverse of make_lens(st) (lensed TT, EE, TE, BB from the unlensed TT, EE, TE, pp, all on
    ells_all), U and gL (B, 4, n_all)."""
    one = E.make_lens(st).one

    def bwd(U, gL, ells_all, tabs):
        def b1(x):
            u, gl = x
            _, pull = jax.vjp(lambda v: jnp.stack(one(v[0], v[1], v[2], v[3], ells_all, tabs)), u)
            return pull(gl)[0]
        return jax.lax.map(b1, (U, gL), batch_size=E.LENS_CHUNK)
    f = cached_jit(bwd, name="post_vjp.lens_bwd")
    return lambda U, gL: f(U, gL, st["ells_all"], st["lens"])


def make_post_vjp(st, PJB):
    """vjp(S, pr, g, U) -> (S_bar, bars) for the route's lensed post (module docstring)."""
    un, lv = make_unlensed_vjp(st, PJB), make_lens_vjp(st)
    n_out, stat = int(st["ell_out"]) - 1, PJB.stat

    def vjp(S, pr, g, U):
        n_all = U.shape[-1]
        pad = lambda x: jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n_all - n_out)])   # noqa: E731
        gU = pad(g[:, :4]) + lv(U, pad(g[:, 4:]))
        T = pr.get("T_cmb", jnp.full_like(pr["tau0"], 2.7255))
        a_save = pr["src"][..., 0] if E.LATE_K0 is not None else None
        return un(S, pr["t_save"], pr["tau0"], pr["tau_star"], pr["A_s"], pr["n_s"], pr["live"], T, a_save, gU, *stat)

    def forward(S, pr):
        """(U, res): the unlensed spectra from the batched projection, the transfer functions kept (un.forward)."""
        T = pr.get("T_cmb", jnp.full_like(pr["tau0"], 2.7255))
        a_save = pr["src"][..., 0] if E.LATE_K0 is not None else None
        return un.forward(S, pr["t_save"], pr["tau0"], pr["tau_star"], pr["A_s"], pr["n_s"], pr["live"], T, a_save, *stat)

    def backward(res, g, U):
        """vjp's result from forward's residuals: no primal projection."""
        n_all = U.shape[-1]
        pad = lambda x: jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, n_all - n_out)])   # noqa: E731
        gU = pad(g[:, :4]) + lv(U, pad(g[:, 4:]))
        return un.backward(res, gU)
    vjp.forward, vjp.backward = forward, backward
    return vjp
