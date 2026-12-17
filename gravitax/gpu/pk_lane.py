"""P(k) helpers for the massive-neutrino path.

delta_m    compute_pk's total-matter weighting (power_spectrum.compute_pk 'P_m'):
           delta_m = (omega_c delta_c + omega_b delta_b + omega_mnu delta_nu) / (omega_c + omega_b + omega_mnu),
           omega_mnu = the builder's omega_mnu_h2 (grho_mnu rho_nu(a = 1) / grhocrit_h2), constant in time.
"""
from __future__ import annotations

import os
import sys

import numpy as np


import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from gravitax.gpu import mnu_two_launch as M  # noqa: E402
from gravitax import kernel_spec as KS  # noqa: E402

CHANNELS = ("delta_cb", "delta_c", "delta_b", "delta_nu", "delta_m")


def grhocrit_h2():
    from gravitax.constants import c_km_s
    return 3.0 * (100.0 / c_km_s) ** 2


def with_delta_m(S, p, omega_mnu_h2):
    """S (..., N_K, NS, 4) -> (..., N_K, NS, 5), delta_m appended. p (..., N_K, 8) (p[3] = grhoc, p[4] = grhob);
    omega_mnu_h2 broadcast against p[..., 0] (scalar, or (...) per cosmology)."""
    S, p = np.asarray(S), np.asarray(p)
    gc = grhocrit_h2()
    oc, ob = p[..., 3] / gc, p[..., 4] / gc
    on = np.broadcast_to(np.asarray(omega_mnu_h2, dtype=np.float64)[..., None] if np.ndim(omega_mnu_h2) else
                         np.asarray(omega_mnu_h2, dtype=np.float64), oc.shape)
    dm = (oc[..., None] * S[..., 1] + ob[..., None] * S[..., 2] + on[..., None] * S[..., 3]) / (oc + ob + on)[..., None]
    return np.concatenate([S, dm[..., None]], axis=-1)



# ------------------------------------------------------------------------------------------------------------------
# Pre stage of the P(k) problem, in the form of gravitax/gpu/pk_d1_problem.pre_one with the massive block
# (mnu_two_launch.make_pre_cl's tables and initial states): per cosmology, traceable and differentiable. Saves tau(z) of the fixed redshifts (z descending, tau ascending; the last one is tau0 = t_end),
# so they move with the cosmology; 7-column save rows; every save live; t0 fixed per node (the rule of pk_start_times
# floored at one constant, so t0 has no tangent; the per-cosmology first table knot is returned and must not exceed it).
# Outputs fit mnu_two_launch.pre_tangents_cl and two_launch_inputs.
# ------------------------------------------------------------------------------------------------------------------
def t0_floor(cells_params):
    """One start-time floor for a set of parameter dicts: the largest first table knot (a = 1e-9; it depends on T_cmb
    and N_eff only) x (1 + 1e-6), as pk_d1_problem.T0_FLOOR."""
    from gravitax.background import compute_background
    taus = []
    for prm in cells_params:
        bg = compute_background(params=prm)
        taus.append(float(1e-9 / np.sqrt(float(bg["grhog"] + bg["grhornomass"] + bg["grho_mnu"]) / 3.0)))
    return max(taus) * (1.0 + 1e-6)


def pk_t0(k_nodes, floor):
    k = np.asarray(k_nodes, dtype=np.float64)
    return np.maximum(np.maximum(np.minimum(0.001 / k, 0.1), 1e-5), float(floor))


def make_pre_pk(base, k_nodes, t0, z_save=None, *, n_q=4, l_max_nu=20):
    """pre(th) -> dict(tab, p, y0, src, t_save, live, tau0, A_s, n_s, k_pivot, n_run, h, omega_mnu_h2, tau_tab0) for ONE
    cosmology; th = dict of the varied inputs merged over `base` (mnu > 0, num_massive_nu). k_nodes, t0 (N_K,), z_save
    (NZ, descending; default kernel_spec.PK_Z): fixed per run."""
    from gravitax.background import compute_background, conformal_time
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax import perturbations as P
    full = KS.make_flat_mnu("pk", n_q, l_max_nu, False)
    k = jnp.asarray(k_nodes, jnp.float64)
    t0 = jnp.asarray(t0, jnp.float64)
    zs = np.sort(np.asarray(KS.PK_Z if z_save is None else z_save, dtype=np.float64))[::-1].copy()
    a_save = jnp.asarray(1.0 / (1.0 + zs))
    nk = int(k.shape[0])
    gc = grhocrit_h2()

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
        t_save = jnp.atleast_1d(conformal_time(a_save, bg)).at[-1].set(bg["tau0"])
        a_s = g["sp_a"].evaluate(t_save)
        lna = jnp.log(jnp.maximum(a_s, 1e-30))
        src = jnp.stack([a_s, g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save),
                         g["sp_exptau"].evaluate(t_save), g["logrhonu_spline"].evaluate(lna),
                         g["logpnu_spline"].evaluate(lna), g["logpnu_spline"].derivative(lna)], -1)
        f64 = lambda v: jnp.asarray(v, jnp.float64)            # noqa: E731
        om = bg["grho_mnu"] * jnp.exp(g["logrhonu_spline"].evaluate(jnp.asarray(0.0))) / gc
        return dict(tab=tab, p=prow, y0=y0, src=src, t_save=t_save, live=jnp.ones(zs.size, bool), tau0=bg["tau0"],
                    A_s=f64(p["A_s"]), n_s=f64(p["n_s"]), k_pivot=f64(p.get("k_pivot", 0.05)),
                    n_run=f64(p.get("n_run", 0.0)), h=f64(p["h"]), omega_mnu_h2=f64(om), tau_tab0=jnp.exp(U[0]))
    pre.z_save = zs
    return pre


# ------------------------------------------------------------------------------------------------------------------
# Post stage: delta at the nodes and saves -> P_cb and P_m [Mpc^3] on k_out at chosen redshift rows
# (pk_d1_problem.make_post's interpolation of delta / k^2 by panels in ln k, and compute_pk's normalisation and P_m
# weights). differentiable in S and in the primordial and weight inputs.
# ------------------------------------------------------------------------------------------------------------------
def make_post_pk(k_nodes, z_save, z_rows=(0.0, 1.0), k_out=None, spec=None):
    """post(S (N_K, NS, 4), q) -> (2, n_z, n_k) = (P_cb, P_m), q = dict(A_s, n_s, k_pivot, n_run, oc, ob, om) with
    oc, ob, om = omega_c h^2, omega_b h^2, omega_mnu h^2 (the delta_m weights). post.jvp(S, dS, q, dq)."""
    from gravitax.assembly import _panel_barycentric_interp1d
    spec = KS.PK_PANELS if spec is None else spec
    k_out = np.geomspace(1e-4, 100.0, 400) if k_out is None else np.asarray(k_out, dtype=np.float64)
    zs = np.asarray(z_save, dtype=np.float64)
    rows = np.array([int(np.argmin(np.abs(zs - z))) for z in z_rows])
    if not (np.allclose(zs[rows], z_rows, atol=1e-12)):
        raise AssertionError((zs[rows], z_rows))
    lnk_out, lnk_n = jnp.log(jnp.asarray(k_out)), jnp.log(jnp.asarray(k_nodes))
    ko, kn = jnp.asarray(k_out), jnp.asarray(k_nodes)

    def core(S, q):
        Sr = S[:, rows, :]                                           # (N_K, n_z, 4)
        dm = (q["oc"] * Sr[..., 1] + q["ob"] * Sr[..., 2] + q["om"] * Sr[..., 3]) / (q["oc"] + q["ob"] + q["om"])
        out = []
        for d in (Sr[..., 0], dm):
            T = _panel_barycentric_interp1d(lnk_out, lnk_n, d / kn[:, None] ** 2, spec=spec)
            dk = T * ko[:, None] ** 2
            lr = jnp.log(ko / q["k_pivot"])
            Pr = 2.0 * jnp.pi ** 2 / ko ** 3 * q["A_s"] * jnp.exp(((q["n_s"] - 1.0) + 0.5 * q["n_run"] * lr) * lr)
            out.append((Pr[:, None] * dk ** 2).T)
        return jnp.stack(out)

    post = jax.jit(core)
    post.jvp = jax.jit(lambda S, dS, q, dq: jax.jvp(core, (S, q), (dS, dq)))
    post.k, post.z, post.rows = k_out, np.asarray(z_rows, dtype=np.float64), rows
    return post


def post_inputs(pr, gc=None):
    """The post stage's q from a pre output (or its tangent: the same keys, linear)."""
    gc = grhocrit_h2() if gc is None else gc
    return dict(A_s=pr["A_s"], n_s=pr["n_s"], k_pivot=pr["k_pivot"], n_run=pr["n_run"],
                oc=pr["p"][0, 3] / gc, ob=pr["p"][0, 4] / gc, om=pr["omega_mnu_h2"])


# ------------------------------------------------------------------------------------------------------------------
# JAX replay of the recorded meshes for the P(k) problem
# ------------------------------------------------------------------------------------------------------------------
def make_replay_pk(n_q=4, l_max_nu=20, fluid=True):
    """jit: (switching, primals, tangents (NT leading), live, t1, mesh1, mesh2) -> (S, dS (NT, NS, 4), y_f, dy_f)."""
    from gradsolve.solvers.rodas5p_step import rodas5p_stages_and_dense, rodas5p_dense_eval
    full, flu = KS.make_flat_mnu("pk", n_q, l_max_nu, False), KS.make_flat_mnu("pk", n_q, l_max_nu, fluid)   # fluid: True or 'dfa'

    def rep(lay, y0, p, tab, ts, srows, live, t1, t_rec, h_rec, nrec, sstep):
        ff = lambda t, y, pp: lay["rhs"](t, y, pp, tab)              # noqa: E731

        def body(y, th):
            yn, (yl, yr, d1, d2, d3) = rodas5p_stages_and_dense(ff, th[0], y, th[1], p)
            return yn, jnp.stack([yl, yr, d1, d2, d3])
        _, Bn = jax.lax.scan(body, y0, (t_rec, h_rec))
        a = jnp.maximum(sstep, 0)                                    # -1: a save at t0, the first step at theta 0
        hs = jnp.where(h_rec[a] > 0, h_rec[a], 1.0)
        th = (ts - t_rec[a]) / hs
        Ys = jax.vmap(lambda b, x: rodas5p_dense_eval(tuple(b), x))(Bn[a], th)
        S = jax.vmap(lay["sources"], in_axes=(0, 0, None, 0))(ts, Ys, p, srows)
        S = jnp.where(((sstep < -1) | ~live)[:, None], 0.0, S)       # dead (-2) and outside (-3) saves
        last = jnp.maximum(nrec - 1, 0)
        hl = jnp.where(h_rec[last] > 0, h_rec[last], 1.0)
        yf = rodas5p_dense_eval(tuple(Bn[last]), (t1 - t_rec[last]) / hl)
        return S, jnp.where(nrec > 0, yf, y0)

    def G(switching, y0, p, tab, ts, srows, live, tsw, m1, m2):
        t_end = ts[-1]
        t1 = tsw if switching else t_end
        S1, y1 = rep(full, y0, p, tab, ts, srows, live, t1, *m1)
        if not switching:
            return S1, y1
        y20 = KS.project_flat(t1, y1, p, tab, "pk", n_q, l_max_nu)
        S2, y2 = rep(flu, y20, p, tab, ts, srows, live, t_end, *m2)
        return jnp.where((ts <= t1)[:, None], S1, S2), y2

    def J(switching, prim, tan, live, tsw, m1, m2):
        f = lambda y0, p, tab, ts, srows: G(switching, y0, p, tab, ts, srows, live, tsw, m1, m2)   # noqa: E731
        (S, yf) = f(*prim)
        dS, dyf = jax.vmap(lambda t: jax.jvp(f, prim, t)[1])(tan)
        return S, dS, yf, dyf
    return jax.jit(J, static_argnums=(0,))
