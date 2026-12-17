"""P(k) problem for gradsolve's kernel: the pre stage, its derivatives, and the P(k) post with its derivative.
jnp only, traceable in theta.

Problem (gravitax/kernel_spec.py, section "P(k) VARIANT"): rhs_flat_pk (NVAR_PK = 79: the C_ell bare hierarchy with the
massless-neutrino tower at lmax 50), sources_flat_pk (N_SRC = 3: delta_cb, delta_c, delta_b; SRC_ROW = 4, the C_ell
srctab layout, unused by the function), norm PK_NORM_IDX = (0, 1, 2, 3), psi guard OFF, tolerances pk_tolerances(k)
(the C_ell per-k rule with rtol/atol x a factor above k = 0.01; env
PK_TOL_FACTOR overrides it here), max steps PK_MAX_STEPS. The 106 k nodes (pk_k_nodes) and the
73 redshifts (PK_Z) are theta-independent; so is t0 (one floor for every cosmology, below).

    th = E.theta_arrays(rows)                            # dict of (B,) arrays, E = gravitax.gpu.e2e_kernel
    pr = pre(th)
        y0 (B, 106, 79)   p (B, 106, 7)   tab (B, TAB_LEN)   t0 (B, 106)
        t_save (B, 73) ascending in tau (z descending), t_save[:, -1] = tau0 = t1   src (B, 73, 4) = (a, opacity,
        visibility, exp(-kappa)) at the saves   tau0 (B,)   A_s, n_s, k_pivot, n_run, h (B,)
    pr, kt = kernel_tangents(th)                     # derivative of pre along DIRS = (omega_b_h2, omega_c_h2, h, tau_reion)
        kt: y0_dot (NT, B, 106, 79)   p_dot (NT, B, 106, 7)   tab_dot (NT, B, TAB_LEN)   src_dot (NT, B, 73, 4)
            t_save_dot (NT, B, 73)   tau0_dot (NT, B)   prd: dict A_s, n_s, k_pivot, n_run, h -> (NT, B)
        (direction-major, cosmology and mode NOT flattened: reshape to (NT, B*106, ...) for the kernel's trajectory order,
        as e2e_kernel.make_kernel). t0_dot is exactly zero (asserted). src_dot is the TOTAL derivative at the moving saves,
        as in the C_ell route.
    S (B, 106, 73, 3) as the kernel saves it (sources_flat_pk at t_save)
    P = post(S, pr)                                  # (B, 7, 400): rows post.z = (0, 0.5, 1, 1.5, 2, 3, 3.6),
                                                     # columns post.k = geomspace(1e-4, 100, 400) [1/Mpc], P in Mpc^3
    P, dP = post_jvp(S, dS, pr, prd_one)             # ONE direction: dS (B, 106, 73, 3), prd_one = {k: kt["prd"][k][d]}
    rel = bin_score(dP_test, dP_ref)               # (B, 7, 24): per z row and log-k bin (4 per decade, 1e-4..100),
                                                     # max |dP_test - dP_ref| / max |dP_ref| in the bin
make_post(k_out, z_rows) builds the same post on any k grid / z subset of the saves (e.g. a narrower P(k) domain).

Start time: t0 = max(max(min(0.001/k, 0.1), 1e-5), T0_FLOOR), the C_ell rule floored at the tables' first knot.
That knot is tau = a_min / sqrt(grho_rad / 3) with a_min = 1e-9 (perturbations.tabulate_perturbation_inputs); grho_rad
depends on T_cmb and N_eff only (fixed here), so the floor is one constant; pre() records the per-cosmology first knot
and check() asserts it never exceeds the floor.
"""
import os, sys, time
import numpy as np
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from gravitax.gpu import e2e_kernel as E  # noqa: E402
from gravitax import kernel_spec as KS  # noqa: E402
from gravitax import perturbations as P  # noqa: E402
from gravitax.assembly import _panel_barycentric_interp1d  # noqa: E402
from gravitax.background import compute_background, conformal_time  # noqa: E402
from gravitax.thermodynamics import compute_thermodynamics  # noqa: E402

DIRS = ("omega_b_h2", "omega_c_h2", "h", "tau_reion")
NT = len(DIRS)
# build constants for the kernel
rhs_flat_pk, sources_flat_pk = KS.rhs_flat_pk, KS.sources_flat_pk
NVAR_PK, N_SRC, SRC_ROW, PK_NORM_IDX, PK_MAX_STEPS = KS.NVAR_PK, KS.PK_NSRC, 4, KS.PK_NORM_IDX, KS.PK_MAX_STEPS
K_NODES_NP = KS.pk_k_nodes()
N_K = K_NODES_NP.size                                    # 106
K_NODES = jnp.asarray(K_NODES_NP)
RTOL, ATOL = KS.pk_tolerances(K_NODES_NP, float(os.environ["PK_TOL_FACTOR"]) if os.environ.get("PK_TOL_FACTOR") else None)
Z_SAVE = np.sort(np.asarray(KS.PK_Z))[::-1].copy()       # 73, descending z = ascending tau
NSAVE = Z_SAVE.size
Z_POST = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 3.6)
K_OUT = np.geomspace(1e-4, 100.0, 400)

_bg0 = compute_background(dict(E.BASE))
TAU_TAB0_FID = float(1e-9 / np.sqrt(float(_bg0["grhog"] + _bg0["grhornomass"] + _bg0["grho_mnu"]) / 3.0))
T0_FLOOR = TAU_TAB0_FID * (1.0 + 1e-6)
T0_NP = np.maximum(np.maximum(np.minimum(0.001 / K_NODES_NP, 0.1), 1e-5), T0_FLOOR)
T0 = jnp.asarray(T0_NP)


def pre_one(th):
    """One cosmology (th: dict of scalars over E.SAMPLED). Same parameters, thermodynamics and tables as e2e_kernel.pre_one."""
    p = dict(E.BASE); p.update(th)
    bg = compute_background(params=p)
    thermo = compute_thermodynamics(bg=bg, params=p)
    g = P.tabulate_perturbation_inputs(bg, thermo, uniform_interp=True, n_uniform=KS.N_UNIFORM)
    sp = [g["sp_a"]._u, g["sp_opacity"]._u, g["sp_cs2"]._u]
    U = sp[0]._x; n = U.shape[0]
    tab = jnp.concatenate([jnp.stack([U[0], (U[-1] - U[0]) / (n - 1)])] + [x for s in sp for x in (s._y, s._S)])
    bgv = g["bg_vec"]
    prow = jnp.concatenate([K_NODES[:, None], jnp.broadcast_to(bgv[:6], (N_K, 6))], axis=1)
    y0 = KS._ics_batch_pk(K_NODES, T0, bg["grhornomass"], bg["grhob"], bg["grhoc"], g["grho_rad"],
                          bgv[6], bgv[5], bgv[7], bgv[8])
    t_save = conformal_time(jnp.asarray(1.0 / (1.0 + Z_SAVE)), bg)
    t_save = t_save.at[-1].set(bg["tau0"])
    src = jnp.stack([g["sp_a"].evaluate(t_save), g["sp_opacity"].evaluate(t_save), g["sp_vis"].evaluate(t_save),
                     g["sp_exptau"].evaluate(t_save)], -1)
    f64 = lambda v: jnp.asarray(v, dtype=jnp.float64)   # noqa: E731
    return dict(tab=tab, p=prow, y0=y0, t0=T0, t_save=t_save, src=src, tau0=bg["tau0"], A_s=f64(p["A_s"]),
                n_s=f64(p["n_s"]), k_pivot=f64(p.get("k_pivot", 0.05)), n_run=f64(p.get("n_run", 0.0)), h=f64(p["h"]),
                tau_tab0=jnp.exp(U[0]))


_pre = jax.jit(jax.vmap(pre_one))


def pre(th):
    return _pre(th)


def _flush(t):
    return jax.tree_util.tree_map(lambda v: jnp.where(jnp.abs(v) < 1e-200, jnp.zeros_like(v), v), t)


def _tangents_one(th):
    x = jnp.stack([th[d] for d in DIRS])

    def f(xx):
        t = dict(th); t.update(zip(DIRS, [xx[i] for i in range(NT)]))
        return pre_one(t)
    primal, tan = jax.vmap(lambda e: jax.jvp(f, (x,), (e,)), out_axes=(None, 0))(jnp.eye(NT))
    return primal, _flush(tan)


_tangents = jax.jit(jax.vmap(_tangents_one))
PRD_KEYS = ("A_s", "n_s", "k_pivot", "n_run", "h")


def kernel_tangents(th):
    pr, tan = _tangents(th)
    mv = lambda v: jnp.moveaxis(v, 1, 0)                 # noqa: E731  (B, NT, ...) -> (NT, B, ...)
    if not (float(jnp.max(jnp.abs(tan["t0"]))) == 0.0):
        raise AssertionError("t0 must be theta-independent")
    kt = dict(y0_dot=mv(tan["y0"]), p_dot=mv(tan["p"]), tab_dot=mv(tan["tab"]), src_dot=mv(tan["src"]),
              t_save_dot=mv(tan["t_save"]), tau0_dot=mv(tan["tau0"]), prd={k: mv(tan[k]) for k in PRD_KEYS})
    return pr, kt


# ------------------------------------------------------------------------------------------------------------------
# post: delta_cb at the nodes and saves -> P(k, z) on K_OUT at Z_POST
# ------------------------------------------------------------------------------------------------------------------
def make_post(k_out=K_OUT, z_rows=Z_POST):
    k_out = np.asarray(k_out, dtype=np.float64)
    rows = np.array([int(np.argmin(np.abs(Z_SAVE - z))) for z in z_rows])
    if not (np.allclose(Z_SAVE[rows], z_rows, atol=1e-12)):
        raise AssertionError((Z_SAVE[rows], z_rows))
    lnk_out, lnk_n = jnp.log(jnp.asarray(k_out)), jnp.log(K_NODES)
    ko, kn = jnp.asarray(k_out), K_NODES

    def core(S, A_s, n_s, k_pivot, n_run):              # one cosmology: S (N_K, NSAVE, 3) -> (n_z, n_k)
        d = S[:, rows, 0] / kn[:, None] ** 2
        T = _panel_barycentric_interp1d(lnk_out, lnk_n, d, spec=KS.PK_PANELS)
        dk = T * ko[:, None] ** 2
        k_ratio = ko / k_pivot
        lr = jnp.log(k_ratio)
        Pr = 2.0 * jnp.pi ** 2 / ko ** 3 * A_s * jnp.exp(((n_s - 1.0) + 0.5 * n_run * lr) * lr)
        return (Pr[:, None] * dk ** 2).T

    f = jax.jit(jax.vmap(core))

    def post(S, pr):
        amp, tilt, piv, run = (pr[name] for name in ("A_s", "n_s", "k_pivot", "n_run"))
        return f(S, amp, tilt, piv, run)

    def one_jvp(S, dS, A, dA, n, dn, kp, dkp, nr, dnr):
        return jax.jvp(core, (S, A, n, kp, nr), (dS, dA, dn, dkp, dnr))
    fj = jax.jit(jax.vmap(one_jvp))

    def post_jvp(S, dS, pr, prd):
        return fj(S, dS, pr["A_s"], prd["A_s"], pr["n_s"], prd["n_s"], pr["k_pivot"], prd["k_pivot"],
                  pr["n_run"], prd["n_run"])
    post.k = post_jvp.k = k_out
    post.z = post_jvp.z = np.asarray(z_rows, dtype=np.float64)
    post.rows = post_jvp.rows = rows
    post.core = core
    return post, post_jvp


post, post_jvp = make_post()
BIN_EDGES = np.logspace(-4, 2, 25)                     # 4 log-k bins per decade, 1e-4 .. 100 -> 24 bins


def bin_score(dP_test, dP_ref, k=K_OUT, edges=BIN_EDGES):
    """(..., n_z, n_k) -> (..., n_z, 24): per log-k bin, max |dP_test - dP_ref| / max |dP_ref|."""
    dP_test, dP_ref = np.asarray(dP_test), np.asarray(dP_ref)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (k >= lo * (1 - 1e-12)) & (k <= hi * (1 + 1e-12))
        num = np.max(np.abs(dP_test[..., m] - dP_ref[..., m]), axis=-1)
        den = np.max(np.abs(dP_ref[..., m]), axis=-1)
        out.append(num / np.where(den > 0, den, 1.0))
    return np.stack(out, -1)


# ------------------------------------------------------------------------------------------------------------------
# Reference solve on pre's arrays (kernel_spec.reference_pk_sources's per-mode ODE solve, batched over cosmologies)
# ------------------------------------------------------------------------------------------------------------------
def standin_sources(pr, rtol=None, atol=None, max_steps=KS.PK_MAX_STEPS):
    """S (B, N_K, NSAVE, 3) from the reference solve on pre's arrays (per mode, CPU reference). rtol / atol: scalars
    overriding pk_tolerances (the finite-difference reference needs a solve far tighter than its step)."""
    B = pr["tab"].shape[0]
    rt = RTOL if rtol is None else np.full(N_K, float(rtol))
    at = ATOL if atol is None else np.full(N_K, float(atol))
    arrays = dict(k=K_NODES_NP, rtol=rt, atol=at, tab=np.asarray(pr["tab"]), y0=np.asarray(pr["y0"]),
                  t0=np.asarray(pr["t0"]), p=np.asarray(pr["p"]), tau_save=np.asarray(pr["t_save"]),
                  src_tab=np.asarray(pr["src"]))
    return np.stack([KS.reference_pk_sources(arrays, c, max_steps=max_steps)[0] for c in range(B)])


def _th_rows(rows):
    return E.theta_arrays(rows)


def check(B=2):
    rows = E.reference_set_rows()[:B]
    th = _th_rows(rows)
    t = time.time(); pr = pre(th); jax.block_until_ready(pr); print(f"pre B={B}: {time.time() - t:.1f} s (incl. compile)")
    if not (float(jnp.max(pr["tau_tab0"])) <= T0_FLOOR):
        raise AssertionError((np.asarray(pr["tau_tab0"]), T0_FLOOR))
    print("first table knot per cosmology", np.asarray(pr["tau_tab0"]), "floor", T0_FLOOR)
    # 1. pre against kernel_spec.build_pk_inputs (same theta)
    thetas = [{k: float(v[c]) for k, v in th.items()} for c in range(B)]
    ref, _ = KS.build_pk_inputs(thetas, z=KS.PK_Z)
    for key, rk in (("tab", "tab"), ("p", "p"), ("y0", "y0"), ("t0", "t0"), ("t_save", "tau_save"), ("src", "src_tab")):
        a, b = np.asarray(pr[key]), np.asarray(ref[rk])
        print(f"  pre vs build_pk_inputs {key:7s} max |rel| {np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)):.2e}")
    # 2. derivatives vs central differences of pre
    t = time.time(); pr2, kt = kernel_tangents(th); jax.block_until_ready(kt); print(f"kernel_tangents: {time.time() - t:.1f} s")
    for d, name in enumerate(DIRS):
        h = 1e-4 * float(np.abs(th[name][0])) if name != "tau_reion" else 1e-4
        thp = dict(th); thp[name] = th[name] + h
        thm = dict(th); thm[name] = th[name] - h
        pp, pm = pre(thp), pre(thm)
        for key, kd in (("y0", "y0_dot"), ("p", "p_dot"), ("tab", "tab_dot"), ("src", "src_dot"), ("t_save", "t_save_dot")):
            fd = (np.asarray(pp[key]) - np.asarray(pm[key])) / (2 * h)
            ad = np.asarray(kt[kd][d])
            den = np.max(np.abs(fd)) if np.max(np.abs(fd)) > 0 else 1.0
            print(f"  d/d{name:10s} {key:6s} max |AD - FD| / max|FD| = {np.max(np.abs(ad - fd)) / den:.2e}")
    # 3. post on reference-solve sources vs kernel_spec.pk_from_sources
    t = time.time(); S = standin_sources(pr); print(f"reference-solve sources: {time.time() - t:.1f} s")
    Pp = np.asarray(post(jnp.asarray(S), pr))
    for c in range(B):
        arrays = dict(k=K_NODES_NP, A_s=np.asarray(pr["A_s"]), n_s=np.asarray(pr["n_s"]), k_pivot=np.asarray(pr["k_pivot"]),
                      n_run=np.asarray(pr["n_run"]))
        Pk = KS.pk_from_sources(S[c][:, post.rows, 0], arrays, c, K_OUT)
        print(f"  post vs kernel_spec.pk_from_sources, cosmology {c}: max |rel| {np.max(np.abs(Pp[c] / Pk - 1)):.2e}")
    # 4. post_jvp identities: along dS = S (theta fixed) dP = 2 P; along A_s alone dP = P / A_s
    zero = {k: jnp.zeros_like(pr[k]) for k in PRD_KEYS}
    P1, dP1 = post_jvp(jnp.asarray(S), jnp.asarray(S), pr, zero)
    one = dict(zero); one["A_s"] = jnp.ones_like(pr["A_s"])
    P2, dP2 = post_jvp(jnp.asarray(S), jnp.zeros_like(jnp.asarray(S)), pr, one)
    print(f"  post_jvp: dS = S -> max |dP / 2P - 1| = {np.max(np.abs(np.asarray(dP1) / (2 * np.asarray(P1)) - 1)):.2e}; "
          f"dA_s = 1 -> max |dP A_s / P - 1| = {np.max(np.abs(np.asarray(dP2) * np.asarray(pr['A_s'])[:, None, None] / np.asarray(P2) - 1)):.2e}")
    print("  bin score (P, P) shape", bin_score(P1, P1).shape)


def fdref(out, i=0, rel=(1e-3, 3e-4), dirs=DIRS, rtol=None, atol=None):
    """Central differences dP/dtheta for one sample row at two relative step sizes.
    rtol/atol: the tolerance of these solves (None = pk_tolerances; the derivative-check reference uses rtol 1e-9, atol 1e-15,
    well below the finite-difference step)."""
    rows = E.reference_set_rows()[i:i + 1]
    th = _th_rows(rows)
    ms = KS.PK_MAX_STEPS if rtol is None else 1_000_000
    pr0 = pre(th)
    S0 = standin_sources(pr0, rtol, atol, ms); P0 = np.asarray(post(jnp.asarray(S0), pr0))[0]
    dP = np.zeros((len(dirs), len(rel)) + P0.shape); steps = np.zeros((len(dirs), len(rel)))
    for d, name in enumerate(dirs):
        for j, r in enumerate(rel):
            h = r * float(np.abs(th[name][0]))
            out_pm = []
            for s in (+1, -1):
                t = dict(th); t[name] = th[name] + s * h
                prs = pre(t)
                out_pm.append(np.asarray(post(jnp.asarray(standin_sources(prs, rtol, atol, ms)), prs))[0])
            dP[d, j] = (out_pm[0] - out_pm[1]) / (2 * h); steps[d, j] = h
            print(f"{name} step {h:.3e} done", flush=True)
    tag = ("" if tuple(dirs) == DIRS else "_" + "_".join(dirs)) + ("" if rtol is None else f"_rt{rtol:g}")
    np.savez(f"{out}/pk_fdref_row{i:04d}{tag}.npz", P=P0, dP=dP, steps=steps, rel=np.asarray(rel), k=K_OUT,
             z=np.asarray(Z_POST), dirs=np.asarray(dirs), theta=np.asarray([float(th[n][0]) for n in E.SAMPLED]),
             sampled=np.asarray(E.SAMPLED), rtol=np.asarray(-1.0 if rtol is None else rtol),
             tol_note=np.asarray("reference solve: Kvaerno5, norm y[0:4]; rtol/atol as stored (-1 = pk_tolerances)"))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif sys.argv[1] == "fdref":
        a = sys.argv
        rt = float(a[5]) if len(a) > 5 else None
        fdref(a[2], int(a[3]) if len(a) > 3 else 0, dirs=(a[4],) if len(a) > 4 and a[4] != "all" else DIRS,
              rtol=rt, atol=None if rt is None else rt * 1e-6)
    else:
        raise SystemExit(__doc__)
