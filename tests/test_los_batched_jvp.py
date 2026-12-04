"""Line-of-sight derivatives as extra columns of one projection (gravitax/los_batched.py): the batched step equals the derivative
of the projection + k integrals to round-off; pre_tangents.post_jvp_batched equals the derivative of the post (pre_tangents.post_jvp_lensed)."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.assembly import _simpson_integrate  # noqa: E402
from gravitax.los_batched import los_cl_chi_nodes_jvp, simpson_weights  # noqa: E402
from gravitax.los_gemm import (chi_simpson_weights, k_simpson_weights, los_cl_chi_nodes,  # noqa: E402
                               los_kernel_tables)

_LOS_ORDER = np.array([0, 2, 3, 4, 1])      # los_batched's channels (j0, lens, j1, j2, E) -> los_gemm's (j0, j1, j2, E, lens)


def _bessel(x, il):   # any smooth stand-in: the identity under test does not depend on the evaluator
    return jnp.sin(x + 0.3 * il) / (1.0 + x), jnp.cos(0.5 * x + il) / (1.0 + x)


def _case(B=2, n_t=3, n_d=4, n_kf=203, n_ode=17, n_chi=61, n_l=9, seed=0):
    gen = np.random.default_rng(seed)
    kf = jnp.asarray(np.geomspace(1e-3, 0.3, n_kf))
    chi = jnp.asarray(np.linspace(14000.0, 10.0, n_chi))
    Wk = jnp.asarray(gen.standard_normal((n_kf, n_ode)) / n_ode)
    s = jnp.asarray(gen.standard_normal((B, 5, n_ode, n_chi)))
    ds = jnp.asarray(gen.standard_normal((B, n_t, 5, n_ode, n_chi)))
    ells = jnp.asarray(np.linspace(2.0, 400.0, n_l))
    wk = k_simpson_weights(jnp.log(kf))
    Pk = jnp.asarray(2e-9 * (np.asarray(kf) / 0.05) ** -0.035)
    q = wk[None] * Pk[None] * jnp.asarray(1.0 + 0.1 * gen.standard_normal((B, 1)))
    dq = q[:, None] * jnp.asarray(gen.standard_normal((B, n_d, 1)))
    return kf, chi, chi_simpson_weights(chi), Wk, s, ds, ells, q, dq


def _reference(kf, chi, w, Wk, s, ds, ells, q, dq, chunk, **kw):
    """The derivative of los_cl_chi_nodes per cosmology and per direction (the existing route, one direction at a time)."""
    B, n_t, n_d = s.shape[0], ds.shape[1], dq.shape[1]
    I, dI = [], []
    for b in range(B):
        f = lambda s_, q_: jnp.stack(los_cl_chi_nodes(s_[_LOS_ORDER], Wk, kf, chi, w, ells, _bessel, q_, chunk, **kw))
        row = []
        for d in range(n_d):
            dsd = ds[b, d] if d < n_t else jnp.zeros_like(s[b])
            prim, tan = jax.jvp(f, (s[b], q[b]), (dsd, dq[b, d]))
            row.append(tan)
        I.append(prim)
        dI.append(jnp.stack(row))
    return jnp.stack(I), jnp.stack(dI)


def _close(a, b, tol):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    for i in range(a.shape[-2] if a.ndim >= 2 else 1):          # per spectrum: its own scale
        sa, sb = a[..., i, :], b[..., i, :]
        err = np.max(np.abs(sa - sb)) / np.max(np.abs(sb))
        assert err <= tol, (i, err)


@pytest.mark.parametrize("n_t,n_d", [(3, 4), (2, 2), (0, 3)])
def test_batched_projection_equals_jvp(n_t, n_d):
    kf, chi, w, Wk, s, ds, ells, q, dq = _case(n_t=n_t, n_d=n_d)
    chunk = 50                                   # 203 fine k: 5 chunks, the last one padded
    I0, dI0 = _reference(kf, chi, w, Wk, s, ds, ells, q, dq, chunk)
    I1, dI1 = los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, chunk)
    _close(I1, I0, 1e-12)
    _close(dI1, dI0, 1e-12)


def test_batched_projection_dense_kernel_tables():
    kf, chi, w, Wk, s, ds, ells, q, dq = _case()
    chunk = 50
    kt = los_kernel_tables(kf, chi, w, ells, _bessel, chunk, None)
    I0, dI0 = _reference(kf, chi, w, Wk, s, ds, ells, q, dq, chunk, kernel_tables=kt)
    I1, dI1 = jax.jit(lambda s_, ds_: los_cl_chi_nodes_jvp(s_, ds_, Wk, kf, chi, w, ells, _bessel, q, dq, chunk,
                                                          kernel_tables=kt))(s, ds)
    _close(I1, I0, 1e-12)
    _close(dI1, dI0, 1e-12)


def test_batched_projection_float32():
    """The float32 projection ('highest'): the batched columns equal the per-direction derivative at the float32 level."""
    kf, chi, w, Wk, s, ds, ells, q, dq = _case()
    chunk = 50
    kw = dict(proj_dtype=jnp.float32, proj_precision="highest")
    I0, dI0 = _reference(kf, chi, w, Wk, s, ds, ells, q, dq, chunk, **kw)
    I1, dI1 = los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, chunk, **kw)
    _close(I1, I0, 3e-6)
    _close(dI1, dI0, 3e-6)


def test_bf16x3_accepted_and_float64_refuses_it():
    kf, chi, w, Wk, s, ds, ells, q, dq = _case(B=1, n_t=1, n_d=1, n_kf=60, n_chi=30)
    I64, _ = los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, 30)
    I, dI = los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, 30, proj_dtype=jnp.float32,
                                 proj_precision="bf16x3")
    _close(I, I64, 2e-2)                          # bfloat16 x3 on three products
    with pytest.raises(ValueError):
        los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, 30, proj_precision="bf16x3")
    with pytest.raises(ValueError):               # one column (B = 1, no tangent source): a matrix-vector product
        los_cl_chi_nodes_jvp(s, ds[:, :0], Wk, kf, chi, w, ells, _bessel, q, dq, 30, proj_dtype=jnp.float32,
                             proj_precision="bf16x3")


def test_compare_jvp_gate():
    """The equality check used by the derivative driver: passes equal arrays, fails a 1e-8 relative change of
    an entry above the floor, ignores a large relative change below the floor (a zero crossing)."""
    from gravitax.los_batched import compare_jvp
    gen = np.random.default_rng(5)
    U0, Ud0 = gen.standard_normal((2, 4, 30)) + 5.0, gen.standard_normal((3, 2, 4, 30))
    assert compare_jvp(U0, Ud0, U0, Ud0)["ok"]
    bad = Ud0.copy()
    bad[1, 0, 2, 7] *= 1.0 + 1e-8
    r = compare_jvp(U0, bad, U0, Ud0)
    assert not r["ok"] and r["worst_entry"] == [1, 0, 2, 7] and abs(r["max_rel_derivative"] - 1e-8) < 1e-10, r
    tiny = Ud0.copy()
    i = (0, 1, 3)
    tiny[i + (0,)] = 1e-9 * np.max(np.abs(Ud0[i]))                      # far below the floor: relative change is irrelevant
    ref = tiny.copy()
    ref[i + (0,)] *= 2.0
    assert compare_jvp(U0, tiny, U0, ref)["ok"]


@pytest.mark.parametrize("n", [11, 12])
def test_simpson_weights_reproduce_simpson(n):
    gen = np.random.default_rng(n)
    x = jnp.asarray(np.sort(gen.uniform(0, 3, n)))
    y = jnp.asarray(gen.standard_normal((4, n)))
    np.testing.assert_allclose(np.asarray(y @ simpson_weights(x)), np.asarray(_simpson_integrate(y, x, axis=1)),
                               rtol=1e-13, atol=1e-14)


# ---------------------------------------------------------------------------------------------------------------------
# The e2e wiring: pre_tangents.post_jvp_batched against post_jvp_lensed (jax.jvp through the post as run), tiny grids.
# The sources are random: the identity under test is the linear algebra of the batched projection and the bookkeeping of
# the stages (lensing cut at chi_star, the Limber tail, the interpolation to every l, the high-k Weyl rows and the
# nonlinear factor, the latter with an analytic stand-in). The Weyl and nonlinear cases run in a subprocess.
# ---------------------------------------------------------------------------------------------------------------------
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

N_CHI, N_KF, B, N_T, N_DIR = 50, 90, 2, 3, 5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_e2e(mode="linear"):
    """(post_jvp_batched object, inputs, the reference U and Ud from post_jvp_lensed one direction at a time).
    modes: 'linear', 'weyl' and 'nonlin'."""
    import gravitax.gpu.e2e_kernel as E
    from gravitax.gpu import pre_tangents as PT
    from gravitax.los_gemm import chi_save_times, k_interp_matrix
    from gravitax.los_integration import _tabulate_jl
    assert (mode == "weyl") == (E.PP_WEYL and not E.PP_NONLIN) and (mode == "nonlin") == bool(E.PP_NONLIN), (mode, E.PP_WEYL)
    n_t, n_dir = (N_DIR, N_DIR) if mode == "nonlin" else (N_T, N_DIR)   # the nonlinear factor depends on A_s, n_s too
    if mode == "nonlin":    # an analytic stand-in: smooth, depends on every parameter
        def _oracle(k, z, P_lin, prm):
            f = 1.0 + 2.0 * (k * prm["h"]) ** 1.2 * jnp.exp(-0.5 * z)[:, None] * (prm["omega_c_h2"] / 0.12) * (prm["logT_AGN"] / 7.8) \
                * (prm["omega_b_h2"] / 0.0224) * (prm["n_s"] / 0.96) * (prm["T_cmb"] / 2.7255)
            return P_lin * f
        E._NLM.load_model = lambda mode_, environ=None, z_batch=None: _oracle
    E.LENSED, E.PP_LIMBER = True, True
    gen = np.random.default_rng(7)
    kf = jnp.asarray(np.geomspace(1e-3, 0.25, N_KF))
    chi = jnp.asarray(np.linspace(3000.0, 10.0, N_CHI))
    ells = jnp.asarray([2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 120.0, 160.0])
    x0, inv_dx, n_x, jl, jl1, djl, djl1, dx = _tabulate_jl(np.asarray(ells), float(kf[-1]) * float(chi[0]) + 2.0,
                                                                   E.BESSEL_DX)
    st = dict(kf=kf, lnkf=jnp.log(kf), chi=chi, w=chi_simpson_weights(chi),
              Wk=k_interp_matrix(jnp.log(kf), jnp.log(E.K_NODES), E.K_INTERP), ells=ells,
              ells_all=jnp.arange(2.0, 161.0), tabs=tuple(jnp.asarray(a) for a in (jl, jl1, djl, djl1)),
              x0=float(x0), inv_dx=float(inv_dx), n_x=int(n_x), ktab=None, ell_out=151)
    PJ, PJB = PT.post_jvp_lensed(st), PT.post_jvp_batched(st, k_chunk=40)
    tau0 = jnp.asarray([3100.0, 2995.0])                     # the second has a dead point (tau0 - chi_max < tau_min)
    ts = jnp.asarray([280.0, 270.0])
    t_save, live = jax.vmap(lambda t0: chi_save_times(t0, chi))(tau0)
    nrm = lambda *shape: jnp.asarray(gen.standard_normal(shape))
    n_rows = E.N_K + (E.N_NL if mode == "nonlin" else E.N_W if mode == "weyl" else 0)
    pr = dict(S=nrm(B, n_rows, N_CHI, 5), t=t_save, tau0=tau0, ts=ts, A=jnp.asarray([2.1e-9, 2.3e-9]),
              n=jnp.asarray([0.96, 0.97]), live=live, T=jnp.full((B,), 2.7255))
    zeros_after = lambda x: x.at[n_t:].set(0.0)              # directions >= n_t: no source / tau0 / tau_star tangent
    tg = dict(Sd=nrm(n_t, B, n_rows, N_CHI, 5), td=1e-2 * nrm(N_DIR, B, N_CHI), tau0d=zeros_after(nrm(N_DIR, B)),
              tsd=zeros_after(nrm(N_DIR, B)), Ad=pr["A"][None] * nrm(N_DIR, B), nd=nrm(N_DIR, B))
    extra, extra_d = (), ()
    if mode == "nonlin":
        a = jnp.asarray(np.geomspace(0.02, 1.0, N_CHI))[None] * jnp.asarray([[1.0], [1.01]])
        nl = dict(a=a, gm=jnp.asarray([2.2e-7, 2.3e-7]), h=jnp.asarray([0.67, 0.70]), wb=jnp.asarray([0.0224, 0.0230]),
                  wc=jnp.asarray([0.120, 0.125]), logT=jnp.asarray([7.8, 7.7]), neff=jnp.asarray([3.044, 3.044]))
        nld = {k: 1e-3 * nrm(N_DIR, *v.shape) * jnp.abs(v)[None] for k, v in nl.items()}
        extra, extra_d = (nl,), (nld,)
    stat = PJB.stat
    ref = []
    for d in range(N_DIR):
        Sd = tg["Sd"][d] if d < n_t else jnp.zeros_like(pr["S"])
        nlx = () if mode != "nonlin" else (extra[0], {k: v[d] for k, v in extra_d[0].items()})
        ref.append(PJ.unlensed_jvp(pr["S"], Sd, pr["t"], tg["td"][d], pr["tau0"], tg["tau0d"][d], pr["ts"], tg["tsd"][d],
                                   pr["A"], tg["Ad"][d], pr["n"], tg["nd"][d], pr["live"], pr["T"], *nlx, *stat))
    return dict(PJB=PJB, st=st, pr=pr, tg=tg, stat=stat, extra=extra, extra_d=extra_d, n_t=n_t, U=ref[0][0],
                Ud=jnp.stack([r[1] for r in ref]))


def _batched(e, n_t, n_dir, PJB=None):
    pr, tg = e["pr"], e["tg"]
    nlx = (e["extra"][0], {k: v[:n_dir] for k, v in e["extra_d"][0].items()}) if e["extra"] else ()
    return (PJB or e["PJB"]).unlensed_jvp(pr["S"], tg["Sd"][:n_t], pr["t"], tg["td"][:n_dir], pr["tau0"], tg["tau0d"][:n_dir], pr["ts"],
                                 tg["tsd"][:n_dir], pr["A"], tg["Ad"][:n_dir], pr["n"], tg["nd"][:n_dir], pr["live"], pr["T"],
                                 *nlx, *e["stat"])


def _errors(e, n_t, n_dir, PJB=None):
    """Per spectrum: max |batched - reference| / max |reference|, for the value and the derivatives."""
    U, Ud = _batched(e, n_t, n_dir, PJB)
    assert U.shape == (B, 4, 159) and Ud.shape == (n_dir, B, 4, 159)
    ref_U, ref_Ud = np.asarray(e["U"]), np.asarray(e["Ud"])[:n_dir]
    out = dict(finite=bool(np.all(np.isfinite(np.asarray(Ud)))), value=[], deriv=[], deriv_scale=[])
    for i in range(4):
        out["value"].append(float(np.max(np.abs(np.asarray(U)[:, i] - ref_U[:, i])) / np.max(np.abs(ref_U[:, i]))))
        sd = float(np.max(np.abs(ref_Ud[:, :, i])))
        out["deriv"].append(float(np.max(np.abs(np.asarray(Ud)[:, :, i] - ref_Ud[:, :, i])) / sd))
        out["deriv_scale"].append(sd)
    return out


def _subprocess_report(mode):
    from gravitax.gpu import pre_tangents as PT
    e = _build_e2e(mode)
    r = _errors(e, e["n_t"], N_DIR)
    r["lbatch"] = _errors(e, e["n_t"], N_DIR, PT.post_jvp_batched(e["st"], k_chunk=40, limber_lbatch=3))   # 8 knots: 3 chunks
    print("REPORT" + json.dumps(r))


@pytest.fixture(scope="module")
def e2e():
    import gravitax.gpu.e2e_kernel as E
    saved = (E.LENSED, E.PP_LIMBER)
    try:
        yield _build_e2e("linear")
    finally:
        E.LENSED, E.PP_LIMBER = saved


@pytest.mark.parametrize("n_t,n_dir", [(3, 5), (3, 3)])
def test_post_jvp_batched_equals_jvp(e2e, n_t, n_dir):
    r = _errors(e2e, n_t, n_dir)
    assert r["finite"] and all(s > 0 for s in r["deriv_scale"])
    assert max(r["value"]) <= 1e-12 and max(r["deriv"]) <= 1e-12, r


def test_post_jvp_batched_limber_in_chunks_and_memory_record(e2e):
    """limber_lbatch (the Limber tail's multipoles in chunks, the last one padded) leaves the result unchanged to round-off."""
    from gravitax.gpu import pre_tangents as PT
    PJB2 = PT.post_jvp_batched(e2e["st"], k_chunk=40, limber_lbatch=3)     # 8 knots: chunks of 3, 3, 2 + 1 pad
    PJB2.unlensed_jvp.memory = {}
    r = _errors(e2e, 3, 5, PJB2)
    assert r["finite"] and max(r["value"]) <= 1e-12 and max(r["deriv"]) <= 1e-12, r
    mem = PJB2.unlensed_jvp.memory
    assert set(mem) == {"prep", "project", "fin"}
    assert all(m["temp_bytes"] > 0 and m["argument_bytes"] > 0 and (m["B"], m["n_t"], m["n_dir"]) == (B, 3, 5) for m in mem.values())


def test_kernel_groups_are_refused_not_scanned(e2e):
    """KernelGroups input in the projection step and in post_jvp_batched."""
    from gravitax.los_gemm import KernelGroups, los_kernel_groups, los_kernel_tables
    kf, chi, w, Wk, s, ds, ells, q, dq = _case()
    kg = los_kernel_groups(los_kernel_tables(kf, chi, w, ells, _bessel, 50, None), n_groups=2, eps=0.0)
    assert isinstance(kg, KernelGroups) and hasattr(kg, "shape")
    with pytest.raises(NotImplementedError):
        los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, 50, kernel_tables=kg)
    stat = list(e2e["stat"])
    stat[8] = kg
    e = dict(e2e, stat=tuple(stat))
    with pytest.raises(NotImplementedError):
        _batched(e, 3, 5)


def test_post_jvp_batched_stage_times_and_refusals(e2e):
    f = e2e["PJB"].unlensed_jvp
    f.times = {}
    try:
        _batched(e2e, 3, 5)
    finally:
        tm, f.times = f.times, None
    assert set(tm) == {"los_prep", "los_project", "los_fin"} and all(v >= 0 for v in tm.values())
    with pytest.raises(ValueError):          # more source directions than directions
        _batched(e2e, 3, 2)


def _run_mode(mode, extra_env):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_PP_WEYL", "E2E_PP_NONLIN"))}
    env.update(JAX_PLATFORMS="cpu", **extra_env)
    code = f"from tests.test_los_batched_jvp import _subprocess_report; _subprocess_report({mode!r})"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.split("REPORT")[-1])


def test_post_jvp_batched_high_k_weyl_rows():
    """The Limber C_L^pp above k = 0.5 from the Weyl rows."""
    r = _run_mode("weyl", {"E2E_PP_WEYL": "pk", "E2E_LENSED": "1", "E2E_PP_LIMBER": "1"})
    assert r["finite"] and all(s > 0 for s in r["deriv_scale"])
    assert max(r["value"]) <= 1e-12 and max(r["deriv"]) <= 1e-12, r
    assert max(r["lbatch"]["value"]) <= 1e-12 and max(r["lbatch"]["deriv"]) <= 1e-12, r["lbatch"]


def test_post_jvp_batched_nonlinear_lensing():
    """The nonlinear factor on the Weyl source, with an analytic stand-in."""
    r = _run_mode("nonlin", {"E2E_PP_WEYL": "pk", "E2E_PP_NONLIN": "hmcode2020", "E2E_PP_NONLIN_ZMAX": "30",
                           "E2E_LENSED": "1", "E2E_PP_LIMBER": "1"})
    assert r["finite"] and all(s > 0 for s in r["deriv_scale"])
    assert max(r["value"]) <= 1e-12 and max(r["deriv"]) <= 1e-12, r
    assert max(r["lbatch"]["value"]) <= 1e-12 and max(r["lbatch"]["deriv"]) <= 1e-12, r["lbatch"]
