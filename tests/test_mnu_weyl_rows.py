"""High-k Weyl rows on the massive C_l lane (opt-in E2E_PP_WEYL=pk; gravitax/gpu/mnu_e2e.py: weyl_rows_mnu, make_weyl_mnu and
MassiveSpectra's use of them).

Run with pytest (CPU; JAX on the CPU, gradsolve's CPU builds). The stand-in tests; the primal kernel tests share one
subprocess; the tangent kernel test has its own subprocess: -k tangent_kernel runs it alone, -k "not kernel" runs the stand-in tests only.

(a) default path: with E2E_PP_WEYL off, MassiveSpectra makes no Weyl runner, kernel() returns its lanes only and post() hands the
    C_l kernel's own S object to the post (stand-in e2e_kernel and drivers: no build, no kernel).
(e) the same stand-ins with E2E_PP_WEYL on: the runner gets e2e_kernel's nodes and tolerances and the P(k) lane's start rule, the
    post gets the N_K C_l rows then the N_W Weyl rows, the record and the summary carry them; MNU_WEYL_DELTA_NU / weyl_delta_nu
    choose the delta_nu term.
(d0) weyl_rows_mnu on synthetic inputs against the Poisson equation written out; its cb term equals e2e_kernel.weyl_rows' form.
(b) the rows of a tiny case (B = 2: m_nu 0.001 and 0.3 eV, one massive state): shape, finiteness, zero channels 0-3, the launch
    statuses and save masks, the start-time floor; the modes' initial states and p rows against the background's own values.
(c) the massless limit: at m_nu = 0.001 eV the rows equal e2e_kernel's massless rows (make_weyl_kernel, the massless P(k) problem)
    at every node and every save of the Limber window (chi < chi_star: z 2.6 to ~1000).
(t) tangent mode, stand-ins: with E2E_PP_WEYL off, kernel_tangents returns the lanes only and post_tangents hands the C_l kernel's
    own S and dS to the post jvp; with it on, the Weyl tangent runner is built with the lanes' tangent count (tangent_split too), gets
    the C_l pre output and its tangents, and the post jvp gets the rows after the C_l rows of S and their tangents after those of dS;
    the summary reads the Weyl launch's tangent statuses.
(t0) weyl_rows_mnu_jvp on synthetic inputs against central finite differences of weyl_rows_mnu (no solver).
(tk) the tangent kernel (subprocess, tolerance factor 1/3000 on 5 Weyl nodes, m_nu 0.001 and 0.3 eV): the rows' tangents from the
    pre stage's jvp and TwoLaunch('pk', tangents=2) against central finite differences of the forward rows, per node:
    max |AD - FD| / max |AD| over the saves of the Limber window. The finite-difference steps are relative to each parameter.
(d) the Poisson factor on the kernel's state at the last save: (1) the rows against Phi + Psi evaluated from the final state with
    the background's densities and its direct rho_nu(a) quadrature (no spline); (2) against the full Weyl potential
    of the same state from GRAVITAX's source function (all species, velocities, anisotropic stress): the contribution
    of each term; (3) at m_nu 0.3 eV, the delta_nu term has the expected sign and scaling.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from gravitax import kernel_spec as KS  # noqa: E402
from gravitax.assembly import _cheb_panel_nodes  # noqa: E402
from gravitax.gpu import mnu_e2e as ME  # noqa: E402
from gravitax.gpu import pk_lane as PL  # noqa: E402
from gravitax.weyl_highk import poisson_weyl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B, NS = 2, 6
K_CL = np.asarray(_cheb_panel_nodes())                     # the 149 C_l nodes MassiveSpectra asserts
K_W = KS.pk_k_nodes()[-29:]                                # e2e_kernel.WEYL_K at the default k_max 30


# ----------------------------------------------------------------------------------------------------------------------
# Stand-ins: e2e_kernel's attributes MassiveSpectra reads, a C_l driver and the Weyl runner factory
# ----------------------------------------------------------------------------------------------------------------------
def _stub_e2e(pp_weyl, nonlin=None):
    rt, at = KS.pk_tolerances(K_W, 1.0 / 300.0)
    return types.SimpleNamespace(
        E2E_REC="segscan", E2E_PRE_DEVICE="cpu", REC_DEVICE=None, ENGINE_COMMIT="stand-in", LABEL="stand-in", E2E_KNODES="panels149",
        LENSED=True, K_NODES=jnp.asarray(K_CL), N_K=int(K_CL.size), CHI_STAR_REF=None, LATE_K0=None, DEAD_SCALE=300.0,
        TOLS_FILE="stand-in", REC_RTOL=1e-8, REC_ATOL=1e-10, PP_WEYL=pp_weyl, PP_NONLIN=nonlin, WEYL_K=jnp.asarray(K_W),
        WEYL_RTOL=jnp.asarray(rt), WEYL_ATOL=jnp.asarray(at), PP_WEYL_KSW=0.5, PP_WEYL_KMAX=30.0,
        PP_WEYL_SPEC=((0.4, 5.0, 100.0), (20, 10)), post_chunked=lambda post, S, pr, B_: post(S, pr))


def _launch_diag(b, n):
    z = jnp.zeros((b, n), jnp.int32)
    return dict(status1=z, n_acc1=z + 1, n_rej1=z, pattern=dict(launch1=jnp.zeros(3, jnp.int32)))


class _StubDrv:
    def __init__(self, nt=0):
        self.nt = int(nt)

    def check(self):
        return {"stand_in": True, "nt": self.nt}

    def run(self, inp, tan=None):
        b, nk = inp["p"].shape[:2]
        ns = inp["t_save"].shape[-1]
        S = jnp.arange(b * nk * ns * 5, dtype=jnp.float64).reshape(b, nk, ns, 5)
        out = dict(S=S, **_launch_diag(b, nk))
        if tan is not None:                                    # a tangent build: dS and the tangent statuses
            n = int(tan["dp"].shape[0])
            out["dS"] = S[None] * (1.0 + jnp.arange(n, dtype=jnp.float64))[:, None, None, None, None]
            out["tstatus1"] = jnp.zeros((n, b, nk), jnp.int32)
            out["pattern"]["tan1"] = jnp.zeros(3, jnp.int32)
        return out


class _StubPJ:
    """The C_l post jvp's contract (MasslessRowPostJvp.__call__, .chunk); records the S and dS it is given."""
    def __init__(self, seen):
        self.seen = seen

    def __call__(self, S, dS, prp, prd_k, post_dirs, post_chunk=None):
        self.seen.update(S=S, dS=dS)
        nb = S.shape[0]
        return jnp.zeros((nb, 8, 3)), jnp.zeros((dS.shape[0] + len(post_dirs), nb, 8, 3))

    def chunk(self, post_chunk, B_):
        return 0


@pytest.fixture
def stubs(monkeypatch):
    """(install(pp_weyl, nonlin) -> stand-in e2e_kernel, calls of the Weyl runner factory, cfg: the stand-in tangent runner's
    tangent status and what it was given)."""
    import gravitax.gpu as G
    calls = []
    cfg = dict(tstatus=0)

    def fake_make_weyl(opts, k, rtol, atol, t0, device, delta_nu=True, tangents=0):
        calls.append(dict(opts=opts, k=np.asarray(k), rtol=np.asarray(rtol), atol=np.asarray(atol), t0=np.asarray(t0),
                          device=device, delta_nu=delta_nu, tangents=tangents))

        def _rows(pr):
            b, ns = pr["t_save"].shape
            w = jnp.full((b, len(k), ns), -7.0)
            z = jnp.zeros_like(w)
            return jnp.stack([z, z, z, z, w], -1)

        def wrun(pr):
            b = pr["t_save"].shape[0]
            return dict(rows=_rows(pr), tau_tab0=jnp.exp(pr["tab"][:, 0]), **_launch_diag(b, len(k)))

        def wrun_t(pr, T):
            cfg.update(pr=pr, T=T)
            b, n = pr["t_save"].shape[0], int(T["tab"].shape[0])
            rows = _rows(pr)
            o = dict(rows=rows, drows=jnp.stack([rows * (j + 2.0) for j in range(n)]), tau_tab0=jnp.exp(pr["tab"][:, 0]),
                     **_launch_diag(b, len(k)))
            ts = jnp.full((n, b, len(k)), cfg["tstatus"], jnp.int32)
            o["tstatus1"] = ts
            o["pattern"]["tan1"] = jnp.array([0, int(np.sum(np.isin(np.asarray(ts), (1, 2, 3)))), 0], jnp.int32)
            return o
        f = wrun_t if tangents else wrun
        f.check = {"stand_in": True, "tangents": tangents}
        return f

    def install(pp_weyl, nonlin=None):
        E = _stub_e2e(pp_weyl, nonlin)
        monkeypatch.setitem(sys.modules, "gravitax.gpu.e2e_kernel", E)
        monkeypatch.setattr(G, "e2e_kernel", E, raising=False)
        return E
    monkeypatch.setattr(ME, "_driver", lambda lane, opts, k, device, tangents=0, variant=None: _StubDrv(tangents))
    monkeypatch.setattr(ME, "make_weyl_mnu", fake_make_weyl)
    monkeypatch.delenv("MNU_WEYL_DELTA_NU", raising=False)
    monkeypatch.delenv("E2E_PP_WEYL_TOL", raising=False)
    return install, calls, cfg


def _ms(**kw):
    seen = {}

    def post(S, pr):
        seen["S"] = S
        return (jnp.zeros((S.shape[0], 3)),)
    ms = ME.MassiveSpectra(1, lanes=("cl",), device="cpu", st={"chi": np.linspace(14000.0, 10.0, NS)}, post=post, cl_tol_factor=1.0,
                           rec="segscan", pre_device="cpu", kernel_variants={}, **kw)
    return ms, seen


def _pr(ln_tau_first=np.log(1e-5)):
    tab = jnp.zeros((B, 8)).at[:, 0].set(ln_tau_first)
    cl = dict(tab=tab, p=jnp.ones((B, K_CL.size, 8)), y0=jnp.zeros((B, K_CL.size, 3)), src=jnp.ones((B, NS, 7)),
              t_save=jnp.tile(jnp.linspace(1.0, 14000.0, NS), (B, 1)), live=jnp.ones((B, NS), bool), tau0=jnp.full((B,), 14000.0),
              tau_star=jnp.full((B,), 280.0), A_s=jnp.full((B,), 2.1e-9), n_s=jnp.full((B,), 0.965), T_cmb=jnp.full((B,), 2.7255))
    return dict(cl=cl, rec_status=None)


# ----------------------------------------------------------------------------------------------------------------------
# (a) default path and (e) wiring, with stand-ins
# ----------------------------------------------------------------------------------------------------------------------
def test_off_no_weyl_code_runs(stubs):
    install, calls, _ = stubs
    install(False)
    ms, seen = _ms()
    assert ms._weyl is None and calls == [] and "pp_weyl" not in ms.check["cl"]
    pr = _pr()
    ko = ms.kernel(pr)
    assert set(ko) == {"cl"}
    out = ms.post(pr, ko)
    assert seen["S"] is ko["cl"]["S"]                          # the C_l kernel's own S object, as before
    assert "weyl" not in out["diag"]
    s = ms.summary(out)
    assert "weyl" not in s and s["ok"]


def test_on_wiring_rows_after_the_cl_rows(stubs):
    install, calls, _ = stubs
    E = install(True)
    ms, seen = _ms()
    assert ms._weyl is not None and len(calls) == 1
    c = calls[0]
    floor = PL.t0_floor(ME.floor_params())
    np.testing.assert_array_equal(c["k"], K_W)
    np.testing.assert_array_equal(c["rtol"], np.asarray(E.WEYL_RTOL))
    np.testing.assert_array_equal(c["atol"], np.asarray(E.WEYL_ATOL))
    np.testing.assert_array_equal(c["t0"], PL.pk_t0(K_W, floor))
    assert c["device"] == "cpu" and c["delta_nu"] is True and c["opts"] == ms.opts
    rec = ms.check["cl"]["pp_weyl"]
    assert rec["n_nodes"] == 29 and rec["delta_nu"] is True and rec["t0_floor"] == floor and rec["k_max"] == 30.0
    pr = _pr()
    ko = ms.kernel(pr)
    assert set(ko) == {"cl", "weyl"}
    out = ms.post(pr, ko)
    S = np.asarray(seen["S"])
    assert S.shape == (B, K_CL.size + K_W.size, NS, 5)
    np.testing.assert_array_equal(S[:, :K_CL.size], np.asarray(ko["cl"]["S"]))
    np.testing.assert_array_equal(S[:, K_CL.size:], np.asarray(ko["weyl"]["rows"]))
    s = ms.summary(out)
    assert s["weyl"]["floor_ok"] and s["weyl"]["lane_ok"] and s["ok"]
    bad = ms.post(_pr(np.log(1.0)), ms.kernel(_pr(np.log(1.0))))     # a first table knot after the start times: not ok
    assert not ms.summary(bad)["weyl"]["floor_ok"] and not ms.summary(bad)["ok"]


def test_on_delta_nu_switches_and_refusals(stubs, monkeypatch):
    install, calls, _ = stubs
    install(True)
    _ms(weyl_delta_nu=False)
    monkeypatch.setenv("MNU_WEYL_DELTA_NU", "0")
    ms0, _ = _ms()
    monkeypatch.setenv("MNU_WEYL_DELTA_NU", "1")
    _ms()
    assert [c["delta_nu"] for c in calls] == [False, False, True]
    assert ms0.check["cl"]["pp_weyl"]["delta_nu"] is False
    monkeypatch.setenv("MNU_WEYL_DELTA_NU", "yes")
    with pytest.raises(ValueError, match="MNU_WEYL_DELTA_NU"):
        _ms()
    monkeypatch.delenv("MNU_WEYL_DELTA_NU")
    install(True, nonlin="hmcode2020")
    with pytest.raises(NotImplementedError, match="not available in this release"):
        _ms()


# ----------------------------------------------------------------------------------------------------------------------
# (t) the tangent mode's wiring, with stand-ins (the C_l pre tangents, the drivers' tangent builds and the post jvp)
# ----------------------------------------------------------------------------------------------------------------------
KD = ("omega_c_h2", "mnu")


def _tan(n=2):
    """The C_l pre's input tangents (MassiveSpectra.pre_tangents' layout: a leading direction axis)."""
    return dict(cl=dict(tab=jnp.ones((n, B, 8)), p=jnp.ones((n, B, K_CL.size, 8)), y0=jnp.zeros((n, B, K_CL.size, 3)),
                        src=jnp.ones((n, B, NS, 7)), t_save=jnp.ones((n, B, NS)), tau0=jnp.ones((n, B)), tau_star=jnp.ones((n, B)),
                        A_s=jnp.zeros((n, B)), n_s=jnp.zeros((n, B))))


def _tangent_call(ms, dirs):
    seen = {}
    ms._post_jvp_cl = lambda: _StubPJ(seen)
    pr, tan = _pr(), _tan(len([d for d in dirs if d in ME.KDIRS]))
    ko = ms.kernel_tangents(pr, tan, dirs)
    return pr, tan, ko, ms.post_tangents(pr, tan, ko, dirs), seen


def test_tangents_off_untouched(stubs):
    install, calls, _ = stubs
    install(False)
    ms, _ = _ms()
    pr, tan, ko, out, seen = _tangent_call(ms, KD + ("lnA",))
    assert set(ko) == {"cl"} and calls == []
    assert seen["S"] is ko["cl"]["S"] and seen["dS"] is ko["cl"]["dS"]          # the C_l kernel's own S and dS objects
    assert "weyl" not in out["diag"] and "weyl" not in ms.check["tangents"]["builds"]["omega_c_h2,mnu"]
    s = ms.summary(out)
    assert "weyl" not in s and s["ok"]


def test_tangents_on_rows_and_tangents_appended(stubs):
    install, calls, cfg = stubs
    install(True)
    ms, _ = _ms()
    pr, tan, ko, out, seen = _tangent_call(ms, KD + ("lnA", "n_s"))
    assert len(calls) == 2 and calls[1]["tangents"] == 2 and calls[1]["delta_nu"] is True and calls[1]["device"] == "cpu"
    for key in ("k", "rtol", "atol", "t0"):                                      # the forward runner's nodes, tolerances, starts
        np.testing.assert_array_equal(calls[1][key], calls[0][key])
    assert cfg["pr"] is pr["cl"] and cfg["T"] is tan["cl"]                      # the C_l pre output and its tangents
    assert set(ko) == {"cl", "weyl"}
    nk, nw = K_CL.size, K_W.size
    S, dS = np.asarray(seen["S"]), np.asarray(seen["dS"])
    assert S.shape == (B, nk + nw, NS, 5) and dS.shape == (2, B, nk + nw, NS, 5)
    np.testing.assert_array_equal(S[:, :nk], np.asarray(ko["cl"]["S"]))
    np.testing.assert_array_equal(S[:, nk:], np.asarray(ko["weyl"]["rows"]))
    np.testing.assert_array_equal(dS[:, :, :nk], np.asarray(ko["cl"]["dS"]))
    np.testing.assert_array_equal(dS[:, :, nk:], np.asarray(ko["weyl"]["drows"]))
    assert ms.check["tangents"]["builds"]["omega_c_h2,mnu"]["weyl"]["tangents"] == 2
    assert set(out["cl"]["J"]) == set(KD + ("lnA", "n_s"))
    s = ms.summary(out)
    assert s["weyl"]["lane_ok"] and s["weyl"]["tangent_status_1_3"] == 0 and s["ok"]
    cfg["tstatus"] = 1                                                           # a tangent status flag
    s1 = ms.summary(ms.post_tangents(pr, tan, ms.kernel_tangents(pr, tan, KD), KD))
    assert s1["weyl"]["tangent_status_1_3"] == 2 * B * nw
    assert not s1["ok"] and s1["ok_except_tangent_status"]


def test_tangents_on_split_takes_the_lanes_tangent_count(stubs):
    install, calls, _ = stubs
    install(True)
    ms, _ = _ms(tangent_split=1)
    ms._tan_setup(KD)
    assert calls[-1]["tangents"] == 1


# ----------------------------------------------------------------------------------------------------------------------
# (d0) the Poisson rows on synthetic inputs
# ----------------------------------------------------------------------------------------------------------------------
def test_poisson_rows_formula():
    r = np.random.default_rng(3)
    nb, nw, ns = 2, 5, 7
    k = np.geomspace(0.4, 100.0, nw)
    Sw = r.standard_normal((nb, nw, ns, 4))
    a = np.sort(r.uniform(0.05, 1.0, (nb, ns)), axis=1)
    lnr = np.log(r.uniform(1.0, 60.0, (nb, ns)))
    src = np.zeros((nb, ns, 7))
    src[..., 0], src[..., 4] = a, lnr
    p = np.zeros((nb, 3, 8))
    p[..., 3], p[..., 4], p[..., 6] = np.array([[0.26], [0.30]]), np.array([[0.05], [0.04]]), np.array([[1.2e-5], [3.4e-5]])
    rows = np.asarray(ME.weyl_rows_mnu(jnp.asarray(Sw), jnp.asarray(src), jnp.asarray(p), k))
    rows_cb = np.asarray(ME.weyl_rows_mnu(jnp.asarray(Sw), jnp.asarray(src), jnp.asarray(p), k, delta_nu=False))
    assert rows.shape == (nb, nw, ns, 5) and np.all(rows[..., :4] == 0) and np.all(rows_cb[..., :4] == 0)
    want = np.empty((nb, nw, ns))
    want_cb = np.empty((nb, nw, ns))
    for b in range(nb):
        gcb, gnu = p[b, 0, 3] + p[b, 0, 4], p[b, 0, 6]
        for i in range(nw):
            for t in range(ns):
                cb = gcb * Sw[b, i, t, 0] / a[b, t]                                    # 8 pi G a^2 rho_cb delta_cb
                nu = gnu * np.exp(lnr[b, t]) * Sw[b, i, t, 3] / a[b, t] ** 2           # 8 pi G a^2 rho_nu delta_nu
                want[b, i, t], want_cb[b, i, t] = -(cb + nu) / k[i] ** 2, -cb / k[i] ** 2
    np.testing.assert_allclose(rows[..., 4], want, rtol=1e-12, atol=1e-13 * np.max(np.abs(want)))   # the two terms can cancel
    np.testing.assert_allclose(rows_cb[..., 4], want_cb, rtol=1e-13, atol=0)
    # the cb term is e2e_kernel.weyl_rows' (massless lane) expression on the same operands
    massless = jax.vmap(lambda d, a_, g: poisson_weyl(d, jnp.asarray(k), a_, g))(jnp.asarray(Sw[..., 0]), jnp.asarray(a),
                                                                                 jnp.asarray(p[:, 0, 3] + p[:, 0, 4]))
    np.testing.assert_allclose(rows_cb[..., 4], np.asarray(massless), rtol=1e-15, atol=0)


def test_rows_jvp_formula():
    r = np.random.default_rng(5)
    nb, nw, ns, n = 2, 4, 6, 3
    k = np.geomspace(0.4, 5.0, nw)
    Sw = r.standard_normal((nb, nw, ns, 4))
    a = np.sort(r.uniform(0.1, 1.0, (nb, ns)), axis=1)
    src = np.zeros((nb, ns, 7))
    src[..., 0], src[..., 4] = a, np.log(r.uniform(1.0, 60.0, (nb, ns)))
    p = np.zeros((nb, 3, 8))
    p[..., 3], p[..., 4], p[..., 6] = np.array([[0.26], [0.30]]), np.array([[0.05], [0.04]]), np.array([[1.2e-5], [3.4e-5]])
    dSw = r.standard_normal((n, nb, nw, ns, 4))
    dsrc = r.standard_normal((n, nb, ns, 7))
    dsrc[..., 0] *= 0.1 * a                                                      # a + eps da stays positive
    dp = r.standard_normal((n, nb, 3, 8)) * p[None]                              # relative changes of the densities
    J = jnp.asarray
    rows, drows = ME.weyl_rows_mnu_jvp(J(Sw), J(dSw), J(src), J(dsrc), J(p), J(dp), k)
    np.testing.assert_allclose(np.asarray(rows), np.asarray(ME.weyl_rows_mnu(J(Sw), J(src), J(p), k)), rtol=1e-15, atol=0)
    assert drows.shape == (n, nb, nw, ns, 5) and np.all(np.asarray(drows)[..., :4] == 0)
    h = 1e-6
    for j in range(n):
        def f(e, j=j):
            return np.asarray(ME.weyl_rows_mnu(J(Sw + e * dSw[j]), J(src + e * dsrc[j]), J(p + e * dp[j]), k))[..., 4]
        fd = (f(h) - f(-h)) / (2.0 * h)
        np.testing.assert_allclose(np.asarray(drows[j])[..., 4], fd, rtol=1e-6, atol=1e-7 * np.max(np.abs(fd)))
    # delta_nu=False: the tangent does not see the neutrino inputs (delta_nu, rho_nu, grho_mnu)
    dS_nu, dsrc_nu, dp_nu = np.zeros_like(dSw), np.zeros_like(dsrc), np.zeros_like(dp)
    dS_nu[..., 3], dsrc_nu[..., 4], dp_nu[..., 6] = 1.0, 1.0, 1.0
    _, d_cb = ME.weyl_rows_mnu_jvp(J(Sw), J(dS_nu), J(src), J(dsrc_nu), J(p), J(dp_nu), k, delta_nu=False)
    assert np.all(np.asarray(d_cb) == 0)


# ----------------------------------------------------------------------------------------------------------------------
# (b), (c), (d): the kernel on a CPU, one subprocess
# ----------------------------------------------------------------------------------------------------------------------
PROBE = r'''
import json
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import gravitax.gpu.e2e_kernel as E
from gravitax.gpu import mnu_e2e as ME, mnu_two_launch as M, pk_lane as PL
from gravitax import kernel_spec as KS
from gravitax.background import compute_background, nu_background
from gravitax.solvers import _compute_source_functions_jax

assert E.PP_WEYL and E.N_W == 20 and E.MNU == 0, (E.PP_WEYL, E.MNU)
SAMPLED = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9, tau_reion=0.0544)
MASSES = (1e-3, 0.3)                       # cosmology 0: the massless limit; cosmology 1: a heavy state (large delta_nu term)
chi = jnp.asarray(np.linspace(14200.0, 6000.0, 48))
opts = ME.preset_options()
k = np.asarray(E.WEYL_K)
floor = PL.t0_floor(ME.floor_params())
t0 = PL.pk_t0(k, floor)
out = {}

# the massive C_l pre (MassiveSpectra's segscan body, two C_l nodes: the rows read only its tables, p rows and save rows)
base = dict(E.BASE, mnu=0.06, num_massive_nu=1)
th = {kk: jnp.full((2,), v) for kk, v in SAMPLED.items()}
th["mnu"] = jnp.asarray(MASSES)
kc = np.array([0.01, 0.1])
pre_m = jax.jit(jax.vmap(M.make_pre_cl(base, kc, np.maximum(np.minimum(0.001 / kc, 0.1), 1e-5), chi, dead_scale=E.DEAD_SCALE,
                                       n_q=opts["n_q"], l_max_nu=opts["l_max_nu"])))
prm = pre_m(th)
wrun = ME.make_weyl_mnu(opts, k, np.asarray(E.WEYL_RTOL), np.asarray(E.WEYL_ATOL), t0, "cpu", delta_nu=True)
o = wrun(prm)
rows = np.asarray(o["rows"])
rows_nonu = np.asarray(ME.weyl_rows_mnu(o["S"], prm["src"], prm["p"], k, delta_nu=False))
summ = M.summarise(o)
tt = np.asarray(o["tau_tab0"])
out["b"] = dict(shape=list(rows.shape), finite=bool(np.all(np.isfinite(rows))), S_finite=bool(np.all(np.isfinite(np.asarray(o["S"])))),
                ch03_zero=bool(np.all(rows[..., :4] == 0)), ok=bool(summ["ok"]), summary=summ, floor=floor,
                tau_tab0=tt.tolist(), floor_ok=bool(np.all(tt <= floor)), sw=[int(x) for x in wrun.driver.sw])

# the modes' initial states and p rows against the background's own values (the P(k) pre's ics_batch arguments)
y0w, pw = (np.asarray(x) for x in wrun.inputs(prm["p"]))
full = KS.make_flat_mnu("pk", opts["n_q"], opts["l_max_nu"], False)
ic, pr_ = [], []
bgs = []
for b in range(2):
    p_ = dict(base)
    p_.update({kk: float(np.asarray(v)[b]) for kk, v in th.items()})
    bg = compute_background(p_)
    bgs.append(bg)
    y_ref = np.asarray(full["ics_batch"](jnp.asarray(k), jnp.asarray(t0), bg["grhornomass"], bg["grhob"], bg["grhoc"],
                                         bg["grhog"] + bg["grhornomass"] + bg["grho_mnu"], bg["amnu"], bg["grho_mnu"], -1.0, 0.0))
    ic.append(float(np.max(np.abs(y0w[b] - y_ref)) / np.max(np.abs(y_ref))))
    want = np.array([float(bg[x]) for x in ("grhog", "grhornomass", "grhoc", "grhob", "grhov", "grho_mnu", "amnu")])
    pr_.append(float(np.max(np.abs(pw[b, :, 1:8] - want[None]) / np.abs(want[None]))))
out["ic"] = dict(y0_rel=ic, p_rel=pr_, k_col=bool(np.all(pw[:, :, 0] == k[None])))

# (c) the massless limit: e2e_kernel's massless rows of the same cosmology at the same chi grid
pr0 = E.pre({kk: jnp.asarray([v]) for kk, v in SAMPLED.items()}, chi)
rows0, st0 = E.make_weyl_kernel(1, kdev="cpu")(pr0)
rows0 = np.asarray(rows0)
live = np.asarray(pr0["live"])[0] & np.asarray(prm["live"])[0]
m = live & (np.asarray(pr0["t_save"])[0] > float(np.asarray(pr0["tau_star"])[0]))   # the Limber window: chi < chi_star
x, y, xn = rows[0][:, m, 4], rows0[0][:, m, 4], rows_nonu[0][:, m, 4]
d = np.abs(x - y) / np.abs(y)
d_all = np.abs(rows[0][:, live, 4] - rows0[0][:, live, 4]) / np.abs(rows0[0][:, live, 4])
a0 = np.asarray(pr0["src"])[0, :, 0]
out["c"] = dict(max_rel=float(d.max()), median_rel=float(np.median(d)), per_node_max=d.max(axis=1).tolist(),
                max_rel_all_live_saves=float(d_all.max()), max_rel_without_delta_nu=float((np.abs(xn - y) / np.abs(y)).max()),
                status_massless=np.asarray(st0).tolist(), n_saves=int(m.sum()),
                z_range=[float(1 / a0[m].max() - 1), float(1 / a0[m].min() - 1)], mass=MASSES[0])

# (d) at the last save (t_end): the rows against Phi + Psi evaluated from launch 2's final state
hier = KS.make_flat_mnu("pk", opts["n_q"], opts["l_max_nu"], opts["fluid"])["hier"]
y2 = np.asarray(o["y2"])
src = np.asarray(prm["src"])
tl = np.asarray(prm["t_save"])[:, -1]
assert y2.shape[:2] == (2, k.size), y2.shape


def full_weyl(t, y, p, s7):
    bgv = jnp.concatenate([p[1:8], jnp.asarray(KS._BG_TAIL[1:], dtype=p.dtype)])
    r = _compute_source_functions_jax(t, y, p[0], bgv, KS._Val(s7[0]), KS._Val(s7[1]), KS._Val(s7[2]), KS._Val(s7[3]), None,
                                      logrhonu_spline=KS._Val(s7[4]), logpnu_spline=KS._ValD(s7[5], s7[6]), nqmax=hier["nqmax"],
                                      ix_nu=hier["ix_nu"], ix_pol=hier["ix_pol"], ix_r=hier["ix_r"], nu_fluid=hier["nu_fluid"])
    return r[6]


fw = np.asarray(jax.jit(jax.vmap(jax.vmap(full_weyl, in_axes=(None, 0, 0, None))))(jnp.asarray(tl), jnp.asarray(y2), jnp.asarray(pw),
                                                                                  jnp.asarray(src[:, -1])))
dd = {}
for b in range(2):
    bg = bgs[b]
    a_b = float(src[b, -1, 0])
    rnu = float(nu_background(a_b, bg["amnu"])[0])                      # the direct quadrature, not the save row's spline
    dc, db, dnu = y2[b, :, 1], y2[b, :, 2], y2[b, :, hier["ix_nu"]]
    w_ind = -((float(bg["grhoc"]) * dc + float(bg["grhob"]) * db) / a_b + float(bg["grho_mnu"]) * rnu * dnu / a_b ** 2) / k ** 2
    r_ = rows[b, :, -1, 4]
    rn = rows_nonu[b, :, -1, 4]
    dd[str(MASSES[b])] = dict(
        a_last=a_b, vs_state_poisson=float(np.max(np.abs(r_ - w_ind) / np.abs(w_ind))),
        vs_full_weyl=float(np.max(np.abs(r_ - fw[b]) / np.abs(fw[b]))),
        vs_full_weyl_without_delta_nu=float(np.max(np.abs(rn - fw[b]) / np.abs(fw[b]))),
        delta_nu_share_first_node=float(abs(r_[0] - rn[0]) / abs(r_[0])), delta_nu_share_last_node=float(abs(r_[-1] - rn[-1]) / abs(r_[-1])),
        vs_full_weyl_per_node=(np.abs(r_ - fw[b]) / np.abs(fw[b])).tolist())
out["d"] = dd
print("PROBE" + json.dumps(out, default=str))
'''


@pytest.fixture(scope="module")
def probe():
    pytest.importorskip("gradsolve.cuda.cuda_rodas5p")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "MNU_", "GX_", "PRESET_", "HIGHL_"))}
    env.update(JAX_PLATFORMS="cpu", E2E_PP_LIMBER="1", E2E_PP_WEYL="pk", E2E_PP_WEYL_KMAX="5",
               PYTHONPATH=ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""))
    r = subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, text=True, cwd=ROOT, timeout=1800)
    assert r.returncode == 0, r.stderr[-4000:]
    out = json.loads(r.stdout.split("PROBE")[-1])
    print(json.dumps({kk: out[kk] for kk in ("c", "d", "ic")}, indent=1))          # the measured values (pytest -s shows them)
    return out


def test_kernel_rows_shapes_finite_statuses(probe):
    b = probe["b"]
    assert b["shape"] == [2, 20, 48, 5]
    assert b["finite"] and b["S_finite"] and b["ch03_zero"]
    assert b["ok"], b["summary"]                               # statuses and save windows of both launches
    assert b["sw"] == list(range(20))                          # every Weyl node switches to the fluid (k >= k_fluid)
    assert b["floor_ok"], (b["tau_tab0"], b["floor"])
    ic = probe["ic"]
    assert ic["k_col"] and max(ic["p_rel"]) <= 1e-12 and max(ic["y0_rel"]) <= 1e-12, ic


def test_kernel_massless_limit(probe):
    c = probe["c"]
    assert all(int(s) == 0 for s in c["status_massless"]), c["status_massless"]
    assert c["max_rel"] < 2e-3, c


def test_poisson_factor_on_the_kernel_state(probe):
    d = probe["d"]
    for m, v in d.items():
        assert v["vs_state_poisson"] < 1e-7, (m, v)
        assert v["vs_full_weyl"] < 1e-4, (m, v)
    heavy = d[str(0.3)]
    assert heavy["vs_full_weyl_without_delta_nu"] > 3.0 * heavy["vs_full_weyl"], heavy


# ----------------------------------------------------------------------------------------------------------------------
# (tk) the tangent kernel against central finite differences of the forward rows, one subprocess
# ----------------------------------------------------------------------------------------------------------------------
PROBE_T = r'''
import json
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import gravitax.gpu.e2e_kernel as E
from gravitax.gpu import mnu_e2e as ME, mnu_two_launch as M, pk_lane as PL
from gravitax import kernel_spec as KS

MASSES = (1e-3, 0.3)                         # one massive state
KD = ("omega_c_h2", "mnu")
REL = {"omega_c_h2": 3e-4, "mnu": 3e-3}      # central finite-difference steps, relative to each parameter (docstring (tk))
TOL = 1.0 / 3000.0                           # the rows' tolerance factor (E2E_PP_WEYL_TOL; the l <= 5000 preset uses 1/300)
chi = jnp.asarray(np.linspace(14200.0, 6000.0, 48))
opts = ME.preset_options()
k = KS.pk_k_nodes()[-29:-9][::4]             # 5 of the 20 Weyl nodes on 0.4-5 /Mpc (E2E_PP_WEYL_KMAX <= 5)
rt, at = KS.pk_tolerances(k, TOL)
floor = PL.t0_floor(ME.floor_params())
t0 = PL.pk_t0(k, floor)
base = ME.base_params(1)
kc = np.array([0.01, 0.1])                   # two C_l nodes: the rows read only the pre's tables, p rows and save rows
body = ME.make_pre_cl_rd(base, kc, np.maximum(np.minimum(0.001 / kc, 0.1), 1e-5), chi, dead_scale=300.0, n_q=opts["n_q"],
                         l_max_nu=opts["l_max_nu"])
th = {kk: jnp.full((2,), float(v)) for kk, v in ME.FID.items()}
th["mnu"] = jnp.asarray(MASSES)

# the tangent route for massive neutrinos, as MassiveSpectra(rec='gpu') runs it: the recombination
# kernel's tangent build on the directions that move its inputs, then the pre body on its recomb_data and the body's jvp
rec = ME.make_rec_massive(base, "cpu", E.REC_RTOL, E.REC_ATOL)
rk = tuple(d for d in KD if d in ME.REC_KDIRS)
rec_tan = ME.make_rec_massive_tangents(base, "cpu", E.REC_RTOL, E.REC_ATOL, rk, handle=rec.handle)
f_p, f_t = ME.make_pre_tangents_rec({"cl": body}, base, rec_tan, KD)
p_all, ys, ysd, rec_status, rec_tstatus = jax.jit(f_p)(th)
prim = p_all["cl"]
T = {kk: jnp.swapaxes(v, 0, 1) for kk, v in jax.jit(f_t)(th, ys, ysd)["cl"].items()}   # directions first
wt = ME.make_weyl_mnu(opts, k, rt, at, t0, "cpu", delta_nu=True, tangents=len(KD))
ot = wt(prim, T)
summ = M.summarise(ot)
drows = np.asarray(ot["drows"])[..., 4]                         # (n, B, N_W, NS)

wf = ME.make_weyl_mnu(opts, k, rt, at, t0, "cpu", delta_nu=True)


def pre_gpu(t):                              # the forward rec='gpu' pre (MassiveSpectra's pre_gpu form: one jit)
    rd, status = rec.raw(t)
    return jax.vmap(body)(t, rd), status


pre_f = jax.jit(pre_gpu)
bad = []


def rows_of(t):
    p, status = pre_f(t)
    if np.any(np.asarray(status) != 0):
        bad.append(dict(rec_status=np.asarray(status).tolist()))
    o = wf(p)
    if not M.summarise(o)["ok"]:
        bad.append(M.summarise(o))
    return np.asarray(o["rows"])[..., 4]


r0 = rows_of(th)
win = np.asarray(prim["live"]) & (np.asarray(prim["t_save"]) > np.asarray(prim["tau_star"])[:, None])   # the Limber window
out = dict(summary=summ, finite=bool(np.all(np.isfinite(drows))), forward_bad=bad, dirs=list(KD), k=k.tolist(), tol_factor=TOL,
           rel_step=REL, primal_vs_forward=float(np.max(np.abs(np.asarray(ot["rows"])[..., 4] - r0)) / np.max(np.abs(r0))),
           route="rec='gpu' (recombination-kernel tangents)", rec_dirs=list(rk), rec_status=np.asarray(rec_status).tolist(),
           rec_tstatus=np.asarray(rec_tstatus).tolist())
fd_err = {}
for j, d in enumerate(KD):
    h = REL[d] * np.asarray(th[d])
    rp = rows_of(dict(th, **{d: th[d] + h}))
    rm = rows_of(dict(th, **{d: th[d] - h}))
    fd = (rp - rm) / (2.0 * h[:, None, None])
    per, chg = [], []
    for b in range(2):
        m = win[b]
        ad_b, fd_b = drows[j, b][:, m], fd[b][:, m]
        per.append((np.max(np.abs(ad_b - fd_b), axis=1) / np.max(np.abs(ad_b), axis=1)).tolist())
        chg.append(float(np.max(np.abs(rp[b] - rm[b])[:, m]) / (2.0 * np.max(np.abs(r0[b])[:, m]))))
    fd_err[d] = dict(per_cosmology_node=per, max_by_cosmology=[max(x) for x in per], rel_change_per_step=chg)
out["fd"] = fd_err
out["forward_bad"] = bad
print("PROBE" + json.dumps(out, default=str))
'''


@pytest.fixture(scope="module")
def probe_tangents():
    pytest.importorskip("gradsolve.cuda.cuda_rodas5p")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "MNU_", "GX_", "PRESET_", "HIGHL_"))}
    env.update(JAX_PLATFORMS="cpu", PYTHONPATH=ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""))
    r = subprocess.run([sys.executable, "-c", PROBE_T], env=env, capture_output=True, text=True, cwd=ROOT, timeout=2400)
    assert r.returncode == 0, r.stderr[-4000:]
    out = json.loads(r.stdout.split("PROBE")[-1])
    print(json.dumps({kk: out[kk] for kk in ("fd", "primal_vs_forward", "summary")}, indent=1, default=str))
    return out


def test_tangent_kernel_vs_finite_differences(probe_tangents):
    o = probe_tangents
    s = o["summary"]
    assert o["finite"] and not o["forward_bad"], o["forward_bad"]
    assert o["rec_dirs"] == ["omega_c_h2", "mnu"]                # both directions move the recombination kernel's inputs
    assert all(x == 0 for x in o["rec_status"]) and all(x == 0 for r in o["rec_tstatus"] for x in r), (o["rec_status"], o["rec_tstatus"])
    for name in ("launch1", "launch2"):                         # the primal launches as designed
        assert sum(s[name]["pattern_bad"]) == 0, s
    for name in ("tan1", "tan2"):                               # dS save windows; tangent status 1-3 printed above
        assert s[name]["pattern_bad"][0] == 0 and s[name]["pattern_bad"][2] == 0, s
    oc, mn = o["fd"]["omega_c_h2"], o["fd"]["mnu"]
    assert max(oc["max_by_cosmology"]) <= 1e-3, oc             # both masses
    assert mn["max_by_cosmology"][1] <= 1e-2, mn                # 0.3 eV