"""Late switch of the massive C_l variant's low-k nodes (solvers.resolve_mnu_options key late_switch_tau): every node with k < k_fluid
switches to the fluid layout at the fixed conformal time late_switch_tau (when it is before the last save); k >= k_fluid nodes keep
trigger / k. Option checks, switch times, switch set, the device switch function; TwoLaunch runs."""
import numpy as np
import pytest

from gravitax.solvers import mnu_switch_times, resolve_mnu_options

S5 = dict(fluid="ncdmfa", n_q=3, l_max_nu=12, trigger_ktau=20, k_fluid=0.02, nu_ur="ufa", lmax_nu_massless=15)
K = np.array([0.0005, 0.003, 0.012, 0.0199, 0.02, 0.05, 0.3])


def test_absent_or_none_is_todays_options_and_times():
    o0 = resolve_mnu_options(S5)
    assert "late_switch_tau" not in o0
    assert resolve_mnu_options(dict(S5, late_switch_tau=None)) == o0
    want = np.where(K >= 0.02, 20.0 / K, np.inf)
    assert np.array_equal(mnu_switch_times(K, 14000.0, o0), want)


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "2000", True])
def test_bad_values_refused(bad):
    with pytest.raises(ValueError, match="late_switch_tau"):
        resolve_mnu_options(dict(S5, late_switch_tau=bad))


def test_fluid_off_refused():
    with pytest.raises(ValueError, match="fluid"):
        resolve_mnu_options(dict(n_q=3, l_max_nu=12, late_switch_tau=2000.0))


def test_switch_times_with_the_option():
    o = resolve_mnu_options(dict(S5, late_switch_tau=2000))
    assert o["late_switch_tau"] == 2000.0
    t = mnu_switch_times(K, 14000.0, o)
    assert np.array_equal(t[K < 0.02], np.full(int((K < 0.02).sum()), 2000.0))
    assert np.array_equal(t[K >= 0.02], 20.0 / K[K >= 0.02])
    t2 = mnu_switch_times(K, 1500.0, o)                      # the late time is after the last save: no low-k switch
    assert np.all(np.isinf(t2[K < 0.02])) and np.array_equal(t2[K >= 0.02], np.where(20.0 / K[K >= 0.02] < 1500.0, 20.0 / K[K >= 0.02], np.inf))


def test_switch_set():
    from gravitax.gpu.mnu_two_launch import switch_set
    o0, o = resolve_mnu_options(S5), resolve_mnu_options(dict(S5, late_switch_tau=2000.0))
    assert switch_set(K, o0).tolist() == np.nonzero(K >= 0.02)[0].tolist()
    assert switch_set(K, o).tolist() == list(range(K.size))


def test_device_switch_function_equals_host():
    from gravitax.gpu import mnu_e2e as ME
    for opts in (S5, dict(S5, late_switch_tau=2000.0)):
        o = resolve_mnu_options(opts)
        te = np.array([14150.0, 1800.0, 3000.0])
        dev = np.asarray(ME._switch_fn(K, o)(te))
        host = np.stack([mnu_switch_times(K, t, o) for t in te])
        assert np.array_equal(dev, host), opts


def test_environment_knob():
    from gravitax.gpu import mnu_e2e as ME
    assert ME._with_late_switch_env(dict(S5), {}) == S5
    assert ME._with_late_switch_env(dict(S5), {"E2E_MNU_LATE_SWITCH": "off"}) == S5
    assert ME._with_late_switch_env(dict(S5), {"E2E_MNU_LATE_SWITCH": " 2000 "}) == dict(S5, late_switch_tau=2000.0)
    assert ME._with_late_switch_env(dict(S5, late_switch_tau=840.0), {"E2E_MNU_LATE_SWITCH": "2000"})["late_switch_tau"] == 840.0
    with pytest.raises(ValueError, match="E2E_MNU_LATE_SWITCH"):
        ME._with_late_switch_env(dict(S5), {"E2E_MNU_LATE_SWITCH": "late"})


def test_lane_opts_drop_the_key_for_pk():
    from gravitax.gpu import mnu_e2e as ME
    o = resolve_mnu_options(dict(S5, late_switch_tau=2000.0))
    assert ME._lane_opts(o, "cl") is o
    assert "late_switch_tau" not in ME._lane_opts(o, "pk") and ME._lane_opts(o, "pk") == {k: v for k, v in o.items() if k != "late_switch_tau"}
    o0 = resolve_mnu_options(S5)
    assert ME._lane_opts(o0, "pk") is o0


class _StubDrv:
    nt = 0

    def check(self):
        return {}


def test_massive_spectra_pk_lane_without_the_key(monkeypatch):
    """MassiveSpectra builds every variant's drivers from one options dict: with the late-switch option set, the P(k) driver and its switch
    times get the options without late_switch_tau (see test_lane_opts_drop_the_key_for_pk). Drivers stubbed (no builds)."""
    from gravitax.gpu import mnu_e2e as ME
    seen = []
    monkeypatch.setattr(ME, "_driver", lambda lane, opts, k, dev, tangents=0, variant=None: seen.append((lane, dict(opts))) or _StubDrv())
    monkeypatch.setenv("E2E_MNU_LATE_SWITCH", "2000")
    ms = ME.MassiveSpectra(1, lanes=("pk",), device="cpu", opts=S5)
    assert ms.opts["late_switch_tau"] == 2000.0
    got = dict(seen)
    assert "late_switch_tau" not in got["pk"], got
    assert not np.any(np.asarray(ms._tsw_pk(np.array([14000.0]))) == 2000.0)


def test_pk_lane_option_rejected():
    from gravitax.gpu.mnu_two_launch import TwoLaunch
    with pytest.raises(ValueError, match="not available in this release"):
        TwoLaunch("pk", dict(S5, late_switch_tau=2000.0), K, device="cpu")


TH = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9, tau_reion=0.0544, mnu=0.06)
NODES = [0.003, 0.012, 0.05]


def _run(opts, nt=0):
    import jax
    jax.config.update("jax_enable_x64", True)
    from gravitax import kernel_spec as KS
    from gravitax.gpu import mnu_two_launch as M
    arr, _ = KS.build_kernel_inputs_mnu_fast([TH], lane="cl", opts=opts, k_nodes=NODES)
    inp = dict(tab=arr["tab"], p=arr["p"], y0=arr["y0"], src_tab=arr["src_tab"], t_save=arr["tau_out"], live=None, t0=arr["t0"],
               t_end=arr["t_end"], tau_switch=arr["tau_switch"], rtol=arr["rtol"], atol=arr["atol"])
    tan = None
    if nt:
        y0, p = np.asarray(arr["y0"]), np.asarray(arr["p"])
        dp = np.zeros((nt,) + p.shape)
        dp[1, ..., 0] = p[..., 0]                                       # direction 1: k (scaled); direction 0: the initial state
        tan = dict(dy0=np.stack([y0, np.zeros_like(y0)]), dp=dp, dtab=np.zeros((nt,) + arr["tab"].shape),
                   dsrc=np.zeros((nt,) + arr["src_tab"].shape), dt_save=None)
    with jax.default_device(jax.devices("cpu")[0]):
        drv = M.TwoLaunch("cl", opts, NODES, device="cpu", tangents=nt)
        o = drv.run(inp, tan)
    return o, arr, drv, M.summarise(o)


def _rel(a, b, axis):
    return np.max(np.abs(a - b), axis=axis) / np.maximum(np.max(np.abs(b), axis=axis), 1e-300)


@pytest.mark.slow
@pytest.mark.parametrize("fluid", ["ncdmfa", "dfa"])
def test_forward_late_switch(fluid):
    pytest.importorskip("gradsolve.cuda.cuda_rodas5p")
    o0, a0, d0, s0 = _run(dict(S5, fluid=fluid))
    o1, a1, d1, s1 = _run(dict(S5, fluid=fluid, late_switch_tau=2000.0))
    assert s0["ok"] and s1["ok"], (s0, s1)
    assert np.array_equal(a1["tau_switch"][0], [2000.0, 2000.0, 20.0 / 0.05]) and d1.sw.tolist() == [0, 1, 2]
    S0, S1 = np.asarray(o0["S"])[0], np.asarray(o1["S"])[0]            # (N_K, NS, 5)
    assert np.array_equal(S0[2], S1[2])                                 # k >= k_fluid: unchanged
    assert np.all(_rel(S1[:2], S0[:2], axis=1) <= 1e-3), _rel(S1[:2], S0[:2], axis=1)
    n0, n1 = np.asarray(o0["n_acc1"])[0], np.asarray(o1["n_acc1"])[0]
    assert np.all(n1[:2] < n0[:2]) and n1[2] == n0[2]                   # launch 1 stops at 2000 Mpc on the low-k nodes


@pytest.mark.slow
@pytest.mark.parametrize("fluid", ["ncdmfa", "dfa"])
def test_tangent_late_switch(fluid):
    """Two directions that need no table tangents (dtab = 0 is then the exact input): the initial state (dy0 = y0; the system
    is linear in y, so dS must equal S, through launch 1, the projection at 2000 Mpc and launch 2) and k. The drivers pass the table tangents (pre_tangents' dtab), as for the k >= k_fluid nodes."""
    pytest.importorskip("gradsolve.cuda.cuda_rodas5p")
    o0, _, _, s0 = _run(dict(S5, fluid=fluid), nt=2)
    o1, _, _, s1 = _run(dict(S5, fluid=fluid, late_switch_tau=2000.0), nt=2)
    assert s0["ok"] and s1["ok"], (s0, s1)
    S1 = np.asarray(o1["S"])[0]
    d0, d1 = np.asarray(o0["dS"])[:, 0], np.asarray(o1["dS"])[:, 0]     # (NT, N_K, NS, 5)
    assert np.all(np.isfinite(d1))
    assert np.all(_rel(d1[0], S1, axis=1) <= 1e-12), _rel(d1[0], S1, axis=1)   # linearity through the switch
    assert np.array_equal(d0[:, 2], d1[:, 2])                           # k >= k_fluid: unchanged
    r = _rel(d1[1, :2], d0[1, :2], axis=1)                              # (2, 5)
    assert np.all(r <= 5e-3), r
