"""Opt-in knobs of the forward C_l kernel: MNU_KERNEL_WARP_PRECISION, MNU_KERNEL_WARP_VM,
MNU_KERNEL_L1_WARP_MAXRREG, MNU_KERNEL_L1_SAVES_U, MNU_KERNEL_L3_PRECISION, MNU_KERNEL_L3_BLOCK as a per-batch rule, MNU_KERNEL_JIT_RUN.

As test_mnu_kernel_variants.py: the engine's build is replaced by a recorder (no compiler), so the test checks what GRAVITAX asks of
the engine (build keyword arguments, run blocks, which build a batch takes) and that nothing changes when no new knob is set.
The jit dispatch of TwoLaunch.run is checked on a stub _run (CPU)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
from gravitax.gpu import mnu_e2e as ME  # noqa: E402
from gravitax.gpu import mnu_two_launch as M  # noqa: E402

K = np.geomspace(1e-4, 1.0, 149)
OPTS = ME.preset_options()
NEW_VARIANT_KEYS = {"warp_precision", "warp_vm", "l1_warp_maxrreg", "l1_saves_u"}
NEW_BUILD_KEYS = {"l3_block_rule", "l3_precision", "jit_run"}


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def fake_build_layout(lane, n_q, l_max_nu, fluid, **kw):
        calls.append(dict(fluid=fluid, **kw))
        return SimpleNamespace(D=100 + len(calls), gen=SimpleNamespace(key="k%d" % len(calls)), n_slot=1,
                               residual_check_resolved=kw.get("residual_check"), lane=None, rhs_fingerprint="fp", nt=0, live=False)
    monkeypatch.setattr(M, "build_layout", fake_build_layout)
    monkeypatch.setattr(ME, "_DRIVERS", {})
    monkeypatch.setattr(ME, "_engine_build_parameters", lambda: None)      # the fake engine takes every option
    return calls


@pytest.fixture
def tl_recorder(monkeypatch):
    """TwoLaunch replaced by a recorder of its constructor's keyword arguments (launch 3 needs real RSA tables otherwise)."""
    made = []

    class _TL:
        def __init__(self, lane, opts, k, **kw):
            self.kw, self.jit_run, self.block, self.block2, self.block3 = kw, False, kw.get("block", 128), None, kw.get("block3", 128)
            made.append(self)

        def check(self):
            return dict(options=dict(OPTS), launch1=dict(residual_check="normwise_cheap", key="a"),
                        launch2=dict(residual_check="normwise_cheap", key="b"))
    monkeypatch.setattr(M, "TwoLaunch", _TL)
    monkeypatch.setattr(ME, "_DRIVERS", {})
    monkeypatch.setattr(ME, "_check_cl_build", lambda *a, **k: None)
    return made


def test_unset_knobs_leave_the_option_dicts_as_today():
    assert ME._kernel_variant_options({}) is None and ME._kernel_build_options({}) is None
    for env in ({"MNU_KERNEL_LAYOUT": "warp"}, {"MNU_KERNEL_L2_PRECISION": "float32"}, {"MNU_KERNEL_L1_PRECISION": "float32"},
                {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "1:32,16:96", "MNU_KERNEL_LAYOUT_BLOCK_L2": "1:32,16:64",
                 "MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BLOCK": "128"}):
        assert not NEW_VARIANT_KEYS & set(ME._kernel_variant_options(env))
    for env in ({"MNU_KERNEL_RSA": "1"}, {"MNU_KERNEL_RSA": "1", "MNU_KERNEL_L3_BLOCK": "64"}, {"MNU_KERNEL_RESIDUAL": "off"}):
        assert not NEW_BUILD_KEYS & set(ME._kernel_build_options(env))
    assert ME._kernel_build_options({"MNU_KERNEL_RSA": "1", "MNU_KERNEL_L3_BLOCK": "64"})["l3_block"] == 64


def test_new_variant_knobs_parse():
    f = ME._kernel_variant_options
    w = {"MNU_KERNEL_LAYOUT": "warp"}
    v = f(dict(w, MNU_KERNEL_WARP_PRECISION="float32", MNU_KERNEL_WARP_VM="recompute", MNU_KERNEL_L1_WARP_MAXRREG="168"))
    assert v["warp_precision"] == "float32" and v["warp_vm"] == "recompute" and v["l1_warp_maxrreg"] == 168 and v["layout"] == "warp"
    s = f({"MNU_KERNEL_L1_SAVES_U": "local"})
    assert s == dict(l1_precision=None, l1_bmin=None, l1_block=None, l1_maxrreg=None, l1_saves_u="local")
    for bad in ({"MNU_KERNEL_WARP_PRECISION": "float32"}, {"MNU_KERNEL_WARP_VM": "recompute"}, {"MNU_KERNEL_L1_WARP_MAXRREG": "168"},
                dict(w, MNU_KERNEL_WARP_PRECISION="float16"), dict(w, MNU_KERNEL_WARP_VM="store"), dict(w, MNU_KERNEL_L1_WARP_MAXRREG="0"),
                dict(w, MNU_KERNEL_L1_WARP_MAXRREG="x"), {"MNU_KERNEL_L1_SAVES_U": "stepper"}):
        with pytest.raises(ValueError):
            f(bad)


def test_new_build_knobs_parse():
    f = ME._kernel_build_options
    r = {"MNU_KERNEL_RSA": "1"}
    o = f(dict(r, MNU_KERNEL_L3_BLOCK="16:64,512:256", MNU_KERNEL_L3_PRECISION="float32"))
    assert o["l3_block_rule"] == ((16, 64), (512, 256)) and o["l3_block"] == 128 and o["l3_precision"] == "float32"
    assert f({"MNU_KERNEL_JIT_RUN": "1"}) == dict(residual=None, safeguard_stats=False, rsa=False, l3_block=128, jit_run=True)
    assert f({"MNU_KERNEL_JIT_RUN": "0"}) is None
    for bad in ({"MNU_KERNEL_L3_BLOCK": "16:64"}, dict(r, MNU_KERNEL_L3_BLOCK="512:256,16:64"), dict(r, MNU_KERNEL_L3_BLOCK="64,256"),
                dict(r, MNU_KERNEL_L3_BLOCK="16:0"), {"MNU_KERNEL_L3_PRECISION": "float32"}, dict(r, MNU_KERNEL_L3_PRECISION="float64"),
                {"MNU_KERNEL_JIT_RUN": "yes"}):
        with pytest.raises(ValueError):
            f(bad)


def test_warp_knobs_reach_the_warp_builds(recorder):
    v = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_WARP_PRECISION": "float32", "MNU_KERNEL_WARP_VM": "recompute",
                                    "MNU_KERNEL_L1_WARP_MAXRREG": "168"})
    ME._driver("cl", OPTS, K, "cuda", variant=("warp", v))
    h1, h2 = recorder
    for c in (h1, h2):
        assert c["layout"] == "warp" and c["precision"] == "float32" and c["warp_vm"] == "recompute"
    assert h1["maxrregcount"] == 168 and "maxrregcount" not in h2


def test_warp_vm_refused_by_an_engine_without_the_option(recorder, monkeypatch):
    """MNU_KERNEL_WARP_VM is passed to the engine's build when the engine accepts the option."""
    v = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_WARP_VM": "recompute"})
    monkeypatch.setattr(ME, "_engine_build_parameters", lambda: {"layout", "warp_field", "precision"})
    with pytest.raises(ValueError, match="not available in this release"):
        ME._driver("cl", OPTS, K, "cuda", variant=("warp", v))
    assert recorder == []
    monkeypatch.setattr(ME, "_engine_build_parameters", lambda: {"layout", "warp_field", "precision", "warp_vm"})
    ME._driver("cl", OPTS, K, "cuda", variant=("warp", v))
    assert all(c["warp_vm"] == "recompute" for c in recorder) and len(recorder) == 2


def test_warp_without_new_knobs_builds_as_today(recorder):
    v = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp"})
    ME._driver("cl", OPTS, K, "cuda", variant=("warp", v))
    for c in recorder:
        assert not {"precision", "warp_vm", "maxrregcount"} & set(c)


def test_new_warp_knobs_change_the_driver_cache_key(recorder):
    v0 = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp"})
    v1 = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_WARP_PRECISION": "float32"})
    a = ME._driver("cl", OPTS, K, "cuda", variant=("warp", v0))
    b = ME._driver("cl", OPTS, K, "cuda", variant=("warp", v1))
    assert a is not b and ME._driver("cl", OPTS, K, "cuda", variant=("warp", v0)) is a and len(recorder) == 4


@pytest.mark.parametrize("l1p", [False, True])
def test_l1_saves_u_reaches_launch_1_only(recorder, l1p):
    ME._driver("cl", OPTS, K, "cuda", variant=("pt", dict(l1p=l1p, l2p=False, rr=None, su="local")))
    h1, h2 = recorder
    assert h1["saves_u"] == "local" and "saves_u" not in h2
    assert (h1.get("precision") == "float32") == l1p and "precision" not in h2


def test_l1_saves_u_dispatch(monkeypatch):
    seen = []
    monkeypatch.setattr(ME, "_driver", lambda lane, opts, k, dev, tangents=0, variant=None: seen.append(variant) or SimpleNamespace(
        block=128, block2=None, check=lambda: {}))
    ms = ME.MassiveSpectra.__new__(ME.MassiveSpectra)
    v = ME._kernel_variant_options({"MNU_KERNEL_L1_SAVES_U": "local", "MNU_KERNEL_L1_PRECISION": "float32", "MNU_KERNEL_L1_BMIN": "128"})
    ms.kvar, ms._drv_var, ms.kernel_used = v, {}, {}
    ms.drv_cl, ms.opts, ms.k_cl, ms.device = SimpleNamespace(block=128, block2=None), OPTS, K, "cuda"
    ms.check = dict(cl=dict(kernel_variants=dict(options=v, builds={})))
    ms._cl_driver(64), ms._cl_driver(512)
    assert ms.kernel_used == {64: "sulocal", 512: "l1f32+sulocal"}
    assert [s[1]["su"] for s in seen] == ["local", "local"] and [s[1]["l1p"] for s in seen] == [False, True]


def test_l3_precision_and_jit_run_reach_twolaunch(tl_recorder, monkeypatch):
    monkeypatch.setenv("MNU_KERNEL_RSA", "1")
    monkeypatch.setenv("MNU_KERNEL_L3_PRECISION", "float32")
    monkeypatch.setenv("MNU_KERNEL_JIT_RUN", "1")
    d = ME._driver("cl", OPTS, K, "cuda")
    assert d.kw["rsa"] is True and d.kw["l3_build"] == dict(precision="float32") and d.jit_run is True
    monkeypatch.delenv("MNU_KERNEL_L3_PRECISION")
    monkeypatch.delenv("MNU_KERNEL_JIT_RUN")
    e = ME._driver("cl", OPTS, K, "cuda")
    assert e is not d and "l3_build" not in e.kw and e.jit_run is False


def test_l3_block_rule_per_batch():
    ms = ME.MassiveSpectra.__new__(ME.MassiveSpectra)
    ms._rsa_bmin, ms._l3_rule, ms.kernel_used = 16, ((16, 64), (512, 256)), {}
    drv = SimpleNamespace(h3=object(), rsa_on=True, block3=128)
    got = {}
    for B in (1, 16, 128, 512, 1024):
        ms.kernel_used[B] = ""
        ms._rsa_gate(drv, B)
        got[B] = (drv.rsa_on, drv.block3)
    assert got[1] == (False, 128) and got[16] == (True, 64) and got[128] == (True, 256) and got[512] == (True, 256) and got[1024] == (True, 256)
    assert ms.kernel_used[16] == ":rsa:L3block64" and ms.kernel_used[1] == ":rsa_off(B<16)"
    ms2 = ME.MassiveSpectra.__new__(ME.MassiveSpectra)       # no rule: block3 untouched
    ms2._rsa_bmin, ms2.kernel_used = 16, {16: ""}
    d2 = SimpleNamespace(h3=object(), rsa_on=True, block3=128)
    ms2._rsa_gate(d2, 16)
    assert d2.block3 == 128 and ms2.kernel_used[16] == ":rsa"


def _stub_twolaunch(jit_run):
    t = M.TwoLaunch.__new__(M.TwoLaunch)
    t.jit_run, t._jit_runs, t.nt, t.record, t.device = jit_run, {}, 0, False, "cpu"
    t.rsa_on, t.block, t.block2, t.block3 = True, 64, 32, 128
    traces = []

    def _run(inp, tan=None):
        traces.append(t.block)
        return dict(S=inp["x"] * 2.0 + t.block, pattern=dict(launch1=jnp.zeros(3, jnp.int32)), status2=None)
    t._run = _run
    return t, traces


def test_jit_run_dispatch_same_values_one_trace_per_blocks():
    x = dict(x=jnp.arange(5.0))
    t0, tr0 = _stub_twolaunch(False)
    e = t0.run(x)
    t0.run(x)
    assert len(tr0) == 2                                       # eager: _run every call
    t1, tr1 = _stub_twolaunch(True)
    j = t1.run(x)
    t1.run(x)
    assert np.array_equal(np.asarray(j["S"]), np.asarray(e["S"])) and j["status2"] is None and len(tr1) == 1
    t1.block = 96                                              # another block: another executable
    t1.run(x)
    assert len(tr1) == 2 and set(t1._jit_runs) == {(True, 64, 32, 128), (True, 96, 32, 128)}
    assert t1.run(x, tan=dict(a=1)) is not None and len(tr1) == 3     # a tangent input never takes the jit