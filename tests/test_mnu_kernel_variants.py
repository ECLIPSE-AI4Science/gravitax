"""Kernel variant options of mnu_e2e: the dispatch and the build arguments. The engine's build is replaced by a recorder; the test checks the keyword arguments each launch's build gets, the launch blocks and which build a batch size takes."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from gravitax.gpu import mnu_e2e as ME  # noqa: E402
from gravitax.gpu import mnu_two_launch as M  # noqa: E402


def test_options_parse():
    f = ME._kernel_variant_options
    assert f({}) is None and f({"MNU_KERNEL_LAYOUT": " ", "MNU_KERNEL_L2_PRECISION": ""}) is None
    assert f({"MNU_KERNEL_LAYOUT": "warp"}) == dict(layout="warp", warp_field="matvec", layout_bmax=16, layout_block=((None, 32),), layout_block_l2=None, l1_precision=None, l1_bmin=None, l1_block=None, l1_maxrreg=None)
    assert f({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_WARP_FIELD": "code", "MNU_KERNEL_LAYOUT_BMAX": "32"}) == \
        dict(layout="warp", warp_field="code", layout_bmax=32, layout_block=((None, 32),), layout_block_l2=None, l1_precision=None, l1_bmin=None, l1_block=None, l1_maxrreg=None)
    assert f({"MNU_KERNEL_L2_PRECISION": "float32"}) == dict(l2_precision="float32", l2_bmin=128, l2_block=None, l1_precision=None, l1_bmin=None, l1_block=None, l1_maxrreg=None)
    assert f({"MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BLOCK": "64"})["l2_block"] == 64
    assert f({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK_L2": "32"})["layout_block_l2"] == ((None, 32),)
    assert f({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK_L2": "1:32,16:64"})["layout_block_l2"] == ((1, 32), (16, 64))
    assert f({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BMIN": "64"}) == \
        dict(layout="warp", warp_field="matvec", layout_bmax=16, layout_block=((None, 32),), layout_block_l2=None, l2_precision="float32", l2_bmin=64, l2_block=None, l1_precision=None, l1_bmin=None, l1_block=None, l1_maxrreg=None)
    assert f({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "1:32,16:64"})["layout_block"] == ((1, 32), (16, 64))
    assert f({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "64"})["layout_block"] == ((None, 64),)
    for bad in ({"MNU_KERNEL_LAYOUT_BLOCK_L2": "32"}, {"MNU_KERNEL_L2_BLOCK": "64"}, {"MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BLOCK": "0"},
                {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK_L2": "x"}, {"MNU_KERNEL_LAYOUT_BLOCK": "32"}, {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "16:64,1:32"},
                {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "x"}, {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "32,64"},
                {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "1:0"}, {"MNU_KERNEL_LAYOUT": "soa"}, {"MNU_KERNEL_L2_PRECISION": "float16"}, {"MNU_KERNEL_WARP_FIELD": "matvec"},
                {"MNU_KERNEL_LAYOUT_BMAX": "16"}, {"MNU_KERNEL_L2_BMIN": "128"},
                {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_WARP_FIELD": "x"}, {"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BMAX": "0"},
                {"MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BMIN": "-3"}):
        with pytest.raises(ValueError):
            f(bad)


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    def fake_build_layout(lane, n_q, l_max_nu, fluid, **kw):
        calls.append(dict(fluid=fluid, **kw))
        return SimpleNamespace(D=100 + len(calls), gen=SimpleNamespace(key="k%d" % len(calls)), n_slot=1,
                               residual_check_resolved=kw.get("residual_check"), lane=None, rhs_fingerprint="fp", nt=0, live=False)
    monkeypatch.setattr(M, "build_layout", fake_build_layout)
    monkeypatch.setattr(ME, "_DRIVERS", {})
    return calls


K = np.geomspace(1e-4, 1.0, 149)
OPTS = ME.preset_options()
V = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_L2_PRECISION": "float32"})


def test_default_driver_unchanged(recorder):
    d = ME._driver("cl", OPTS, K, "cuda")
    h1, h2 = recorder
    assert h1["residual_check"] == "normwise_cheap" and h1["maxrregcount"] == 168 and h2["residual_check"] == "normwise_cheap"
    assert not ({"layout", "warp_field", "precision"} & (set(h1) | set(h2)))
    assert d.block == 128 and d.block2 == M.FORWARD_L2_BLOCK
    assert "l2_build" not in d.check() and "engine_build_options" not in d.check()


def test_warp_driver_builds_both_launches_in_warp_layout_at_block_32(recorder):
    d = ME._driver("cl", OPTS, K, "cuda", variant=("warp", V))
    h1, h2 = recorder
    for h in (h1, h2):
        assert h["layout"] == "warp" and h["warp_field"] == "matvec" and h["residual_check"] == "normwise_cheap"
        assert "maxrregcount" not in h and "precision" not in h
    assert d.block == 32 and d.block2 is None and not d.tuned
    chk = d.check()
    assert chk["engine_build_options"] == dict(layout="warp", warp_field="matvec")
    # the launch block of both launches
    assert d.block2 is None and d.block == ME.WARP_BLOCK


def test_float32_on_launch_2_only(recorder):
    d = ME._driver("cl", OPTS, K, "cuda", variant=("l2f32", V))
    h1, h2 = recorder
    assert "precision" not in h1 and h2["precision"] == "float32" and h1["maxrregcount"] == 168 and "maxrregcount" not in h2
    assert "layout" not in h1 and "layout" not in h2
    assert d.block == 128 and d.block2 == M.FORWARD_L2_BLOCK
    assert d.check()["l2_build"] == dict(precision="float32")


def test_variants_do_not_touch_the_other_lanes_or_tangents(recorder):
    with pytest.raises(AssertionError):
        ME._driver("pk", OPTS, K, "cuda", variant=("warp", V))
    with pytest.raises(AssertionError):
        ME._driver("cl", OPTS, K, "cuda", tangents=3, variant=("warp", V))


class _Drv:
    def __init__(self, name):
        self.name = name
        self.block = 128
        self.block2 = None

    def check(self):
        return dict(name=self.name)


def _ms(kvar, monkeypatch):
    monkeypatch.setattr(ME, "_driver", lambda lane, opts, k, dev, tangents=0, variant=None: _Drv(
        "warp" if variant and variant[0] == "warp" else (ME._pt_name(variant[1]) if variant else "default")))
    ms = ME.MassiveSpectra.__new__(ME.MassiveSpectra)
    ms.kvar, ms._drv_var, ms.kernel_used = kvar, {}, {}
    ms.drv_cl, ms.opts, ms.k_cl, ms.device = _Drv("default"), OPTS, K, "cuda"
    ms.check = dict(cl=dict(kernel_variants=dict(options=kvar, builds={})) if kvar else {})
    return ms


def test_dispatch_by_batch_size(monkeypatch):
    ms = _ms(V, monkeypatch)
    got = {B: ms._cl_driver(B).name for B in (1, 16, 17, 64, 127, 128, 512)}
    assert got == {1: "warp", 16: "warp", 17: "default", 64: "default", 127: "default", 128: "l2f32", 512: "l2f32"}
    assert ms.kernel_used == {1: "warp:L1block32:L2block32", 16: "warp:L1block32:L2block32", 17: "default", 64: "default", 127: "default", 128: "l2f32:L2block64", 512: "l2f32:L2block64"}
    assert set(ms.check["cl"]["kernel_variants"]["builds"]) == {"warp", "l2f32"}
    d1 = ms._cl_driver(512)
    assert ms._cl_driver(256) is d1                          # built once


def test_warp_block_by_batch_size(monkeypatch):
    v = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "1:32,16:64"})
    ms = _ms(v, monkeypatch)
    blocks = {B: ms._cl_driver(B).block for B in (1, 2, 16, 17)}
    assert blocks[1] == 32 and blocks[2] == 64 and blocks[16] == 64 and blocks[17] == 128     # 17: not warp, the stub's default block
    assert ms.kernel_used == {1: "warp:L1block32:L2block32", 2: "warp:L1block64:L2block64", 16: "warp:L1block64:L2block64", 17: "default"}
    assert ME._block_for(((1, 32), (16, 64)), 40) == 64 and ME._block_for(((None, 32),), 9) == 32


def test_per_launch_blocks(monkeypatch):
    """The block rule: L1 block 32 at B 1 and 64 at B 16, L2 block 32 at both; float32 L2 at block 64 from B 128."""
    v = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "1:32,16:64", "MNU_KERNEL_LAYOUT_BLOCK_L2": "32",
                                    "MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BLOCK": "64"})
    ms = _ms(v, monkeypatch)
    got = {B: (lambda d: (d.name, d.block, d.block2))(ms._cl_driver(B)) for B in (1, 16, 32, 128, 512)}
    assert got[1] == ("warp", 32, 32) and got[16] == ("warp", 64, 32)
    assert got[32][0] == "default"
    assert got[128] == ("l2f32", 128, 64) and got[512] == ("l2f32", 128, 64)       # launch 1's block: the driver's own (128)
    assert ms.kernel_used[1] == "warp:L1block32:L2block32" and ms.kernel_used[16] == "warp:L1block64:L2block32"
    assert ms.kernel_used[512] == "l2f32:L2block64"
    v2 = ME._kernel_variant_options({"MNU_KERNEL_L2_PRECISION": "float32"})               # L2_BLOCK unset: the launch-2 block
    assert _ms(v2, monkeypatch)._cl_driver(128).block2 == M.FORWARD_L2_BLOCK


def test_dispatch_warp_only_and_off(monkeypatch):
    ms = _ms(ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BMAX": "4"}), monkeypatch)
    assert [ms._cl_driver(B).name for B in (1, 4, 5, 512)] == ["warp", "warp", "default", "default"]
    off = _ms(None, monkeypatch)
    assert [off._cl_driver(B).name for B in (1, 16, 512)] == ["default"] * 3
    assert off._drv_var == {}


# ---- launch 1 knobs: L1 float32, L1 block, L1 register cap

def test_l1_options_parse():
    f = ME._kernel_variant_options
    assert f({"MNU_KERNEL_L1_PRECISION": "float32"}) == dict(l1_precision="float32", l1_bmin=128, l1_block=None, l1_maxrreg=None)
    assert f({"MNU_KERNEL_L1_PRECISION": "float32", "MNU_KERNEL_L1_BMIN": "64"})["l1_bmin"] == 64
    assert f({"MNU_KERNEL_L1_BLOCK": "64"})["l1_block"] == 64 and f({"MNU_KERNEL_L1_MAXRREG": "0"})["l1_maxrreg"] == 0
    assert f({"MNU_KERNEL_L1_MAXRREG": "128"})["l1_maxrreg"] == 128 and f({"MNU_KERNEL_L1_MAXRREG": ""}) is None
    for bad in ({"MNU_KERNEL_L1_BMIN": "128"}, {"MNU_KERNEL_L1_PRECISION": "float16"}, {"MNU_KERNEL_L1_BLOCK": "0"}, {"MNU_KERNEL_L1_BLOCK": "x"},
                {"MNU_KERNEL_L1_MAXRREG": "-1"}, {"MNU_KERNEL_L1_MAXRREG": "x"}, {"MNU_KERNEL_L1_PRECISION": "float32", "MNU_KERNEL_L1_BMIN": "0"}):
        with pytest.raises(ValueError):
            f(bad)


def test_l1_float32_driver_builds_launch_1_in_float32_only(recorder):
    d = ME._driver("cl", OPTS, K, "cuda", variant=("pt", dict(l1p=True, l2p=False, rr=None)))
    h1, h2 = recorder
    assert h1["precision"] == "float32" and h1["maxrregcount"] == 168 and "precision" not in h2 and "maxrregcount" not in h2
    assert d.check()["l1_build"] == dict(precision="float32") and d.block == 128 and d.block2 == M.FORWARD_L2_BLOCK


def test_l1_and_l2_float32_together_and_register_cap(recorder):
    ME._driver("cl", OPTS, K, "cuda", variant=("pt", dict(l1p=True, l2p=True, rr=None)))
    h1, h2 = recorder
    assert h1["precision"] == "float32" and h2["precision"] == "float32" and h1["maxrregcount"] == 168


@pytest.mark.parametrize("rr,expect", [(0, None), (128, 128), (168, 168)])
def test_l1_register_cap(recorder, rr, expect):
    d = ME._driver("cl", OPTS, K, "cuda", variant=("pt", dict(l1p=False, l2p=False, rr=rr)))
    h1, h2 = recorder
    assert h1.get("maxrregcount") == expect and "precision" not in h1 and "maxrregcount" not in h2
    assert d.check()["forward_maxrreg"] == rr and d.block == 128


def test_default_driver_has_no_new_kwargs(recorder):
    d = ME._driver("cl", OPTS, K, "cuda")
    assert "l1_build" not in d.check() and "forward_maxrreg" not in d.check()


def test_l1_dispatch_and_blocks(monkeypatch):
    v = ME._kernel_variant_options({"MNU_KERNEL_LAYOUT": "warp", "MNU_KERNEL_LAYOUT_BLOCK": "1:32,16:64", "MNU_KERNEL_LAYOUT_BLOCK_L2": "32",
                                    "MNU_KERNEL_L2_PRECISION": "float32", "MNU_KERNEL_L2_BLOCK": "64", "MNU_KERNEL_L1_PRECISION": "float32",
                                    "MNU_KERNEL_L1_BMIN": "128", "MNU_KERNEL_L1_BLOCK": "64", "MNU_KERNEL_L1_MAXRREG": "0"})
    ms = _ms(v, monkeypatch)
    got = {B: (lambda d: (d.name, d.block, d.block2))(ms._cl_driver(B)) for B in (1, 16, 32, 127, 128, 512)}
    assert got[1] == ("warp", 32, 32) and got[16] == ("warp", 64, 32)
    assert got[32][0] == "rr0" and got[32][1] == 64 and got[127][0] == "rr0"          # per-thread builds: cap off, L1 block 64
    assert got[128] == ("l1f32+l2f32+rr0", 64, 64) and got[512] == ("l1f32+l2f32+rr0", 64, 64)
    assert ms.kernel_used[128] == "l1f32+l2f32+rr0:L1block64:L2block64" and ms.kernel_used[32] == "rr0:L1block64"


def test_l1_float32_only_dispatch_unset_blocks(monkeypatch):
    ms = _ms(ME._kernel_variant_options({"MNU_KERNEL_L1_PRECISION": "float32", "MNU_KERNEL_L1_BMIN": "128"}), monkeypatch)
    assert [ms._cl_driver(B).name for B in (1, 16, 127, 128, 512)] == ["default", "default", "default", "l1f32", "l1f32"]
    assert ms.kernel_used[128] == "l1f32" and ms.kernel_used[16] == "default"
    # L1 block alone changes only a run argument, and returns to 128 where unset
    ms2 = _ms(ME._kernel_variant_options({"MNU_KERNEL_L1_BLOCK": "64"}), monkeypatch)
    assert ms2._cl_driver(16).block == 64 and ms2.kernel_used[16] == "default:L1block64"


# ---- residual check override and safeguard stats (MNU_KERNEL_RESIDUAL / MNU_KERNEL_SAFEGUARD_STATS)

def test_build_options_parse():
    f = ME._kernel_build_options
    assert f({}) is None and f({"MNU_KERNEL_RESIDUAL": " ", "MNU_KERNEL_SAFEGUARD_STATS": "0"}) is None
    assert f({"MNU_KERNEL_RESIDUAL": "off"}) == dict(residual="off", safeguard_stats=False, rsa=False, l3_block=128)
    assert f({"MNU_KERNEL_SAFEGUARD_STATS": "1"}) == dict(residual=None, safeguard_stats=True, rsa=False, l3_block=128)
    assert f({"MNU_KERNEL_RSA": "1"}) == dict(residual=None, safeguard_stats=False, rsa=True, l3_block=128, rsa_bmin=1) and f({"MNU_KERNEL_RSA": "0"}) is None
    assert f({"MNU_KERNEL_RSA": "1", "MNU_KERNEL_RSA_BMIN": "64"})["rsa_bmin"] == 64
    assert f({"MNU_KERNEL_RSA": "1", "MNU_KERNEL_L3_BLOCK": "64"})["l3_block"] == 64
    for bad_rsa in ({"MNU_KERNEL_RSA": "2"}, {"MNU_KERNEL_L3_BLOCK": "64"}, {"MNU_KERNEL_RSA": "1", "MNU_KERNEL_L3_BLOCK": "0"}):
        with pytest.raises(ValueError):
            f(bad_rsa)
    assert f({"MNU_KERNEL_RESIDUAL": "componentwise", "MNU_KERNEL_SAFEGUARD_STATS": "1"}) == dict(residual="componentwise", safeguard_stats=True, rsa=False, l3_block=128)
    for bad in ({"MNU_KERNEL_RESIDUAL": "normwise"}, {"MNU_KERNEL_RESIDUAL": "Off"}, {"MNU_KERNEL_SAFEGUARD_STATS": "yes"}):
        with pytest.raises(ValueError):
            f(bad)


@pytest.mark.parametrize("res", ["off", "componentwise", "normwise_cheap"])
def test_residual_override_reaches_both_builds_and_the_guard_accepts_it(recorder, monkeypatch, res):
    monkeypatch.setenv("MNU_KERNEL_RESIDUAL", res)
    d = ME._driver("cl", OPTS, K, "cuda")                     # the guard ran inside _driver: no RuntimeError
    h1, h2 = recorder
    assert h1["residual_check"] == res and h2["residual_check"] == res and "safeguard_stats" not in h1
    assert d.check()["launch1"]["residual_check"] == res


def test_guard_still_refuses_a_registry_default_when_unset(recorder):
    drv = ME._driver("cl", OPTS, K, "cuda")                   # unset: normwise_cheap, accepted
    assert drv.check()["launch1"]["residual_check"] == "normwise_cheap"

    class _Bad:
        def check(self):
            return dict(options=dict(ME.SETTING_4), launch1=dict(residual_check="componentwise", key="x"), launch2=dict(residual_check="normwise_cheap", key="y"))
    with pytest.raises(RuntimeError, match="not the default"):
        ME._check_cl_build(_Bad())
    with pytest.raises(RuntimeError, match="requested"):       # an override is enforced exactly, too
        ME._check_cl_build(_Bad(), requested="off")


def test_safeguard_stats_is_a_build_kwarg_of_every_forward_build(recorder, monkeypatch):
    monkeypatch.setenv("MNU_KERNEL_SAFEGUARD_STATS", "1")
    d = ME._driver("cl", OPTS, K, "cuda")
    ME._driver("cl", OPTS, K, "cuda", variant=("warp", V))
    ME._driver("cl", OPTS, K, "cuda", variant=("pt", dict(l1p=True, l2p=True, rr=None)))
    assert len(recorder) == 6 and all(c.get("safeguard_stats") is True for c in recorder)
    assert d.check()["safeguard_stats"] is True and d.safeguard_stats


def test_override_changes_the_driver_cache_key(recorder, monkeypatch):
    a = ME._driver("cl", OPTS, K, "cuda")
    monkeypatch.setenv("MNU_KERNEL_RESIDUAL", "off")
    b = ME._driver("cl", OPTS, K, "cuda")
    assert a is not b and len(recorder) == 4


def test_lmax_nu_massless_reaches_both_builds_and_the_driver_cache_key(recorder):
    a = ME._driver("cl", OPTS, K, "cuda")
    assert [c["lmaxnr"] for c in recorder] == [None, None]
    b = ME._driver("cl", dict(OPTS, lmax_nu_massless=15), K, "cuda")
    assert b is not a and [c["lmaxnr"] for c in recorder] == [None, None, 15, 15]
    assert ME._driver("cl", OPTS, K, "cuda") is a and len(recorder) == 4


def test_unset_builds_carry_neither_option(recorder):
    ME._driver("cl", OPTS, K, "cuda")
    assert not any("safeguard_stats" in c for c in recorder) and all(c["residual_check"] == "normwise_cheap" for c in recorder)


def test_safeguard_summary():
    cnt = np.zeros((6, 9), np.int32)
    cnt[1, 2] = 3; cnt[1, 7] = 1; cnt[4, 0] = 2; cnt[5, 8] = 5
    tf = np.array([np.nan, 12.5, np.nan, np.nan, 3.25, np.nan])
    s = ME._safeguard_summary(dict(stats1=dict(counts=cnt, t_first=tf), stats2=None))
    l1 = s["launch1"]
    assert "launch2" not in s and l1["n"] == 6 and l1["residual_rejections_by_stage"] == [2, 0, 3, 0, 0, 0, 0, 1]
    assert l1["residual_rejections"] == 6 and l1["pivot_rejections"] == 5 and l1["trajectories_with_residual_rejection"] == 2 and l1["t_first_residual_min"] == 3.25
    assert ME._safeguard_summary(dict(stats1=None, stats2=None)) is None
    assert {"stats1", "stats2"} <= set(ME._diag({"status1": 1, "stats1": 3}))
