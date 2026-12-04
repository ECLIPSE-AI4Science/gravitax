"""Float tangent arithmetic of the massive C_l tangent builds (E2E_MNU_TAN_PRECISION_L1 / _L2 -> tan_precision).
Recorder in place of TwoLaunch (no engine): unset / float64 = the default call; mixed / float32 per launch in l1_build / l2_build
(merged with a shared-primal dict only where allowed).
float32_dt64: float32 with dfdt_dot in double, passed through unchanged."""
import pytest

from gravitax.gpu import mnu_e2e as E

ENV = ("E2E_MNU_TAN_PRECISION_L1", "E2E_MNU_TAN_PRECISION_L2", "E2E_MNU_TAN_SHARED_PRIMAL", "E2E_MNU_TAN_CHECK", "E2E_MNU_TAN_FUSE",
       "E2E_MNU_TAN_LAYOUT", "E2E_MNU_TAN_WARP_FIELD", "E2E_MNU_TAN_LATE", "E2E_MNU_TAN_START", "E2E_MNU_TAN_BLOCK_L1", "E2E_MNU_TAN_BLOCK_L2",
       "E2E_MNU_TAN_MAXRREG_L1")
OPTS = dict(n_q=5, l_max_nu=17, fluid=False)


@pytest.fixture
def rec(monkeypatch):
    calls = []

    class Rec:
        def __init__(self, lane, opts, k, **kw):
            calls.append(dict(lane=lane, **kw))

    for n in ENV:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(E.M, "TwoLaunch", Rec)
    monkeypatch.setattr(E, "_DRIVERS", {})
    return calls


def _drv(lane="cl", nt=3):
    return E._driver(lane, OPTS, [1e-3, 1e-2], "cpu", tangents=nt)


def test_unset_and_float64_are_todays_call(rec, monkeypatch):
    assert E._tan_precision({}) == (None, None)
    assert E._tan_precision(dict(E2E_MNU_TAN_PRECISION_L1="float64", E2E_MNU_TAN_PRECISION_L2="float64")) == (None, None)
    _drv()
    assert rec == [dict(lane="cl", device="cpu", tangents=3, build=None)]


def test_the_suggested_env(rec, monkeypatch):
    for k, v in dict(E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_FUSE="1", E2E_MNU_TAN_PRECISION_L1="mixed", E2E_MNU_TAN_PRECISION_L2="float32").items():
        monkeypatch.setenv(k, v)
    _drv()
    r = rec[0]
    assert r["build"] == dict(tan_check="off", fuse_start=True)
    assert r["l1_build"] == dict(tan_precision="mixed") and r["l2_build"] == dict(tan_precision="float32")


@pytest.mark.parametrize("l2", ["float32", "mixed", None])
def test_float32_dt64_passed_through(rec, monkeypatch, l2):
    monkeypatch.setenv("E2E_MNU_TAN_CHECK", "off")
    monkeypatch.setenv("E2E_MNU_TAN_PRECISION_L1", "float32_dt64")
    if l2:
        monkeypatch.setenv("E2E_MNU_TAN_PRECISION_L2", l2)
    assert E._tan_precision() == ("float32_dt64", l2)
    _drv()
    r = rec[0]
    assert r["l1_build"] == dict(tan_precision="float32_dt64")
    assert (r["l2_build"] == dict(tan_precision=l2)) if l2 else ("l2_build" not in r)


def test_one_launch_only(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_CHECK", "off")
    monkeypatch.setenv("E2E_MNU_TAN_PRECISION_L2", "mixed")
    _drv()
    assert rec[0]["l2_build"] == dict(tan_precision="mixed") and "l1_build" not in rec[0]


@pytest.mark.parametrize("env", [dict(E2E_MNU_TAN_PRECISION_L1="mixed"),                                       # no check off
                                 dict(E2E_MNU_TAN_PRECISION_L1="half", E2E_MNU_TAN_CHECK="off"),
                                 dict(E2E_MNU_TAN_PRECISION_L1="float32_dt64"),                               # no check off
                                 dict(E2E_MNU_TAN_PRECISION_L1="float32_dt64", E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_LAYOUT="warp"),
                                 dict(E2E_MNU_TAN_PRECISION_L1="mixed", E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_LAYOUT="warp"),
                                 dict(E2E_MNU_TAN_PRECISION_L2="mixed", E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_SHARED_PRIMAL="1")])
def test_refusals(env):
    with pytest.raises(ValueError):
        E._tan_precision(env)


def test_pk_untouched_and_key(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_CHECK", "off")
    _drv()
    monkeypatch.setenv("E2E_MNU_TAN_PRECISION_L1", "mixed")
    _drv()
    _drv(lane="pk")
    assert len(rec) == 3 and "l1_build" not in rec[0] and rec[1]["l1_build"] == dict(tan_precision="mixed") and "l1_build" not in rec[2]
