"""Shared-primal massive C_l tangent builds (mnu_e2e E2E_MNU_TAN_SHARED_PRIMAL). Recorder in place of TwoLaunch (no engine):
unset = the default call; 1 / l1 / l2 = shared_primal=True in both launches' build / launch 1's l1_build / launch 2's l2_build; composes with
the other tangent options; not combined with the warp layout; other builds and P(k) untouched."""
import pytest

from gravitax.gpu import mnu_e2e as E

ENV = ("E2E_MNU_TAN_SHARED_PRIMAL", "E2E_MNU_TAN_CHECK", "E2E_MNU_TAN_FUSE", "E2E_MNU_TAN_LAYOUT", "E2E_MNU_TAN_WARP_FIELD", "E2E_MNU_TAN_LATE",
       "E2E_MNU_TAN_START", "E2E_MNU_TAN_BLOCK_L1", "E2E_MNU_TAN_BLOCK_L2", "E2E_MNU_TAN_MAXRREG_L1")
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


def test_unset_is_todays_call(rec):
    assert E._tan_shared_primal({}) is None and E._tan_shared_primal(dict(E2E_MNU_TAN_SHARED_PRIMAL="0")) is None
    _drv()
    assert rec == [dict(lane="cl", device="cpu", tangents=3, build=None)]


@pytest.mark.parametrize("v,where", [("1", "build"), ("l1", "l1_build"), ("l2", "l2_build")])
def test_modes(rec, monkeypatch, v, where):
    monkeypatch.setenv("E2E_MNU_TAN_SHARED_PRIMAL", v)
    _drv()
    r = rec[0]
    assert r[where] == dict(shared_primal=True)
    if where != "build":
        assert r["build"] is None
    for other in {"l1_build", "l2_build"} - {where}:
        assert other not in r


def test_composes_with_late_check_fuse_blocks(rec, monkeypatch):
    for k, v in dict(E2E_MNU_TAN_SHARED_PRIMAL="1", E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_FUSE="1", E2E_MNU_TAN_LATE="1",
                     E2E_MNU_TAN_START="h:2e-3,tau_reion:0.02", E2E_MNU_TAN_BLOCK_L1="32", E2E_MNU_TAN_BLOCK_L2="32").items():
        monkeypatch.setenv(k, v)
    _drv()
    r = rec[0]
    assert r["build"] == dict(tan_check="off", fuse_start=True, tan_late=True, shared_primal=True)
    assert (r["block"], r["block2"]) == (32, 32)


def test_l1_keeps_blocks(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_SHARED_PRIMAL", "l1")
    monkeypatch.setenv("E2E_MNU_TAN_BLOCK_L1", "32")
    monkeypatch.setenv("E2E_MNU_TAN_BLOCK_L2", "8")
    _drv()
    r = rec[0]
    assert r["l1_build"] == dict(shared_primal=True) and (r["block"], r["block2"], r["maxrreg_l1"]) == (32, 8, None)


def test_warp_refused(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_SHARED_PRIMAL", "1")
    monkeypatch.setenv("E2E_MNU_TAN_LAYOUT", "warp")
    with pytest.raises(ValueError):
        _drv()


def test_pk_and_bad_value(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_SHARED_PRIMAL", "1")
    _drv(lane="pk")
    assert rec[0]["build"] is None and "l1_build" not in rec[0]
    with pytest.raises(ValueError):
        E._tan_shared_primal(dict(E2E_MNU_TAN_SHARED_PRIMAL="yes"))


def test_driver_cache_key_separates(rec, monkeypatch):
    _drv()
    monkeypatch.setenv("E2E_MNU_TAN_SHARED_PRIMAL", "1")
    _drv()
    assert len(rec) == 2          # a new TwoLaunch, not the cached per-thread one