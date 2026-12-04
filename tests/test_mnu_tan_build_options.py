"""Opt-in tangent build options of the massive C_l tangent builds (mnu_e2e._tan_build_options).
Recorder in place of TwoLaunch: the build keywords and blocks of each option."""
import pytest

from gravitax.gpu import mnu_e2e as E

TAN_ENV = ("E2E_MNU_TAN_CHECK", "E2E_MNU_TAN_FUSE", "E2E_MNU_TAN_LAYOUT", "E2E_MNU_TAN_WARP_FIELD",
           "E2E_MNU_TAN_BLOCK_L1", "E2E_MNU_TAN_BLOCK_L2", "E2E_MNU_TAN_MAXRREG_L1")


@pytest.fixture
def rec(monkeypatch):
    calls = []

    class Rec:
        def __init__(self, lane, opts, k, **kw):
            calls.append(dict(lane=lane, **kw))

    for n in TAN_ENV:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(E.M, "TwoLaunch", Rec)
    monkeypatch.setattr(E, "_DRIVERS", {})
    return calls


OPTS = dict(n_q=5, l_max_nu=17, fluid=False)


def _drv(lane="cl", nt=3):
    return E._driver(lane, OPTS, [1e-3, 1e-2], "cpu", tangents=nt)


def test_unset_is_todays_call(rec):
    assert E._tan_build_options({}) == {}
    _drv()
    assert rec == [dict(lane="cl", device="cpu", tangents=3, build=None)]


def test_check_fuse(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_CHECK", "off")
    monkeypatch.setenv("E2E_MNU_TAN_FUSE", "1")
    _drv()
    assert rec[0]["build"] == dict(tan_check="off", fuse_start=True)
    assert "block" not in rec[0]


def test_check_fuse_keeps_blocks(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_FUSE", "1")
    monkeypatch.setenv("E2E_MNU_TAN_BLOCK_L1", "32")
    monkeypatch.setenv("E2E_MNU_TAN_BLOCK_L2", "8")
    _drv()
    assert rec[0]["build"] == dict(fuse_start=True)
    assert (rec[0]["block"], rec[0]["block2"], rec[0]["maxrreg_l1"]) == (32, 8, None)


def test_warp(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_LAYOUT", "warp")
    _drv()
    assert rec[0]["build"] == dict(layout="warp", warp_field="matvec")
    assert (rec[0]["block"], rec[0]["block2"]) == (32, 32) and "maxrreg_l1" not in rec[0]


def test_warp_needs_whole_warps(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_LAYOUT", "warp")
    monkeypatch.setenv("E2E_MNU_TAN_BLOCK_L2", "8")
    with pytest.raises(ValueError):
        _drv()


def test_forward_and_pk_untouched(rec, monkeypatch):
    monkeypatch.setenv("E2E_MNU_TAN_FUSE", "1")
    _drv(lane="pk", nt=3)
    assert rec[0]["build"] is None


@pytest.mark.parametrize("env", [dict(E2E_MNU_TAN_CHECK="first"), dict(E2E_MNU_TAN_FUSE="yes"), dict(E2E_MNU_TAN_LAYOUT="thread"),
                                 dict(E2E_MNU_TAN_WARP_FIELD="matvec")])
def test_bad_values_raise(env):
    with pytest.raises(ValueError):
        E._tan_build_options(env)
