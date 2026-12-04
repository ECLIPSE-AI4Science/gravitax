"""Residual check of the massive C_l tangent builds (E2E_MNU_TAN_RESIDUAL). Recorder in place of TwoLaunch:
unset = the default call; set = residual_check in TwoLaunch's build (both launches), composed with the other tangent options."""
import pytest

from gravitax.gpu import mnu_e2e as E

ENV = ("E2E_MNU_TAN_RESIDUAL", "E2E_MNU_TAN_CHECK", "E2E_MNU_TAN_FUSE", "E2E_MNU_TAN_LAYOUT", "E2E_MNU_TAN_WARP_FIELD", "E2E_MNU_TAN_LATE",
       "E2E_MNU_TAN_START", "E2E_MNU_TAN_SHARED_PRIMAL", "E2E_MNU_TAN_BLOCK_L1", "E2E_MNU_TAN_BLOCK_L2", "E2E_MNU_TAN_MAXRREG_L1")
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
    _drv()
    assert rec == [dict(lane="cl", device="cpu", tangents=3, build=None)]


@pytest.mark.parametrize("v", ["normwise_cheap", "componentwise", "off"])
def test_value_reaches_both_launches(rec, monkeypatch, v):
    monkeypatch.setenv("E2E_MNU_TAN_RESIDUAL", v)
    _drv()
    assert rec[0]["build"] == dict(residual_check=v) and "l1_build" not in rec[0] and "l2_build" not in rec[0]


def test_composes_with_check_fuse(rec, monkeypatch):
    for k, v in dict(E2E_MNU_TAN_RESIDUAL="normwise_cheap", E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_FUSE="1").items():
        monkeypatch.setenv(k, v)
    _drv()
    assert rec[0]["build"] == dict(tan_check="off", fuse_start=True, residual_check="normwise_cheap")


def test_refusal_pk_and_key(rec, monkeypatch):
    with pytest.raises(ValueError):
        E._tan_build_options(dict(E2E_MNU_TAN_RESIDUAL="normwise"))
    _drv()
    monkeypatch.setenv("E2E_MNU_TAN_RESIDUAL", "normwise_cheap")
    _drv()
    _drv(lane="pk")
    assert len(rec) == 3 and rec[0]["build"] is None and rec[1]["build"] == dict(residual_check="normwise_cheap") and rec[2]["build"] is None
