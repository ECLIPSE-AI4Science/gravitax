"""mnu_e2e / mnu_two_launch records of the opt-in RSA third launch, without a GPU: _diag carries launch 3's
statuses only when present, and summarise counts launch 3."""
import numpy as np

from gravitax.gpu import mnu_e2e as ME
from gravitax.gpu import mnu_two_launch as M


def _out(with3):
    B, nk, nsw = 2, 5, 2
    o = dict(status1=np.zeros((B, nk), int), n_acc1=np.full((B, nk), 10), n_rej1=np.ones((B, nk), int),
             status2=np.full((B, nsw), 4), n_acc2=np.full((B, nsw), 7), n_rej2=np.zeros((B, nsw), int),
             pattern=dict(launch1=[0, 0, 0], launch2=[0, 0, 0]))
    if with3:
        o.update(status3=np.full((B, nsw), 4), n_acc3=np.full((B, nsw), 3), n_rej3=np.zeros((B, nsw), int))
        o["pattern"]["launch3"] = [0, 0, 0]
    return o


def test_diag_default_unchanged():
    d = ME._diag(_out(False))
    assert set(d) == {"status1", "status2", "n_acc1", "n_rej1", "n_acc2", "n_rej2", "pattern", "tstatus1", "tstatus2", "stats1", "stats2",
                      "bad1", "bad2"}   # bad1 / bad2: the per-mode window checks


def test_diag_and_summary_carry_launch3():
    d = ME._diag(_out(True))
    assert {"status3", "n_acc3", "n_rej3"} <= set(d)
    s = M.summarise(d)
    assert s["launch3"]["attempts_sum"] == 12 and s["launch3"]["n"] == 4 and s["ok"]
    s0 = M.summarise(ME._diag(_out(False)))
    assert "launch3" not in s0 and s0["ok"]


def test_build_options_rsa_bmin():
    import pytest
    f = ME._kernel_build_options
    assert f({}) is None                                                               # nothing set: the default builds
    assert f({"MNU_KERNEL_RESIDUAL": "off"}) is None                                   # not a knob of the C_l route: not read
    assert f({"MNU_KERNEL_RSA": "1"})["rsa_bmin"] == 1                                 # default: every batch
    assert f({"MNU_KERNEL_RSA": "1", "MNU_KERNEL_RSA_BMIN": "16"})["rsa_bmin"] == 16
    for bad in ({"MNU_KERNEL_RSA_BMIN": "16"}, {"MNU_KERNEL_RSA": "1", "MNU_KERNEL_RSA_BMIN": "0"},
                {"MNU_KERNEL_RSA": "1", "MNU_KERNEL_RSA_BMIN": "x"}):
        with pytest.raises(ValueError, match="MNU_KERNEL_RSA_BMIN"):
            f(bad)


def test_rsa_gate_per_batch():
    from types import SimpleNamespace as NS
    ms = NS(_rsa_bmin=16, kernel_used={})
    drv = NS(h3=object(), rsa_on=True)
    for B, on in ((1, False), (15, False), (16, True), (512, True)):
        ms.kernel_used[B] = "default"
        ME.MassiveSpectra._rsa_gate(ms, drv, B)
        assert drv.rsa_on is on and ms.kernel_used[B].endswith(":rsa" if on else ":rsa_off(B<16)"), (B, ms.kernel_used[B])
    plain = NS(h3=None)                                                                 # a driver without launch 3
    ms.kernel_used[1] = "default"
    ME.MassiveSpectra._rsa_gate(ms, plain, 1)
    assert ms.kernel_used[1] == "default" and not hasattr(plain, "rsa_on")


def test_two_launch_gate_in_source():
    import inspect
    src = inspect.getsource(M.TwoLaunch._run)
    assert src.count("if self.h3 is not None and self.rsa_on:") == 2
