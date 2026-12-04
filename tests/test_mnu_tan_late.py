"""Late-start derivatives on the massive route (E2E_MNU_TAN_LATE / E2E_MNU_TAN_START).
Checks the build options, launch 1's start array (values, order), that it reaches launch 1's prepare and only it, and run_split."""
import numpy as np
import pytest
import jax.numpy as jnp

from gravitax.gpu import mnu_e2e as E
from gravitax.gpu import mnu_two_launch as M

KD = ("omega_b_h2", "omega_c_h2", "h", "tau_reion", "mnu")


def test_unset_is_today():
    assert E._tan_build_options({}) == {}
    assert E.tan_start_launch1(KD, [0.022], [0.12], 4, {}) is None


def test_build_option_and_refusals():
    assert E._tan_build_options(dict(E2E_MNU_TAN_LATE="1")) == dict(tan_late=True)
    assert E._tan_build_options(dict(E2E_MNU_TAN_LATE="1", E2E_MNU_TAN_CHECK="off", E2E_MNU_TAN_FUSE="1")) == dict(tan_check="off", fuse_start=True, tan_late=True)
    for env in (dict(E2E_MNU_TAN_LATE="1", E2E_MNU_TAN_LAYOUT="warp"), dict(E2E_MNU_TAN_START="h:5e-5"), dict(E2E_MNU_TAN_LATE="2")):
        with pytest.raises(ValueError):
            E._tan_build_options(env)
    for spec in ("n_s:0.01", "h:0", "h:5e-5,h:1e-4"):
        with pytest.raises(ValueError):
            E._tan_start_spec(dict(E2E_MNU_TAN_LATE="1", E2E_MNU_TAN_START=spec))


def test_start_array():
    env = dict(E2E_MNU_TAN_LATE="1", E2E_MNU_TAN_START="h:5e-5,tau_reion:0.02")
    ob, oc, nk = np.array([0.021, 0.023]), np.array([0.11, 0.13]), 3
    ts = E.tan_start_launch1(KD, ob, oc, nk, env)
    assert ts.shape == (5, 6)
    assert np.all(np.isneginf(ts[[0, 1, 4]]))
    for b in range(2):
        om = ob[b] + oc[b]
        assert np.all(ts[2, b * nk:(b + 1) * nk] == E.tan_tau_of_a(5e-5, om))
        assert np.all(ts[3, b * nk:(b + 1) * nk] == E.tan_tau_of_a(0.02, om))
        t = E.tan_tau_of_a(0.02, om)
        assert abs(om / (4 * 2997.92458 ** 2) * t * t + np.sqrt(4.18e-5) / 2997.92458 * t - 0.02) < 1e-14
    assert 21.0 < E.tan_tau_of_a(5e-5, 0.14175) < 23.5
    nt3 = E.tan_start_launch1(("omega_b_h2", "omega_c_h2", "h"), ob, oc, nk, env)
    assert nt3.shape == (3, 6) and np.all(np.isneginf(nt3[:2])) and np.all(np.isfinite(nt3[2]))


class _Stop(Exception):
    pass


def _drv(nt, nk=3, nvar1=4):
    d = object.__new__(M.TwoLaunch)
    d.n_k, d.nvar1, d.nt, d.h1, d.record = nk, nvar1, nt, object(), False
    d.l0 = d.h0 = None          # as TwoLaunch.__init__ does when the opt-in early launch 0 is off
    return d


def _inputs(B, nk=3, ns=5, nt=2, nvar1=4):
    inp = dict(tab=np.zeros((B, 6)), p=np.zeros((B, nk, 8)), y0=np.zeros((B, nk, nvar1)), src_tab=np.zeros((B, ns, 7)),
               t_save=np.linspace(1.0, 10.0, ns), live=None, t0=np.full(nk, 1e-3), t_end=np.full(B, 10.0),
               tau_switch=np.full((B, nk), 5.0), rtol=np.ones(nk), atol=np.ones(nk))
    tan = dict(dtab=np.zeros((nt, B, 6)), dp=np.zeros((nt, B, nk, 8)), dy0=np.zeros((nt, B, nk, nvar1)), dsrc=np.zeros((nt, B, ns, 7)), dt_save=None)
    return inp, tan


@pytest.mark.parametrize("given", [False, True])
def test_launch1_gets_tan_start(given):
    B, nk = 2, 3
    d = _drv(2, nk)
    cap = {}

    def prep(h, *a, **k):
        cap["tan"] = a[-1] if len(a) == 12 else k.get("tan")
        raise _Stop

    d._prep = prep
    inp, tan = _inputs(B, nk)
    ts = np.arange(2 * B * nk, dtype=float).reshape(2, B * nk)
    if given:
        tan["tan_start1"] = ts
    with pytest.raises(_Stop):
        d._run(inp, tan)
    if given:
        assert np.array_equal(np.asarray(cap["tan"]["tan_start"]), ts)
    else:
        assert "tan_start" not in cap["tan"]


def test_launch2_has_no_tan_start():
    import inspect
    src = inspect.getsource(M.TwoLaunch._run)
    i2 = src.index("tan2 = dict(")
    assert "tan_start" not in src[i2:src.index("t_stop2 = t_end2", i2)]       # the tan2 dict and its inputs: no start time
    assert 'raise ValueError("This configuration is not available in this release.")' in src


@pytest.mark.parametrize("key", ["tan_start", "tan_start2"])
def test_launch2_start_refused(key):
    d = _drv(2)
    d._prep = lambda *a, **k: (_ for _ in ()).throw(AssertionError("prep must not be reached"))
    inp, tan = _inputs(2)
    tan[key] = np.zeros((2, 6))
    with pytest.raises(ValueError):
        d._run(inp, tan)


def test_run_split_carries_tan_start():
    B, nk, n = 2, 3, 3
    cap = {}

    class D:
        nt = 1

        def run(self, rep, tg):
            cap["tg"] = tg
            raise _Stop

    inp, tan = _inputs(B, nk, nt=n)
    ts = np.stack([np.full(B * nk, -np.inf), np.full(B * nk, 22.0), np.full(B * nk, 2000.0)])
    tan["tan_start1"] = ts
    with pytest.raises(_Stop):
        E.run_split(D(), inp, tan, n)
    got = np.asarray(cap["tg"]["tan_start1"])
    assert got.shape == (1, 3 * B * nk)
    assert np.isneginf(got[0, :B * nk]).all() and (got[0, B * nk:2 * B * nk] == 22.0).all() and (got[0, 2 * B * nk:] == 2000.0).all()
