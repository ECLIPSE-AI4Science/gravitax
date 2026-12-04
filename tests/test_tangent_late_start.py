"""Late-start tangents of the gradient route (tangent_layout: GX_GRAD_TAN_LATE / GX_GRAD_TAN_START).
No engine: the build kwargs, the start-time array (values, shape, caller's cosmology-major order) and the option checks."""
import numpy as np
import pytest

from gravitax.gpu import tangent_layout as TL

DIRS4 = ("omega_b_h2", "omega_c_h2", "h", "tau_reion")
DIRS3 = DIRS4[:3]


def test_unset_is_today():
    assert TL.kernel_kw({}) == {}
    assert TL.tan_late_on({}) is False
    assert TL.tan_start_spec({}) == {}
    assert TL.tan_start(DIRS4, [0.022], [0.12], 5, {}) is None


def test_late_alone_adds_only_the_build_option():
    env = dict(GX_GRAD_TAN_LATE="1")
    assert TL.kernel_kw(env) == dict(tan_late=True)
    assert TL.tan_start(DIRS4, [0.022], [0.12], 5, env) is None        # no start given: the call omits tan_start (engine default -inf)
    env2 = dict(env, GX_GRAD_TAN_CHECK="off", GX_GRAD_TAN_FUSE="1")
    assert TL.kernel_kw(env2) == dict(tan_check="off", fuse_start=True, tan_late=True)


def test_tau_of_a_formula_and_value():
    om = 0.02242 + 0.11933
    for a in (5e-5, 0.02):
        t = TL.tau_of_a(a, om)
        A, Bc = om / (4 * 2997.92458 ** 2), np.sqrt(4.18e-5) / 2997.92458
        assert abs(A * t * t + Bc * t - a) <= 1e-12 * a                 # a = A tau^2 + B tau
    assert 21.0 < TL.tau_of_a(5e-5, om) < 23.5                         # about 22 Mpc


def test_start_array_order_and_values():
    env = dict(GX_GRAD_TAN_LATE="1", GX_GRAD_TAN_START="h:5e-5,tau_reion:0.02")
    ob, oc, nk = np.array([0.020, 0.023, 0.025]), np.array([0.10, 0.12, 0.14]), 4
    ts = TL.tan_start(DIRS4, ob, oc, nk, env)
    assert ts.shape == (4, 3 * nk) and ts.dtype == np.float64
    assert np.all(np.isneginf(ts[0])) and np.all(np.isneginf(ts[1]))
    for b in range(3):                                                  # trajectory b * nk + k: cosmology-major, as the GPU derivative route's group
        seg = slice(b * nk, (b + 1) * nk)
        assert np.all(ts[2, seg] == TL.tau_of_a(5e-5, ob[b] + oc[b]))
        assert np.all(ts[3, seg] == TL.tau_of_a(0.02, ob[b] + oc[b]))
    assert ts[2, 0] != ts[2, nk]                                        # per cosmology


def test_nt3_ignores_tau_and_keeps_h():
    env = dict(GX_GRAD_TAN_LATE="1", GX_GRAD_TAN_START="h:5e-5,tau_reion:0.02")
    ts = TL.tan_start(DIRS3, [0.022], [0.12], 2, env)
    assert ts.shape == (3, 2) and np.all(np.isneginf(ts[:2])) and np.all(np.isfinite(ts[2]))
    assert TL.tan_start(DIRS3, [0.022], [0.12], 2, dict(env, GX_GRAD_TAN_START="tau_reion:0.02")) is None


@pytest.mark.parametrize("env", [dict(GX_GRAD_TAN_START="h:5e-5"),                       # START without LATE
                                 dict(GX_GRAD_TAN_LATE="yes"),
                                 dict(GX_GRAD_TAN_LATE="1", GX_GRAD_TAN_START="n_s:0.01"),
                                 dict(GX_GRAD_TAN_LATE="1", GX_GRAD_TAN_START="h:2"),
                                 dict(GX_GRAD_TAN_LATE="1", GX_GRAD_TAN_START="h:5e-5,h:1e-4")])
def test_refusals(env):
    with pytest.raises(AssertionError):
        TL.tan_late_on(env) and TL.tan_start_spec(env)
        TL.tan_start_spec(env)