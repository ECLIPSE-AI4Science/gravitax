"""Step-count options: the RSA fill and right-hand side (gravitax/rsa.py), the lane registry,
the phase logic and the lane with the options off and on (gravitax/step_lane.py).
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax import kernel_spec as K  # noqa: E402
from gravitax import perturbations as P  # noqa: E402
from gravitax import rsa as R  # noqa: E402
from gravitax import step_lane as SL  # noqa: E402

FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}


def test_registry_base_lane_and_env(monkeypatch):
    assert SL.StepOptions().is_base and SL.STEP_LANES["base"] == SL.StepOptions()     # the explicit base lane
    assert all(not o.is_base for n, o in SL.STEP_LANES.items() if n != "base")
    monkeypatch.delenv("E2E_STEP_LANE", raising=False)
    assert SL.lane_from_env("E2E_STEP_LANE") == (None, None)
    monkeypatch.setenv("E2E_STEP_LANE", "")
    assert SL.lane_from_env("E2E_STEP_LANE") == (None, None)
    monkeypatch.setenv("E2E_STEP_LANE", "nonsense")
    with pytest.raises(KeyError):
        SL.lane_from_env("E2E_STEP_LANE")
    assert np.all(np.isinf(SL.StepOptions().switch_times([1e-3, 0.1, 0.5])))


def test_switch_times_and_defaults():
    assert (R.RSA_X, R.RSA_TMIN, R.RSA_KMIN, R.RSA_REIO_SIGN) == (100.0, 340.0, 0.02, -1.0)
    ts = R.rsa_switch_times([0.01, 0.0199, 0.02, 0.1, 0.5])
    assert np.isinf(ts[0]) and np.isinf(ts[1])
    np.testing.assert_allclose(ts[2:], [5000.0, 1000.0, 340.0], rtol=0, atol=1e-12)


def test_phases():
    t_end = 14000.0
    base, psi, rsa, both = (SL.STEP_LANES[n] for n in ("base", "psi1000_trunc", "rsa", "psi1000_trunc_rsa"))
    assert SL.phases_for(0.1, t_end, base) == [(t_end, "psi")]
    assert SL.phases_for(0.1, t_end, psi) == [(1000.0, "psi"), (t_end, "nopsi")]
    assert SL.phases_for(0.5, t_end, rsa) == [(340.0, "psi"), (t_end, "rsa")]
    assert SL.phases_for(0.01, t_end, rsa) == [(t_end, "psi")]                      # below k_min: no RSA
    assert SL.phases_for(0.1, t_end, both) == [(1000.0, "psi"), (t_end, "rsa")]      # switch at the psi limit
    assert SL.phases_for(0.03, t_end, both) == [(1000.0, "psi"), (100.0 / 0.03, "nopsi"), (t_end, "rsa")]
    assert SL.phases_for(0.5, t_end, both) == [(340.0, "psi"), (t_end, "rsa")]
    assert SL.phases_for(0.1, 500.0, psi) == [(500.0, "psi")]                         # ends before the limit
    # the rule ('psi1000', psi_switch 'norm'): no phase boundary at the limit; the RSA switch still truncates
    assert SL.phases_for(0.1, t_end, SL.STEP_LANES["psi1000"]) == [(t_end, "psi")]
    assert SL.phases_for(0.03, t_end, SL.STEP_LANES["psi1000_rsa"]) == [(100.0 / 0.03, "psi"), (t_end, "rsa")]
    assert SL.StepOptions(psi_tmax=1000.0).psi_switch == "norm"


@pytest.fixture(scope="module")
def fid():
    arrays, _ = K.build_kernel_inputs([FID])
    return arrays, jnp.asarray(K.pack_tab(arrays, 0)), K.pack_p(arrays, 0)


def _ct(a, y, k, bgv, hier):
    return P._common_terms_from_a(a, y, k, bgv, K._ZERO, ix_r=int(hier["ix_r"]), ix_nu=int(hier["ix_nu"]), nqmax=0)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_fill_follows_the_equations(fid, sign):
    """The filled state satisfies Blas, Lesgourgues & Tram (2011), section 4 (sign s of the delta_g reionization term) with
    h' = 2 k z of the FILLED state (self-consistent), d ln(opacity)/d tau by AD of the table lookup."""
    arrays, tab, prows = fid
    ns = R.make_rsa(reio_sign=sign)
    hier, nvar = ns.hier, ns.nvar
    rng = np.random.default_rng(3)
    for ik, t in ((120, 600.0), (140, 400.0), (100, 3000.0), (150, 9000.0)):
        p = jnp.asarray(prows[ik])
        k = float(p[0])
        y = jnp.asarray(rng.standard_normal(nvar))
        yf = np.asarray(ns.fill(jnp.asarray(t), y, p, tab))
        bgv = R._bgv(p)
        a = float(K._lookup_flat(tab, 0, jnp.log(t)))
        opac = float(K._lookup_flat(tab, 1, jnp.log(t)))
        cs2 = float(K._lookup_flat(tab, 2, jnp.log(t)))
        dlnop = float(jax.jvp(lambda tt: jnp.log(K._lookup_flat(tab, 1, jnp.log(tt))), (jnp.asarray(t),),
                              (jnp.asarray(1.0),))[1])
        c = _ct(a, jnp.asarray(yf), p[0], bgv, hier)
        adotoa, z = float(c.adotoa), float(c.z)
        hp, eta, thb, db = 2 * k * z, float(y[0]) / k, float(y[3]) * k, float(y[2])
        ix_r = int(hier["ix_r"])
        d_nu = 4 / k ** 2 * (adotoa * hp - k ** 2 * eta)
        d_g = d_nu + sign * 4 * opac / k ** 2 * (thb + hp / 2)
        th_g = -hp / 2 + 3 * opac / k ** 2 * (dlnop * (thb + hp / 2) - adotoa * thb + cs2 * k ** 2 * db - adotoa * hp
                                              + k ** 2 * eta)
        want = {4: d_g, 5: 4 * th_g / (3 * k), ix_r: d_nu, ix_r + 1: 4 * (-hp / 2) / (3 * k)}
        sc = max(abs(v) for v in want.values())
        for j, v in want.items():
            assert abs(yf[j] - v) <= 1e-11 * sc, (ik, t, j, yf[j], v)
        np.testing.assert_array_equal(yf[:4], np.asarray(y[:4]))
        others = [j for j in range(4, nvar) if j not in want]
        assert np.all(yf[others] == 0.0)


def test_rhs_rsa_structure(fid):
    arrays, tab, prows = fid
    ns = R.make_rsa()
    _, nvar, rhs_bare, _, _ = K.make_flat_cl()
    rng = np.random.default_rng(5)
    for ik, t in ((120, 600.0), (150, 5000.0)):
        p = jnp.asarray(prows[ik])
        y = jnp.asarray(rng.standard_normal(nvar))
        d = np.asarray(ns.rhs(jnp.asarray(t), y, p, tab))
        assert np.all(d[4:] == 0.0)
        np.testing.assert_array_equal(d[:4], np.asarray(ns.rhs4(jnp.asarray(t), y[:4], p, tab)))
        want = np.asarray(rhs_bare(jnp.asarray(t), ns.fill(jnp.asarray(t), y, p, tab), p, tab))[:4]
        np.testing.assert_array_equal(d[:4], want)
        np.testing.assert_array_equal(np.asarray(ns.fill4(jnp.asarray(t), y[:4], p, tab)),
                                      np.asarray(ns.fill(jnp.asarray(t), y, p, tab)))


def test_rsa_six_column_saves(fid):
    """The 6-column save row: fill6 / sources6 on a row whose columns are the flat
    table's values at t equal fill / sources from the table bitwise; srctab6_extra gives c_s^2 and d ln opacity / d tau; with the
    RSA on, kernel_options declares the 6-column row and the 6-column source function."""
    arrays, tab, prows = fid
    ns = R.make_rsa()
    rng = np.random.default_rng(9)
    ts = jnp.asarray([400.0, 2500.0, 9000.0])
    ext = np.asarray(R.srctab6_extra(tab, ts))
    assert ext.shape == (3, 2)
    for j, t in enumerate(np.asarray(ts)):
        a, opac, cs2, dlnop = (float(x) for x in R._thermo(jnp.asarray(t), tab))
        np.testing.assert_allclose(ext[j], [cs2, dlnop], rtol=1e-14, atol=0)   # vectorised vs scalar lookup: ulps
        s6 = jnp.asarray([a, opac, 1e-3, 0.9, cs2, dlnop])
        p = jnp.asarray(prows[150])
        y = jnp.asarray(rng.standard_normal(ns.nvar))
        tj = jnp.asarray(t)
        np.testing.assert_array_equal(np.asarray(ns.fill6(tj, y, p, s6)), np.asarray(ns.fill(tj, y, p, tab)))
        np.testing.assert_array_equal(np.asarray(ns.sources6(tj, y, p, s6)), np.asarray(ns.sources(tj, y, p, tab, s6[:4])))
    hier = K.make_flat_cl()[0]
    (onb, onp), (psb, psp) = SL.kernel_options(SL.STEP_LANES["rsa"], hier), SL.kernel_options(SL.STEP_LANES["psi1000"], hier)
    assert onb["rsa"]["src_row"] == 6 and onb["rsa"]["sources"] is ns.sources6 and onp == {"t_switch": True}
    assert "psi_until" not in onb and (psb, psp) == ({"psi_until": 1000.0}, {})
    assert SL.kernel_options(SL.STEP_LANES["base"], hier) == ({}, {})
    with pytest.raises(ValueError):
        SL.kernel_options(SL.STEP_LANES["psi1000_trunc"], hier)


