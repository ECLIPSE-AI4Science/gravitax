"""The closures of the scatter and fluid right-hand sides, written from the papers: massive-neutrino fluid (Lesgourgues & Tram
2011), ultra-relativistic fluid approximation (Blas, Lesgourgues & Tram 2011) and tight coupling (Ma & Bertschinger 1995).

1. The massive-neutrino sound speeds against the tables: c_g^2 = dp/drho from the slopes of the ln rho_nu and ln p_nu tables, and
   the massless limit (1/3, 1, 1/3, 1/3).
2. The ultra-relativistic closure is the shear equation of the paper written in the module's variables.
3. Frozen values of the scatter right-hand side (tight coupling, streaming and fluid blends), recorded from an independent implementation of the right-hand side,
   massless and one massive neutrino, deep tight coupling and late times.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import perturbations as P
from gravitax.background import compute_background
from gravitax.params import default_params
from gravitax.thermodynamics import compute_thermodynamics


def _grid(mnu):
    p = {**default_params}
    p['mnu'] = mnu
    bkg = compute_background(p)
    th = compute_thermodynamics(bkg, p)
    return bkg, P.tabulate_perturbation_inputs(bkg, th)


def test_massless_limit_of_the_fluid_closure():
    w, pseudo, cg2, cvis2 = P._nu_fluid_closure(3.0, 1.0, 0.0)     # P / R = 1/3 and d ln P / d ln a = 0 (p~ = p)
    assert (float(w), float(pseudo)) == pytest.approx((1.0 / 3.0, 1.0), rel=1e-15)
    assert float(cg2) == pytest.approx(1.0 / 3.0, rel=1e-14) and float(cvis2) == pytest.approx(1.0 / 3.0, rel=1e-14)


def test_adiabatic_sound_speed_matches_the_table_slopes():
    """c_g^2 = (dp/dln a) / (drho/dln a) from the two tables (rho = R a^-4, p = P a^-4), against w (5 - p~/p) / (3 (1 + w))."""
    _, pg = _grid(0.15)
    for a in (2e-4, 1e-3, 1e-2, 0.1, 0.5):
        R, Pp, dlnP = P._nu_fluid_background(a, pg['logrhonu_spline'], pg['logpnu_spline'])
        dlnR = float(pg['logrhonu_spline'].derivative(jnp.log(a)))
        c_tables = float(Pp * (dlnP - 4.0) / (R * (dlnR - 4.0)))
        w, _, cg2, cvis2 = P._nu_fluid_closure(R, Pp, dlnP)
        assert float(cg2) == pytest.approx(c_tables, rel=2e-4), (a, float(cg2), c_tables)
        assert float(cvis2) == pytest.approx(3.0 * float(w) * float(cg2), rel=1e-14)


def test_ufa_shear_rate_is_the_papers_equation():
    """sigma' = -3 sigma / tau + (2/3) theta + (1/3) h' with pi_r = 2 sigma, theta = (3/4) k q_r, h' = 2 k z."""
    gen = np.random.default_rng(3)
    for _ in range(5):
        k, z, qr, pir, tau = (float(x) for x in (10 ** gen.uniform(-2, 0), gen.normal(), gen.normal(), gen.normal(), 10 ** gen.uniform(1, 4)))
        sigma = pir / 2.0
        dsigma = -3.0 * sigma / tau + 2.0 / 3.0 * (0.75 * k * qr) + 1.0 / 3.0 * (2.0 * k * z)
        assert float(P._ufa_pi_rate(k, z, qr, pir, cot=1.0 / tau)) == pytest.approx(2.0 * dsigma, rel=1e-13, abs=1e-15)
        assert float(P._ufa_pi_rate(k, z, qr, pir, tau=tau)) == pytest.approx(2.0 * dsigma, rel=1e-13, abs=1e-15)
        blk = P._nr_fluid_block(k, z, 1.0 / tau, 0.3, qr, pir)
        assert float(blk[2]) == pytest.approx(2.0 * dsigma, rel=1e-13, abs=1e-15)


# (mnu, k, tau) -> d/dtau of (v_b, delta_g, q_g, Pi_g, E_2, Pi_r) from the reference _mode_equations. The state is
# initial_state_adiabatic(k, 1e-3) times (1 + 0.05 cos(0.7 i)). (0.01, 3): deep tight coupling; (0.3, 60): the blend; (0.3, 2000): streaming and UFA.
GOLDEN = {
    (0.0, 0.01, 3.0): [1.0338435490917124e-10, 0.00041771212110923016, 1.384183445875494e-10, -0.00022277708165781816, -5.569225207470497e-05, -0.00016708482959260296],
    (0.0, 0.3, 60.0): [5.946430930107569e-10, 6.87762147034501, 3.736391801408687e-09, -2.751046741398314, -2.616778401344297e-08, -2.7510467161728434],
    (0.0, 0.3, 2000.0): [-6.527855347067785e-16, 141.10132100993155, 2.858662450641043e-09, -0.0, -0.0, -141.1013210099205],
    (0.06, 0.01, 3.0): [1.0338435493422429e-10, 0.00041771211394865145, 1.3841834462610782e-10, -0.00022277707783889753, -5.569225112000721e-05, -0.0001670848267283801],
    (0.06, 0.3, 60.0): [5.945339433436123e-10, 6.877580871076085, 3.736231989658973e-09, -2.7510305016968655, -2.61628488110833e-08, -2.751030476476324],
    (0.06, 0.3, 2000.0): [-6.533169922906961e-16, 140.9865677393078, 2.858662450641043e-09, -0.0, -0.0, -140.98656773929673],
}


@pytest.fixture(scope="module")
def grids():
    return {m: _grid(m) for m in (0.0, 0.06)}


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_scatter_rhs_blends_frozen(grids, key):
    m, k, tau = key
    bkg, pg = grids[m]
    hier = P.make_hierarchy_config(lmaxnu=0, nqmax=0) if m == 0.0 else P.make_hierarchy_config()
    y = P.initial_state_adiabatic(k, 1e-3, bkg['grhornomass'], bkg['grhob'], bkg['grhoc'], pg['grho_rad'], amnu=pg['bg_vec'][6],
                        grho_mnu=pg['bg_vec'][5], nvar=hier['nvar'], nqmax=hier['nqmax'], ix_r=hier['ix_r'], ix_nu=hier['ix_nu'])
    y = y * (1.0 + 0.05 * jnp.cos(jnp.arange(hier['nvar']) * 0.7))
    dy = P._mode_equations(tau, y, k, pg['bg_vec'], pg['sp_a'], pg['sp_opacity'], pg['sp_cs2'],
                          logrhonu_spline=pg['logrhonu_spline'], nvar=hier['nvar'], hier=hier, logpnu_spline=pg['logpnu_spline'])
    got = [float(dy[i]) for i in (3, 4, 5, 6, hier['ix_pol'], hier['ix_r'] + 2)]
    np.testing.assert_allclose(got, GOLDEN[key], rtol=1e-11, atol=1e-25)
