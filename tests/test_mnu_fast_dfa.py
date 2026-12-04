"""Dispersive fluid (DFA) of Nasiri, Saravanan & Nascimento 2026 (arXiv 2610.40275 sec. 2.2; sound speed of
Nascimento 2023, arXiv 2303.09580), the third value of the fluid option.

1. Layout and options: fluid 'dfa' has the standard fluid layout (3 variables) and switch rule; unknown kinds raise.
2. lambda (the 1/v^3 moment of c_asp^2) from the 15-node Gauss-Laguerre rule against 128-point Gauss-Legendre, within
   2e-6 relative for a amnu = 1e-4..3e3.
3. Sound speed against an independent evaluation: w, c_g^2, lambda by 128-point quadrature, H from
   background.aH_of_lna, Omega_m(a) = 8 pi G a^2 (rho_c + rho_b + rho_nu - 3 p_nu) / (3 (aH)^2); c_eff^2 within 1e-5
   relative at a = 1e-4..1, k = 1e-3..3/Mpc; its limits c_g^2 (k << k_fs) and c_asp^2 (k >> k_fs).
4. Wiring in the bare core: against the standard fluid at the same (a, tau, y, k), every slot but delta' and u' is bitwise
   equal; delta' and u' differ by the same delta p / rho - c_g^2 delta, which equals the formula evaluated with the
   metric shear alpha k = (h' + 6 eta') / (2k) rebuilt from h' = 2 k z and eta' = dgq / (2k), and
   grho_m = (grhoc + grhob) / a + grho_mnu (R - 3P) / a^2 from bg_vec, to 1e-12.
The continuity at the switch and the massless limit are test_mnu_fast_fluid.py's tests, run for both kinds.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import perturbations as P
from gravitax import solvers as S
from gravitax.background import compute_background, aH_of_lna
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.utils import GL_NODES_128, GL_WEIGHTS_128

BASE = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9,
        "tau_reion": 0.0544, "N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05, "ell_max": 2500}
KW = dict(nqmax=4, lmaxnu=20, lmaxg=15, lmaxpol=15, lmaxnr=25)


@pytest.fixture(scope="module", params=[(0.06, 1), (0.30, 3)], ids=["0.06x1", "0.30x3"])
def grid(request):
    p = dict(BASE, mnu=request.param[0], num_massive_nu=request.param[1])
    bkg = compute_background(p)
    return bkg, P.tabulate_perturbation_inputs(bkg, compute_thermodynamics(bkg, p))


def test_layout_and_options():
    hc = P.make_hierarchy_config(nu_fluid=True, **KW)
    hd = P.make_hierarchy_config(nu_fluid=True, nu_fluid_kind="dfa", **KW)
    assert hd['nu_fluid_kind'] == "dfa" and hc['nu_fluid_kind'] == "ncdmfa"
    assert {k: v for k, v in hd.items() if k != 'nu_fluid_kind'} == {k: v for k, v in hc.items() if k != 'nu_fluid_kind'}
    with pytest.raises(ValueError):
        P.make_hierarchy_config(nu_fluid=True, nu_fluid_kind="dispersive", **KW)
    k = np.array([0.001, 0.05, 0.15, 0.5])
    on, dfa = S.resolve_mnu_options(fluid="ncdmfa", k_fluid=0.0), S.resolve_mnu_options(fluid="dfa", k_fluid=0.0)
    np.testing.assert_array_equal(S.mnu_switch_times(k, 14000.0, dfa), S.mnu_switch_times(k, 14000.0, on))
    assert S.mnu_hiers(dfa, "pk")[1]['nvar'] == S.mnu_hiers(on, "pk")[1]['nvar'] == 82


def _quad(a, amnu):
    """R, P, Pps, Lam (units of one massless species) by 128-point Gauss-Legendre on q in [0, 30]."""
    q = 15.0 * (np.asarray(GL_NODES_128) + 1.0)
    w = 15.0 * np.asarray(GL_WEIGHTS_128) * q ** 3 / (np.exp(q) + 1.0) / (7.0 * np.pi ** 4 / 120.0)
    v = 1.0 / np.sqrt(1.0 + (a * amnu / q) ** 2)
    return np.sum(w / v), np.sum(w * v) / 3, np.sum(w * v ** 3) / 3, np.sum(w / v ** 3) / 3


def test_lambda_against_quadrature():
    worst = 0.0
    for x in np.logspace(-4, np.log10(3e3), 300):
        R, _, _, Lam = _quad(1.0, x)
        worst = max(worst, abs(float(P._nu_dfa_lambda(1.0, x)) / (Lam / R) - 1.0))
    assert worst < 2e-6, worst


def _ceff2_independent(a, k, bkg, amnu):
    R, Pn, Pps, Lam = _quad(a, amnu)
    w = Pn / R
    cg2 = w * (5.0 - Pps / Pn) / (3.0 * (1.0 + w))
    casp2 = (1.0 + w) / (1.0 + Lam / R) / 3.0
    aH = float(aH_of_lna(np.log(a), bkg))
    om = ((bkg['grhoc'] + bkg['grhob']) / a + bkg['grho_mnu'] * (R - 3.0 * Pn) / a ** 2) / (3.0 * aH ** 2)
    kfs = np.sqrt(1.5 * om) * aH / np.sqrt(casp2)
    return cg2 + (casp2 - cg2) * np.exp(-4.0 / 3.0 * kfs / k), cg2, casp2, kfs


def _code_pieces(a, g):
    """adotoa, w, c_a^2 and grho_m as the bare core computes them at a (tables, Friedmann from bg_vec)."""
    bgv, rho, pnu = g['bg_vec'], g['logrhonu_spline'], g['logpnu_spline']
    h = P.make_hierarchy_config(nu_fluid=True, **KW)
    c = P._common_terms_from_a(a, jnp.zeros(h['nvar']), 0.1, bgv, rho, ix_r=h['ix_r'], ix_nu=h['ix_nu'], nqmax=4,
                               logpnu_spline=pnu, nu_fluid=True)
    R, Pn, dlnP = P._nu_fluid_background(a, rho, pnu)
    w, _, ca2, _ = P._nu_fluid_closure(R, Pn, dlnP)
    return c.adotoa, w, ca2, c.grhoc_t + c.grhob_t + c.grho_mnu_t * (1.0 - 3.0 * Pn / R)


def test_sound_speed_against_independent_evaluation(grid):
    bkg, g = grid
    amnu = float(g['bg_vec'][6])
    worst = 0.0
    for a in np.logspace(-4, 0, 9):
        adotoa, w, ca2, grho_m = _code_pieces(a, g)
        for k in (1e-3, 1e-2, 0.05, 0.2, 1.0, 3.0):
            ceff2 = float(P._nu_dfa_dp_over_rho(1.0, k, adotoa, w, ca2, 0.0, a, amnu, grho_m))
            ref, cg2, casp2, kfs = _ceff2_independent(a, k, bkg, amnu)
            worst = max(worst, abs(ceff2 / ref - 1.0))
        # limits: k << k_fs gives c_g^2; k >> k_fs gives c_asp^2 up to (4/3) k_fs / k
        lo = float(P._nu_dfa_dp_over_rho(1.0, kfs * 1e-3, adotoa, w, ca2, 0.0, a, amnu, grho_m))
        hi = float(P._nu_dfa_dp_over_rho(1.0, kfs * 1e6, adotoa, w, ca2, 0.0, a, amnu, grho_m))
        assert abs(lo - float(ca2)) <= 1e-15, (a, lo, float(ca2))
        assert abs(hi / casp2 - 1.0) < 4e-6, (a, hi, casp2)        # lambda 1.2e-6, (4/3) k_fs / k 1.3e-6
    assert worst < 1e-5, worst


def test_core_wiring_against_ncdmfa_fluid(grid):
    bkg, g = grid
    hc = P.make_hierarchy_config(nu_fluid=True, **KW)
    hd = P.make_hierarchy_config(nu_fluid=True, nu_fluid_kind="dfa", **KW)
    bgv, rho, pnu = g['bg_vec'], g['logrhonu_spline'], g['logpnu_spline']
    amnu, ix = bgv[6], hc['ix_nu']
    gen = np.random.default_rng(7)
    seen_dispersion = 0.0
    for k in (0.003, 0.05, 0.3, 2.0):
        for tau in (31.0 / k, 3000.0, 13000.0):
            if tau < 31.0 / k:
                continue
            a, op, cs2 = (float(s.evaluate(tau)) for s in (g['sp_a'], g['sp_opacity'], g['sp_cs2']))
            y = jnp.asarray(gen.standard_normal(hc['nvar']))
            dc, _ = P._boltzmann_rhs_concat_core(a, op, cs2, tau, y, k, bgv, logrhonu_spline=rho, nvar=hc['nvar'],
                                                 hier=hc, logpnu_spline=pnu)
            dd, _ = P._boltzmann_rhs_concat_core(a, op, cs2, tau, y, k, bgv, logrhonu_spline=rho, nvar=hd['nvar'],
                                                 hier=hd, logpnu_spline=pnu)
            dc, dd = np.asarray(dc), np.asarray(dd)
            np.testing.assert_array_equal(np.delete(dd, [ix, ix + 1]), np.delete(dc, [ix, ix + 1]))
            c = P._common_terms_from_a(a, y, k, bgv, rho, ix_r=hc['ix_r'], ix_nu=ix, nqmax=4, logpnu_spline=pnu,
                                       nu_fluid=True)
            adotoa, z, dgq = c.adotoa, c.z, c.dgq
            R, Pn, dlnP = P._nu_fluid_background(a, rho, pnu)
            w, _, ca2, _ = P._nu_fluid_closure(R, Pn, dlnP)
            # delta p / rho - c_g^2 delta from each changed slot; the tolerances add the round-off of the slots' other terms
            H, opw, d, u, sig = float(adotoa), 1.0 + float(w), float(y[ix]), float(y[ix + 1]), float(y[ix + 2])
            x_delta = -(dd[ix] - dc[ix]) / (3.0 * H)
            x_u = (dd[ix + 1] - dc[ix + 1]) * opw / k
            hdot, etadot = 2.0 * k * z, 0.5 * dgq / k
            grho_m = (bgv[2] + bgv[3]) / a + bgv[5] * (R - 3.0 * Pn) / a ** 2
            x_ref = float(P._nu_dfa_dp_over_rho(y[ix], k, adotoa, w, ca2, (hdot + 6.0 * etadot) / (2.0 * k), a, amnu,
                                                grho_m) - ca2 * y[ix])
            cad = abs(float(ca2) * d)
            mag_delta = opw * k * abs(u + float(z)) / (3.0 * H) + abs(float(w) * d) + 2.0 * cad + abs(x_ref)
            mag_u = (H * abs(u) + k * abs(sig)) * opw / k + 2.0 * cad + abs(x_ref)
            assert abs(x_delta - x_ref) <= 1e-12 * abs(x_ref) + 1e-15 * mag_delta, (k, tau, x_delta, x_ref)
            assert abs(x_u - x_ref) <= 1e-12 * abs(x_ref) + 1e-15 * mag_u, (k, tau, x_u, x_ref)
            seen_dispersion = max(seen_dispersion, abs(x_ref) / cad)
    assert seen_dispersion > 1e-2, seen_dispersion        # the test points do see the dispersive term
