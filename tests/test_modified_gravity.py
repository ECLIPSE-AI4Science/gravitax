"""mu-Sigma modified gravity: basis, GR limit and the
closure's internal consistency. RHS-level only, no ODE solve."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax import modified_gravity as MG
from gravitax import perturbations as P
from gravitax.background import compute_background, conformal_time
from gravitax.params import default_params
from gravitax.solvers import _compute_source_functions_jax
from gravitax.thermodynamics import compute_thermodynamics

# pixel grid, plus DES and BZ pieces switched on together for the identity tests.
LNA_EDGES = [-math.log(4.0), -math.log(2.0), 0.5]        # z = 3, 1, and the z = 0 edge moved to ln a = 0.5
LNK_EDGES = [math.log(1e-4), math.log(0.03), math.log(10.0)]
MU_PIX = [[0.1, 0.3], [0.2, -0.1]]                          # rows ascending ln a (z 3..1 first, then z 1..0)
SIG_PIX = [[-0.05, 0.15], [0.1, 0.05]]


def _mg_dict(scale=1.0, des=True, bz=True):
    d = dict(lna_edges=LNA_EDGES, lnk_edges=LNK_EDGES, width_lna=0.15, width_lnk=0.5,
             mu_pix=scale * np.array(MU_PIX), Sigma_pix=scale * np.array(SIG_PIX))
    if des:
        d.update(mu0=0.3 * scale, Sigma0=0.2 * scale)
    if bz:
        d['bz'] = dict(B1=1.0 + 0.333 * scale, lambda1_2=1000.0, B2=1.0 - 0.5 * scale, lambda2_2=1000.0, s=4.0)
    return d


@pytest.fixture(scope="module")
def setups():
    out = {}
    for name, mnu, mg in (("gr", 0.0, None), ("mg", 0.0, _mg_dict()), ("zero", 0.0, dict(_mg_dict(0.0), force_closure=True)),
                          ("mg_nu", 0.06, _mg_dict())):
        p = dict(default_params)
        p['mnu'] = mnu
        if mg is not None:
            p['modified_gravity'] = mg
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p)
        out[name] = (p, bg, th, P.tabulate_perturbation_inputs(bg, th))
    return out


def test_bg_vec_layout(setups):
    assert setups["gr"][3]['bg_vec'].shape == (11,)
    # concrete mu = Sigma = 1 skips the closure (bitwise GR); force_closure keeps it
    p = dict(default_params, modified_gravity=_mg_dict(0.0))
    assert 'mg_vec' not in compute_background(p) and not MG.active(p)
    assert setups["zero"][3]['bg_vec'].shape[0] > 11
    n = 2
    assert setups["mg"][3]['bg_vec'].shape == (11 + MG._tail_length(n),)
    assert MG._n_from_tail(MG._tail_length(7)) == 7


def test_pixels_match_independent_formula(setups):
    """The pixel basis equals smooth top hats, re-derived here in numpy."""
    bgv = setups["mg"][3]['bg_vec']
    hdr = np.asarray(bgv[11:11 + MG.N_HEADER]).copy()
    # switch the DES and BZ pieces off and the early switch to 1, to isolate the pixels
    hdr[MG.H_MU0] = hdr[MG.H_SIGMA0] = 0.0
    hdr[MG.H_BZ_B1] = hdr[MG.H_BZ_B2] = 1.0
    hdr[MG.H_SWITCH_LNA] = -50.0
    bgv = bgv.at[11:11 + MG.N_HEADER].set(jnp.asarray(hdr))

    def th(x, lo, hi, w):
        return 0.5 * (np.tanh((x - lo) / w) - np.tanh((x - hi) / w))
    rng = np.random.default_rng(1)
    for _ in range(20):
        lna = rng.uniform(-2.5, 0.0)
        lnk = rng.uniform(math.log(1e-4), math.log(5.0))
        ta = np.array([th(lna, LNA_EDGES[i], LNA_EDGES[i + 1], 0.15) for i in range(2)])
        tk = np.array([th(lnk, LNK_EDGES[j], LNK_EDGES[j + 1], 0.5) for j in range(2)])
        ref_mu = ta @ np.array(MU_PIX) @ tk
        ref_sig = ta @ np.array(SIG_PIX) @ tk
        dmu, dsg, dmu_x, dsg_x = MG.mu_sigma(math.exp(lna), math.exp(lnk), 0.7, 0.0, bgv)
        assert abs(float(dmu) - ref_mu) < 1e-14 and abs(float(dsg) - ref_sig) < 1e-14
        g = jax.grad(lambda x: MG.mu_sigma(jnp.exp(x), math.exp(lnk), 0.7, 0.0, bgv)[0])(lna)
        assert abs(float(g) - float(dmu_x)) < 1e-12 * max(1.0, abs(float(g)))


def test_zero_amplitudes_give_exact_zeros(setups):
    bgv = setups["zero"][3]['bg_vec']
    for a in (1e-3, 0.1, 0.5, 1.0):
        for k in (1e-4, 0.01, 1.0):
            out = MG.mu_sigma(a, k, 0.5, 2.0, bgv)
            assert all(float(v) == 0.0 for v in out)


def _alpha_psi_phi(lna, y, k, grid, hier, logpnu=None):
    """alpha = sigma_MG / k, Psi_MG and phi_MG = (Phi + Psi)/2 from the same helpers the RHS uses."""
    a = jnp.exp(lna)
    bgv = grid['bg_vec']
    ct = P._common_terms_from_a(
        a, y, k, bgv, grid['logrhonu_spline'], ix_r=hier['ix_r'], ix_nu=hier['ix_nu'], nqmax=hier['nqmax'],
        logpnu_spline=logpnu, mg_ok=True)
    a, H, dgrho, dgq, z, sigma, shearnu = ct.a, ct.adotoa, ct.dgrho, ct.dgq, ct.z, ct.sigma, ct.shearnu
    grhog_t, grhor_t, grhoc_t, grhob_t, grho_mnu_t = ct.grhog_t, ct.grhor_t, ct.grhoc_t, ct.grhob_t, ct.grho_mnu_t
    pig = y[P.IX_G + 2]
    pir = y[hier['ix_r'] + 2]
    nq = hier['nqmax']
    grhor_eff = grhor_t if nq > 0 else grhor_t + grho_mnu_t
    anis_stress = grhog_t * pig + grhor_eff * pir
    if nq > 0:
        anis_stress = anis_stress + bgv[5] * shearnu / (a * a)
    gpres_nu = P._gpres_mnu_t(a, bgv[5], grho_mnu_t, logpnu)
    gpp = MG.gpp_background(grhog_t, grhor_t, grhoc_t, grhob_t, grho_mnu_t, gpres_nu)
    grho_de = bgv[4] * a * a
    grho_a2 = grhog_t + grhor_t + grhoc_t + grhob_t + grho_de + grho_mnu_t
    c = MG.closure(a, H, k, bgv, grho_a2, gpp, grho_de, dgrho, dgq, anis_stress)
    D = dgrho + 3.0 * H * dgq / k
    psi = (1.0 + c['dmu']) * (-(D + 2.0 * anis_stress) / (2.0 * k * k))
    phi = (1.0 + c['dSigma']) * (-(D + anis_stress) / (2.0 * k * k))
    return (sigma + c['dsig']) / k, psi, phi, H


def _state(nvar, seed):
    return jnp.asarray(np.random.default_rng(seed).normal(size=nvar))


@pytest.mark.parametrize("case", ["mg", "zero"])
def test_constraint_bare_rhs(setups, case):
    """The constraint on the bare RHS (compute_cls default): alpha' + H alpha = Psi_MG along the RHS."""
    _, bg, _, grid = setups[case]
    hier = P.make_hierarchy_config(lmaxg=12, lmaxpol=12, lmaxnr=12, lmaxnu=0, nqmax=0)
    k = 0.05
    for a_val, seed in ((0.5, 0), (0.25, 1), (0.9, 2)):
        tau = conformal_time(a_val, bg)
        a_sp = grid['sp_a'].evaluate(tau)
        lna = jnp.log(a_sp)
        op = grid['sp_opacity'].evaluate(tau)
        cs2 = grid['sp_cs2'].evaluate(tau)
        y = _state(hier['nvar'], seed)
        dy, _ = P._boltzmann_rhs_concat_core(a_sp, op, cs2, tau, y, k, grid['bg_vec'],
                                             logrhonu_spline=grid['logrhonu_spline'], nvar=hier['nvar'], hier=hier)
        alpha, psi, _, H = _alpha_psi_phi(lna, y, k, grid, hier)
        _, dalpha = jax.jvp(lambda l, yy: _alpha_psi_phi(l, yy, k, grid, hier)[0], (lna, y), (H, dy))
        res = float(jnp.abs(dalpha + H * alpha - psi) / jnp.abs(psi))
        assert res < 1e-8, (a_val, res)


def _full_rhs_residual(setup, a_val, seed):
    p, bg, _, grid = setup
    nq = 5 if p['mnu'] > 0 else 0
    hier = P.make_hierarchy_config(lmaxg=12, lmaxpol=12, lmaxnr=12, lmaxnu=(P.LMAXNU if nq else 0), nqmax=nq,
                                   rsa_threshold=1e9, ufa_threshold=1e9)
    k = 0.05
    tau = conformal_time(a_val, bg)
    lna = jnp.log(grid['sp_a'].evaluate(tau))
    y = _state(hier['nvar'], seed)
    dy = P._mode_equations(tau, y, k, grid['bg_vec'], grid['sp_a'], grid['sp_opacity'], grid['sp_cs2'],
                          logrhonu_spline=grid['logrhonu_spline'], nvar=hier['nvar'], hier=hier,
                          logpnu_spline=grid['logpnu_spline'])
    f = lambda l, yy: _alpha_psi_phi(l, yy, k, grid, hier, grid['logpnu_spline'])  # noqa: E731
    alpha, psi, _, H = f(lna, y)
    _, dalpha = jax.jvp(lambda l, yy: f(l, yy)[0], (lna, y), (H, dy))
    r = jnp.abs(dalpha + H * alpha - psi)
    return float(r / jnp.abs(psi)), float(r / (jnp.abs(H * alpha) + jnp.abs(psi)))


def test_constraint_full_rhs_blends_off(setups):
    """The constraint on the full (scatter) RHS at late times, tight coupling / streaming / fluid blends off."""
    for a_val, seed in ((0.5, 3), (0.2, 4)):
        res, _ = _full_rhs_residual(setups["mg"], a_val, seed)
        assert res < 1e-8, (a_val, res)


def test_constraint_massive_nu_reported(setups):
    """The constraint with the massive-neutrino hierarchy. The constraint holds at the level of the neutrino quadrature. The
    residual is normalised by |H alpha| + |Psi| (a random state has a large alpha) and the MG residual must stay at the GR level."""
    for a_val, seed in ((0.5, 3), (0.2, 4)):
        _, res_mg = _full_rhs_residual(setups["mg_nu"], a_val, seed)
        p, _, _, _ = setups["mg_nu"]
        pz = dict(p)
        pz['modified_gravity'] = dict(_mg_dict(0.0), force_closure=True)
        bgz = compute_background(pz)
        thz = compute_thermodynamics(bgz, pz)
        _, res_gr = _full_rhs_residual((pz, bgz, thz, P.tabulate_perturbation_inputs(bgz, thz)), a_val, seed)
        print(f"\nD1 massive nu, a = {a_val}: residual / (|H alpha| + |Psi|) MG {res_mg:.2e}, GR {res_gr:.2e}")
        assert res_mg < 1e-6 and res_mg < 10.0 * res_gr + 1e-10, (a_val, res_mg, res_gr)


def test_constraint_full_rhs_with_blends_reported(setups):
    """The constraint with the streaming and neutrino-fluid blends on (compute_pk's defaults 160 / 240).
    Asserts that the residual stays small."""
    _, bg, _, grid = setups["mg"]
    hier = P.make_hierarchy_config(lmaxg=12, lmaxpol=12, lmaxnr=12, lmaxnu=0, nqmax=0, drop_polarization=True)
    k = 0.05
    tau = conformal_time(0.5, bg)
    lna = jnp.log(grid['sp_a'].evaluate(tau))
    y = _state(hier['nvar'], 5)
    dy = P._mode_equations(tau, y, k, grid['bg_vec'], grid['sp_a'], grid['sp_opacity'], grid['sp_cs2'],
                          logrhonu_spline=grid['logrhonu_spline'], nvar=hier['nvar'], hier=hier,
                          logpnu_spline=grid['logpnu_spline'])
    f = lambda l, yy: _alpha_psi_phi(l, yy, k, grid, hier, grid['logpnu_spline'])  # noqa: E731
    alpha, psi, _, H = f(lna, y)
    _, dalpha = jax.jvp(lambda l, yy: f(l, yy)[0], (lna, y), (H, dy))
    res = float(jnp.abs(dalpha + H * alpha - psi) / jnp.abs(psi))
    print(f"\nD1 with streaming + fluid blends on (k tau = {float(k * tau):.0f}): residual {res:.3e}")
    assert res < 1e-2


@pytest.mark.parametrize("case", ["mg", "zero"])
def test_isw_source_is_weyl_derivative(setups, case):
    """The ISW source 2 phi' e^-kappa uses phi' = d[(Phi + Psi)/2]/dtau along the bare RHS."""
    _, bg, _, grid = setups[case]
    hier = P.make_hierarchy_config(lmaxg=12, lmaxpol=12, lmaxnr=12, lmaxnu=0, nqmax=0)
    k = 0.05
    for a_val, seed in ((0.5, 6), (0.3, 7)):
        tau = conformal_time(a_val, bg)
        a_sp = grid['sp_a'].evaluate(tau)
        lna = jnp.log(a_sp)
        y = _state(hier['nvar'], seed)
        dy, _ = P._boltzmann_rhs_concat_core(a_sp, grid['sp_opacity'].evaluate(tau), grid['sp_cs2'].evaluate(tau),
                                             tau, y, k, grid['bg_vec'], logrhonu_spline=grid['logrhonu_spline'],
                                             nvar=hier['nvar'], hier=hier)
        _, _, phi, H = _alpha_psi_phi(lna, y, k, grid, hier)
        _, dphi = jax.jvp(lambda l, yy: _alpha_psi_phi(l, yy, k, grid, hier)[2], (lna, y), (H, dy))
        ISW, mono, sv, vis, polter, srcE, weyl = _compute_source_functions_jax(
            tau, y, k, grid['bg_vec'], grid['sp_a'], grid['sp_opacity'], grid['sp_vis'], grid['sp_exptau'],
            grid['tau0'], logrhonu_spline=grid['logrhonu_spline'], logpnu_spline=grid['logpnu_spline'], nqmax=0,
            ix_nu=hier['ix_nu'], ix_pol=hier['ix_pol'], ix_r=hier['ix_r'])
        phidot_src = ISW / (2.0 * grid['sp_exptau'].evaluate(tau))
        res = float(jnp.abs(phidot_src - dphi) / jnp.abs(dphi))
        assert res < 1e-8, (a_val, res)
        # the lensing source is 2 phi_MG = Phi + Psi, plus GRAVITAX's existing GR term -dgpi/(2 k^2)
        a_ = jnp.exp(lna)
        grhog_t = grid['bg_vec'][0] / a_ ** 2
        rhonu = jnp.exp(grid['logrhonu_spline'].evaluate(lna))
        grhor_eff = (grid['bg_vec'][1] + grid['bg_vec'][5] * rhonu) / a_ ** 2
        dgpi = grhog_t * y[P.IX_G + 2] + grhor_eff * y[hier['ix_r'] + 2]
        ref = 2.0 * phi - dgpi / (2.0 * k * k)
        assert float(jnp.abs(weyl - ref)) < 1e-10 * float(jnp.abs(ref))


def test_unwired_paths_raise(setups):
    p, bg, th, grid = setups["mg"]
    from gravitax.assembly import compute_cls
    from gravitax.power_spectrum import compute_pk
    with pytest.raises(NotImplementedError):
        compute_cls(bg, th, p, solver='ap_imex')
    with pytest.raises(NotImplementedError):
        compute_pk(bg, th, p, solver='ap_imex', nk=4)
    with pytest.raises(NotImplementedError):
        compute_cls(bg, th, p, time_variable='lna')
    pg, bgg, thg, _ = setups["gr"]
    with pytest.raises(ValueError):
        compute_cls(bgg, thg, p)          # params carry MG, background does not
    # a caller without the closure does not receive the MG tail
    hier = P.make_hierarchy_config(lmaxnu=0, nqmax=0)
    with pytest.raises(NotImplementedError):
        P._metric_and_fluid_terms(1000.0, jnp.zeros(hier['nvar']), 0.05, grid['bg_vec'], grid['sp_a'],
                        grid['logrhonu_spline'], ix_r=hier['ix_r'], ix_nu=hier['ix_nu'], nqmax=0)
