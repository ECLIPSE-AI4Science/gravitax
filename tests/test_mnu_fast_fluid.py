"""Massive-neutrino fluid after the switch.

1. Continuity : at the switch the projected fluid state gives the same dgrho, dgq and dgpi as
   the hierarchy state, to 1e-12 relative, and so the same metric and every line-of-sight source except the ISW term
   (the fluid's shear derivative differs from the hierarchy's, so phidot steps). Both fluid kinds ('ncdmfa', 'dfa').
2. Massless limit: at amnu = 0 (R = 1, P = 1/3, d ln P / d ln a = 0), with (delta, u, sigma) = (clxr, 3/4 qr, pir/2),
   the fluid's equations are the scatter RHS's massless l = 0, 1 equations and its massless-fluid (UFA) shear closure;
   for the dispersive fluid too (lambda = w = 1/3, so c_asp^2 = c_g^2 and the dispersion vanishes).
3. c_a^2 from the ln p_nu table's derivative against direct quadrature, within 1e-6 relative, a = 1e-6..1, masses
   0.02, 0.06, 0.10 eV per state; the flat kernel's ln-a cubic (_LnAUniform) against the spline.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import perturbations as P
from gravitax import solvers as S
from gravitax import kernel_spec as K
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.utils import GL_NODES_128, GL_WEIGHTS_128

BASE = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9,
        "tau_reion": 0.0544, "N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05, "ell_max": 2500}


def _grid(mnu, nmass):
    p = dict(BASE, mnu=mnu, num_massive_nu=nmass)
    bg = compute_background(p)
    return bg, P.tabulate_perturbation_inputs(bg, compute_thermodynamics(bg, p))


@pytest.fixture(scope="module", params=[(0.06, 1), (0.30, 3)], ids=["0.06x1", "0.30x3"])
def grid(request):
    return _grid(*request.param)


def _hiers(nq=4, lmaxnu=20, de=False, kind='ncdmfa'):
    kw = dict(nqmax=nq, lmaxnu=lmaxnu, lmaxg=15, lmaxpol=15, lmaxnr=25, de_dynamical=de)
    return P.make_hierarchy_config(**kw), P.make_hierarchy_config(nu_fluid=True, nu_fluid_kind=kind, **kw)


def test_fluid_layout():
    hf, hu = _hiers()
    assert (hf['nvar'], hu['nvar'], hu['ix_nu']) == (144, 63, 60)
    hf, hu = _hiers(de=True)
    assert hu['ix_fld'] == hu['ix_nu'] + P.N_NU_FLUID and hu['nvar'] == hu['ix_fld'] + P.N_FLD_VARS
    y = jnp.arange(hf['nvar'], dtype=jnp.float64) + 1.0
    yf = P.nu_fluid_project(0.01, 50.0, y, hf, hu, _Const(0.0), _Const(np.log(1 / 3.0)))
    assert yf.shape == (hu['nvar'],)
    np.testing.assert_array_equal(np.asarray(yf[:60]), np.asarray(y[:60]))
    np.testing.assert_array_equal(np.asarray(yf[-2:]), np.asarray(y[-2:]))
    with pytest.raises(ValueError):
        P.make_hierarchy_config(nqmax=0, lmaxnu=0, nu_fluid=True)


def _rel(a, b):
    return abs(float(a) - float(b)) / max(abs(float(b)), 1e-300)


@pytest.mark.parametrize("kind", ["ncdmfa", "dfa"])
@pytest.mark.parametrize("k", [0.15, 0.3, 1.0, 3.0])
def test_continuity_at_switch(grid, k, kind):
    bg, g = grid
    hf, hu = _hiers(kind=kind)
    tau_sw = 31.0 / k
    a = float(g['sp_a'].evaluate(tau_sw))
    rho, pnu, bgv = g['logrhonu_spline'], g['logpnu_spline'], g['bg_vec']
    rng = np.random.default_rng(int(k * 100))
    for _ in range(4):
        y = jnp.asarray(rng.standard_normal(hf['nvar']))
        yf = P.nu_fluid_project(a, bgv[6], y, hf, hu, rho, pnu)
        cf = P._common_terms_from_a(a, y, k, bgv, rho, ix_r=hf['ix_r'], ix_nu=hf['ix_nu'], nqmax=hf['nqmax'],
                                    nu_scalar=True)
        cu = P._common_terms_from_a(a, yf, k, bgv, rho, ix_r=hu['ix_r'], ix_nu=hu['ix_nu'], nqmax=hu['nqmax'],
                                    logpnu_spline=pnu, nu_fluid=True)
        for name in ('dgrho', 'dgq', 'z', 'sigma', 'shearnu'):
            assert _rel(getattr(cu, name), getattr(cf, name)) < 1e-12, (name, float(getattr(cf, name)), float(getattr(cu, name)))
        src = {}
        for lab, yy, h in (('full', y, hf), ('fluid', yf, hu)):
            src[lab] = S._compute_source_functions_jax(
                tau_sw, yy, k, bgv, g['sp_a'], g['sp_opacity'], g['sp_vis'], g['sp_exptau'], None,
                logrhonu_spline=rho, logpnu_spline=pnu, nqmax=h['nqmax'], ix_nu=h['ix_nu'], ix_pol=h['ix_pol'],
                ix_r=h['ix_r'], nu_fluid=h['nu_fluid'])
        for i, name in enumerate(('ISW', 'monopole', 'sigma+vb', 'vis', 'polter', 'E', 'weyl')):
            if name != 'ISW':
                assert _rel(src['fluid'][i], src['full'][i]) < 1e-12, (name, float(src['full'][i]))
        assert np.isfinite(float(src['fluid'][0]))


class _Const:
    def __init__(self, v, dv=0.0):
        self.v, self.dv = v, dv

    def evaluate(self, x):
        return self.v

    def derivative(self, x):
        return self.dv


@pytest.mark.parametrize("kind", ["ncdmfa", "dfa"])
@pytest.mark.parametrize("k", [0.05, 0.3, 2.0])
def test_massless_limit_is_scatter_ufa(grid, k, kind):
    bg, g = grid
    lnR, lnP = _Const(0.0), _Const(float(np.log(1.0 / 3.0)), 0.0)
    bg0 = g['bg_vec'].at[6].set(0.0)
    h0 = P.make_hierarchy_config(nqmax=0, lmaxnu=0, lmaxg=15, lmaxpol=15, lmaxnr=25, rsa_threshold=1e9,
                                 ufa_threshold=-1e9)          # massless fluid closure on, radiation streaming off
    hb = P.make_hierarchy_config(nqmax=0, lmaxnu=0, lmaxg=15, lmaxpol=15, lmaxnr=25)
    _, hu = _hiers(kind=kind)
    ir = h0['ix_r']
    rng = np.random.default_rng(int(k * 1000))
    for tau in (40.0 / k, 400.0 / k, 4000.0):
        a, op, cs2 = (float(s.evaluate(tau)) for s in (g['sp_a'], g['sp_opacity'], g['sp_cs2']))
        y0 = rng.standard_normal(h0['nvar'])
        yf = np.concatenate([y0, [y0[ir], 0.75 * y0[ir + 1], 0.5 * y0[ir + 2]]])
        ds = np.asarray(P._mode_equations(tau, jnp.asarray(y0), k, bg0, g['sp_a'], g['sp_opacity'], g['sp_cs2'],
                                         logrhonu_spline=lnR, nvar=h0['nvar'], hier=h0, logpnu_spline=lnP))
        db, _ = P._boltzmann_rhs_concat_core(a, op, cs2, tau, jnp.asarray(y0), k, bg0, logrhonu_spline=lnR,
                                             nvar=hb['nvar'], hier=hb)
        du, _ = P._boltzmann_rhs_concat_core(a, op, cs2, tau, jnp.asarray(yf), k, bg0, logrhonu_spline=lnR,
                                             nvar=hu['nvar'], hier=hu, logpnu_spline=lnP)
        du, db = np.asarray(du), np.asarray(db)
        expect = np.array([ds[ir], 0.75 * ds[ir + 1], 0.5 * ds[ir + 2]])
        scale = np.max(np.abs(ds[ir:ir + 3]))
        assert np.max(np.abs(du[hu['ix_nu']:] - expect)) <= 1e-13 * scale, (du[hu['ix_nu']:], expect)
        assert np.max(np.abs(du[:hu['ix_nu']] - db)) <= 1e-13 * np.max(np.abs(db))


def _quadrature(a, amnu):
    """R, P, Pps by 128-point Gauss-Legendre on q in [0, 30] (background.nu_background's rule)."""
    q = 15.0 * (np.asarray(GL_NODES_128) + 1.0)
    w = 15.0 * np.asarray(GL_WEIGHTS_128)
    f0 = 1.0 / (np.exp(q) + 1.0)
    v = 1.0 / np.sqrt(1.0 + (a * amnu / q) ** 2)
    F = 7.0 * np.pi ** 4 / 120.0
    return (np.sum(w * q ** 3 * f0 / v) / F, np.sum(w * q ** 3 * f0 * v) / (3 * F),
            np.sum(w * q ** 3 * f0 * v ** 3) / (3 * F))


@pytest.mark.parametrize("m", [0.02, 0.06, 0.10])
def test_ca2_against_quadrature(m):
    bg, g = _grid(m, 1)
    rho, pnu = g['logrhonu_spline'], g['logpnu_spline']
    amnu = float(g['bg_vec'][6])
    tab = jnp.asarray(np.concatenate([[float(pnu._x[0]), float(pnu._x[-1] - pnu._x[0]) / (K.N_NU - 1)],
                                      np.asarray(pnu._y), np.asarray(pnu._S)]))
    flat = K._LnAUniform(tab, 0)
    worst = worst_flat = 0.0
    for a in np.logspace(-6, 0, 241):
        R, Pn, dlnP = (float(x) for x in P._nu_fluid_background(a, rho, pnu))
        ca2 = float(P._nu_fluid_closure(R, Pn, dlnP)[2])
        Rq, Pq, Ppsq = _quadrature(a, amnu)
        wq = Pq / Rq
        ca2q = wq * (5.0 - Ppsq / Pq) / (3.0 * (1.0 + wq))
        worst = max(worst, abs(ca2 / ca2q - 1.0))
        lna = np.log(a)
        worst_flat = max(worst_flat, abs(float(flat.derivative(lna)) - float(pnu.derivative(lna))),
                         abs(float(flat.evaluate(lna)) - float(pnu.evaluate(lna))))
    assert worst < 1e-6, worst
    assert worst_flat < 1e-12, worst_flat
