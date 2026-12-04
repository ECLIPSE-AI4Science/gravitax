"""Massive neutrinos on the bare concatenated core.

1. The bare core with a massive block equals the scatter right-hand side with every blend off (bare_rhs, radiation
   streaming and massless-fluid thresholds at 1e9), to 1e-13 of the largest derivative, at random states.
2. The scalar-loop momentum sums equal the dot-product ones.
3. m_nu = 0 identity: with amnu = 0 and psi_l(q_i) = -(1/4) dlnf0/dlnq(q_i) N_l, the massive block carries the
   massless moments and the core reproduces the massless core (nqmax = 0) exactly. The test normalises the background
   stand-ins by S = sum_i w_i (-(1/4) dlnf0/dlnq)_i (grho_mnu / S with ln rho_nu = ln S), so the identity is exact up to round-off.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import perturbations as P
from gravitax.background import compute_background, get_neutrino_momentum_bins
from gravitax.thermodynamics import compute_thermodynamics

PARAMS = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9,
          "tau_reion": 0.0544, "N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05, "ell_max": 2500,
          "num_massive_nu": 1}


@pytest.fixture(scope="module", params=[0.06, 0.30])
def grid(request):
    p = dict(PARAMS, mnu=request.param)
    bkg = compute_background(p)
    return P.tabulate_perturbation_inputs(bkg, compute_thermodynamics(bkg, p))


def _bare(nq, lmaxnu, lmaxg=15, lmaxnr=25):
    return P.make_hierarchy_config(nqmax=nq, lmaxnu=lmaxnu, lmaxg=lmaxg, lmaxpol=lmaxg, lmaxnr=lmaxnr,
                                   rsa_threshold=1e9, ufa_threshold=1e9, bare_rhs=True)


@pytest.mark.parametrize("nq,lmaxnu", [(3, 15), (4, 20), (5, 15)])
def test_bare_massive_core_equals_scatter_without_blends(grid, nq, lmaxnu):
    g = grid
    h = _bare(nq, lmaxnu)
    args = (g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_cs2'])
    kw = dict(logrhonu_spline=g['logrhonu_spline'], nvar=h['nvar'], hier=h)
    f_scatter = jax.jit(lambda t, y, k: P._mode_equations(t, y, k, *args, logpnu_spline=g['logpnu_spline'], **kw))
    f_concat = jax.jit(lambda t, y, k: P._boltzmann_rhs_concat(t, y, k, *args, **kw))
    gen = np.random.default_rng(nq * 100 + lmaxnu)
    worst = 0.0
    for k in (1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0):
        for t in (1e-3, 0.5, 50.0, 300.0, 3000.0, 14000.0):
            y = jnp.asarray(gen.standard_normal(h['nvar']))
            a, b = np.asarray(f_concat(t, y, k)), np.asarray(f_scatter(t, y, k))
            assert a.shape == b.shape == (h['nvar'],)
            worst = max(worst, float(np.max(np.abs(a - b)) / np.max(np.abs(b))))
    assert worst < 1e-13, worst


@pytest.mark.parametrize("nq", [3, 4, 5])
def test_scalar_sums_equal_dot_sums(grid, nq):
    g = grid
    h = _bare(nq, 15)
    gen = np.random.default_rng(nq)
    for a in (1e-6, 1e-3, 0.1, 1.0):
        y = jnp.asarray(gen.standard_normal(h['nvar']))
        ref = P._nu_perturb(a, g['bg_vec'][6], y, ix_nu=h['ix_nu'], nqmax=nq)
        new = P._nu_perturb_scalar(a, g['bg_vec'][6], y, ix_nu=h['ix_nu'], nqmax=nq)
        for r, n in zip(ref, new):
            assert abs(float(n) - float(r)) <= 1e-14 * max(abs(float(r)), 1.0), (a, float(r), float(n))


class _Const:
    def __init__(self, v):
        self.v = v

    def evaluate(self, x):
        return self.v


@pytest.mark.parametrize("nq", [3, 4, 5])
def test_mnu0_massive_block_carries_massless_moments(grid, nq):
    g = grid
    L = 15
    h_m = _bare(nq, L, lmaxg=12, lmaxnr=L)
    h_0 = P.make_hierarchy_config(nqmax=0, lmaxnu=0, lmaxg=12, lmaxpol=12, lmaxnr=L, rsa_threshold=1e9,
                                  ufa_threshold=1e9, bare_rhs=True)
    assert h_m['ix_nu'] == h_0['nvar']
    q, w = (np.asarray(x) for x in get_neutrino_momentum_bins(nq))
    c = q / (1.0 + np.exp(-q)) / 4.0                      # -(1/4) dlnf0/dlnq
    S = float(np.sum(w * c))
    assert abs(S - 1.0) < 3e-3, S
    bg0 = g['bg_vec'].at[6].set(0.0)                       # amnu = 0
    bgm = bg0.at[5].set(bg0[5] / S)
    lna, lnS = _Const(0.0), _Const(float(np.log(S)))
    gen = np.random.default_rng(7 + nq)
    for k in (1e-3, 0.05, 0.5):
        for t in (0.3, 200.0, 5000.0):
            a, op, cs2 = (float(s.evaluate(t)) for s in (g['sp_a'], g['sp_opacity'], g['sp_cs2']))
            y0 = gen.standard_normal(h_0['nvar'])
            N = y0[h_0['ix_r']:h_0['ix_r'] + L + 1]
            ym = np.concatenate([y0, (c[None, :] * N[:, None]).ravel()])     # psi_l(q_i) = c_i N_l, l outer
            d0, _ = P._boltzmann_rhs_concat_core(a, op, cs2, t, jnp.asarray(y0), k, bg0, logrhonu_spline=lna,
                                                 nvar=h_0['nvar'], hier=h_0)
            dm, _ = P._boltzmann_rhs_concat_core(a, op, cs2, t, jnp.asarray(ym), k, bgm, logrhonu_spline=lnS,
                                                 nvar=h_m['nvar'], hier=h_m)
            d0, dm = np.asarray(d0), np.asarray(dm)
            scale = np.max(np.abs(d0))
            assert np.max(np.abs(dm[:h_m['ix_nu']] - d0)) <= 1e-13 * scale
            dN = d0[h_0['ix_r']:h_0['ix_r'] + L + 1]
            expect = (c[None, :] * dN[:, None]).ravel()
            assert np.max(np.abs(dm[h_m['ix_nu']:] - expect)) <= 1e-13 * scale
