"""mu-Sigma GPU kernel spec (gravitax/kernel_spec_mg.py): the time-coefficient layout reproduces the
JAX route's pixel layout, the zero-amplitude spec is the LCDM spec, and the chain rule from time coefficients to bin
amplitudes is exact. Fast: point evaluations only, no ODE solve."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax import kernel_spec as KS
from gravitax import kernel_spec_mg as KM
from gravitax import modified_gravity as MG
from gravitax import perturbations as P
from gravitax.assembly import _cheb_panel_nodes
from gravitax.background import conformal_time

FID = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9, tau_reion=0.0544)
G = KM.PRESET_GRID


@pytest.fixture(scope="module")
def setup():
    k = np.asarray(_cheb_panel_nodes())
    arrays, objs = KS.build_kernel_inputs([FID], k_nodes=k)
    rng = np.random.default_rng(3)
    mu, sig = 0.1 * rng.standard_normal((4, 4)), 0.1 * rng.standard_normal((4, 4))
    return dict(k=k, tab=jnp.asarray(KS.pack_tab(arrays, 0)), p7=KS.pack_p(arrays, 0), bgv=jnp.asarray(arrays['bgv'][0]),
                bg=objs[0]['bg'], mu=mu, sig=sig)


def _lane_rhs(t, y, k, bgv, tab, hier, nvar):
    u = jnp.log(t)
    a, op, cs = (KS._lookup_flat(tab, j, u) for j in range(3))
    return P._boltzmann_rhs_concat_core(a, op, cs, t, y, k, bgv, logrhonu_spline=KS._ZERO, nvar=nvar, hier=hier)[0]


def test_layouts_disjoint_and_reference_constants():
    assert not any(MG.tc_layout(jnp.zeros(MG.BG_VEC_BASE + MG._tail_length(n))) for n in range(64))
    assert all(MG.tc_layout(jnp.zeros(MG.BG_VEC_BASE + MG.tc_tail_length(n))) for n in range(1, 64))
    assert not MG.tc_layout(jnp.zeros(MG.BG_VEC_BASE))
    assert KM.NP_MG == 15 and KM.NVAR_MG == 60 and KM.NVAR_PK_MG == 79
    assert np.allclose(np.exp(-np.asarray(G.lna_edges[:-1])) - 1.0, [3.0, 2.0 ** 1.5 - 1.0, 1.0, 2.0 ** 0.5 - 1.0])
    assert G.lna_edges[-1] == 0.5 and G.width_lna == 0.1 and G.width_lnk == 0.3
    assert G.switch_lna == -math.log(31.0) and G.switch_width == 0.2


@pytest.mark.parametrize("lane", ["cl", "pk"])
def test_spec_equals_lane_core_on_same_tables(setup, lane):
    s = setup
    hier, nvar, _, rhs, _, _ = KM.make_flat_cl_mg() if lane == "cl" else KM.make_flat_pk_mg()
    bgv_pix = jnp.concatenate([s['bgv'], MG.build_mg_vec(G.lane_dict(s['mu'], s['sig']), s['bg'])])
    p15 = KM.pack_p_mg(s['p7'], s['mu'], s['sig'])
    f = jax.jit(rhs)
    g = jax.jit(lambda t, y, k: _lane_rhs(t, y, k, bgv_pix, s['tab'], hier, nvar))
    f_gr = jax.jit(KS.make_flat_cl(25, 15)[2] if lane == "cl" else KS.rhs_flat_pk)
    rng = np.random.default_rng(11)
    tau0 = float(conformal_time(1.0, s['bg']))
    effect = 0.0
    for _ in range(20):
        n = int(rng.integers(0, s['k'].size))
        t = float(rng.uniform(0.2 * tau0, tau0))
        y = jnp.asarray(rng.standard_normal(nvar))
        a, b = np.asarray(f(t, y, jnp.asarray(p15[n]), s['tab'])), np.asarray(g(t, y, float(s['k'][n])))
        assert np.max(np.abs(a - b)) <= 1e-13 * np.max(np.abs(b))
        gr = np.asarray(f_gr(t, y, jnp.asarray(s['p7'][n]), s['tab']))
        effect = max(effect, np.max(np.abs(a - gr)) / np.max(np.abs(gr)))
    assert effect > 1e-5          # the comparison is not trivial: MG moves the RHS far above the 1e-13 tolerance


def test_zero_amplitudes_are_the_lcdm_spec_op_by_op(setup):
    s = setup
    p15 = KM.pack_p_mg(s['p7'], np.zeros((4, 4)), np.zeros((4, 4)))
    rng = np.random.default_rng(5)
    with jax.disable_jit():
        for rhs_mg, rhs_gr, nvar in ((KM.rhs_flat_mg, KS.make_flat_cl(25, 15)[2], 60), (KM.rhs_flat_pk_mg, KS.rhs_flat_pk, 79)):
            for _ in range(3):
                n = int(rng.integers(0, s['k'].size))
                t = float(np.exp(rng.uniform(np.log(1.0), np.log(14000.0))))
                y = jnp.asarray(rng.standard_normal(nvar))
                a = np.asarray(rhs_mg(t, y, jnp.asarray(p15[n]), s['tab']))
                b = np.asarray(rhs_gr(t, y, jnp.asarray(s['p7'][n]), s['tab']))
                assert np.array_equal(a, b)


def test_chain_rule_to_amplitudes(setup):
    s = setup
    hier, nvar = KM.HIER_MG, KM.NVAR_MG
    CJ = KM.coefficient_jacobian(s['k'])
    p15 = KM.pack_p_mg(s['p7'], s['mu'], s['sig'])
    amps = jnp.concatenate([jnp.ravel(jnp.asarray(s['mu'])), jnp.ravel(jnp.asarray(s['sig']))])

    def lane(v, t, y, k):
        tail = MG.build_mg_vec(G.lane_dict(v[:16].reshape(4, 4), v[16:].reshape(4, 4)), s['bg'])
        return _lane_rhs(t, y, k, jnp.concatenate([s['bgv'], tail]), s['tab'], hier, nvar)
    jl = jax.jit(jax.jacfwd(lane))
    js = jax.jit(jax.jacfwd(KM.rhs_flat_mg, argnums=2))
    rng = np.random.default_rng(9)
    tau0 = float(conformal_time(1.0, s['bg']))
    for n in (10, 60, 120):
        t = float(rng.uniform(0.3 * tau0, tau0))
        y = jnp.asarray(rng.standard_normal(nvar))
        a = np.asarray(js(t, y, jnp.asarray(p15[n]), s['tab']))[:, 7:] @ CJ[n]
        b = np.asarray(jl(amps, t, y, float(s['k'][n])))
        assert np.max(np.abs(a - b)) <= 1e-13 * np.max(np.abs(b))
