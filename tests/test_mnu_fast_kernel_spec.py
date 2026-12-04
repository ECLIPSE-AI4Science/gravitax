"""Flat kernel functions of the massive fast path.

1. make_flat_mnu's right-hand sides and sources (C_l and P(k) lanes, hierarchy and fluid layouts) and project_flat
   equal the JAX path (perturbations / solvers on the reference spline objects) at random points;
   both fluid kinds, the standard ('ncdmfa') and the dispersive fluid ('dfa'), for every test of this file.
2. build_kernel_inputs_mnu_fast's layout: 8-entry parameter rows, 7-column source rows (the last is d ln p_nu / d ln a),
   initial states of the hierarchy layout, switch times and launch 1's end.
3. project_flat's tangent in amnu (the m_nu direction through the projection) against a central finite difference.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import kernel_spec as K
from gravitax import perturbations as P

THETA = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9,
         "tau_reion": 0.0544, "mnu": 0.06}
NODES = {"cl": [1e-3, 0.01, 0.1, 0.16, 0.3, 0.5], "pk": [1e-3, 0.05, 0.2, 1.0, 5.0]}


@pytest.fixture(scope="module", params=[("cl", "ncdmfa"), ("pk", "ncdmfa"), ("cl", "dfa"), ("pk", "dfa")],
                ids=lambda x: "-".join(x))
def built(request):
    lane, fluid = request.param
    arrays, objs = K.build_kernel_inputs_mnu_fast([THETA], lane=lane, opts=dict(fluid=fluid), k_nodes=NODES[lane],
                                                  z=[0.0, 1.0, 3.0])
    assert arrays['options']['fluid'] == fluid
    return lane, arrays, objs


def test_flat_equals_jax_path(built):
    lane, arrays, objs = built
    worst = K.check_mnu_fast_flat(arrays, objs, n_points=60)
    assert set(worst) == {"rhs_hier", "rhs_fluid", "sources_hier", "sources_fluid", "project"}, worst
    assert max(worst.values()) < 1e-12, worst


def test_builder_layout(built):
    lane, a, objs = built
    k = np.asarray(NODES[lane])
    nvar_full = {"cl": 60, "pk": 79}[lane] + 4 * 21
    assert a['nvar_full'] == nvar_full and a['nvar_fluid'] == nvar_full - 4 * 21 + 3
    n_save = a['tau_out'].size if lane == "cl" else 3
    assert a['p'].shape == (1, k.size, 8) and a['tab'].shape == (1, K.TAB_MNU_LEN)
    assert a['y0'].shape == (1, k.size, nvar_full) and a['src_tab'].shape == (1, n_save, K.SRC_ROW_MNU_FAST)
    np.testing.assert_array_equal(np.isinf(a['tau_switch'][0]), k < 0.15)
    np.testing.assert_allclose(a['tau_switch'][0][k >= 0.15], 31.0 / k[k >= 0.15], rtol=1e-15)
    np.testing.assert_array_equal(a['t1'][0], np.minimum(a['tau_switch'][0], a['t_end'][0]))
    g = objs[0]['pgrid']
    saves = a['tau_out'] if lane == "cl" else a['tau_save'][0]
    lna = np.log(np.asarray(g['sp_a'].evaluate(jnp.asarray(saves))))
    np.testing.assert_allclose(a['src_tab'][0, :, 6], np.asarray(g['logpnu_spline'].derivative(jnp.asarray(lna))),
                               rtol=1e-14, atol=0)
    hier = K.make_flat_mnu(lane, 4, 20, False)['hier']
    t0 = a['t0'] if lane == "cl" else a['t0'][0]
    bg = objs[0]['bg']
    for i in (0, k.size - 1):
        y0 = P.initial_state_adiabatic(k[i], t0[i], bg['grhornomass'], bg['grhob'], bg['grhoc'], g['grho_rad'],
                             amnu=g['bg_vec'][6], grho_mnu=g['bg_vec'][5], nvar=hier['nvar'], nqmax=4,
                             ix_r=hier['ix_r'], ix_nu=hier['ix_nu'])
        np.testing.assert_allclose(a['y0'][0, i], np.asarray(y0), rtol=1e-14, atol=1e-300)
    off = K.build_kernel_inputs_mnu_fast([THETA], lane=lane, k_nodes=NODES[lane], z=[0.0])[0]
    assert off['nvar_fluid'] == 0 and np.all(np.isinf(off['tau_switch']))


def test_project_flat_amnu_tangent(built):
    lane, a, _ = built
    tab = jnp.asarray(a['tab'][0])
    p = jnp.asarray(a['p'][0, -1])
    y = jnp.asarray(np.random.default_rng(3).standard_normal(a['nvar_full']))
    t_sw = 31.0 / NODES[lane][-1]
    f = lambda amnu: K.project_flat(t_sw, y, p.at[7].set(amnu), tab, lane)
    _, tan = jax.jvp(f, (p[7],), (1.0,))
    h = 1e-3 * float(p[7])
    fd = (f(p[7] + h) - f(p[7] - h)) / (2 * h)
    nu = slice(a['nvar_fluid'] - 3, a['nvar_fluid'])
    np.testing.assert_allclose(np.asarray(tan[nu]), np.asarray(fd[nu]), rtol=1e-6, atol=1e-12 * float(jnp.max(jnp.abs(fd))))
    assert float(jnp.max(jnp.abs(tan[nu]))) > 0.0 and float(jnp.max(jnp.abs(tan[:nu.start]))) == 0.0


def test_dump_roundtrip(built, tmp_path):
    lane, a, _ = built
    path = tmp_path / f"mnu_fast_{lane}.npz"
    K.dump_kernel_inputs_mnu_fast(path, a, cells=["fid"])
    with np.load(path) as f:
        assert str(f['lane']) == lane and int(f['src_row']) == 7 and int(f['tab_len']) == K.TAB_MNU_LEN
        np.testing.assert_array_equal(f['y0'], a['y0'])
        np.testing.assert_array_equal(f['t1'], a['t1'])


def test_two_launch_flow_on_flat_inputs_equals_jax_path(built):
    """The launch sequence a kernel runs (launch 1, project_flat, launch 2), with the ODE solver on the flat functions and
    the builder's arrays (t0, t1, y0, saves, source rows), against solvers.mnu_sources_grid on the reference spline objects."""
    from gravitax import solvers as S
    lane, a, objs = built
    i = 3                                               # a switching node (k = 0.16 / 1.0)
    assert np.isfinite(a['tau_switch'][0, i])
    tab, p = jnp.asarray(a['tab'][0]), jnp.asarray(a['p'][0, i])
    saves = jnp.asarray(a['tau_out'] if lane == "cl" else a['tau_save'][0])
    t0 = float(a['t0'][i] if lane == "cl" else a['t0'][0, i])
    t1, t_end = float(a['t1'][0, i]), float(a['t_end'][0])
    fluid = a['options']['fluid']
    full, fl = K.make_flat_mnu(lane, 4, 20, False), K.make_flat_mnu(lane, 4, 20, fluid)
    rt, at = 1e-6, 1e-10
    s1 = S._kvaerno5_lane_solve(lambda t, y, _: full['rhs'](t, y, p, tab), t0, t1, jnp.asarray(a['y0'][0, i]),
                                jnp.minimum(saves, t1), rt, at, 32768)
    y2 = K.project_flat(t1, s1.ys[-1], p, tab, lane)
    s2 = S._kvaerno5_lane_solve(lambda t, y, _: fl['rhs'](t, y, p, tab), t1, t_end, y2, jnp.maximum(saves, t1), rt, at,
                                32768)
    rows = jnp.asarray(a['src_tab'][0])
    src1 = jax.vmap(lambda t, y, r: full['sources'](t, y, p, r))(saves, s1.ys, rows)
    src2 = jax.vmap(lambda t, y, r: fl['sources'](t, y, p, r))(saves, s2.ys, rows)
    flat = np.asarray(jnp.where((saves <= t1)[:, None], src1, src2))
    g, bg = objs[0]['pgrid'], objs[0]['bg']
    ref = S.mnu_sources_grid(np.asarray(NODES[lane])[i:i + 1], np.asarray(saves), g, bg, dict(fluid=fluid),
                             lane=lane, rtol=rt, atol=at)['obs'][0]
    ref = ref[:5].T if lane == "cl" else np.stack([(p[3] * ref[5] + p[4] * ref[6]) / (p[3] + p[4]), ref[5], ref[6],
                                                    ref[7]], -1)
    err = np.max(np.abs(flat - ref), axis=0) / np.max(np.abs(ref), axis=0)
    # The two solves agree to the solver tolerance (rtol 1e-6).
    bars = np.array([1e-6] * 5 if lane == "cl" else [1e-6, 1e-6, 1e-6, 1e-5])
    assert np.all(err < bars), err
