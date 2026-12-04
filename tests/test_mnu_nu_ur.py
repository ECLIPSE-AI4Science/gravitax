"""Opt-in ultra-relativistic fluid for the massless neutrinos in launch 2 of the massive C_l route (MNU_L2_NU_FLUID=ufa, option key nu_ur).

1. Unset = the default layouts, options and traces: the resolved options carry no nu_ur key, the layouts keep their sizes and
   their dicts carry no nr_fluid key, the environment knob changes nothing, and the build calls of TwoLaunch are the default ones.
2. NVAR: launch 2 with the knob has fewer variables.
3. Values: the fluid right-hand side equals the hierarchy fluid layout's at a state whose massless moments l >= 3 are zero, except at the
   shear (the UFA closure), the sources agree except the Weyl source, and the projection keeps the l = 0, 1, 2 moments.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import kernel_spec as K
from gravitax import perturbations as P
from gravitax import solvers as S

THETA = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544, "mnu": 0.06}
NODES = [0.01, 0.1, 0.3, 0.5]


def test_default_options_layouts_unchanged():
    o = S.resolve_mnu_options({})
    assert "nu_ur" not in o and o == S.MNU_FAST_DEFAULTS
    assert "nu_ur" not in S.resolve_mnu_options(dict(fluid="dfa", nu_ur="off"))
    assert "nr_fluid" not in P.make_hierarchy_config()
    for fluid, nvar in ((False, 144), ("ncdmfa", 63), ("dfa", 63)):
        h = K.make_flat_mnu("cl", 4, 20, fluid)["hier"]
        assert h["nvar"] == nvar and h["lmaxnr"] == 25 and "nr_fluid" not in h
    full, fl = S.mnu_hiers(S.resolve_mnu_options(dict(fluid="dfa")), "cl")
    assert (full["nvar"], fl["nvar"]) == (144, 63) and "nr_fluid" not in fl


def test_env_knob():
    from gravitax.gpu import mnu_e2e as ME
    base = {"fluid": "dfa", "trigger_ktau": 31.0}
    assert ME._with_nu_ur_env(base, {}) is base and ME._with_nu_ur_env(base, {"MNU_L2_NU_FLUID": ""}) is base
    assert ME._with_nu_ur_env(base, {"MNU_L2_NU_FLUID": "off"}) is base
    assert ME._with_nu_ur_env(base, {"MNU_L2_NU_FLUID": "ufa"}) == dict(base, nu_ur="ufa")
    assert ME._with_nu_ur_env(dict(base, nu_ur="off"), {"MNU_L2_NU_FLUID": "ufa"}) == dict(base, nu_ur="off")   # a key already in opts wins
    with pytest.raises(ValueError):
        ME._with_nu_ur_env(base, {"MNU_L2_NU_FLUID": "hier"})
    # the driver cache key (json of the resolved options) differs with the knob and is unchanged without it
    import json
    k0 = json.dumps(S.resolve_mnu_options(base), sort_keys=True)
    k1 = json.dumps(S.resolve_mnu_options(ME._with_nu_ur_env(base, {"MNU_L2_NU_FLUID": "ufa"})), sort_keys=True)
    assert k0 == json.dumps(S.resolve_mnu_options(ME._with_nu_ur_env(base, {})), sort_keys=True) and k0 != k1


def test_option_errors():
    with pytest.raises(ValueError):
        S.resolve_mnu_options(dict(fluid="dfa", nu_ur="fluid"))
    with pytest.raises(ValueError):
        S.resolve_mnu_options(dict(fluid="off", nu_ur="ufa"))     # launch 2 does not exist without the massive fluid


def test_nvar():
    for lane, nfull, nlam in (("cl", 144, 26), ("pk", 79 + 84, 51)):
        a = K.make_flat_mnu(lane, 4, 20, "dfa")["nvar"]
        u = K.make_flat_mnu(lane, 4, 20, "dfa", nr_fluid=True)
        assert u["nvar"] == a - nlam + 3 and u["hier"]["lmaxnr"] == 2 and u["hier"]["ix_nu"] == u["hier"]["ix_r"] + 3
    assert K.make_flat_mnu("cl", 4, 20, "dfa", nr_fluid=True)["nvar"] == 40
    with pytest.raises(AssertionError):
        K.make_flat_mnu("cl", 4, 20, False, nr_fluid=True)
    with pytest.raises(ValueError):
        P.make_hierarchy_config(nr_fluid=True)


@pytest.fixture(scope="module")
def built():
    arrays, objs = K.build_kernel_inputs_mnu_fast([THETA], lane="cl", opts=dict(fluid="dfa", nu_ur="ufa"), k_nodes=NODES)
    assert arrays["options"]["nu_ur"] == "ufa" and arrays["nvar_full"] == 144 and arrays["nvar_fluid"] == 40
    return arrays, objs


def test_values_vs_hierarchy_fluid(built):
    arrays, objs = built
    mid = K.make_flat_mnu("cl", 4, 20, "dfa")      # massless hierarchy, massive fluid (63)
    ur = K.make_flat_mnu("cl", 4, 20, "dfa", nr_fluid=True)
    hm, hu = mid["hier"], ur["hier"]
    ix_r = hu["ix_r"]
    tab, p = jnp.asarray(arrays["tab"][0]), jnp.asarray(arrays["p"][0])
    rng = np.random.RandomState(3)
    for ik in (0, 2, 3):
        for t in (60.0, 150.0, 400.0):
            yu = jnp.asarray(1e-3 * rng.randn(hu["nvar"]))
            ym = jnp.concatenate([yu[:ix_r + 3], jnp.zeros(hm["ix_nu"] - ix_r - 3), yu[ix_r + 3:]])      # l >= 3 massless moments zero
            du = ur["rhs"](t, yu, p[ik], tab)
            dm = mid["rhs"](t, ym, p[ik], tab)
            keep = np.r_[0:ix_r + 2]
            np.testing.assert_allclose(np.asarray(du)[keep], np.asarray(dm)[keep], rtol=1e-13, atol=1e-18)
            np.testing.assert_allclose(np.asarray(du)[ix_r + 3:], np.asarray(dm)[hm["ix_nu"]:], rtol=1e-13, atol=1e-18)   # massive fluid
            k = float(p[ik, 0])
            # the UFA shear closure: -3 pi_r / t + k (q_r + 4/3 z), with k z read from the clxc equation (d delta_c = -k z)
            kz = -float(du[1])
            np.testing.assert_allclose(float(du[ix_r + 2]), -3.0 * float(yu[ix_r + 2]) / t + k * float(yu[ix_r + 1]) + 4.0 / 3.0 * kz, rtol=1e-12, atol=1e-16)
    # sources: the same state, every row except the Weyl source (its massless pi' differs by construction)
    s7 = jnp.asarray(arrays["src_tab"][0][40])
    yu = jnp.asarray(1e-3 * rng.randn(hu["nvar"]))
    ym = jnp.concatenate([yu[:ix_r + 3], jnp.zeros(hm["ix_nu"] - ix_r - 3), yu[ix_r + 3:]])
    su, sm = ur["sources"](200.0, yu, p[1], s7), mid["sources"](200.0, ym, p[1], s7)
    np.testing.assert_allclose(np.asarray(su)[:4], np.asarray(sm)[:4], rtol=1e-13, atol=1e-18)
    assert np.all(np.isfinite(np.asarray(su)))


def test_projection(built):
    arrays, objs = built
    tab, p = jnp.asarray(arrays["tab"][0]), jnp.asarray(arrays["p"][0])
    hf = K.make_flat_mnu("cl", 4, 20, False)["hier"]
    yfull = jnp.asarray(1e-3 * np.random.RandomState(5).randn(hf["nvar"]))
    ymid = K.project_flat(100.0, yfull, p[2], tab, "cl", 4, 20)
    yur = K.project_flat(100.0, yfull, p[2], tab, "cl", 4, 20, nr_fluid=True)
    ix_r = hf["ix_r"]
    assert yur.shape == (40,) and ymid.shape == (63,)
    np.testing.assert_array_equal(np.asarray(yur[:ix_r + 3]), np.asarray(ymid[:ix_r + 3]))       # moments l = 0, 1, 2 and everything before
    np.testing.assert_array_equal(np.asarray(yur[ix_r + 3:]), np.asarray(ymid[-3:]))              # the massive fluid
    # tangent through the projection exists (jvp) and is finite
    _, dy = jax.jvp(lambda yy: K.project_flat(100.0, yy, p[2], tab, "cl", 4, 20, nr_fluid=True), (yfull,), (jnp.ones_like(yfull),))
    assert np.all(np.isfinite(np.asarray(dy)))


def test_flat_equals_jax_path_ur(built):
    """The flat right-hand side / sources / projection of the UFA layout equal the JAX path's (splines) at random points."""
    arrays, objs = built
    worst = K.check_mnu_fast_flat(arrays, objs, n_points=40)
    assert set(worst) == {"rhs_hier", "rhs_fluid", "sources_hier", "sources_fluid", "project"}, worst
    assert max(worst.values()) < 1e-12, worst


def test_two_launch_build_calls(monkeypatch):
    """Unset: TwoLaunch makes exactly the default calls (no nr_fluid keyword, the projection with three arguments); ufa: launch 2
    gets nr_fluid=True, launch 1 is untouched, and check() reports both NVARs. Build and projection stubbed (no engine)."""
    from gravitax.gpu import mnu_two_launch as M
    calls = []

    class H:
        def __init__(self, D):
            self.D = D

    def fake_build(lane, nq, lm, fluid, **kw):
        calls.append(("build", fluid, dict(kw)))
        return H(K.make_flat_mnu(lane, nq, lm, fluid, **({"nr_fluid": True} if kw.get("nr_fluid") else {}))["nvar"])

    monkeypatch.setattr(M, "build_layout", fake_build)
    monkeypatch.setattr(M, "_project_batch", lambda *a: calls.append(("project", a)))
    k = np.geomspace(1e-4, 0.5, 20)
    s4 = {"fluid": "dfa", "trigger_ktau": 31.0, "k_fluid": 0.05, "n_q": 4, "l_max_nu": 20}
    d = M.TwoLaunch("cl", s4, k, device="cpu")
    assert [c[0] for c in calls] == ["build", "build", "project"]
    assert all("nr_fluid" not in c[2] for c in calls if c[0] == "build") and calls[2][1] == ("cl", 4, 20, None, False)     # (lmaxnr, nr_fluid) after the lmax_nu_massless option
    assert (d.nvar1, d.nvar2) == (144, 63)
    calls.clear()
    u = M.TwoLaunch("cl", dict(s4, nu_ur="ufa"), k, device="cpu")
    assert "nr_fluid" not in calls[0][2] and calls[1][2].get("nr_fluid") is True and calls[2][1] == ("cl", 4, 20, None, True)
    assert (u.nvar1, u.nvar2) == (144, 40)
    with pytest.raises(AssertionError):
        M.TwoLaunch("pk", dict(s4, nu_ur="ufa"), k, device="cpu")


def test_psi_guard_points_at_ufa_shear():
    from gravitax.gpu import mnu_two_launch as M
    kd = M.build_kwargs("cl", "dfa", 4, 20)
    ku = M.build_kwargs("cl", "dfa", 4, 20, nr_fluid=True)
    hu = K.make_flat_mnu("cl", 4, 20, "dfa", nr_fluid=True)["hier"]
    assert ku["psi_guard"] == kd["psi_guard"] and ku["psi_guard"][2] == hu["ix_r"] + 2
    assert {k: v for k, v in ku.items() if k != "psi_guard"} == {k: v for k, v in kd.items() if k != "psi_guard"}
