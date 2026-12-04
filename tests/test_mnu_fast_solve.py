"""Two-phase massive-neutrino solve, options and preset.

1. preset_mnu.json (beside preset.json): its exact
   setting equals the code's defaults, which keep the fluid off; its preset options are the dispersive fluid with k_fluid 0.05, n_q 4, l_max_nu 20.
2. Options and the static per-node switch rule (k_fluid, a k-dependent trigger, the end of the saves).
3. Save split: splitting the solve at tau_sw with the fluid off (the hierarchy continues) reproduces the single solve
   at every save, with no spike next to tau_sw.
4. Fluid on: the neutrino density contrast at z = 0 follows the reference fluid-on over fluid-off ratio.
"""
import json
import os

import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)

from gravitax import perturbations as P
from gravitax import solvers as S
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics

from gravitax.data import reference_preset_file
PRESET_MNU = reference_preset_file("preset_mnu.json")   # package data
BASE = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9,
        "tau_reion": 0.0544, "N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05, "ell_max": 2500,
        "mnu": 0.06, "num_massive_nu": 1}


def test_preset_mnu_json_equals_code_defaults():
    with open(PRESET_MNU) as f:
        pre = json.load(f)
    assert pre["exact_setting"] == S.MNU_FAST_DEFAULTS
    assert pre["lanes"] == S.MNU_FAST_LANES
    assert S.MNU_FAST_DEFAULTS["fluid"] == "off"
    # the preset: dispersive fluid, k_fluid 0.05, n_q 4, l_max_nu 20, already in resolved form
    setting4 = {"fluid": "dfa", "trigger_ktau": 31.0, "k_fluid": 0.05, "n_q": 4, "l_max_nu": 20}
    assert pre["massive_neutrinos"] == setting4 == S.resolve_mnu_options(pre["massive_neutrinos"])


def test_options_and_switch_rule():
    o = S.resolve_mnu_options()
    assert o == S.MNU_FAST_DEFAULTS
    k = np.array([0.001, 0.1, 0.15, 0.3, 1.0])
    assert np.all(np.isinf(S.mnu_switch_times(k, 14000.0, o)))                  # fluid off: nobody switches
    on = S.resolve_mnu_options(fluid="ncdmfa")
    np.testing.assert_array_equal(S.mnu_switch_times(k, 14000.0, on), [np.inf, np.inf, 31 / 0.15, 31 / 0.3, 31.0])
    low = S.resolve_mnu_options(fluid="ncdmfa", k_fluid=0.0)
    np.testing.assert_array_equal(S.mnu_switch_times([0.002, 0.0023], 14000.0, low), [np.inf, 31 / 0.0023])
    kdep = S.resolve_mnu_options(fluid="ncdmfa", trigger_ktau=[(0.15, 31.0), (0.5, 100.0)])
    np.testing.assert_array_equal(S.mnu_switch_times(k, 14000.0, kdep), [np.inf, np.inf, 31 / 0.15, 31 / 0.3, 100.0])
    for bad in (dict(fluid="cdm"), dict(n_q=7), dict(l_max_nu=2), dict(trigger_ktau=-1.0),
                dict(trigger_ktau=[(0.5, 31.0), (0.1, 40.0)]), dict(k_fluid=-1.0), dict(lmax=3)):
        with pytest.raises(ValueError):
            S.resolve_mnu_options(**bad)
    with pytest.raises(ValueError):
        S.resolve_mnu_options(fluid="dispersive")              # the dispersive fluid is spelled 'dfa'
    dfa = S.resolve_mnu_options(fluid="dfa")
    np.testing.assert_array_equal(S.mnu_switch_times(k, 14000.0, dfa), S.mnu_switch_times(k, 14000.0, on))
    assert S.mnu_hiers(dfa, "cl")[1]['nu_fluid_kind'] == "dfa" and S.mnu_hiers(on, "cl")[1]['nu_fluid_kind'] == "ncdmfa"
    hf, hu = S.mnu_hiers(on, "cl")
    assert (hf['nvar'], hu['nvar']) == (60 + 4 * 21, 63)
    hf, hu = S.mnu_hiers(o, "pk")
    assert (hf['nvar'], hu) == (79 + 4 * 21, None)


@pytest.fixture(scope="module")
def grid():
    bg = compute_background(BASE)
    th = compute_thermodynamics(bg, BASE)
    g = P.tabulate_perturbation_inputs(bg, th)
    tau_out = np.geomspace(1.0, float(bg['tau0']) - 1.0, 400)
    return bg, g, tau_out


K_NODES = np.array([0.2, 0.6])
OPTS = dict(fluid="ncdmfa", n_q=3, l_max_nu=12)


def test_split_without_fluid_matches_single_solve(grid):
    bg, g, tau_out = grid
    kw = dict(rtol=1e-8, atol=1e-12, lane="cl")
    one = S.mnu_sources_grid(K_NODES, tau_out, g, bg, dict(OPTS, fluid="off"), **kw)
    two = S.mnu_sources_grid(K_NODES, tau_out, g, bg, OPTS, split_without_fluid=True, **kw)
    assert np.all(np.isinf(one['tau_switch'])) and np.allclose(two['tau_switch'], 31.0 / K_NODES)
    assert np.all(two['steps'][:, 1] > 0)
    for i in range(K_NODES.size):
        a, b = one['obs'][i], two['obs'][i]
        assert np.all(np.isfinite(b))
        scale = np.max(np.abs(a), axis=1, keepdims=True)
        err = np.abs(b - a) / scale
        assert np.max(err) < 1e-5, (K_NODES[i], np.max(err, axis=1))
        j = int(np.searchsorted(tau_out, two['tau_switch'][i]))
        near = err[:, max(j - 3, 0):j + 3]
        assert np.max(near) <= max(10 * np.median(err), 1e-7), (K_NODES[i], np.max(near), np.median(err))


# GRAVITAX's own stored ratio (one state at 0.06 eV, z = 0, fluid on against fluid off, n_q 4, l_max 20):
# delta_nu ratio 0.4888 at k = 0.3/Mpc and 0.4315 at 0.6/Mpc.
REF_DNU_RATIO = {0.3: 0.4888, 0.6: 0.4315}


def test_fluid_on_neutrino_density_tracks_reference(grid):
    """Fluid on against fluid off at the preset's n_q 4, l_max 20: delta_nu at z = 0 within 0.01 of the reference ratio (a
    sign or closure error moves it by tens of per cent); delta_c within 1e-3 (the off run's l_max-20 truncation)."""
    bg, g, _ = grid
    tau_out = np.geomspace(1.0, float(bg['tau0']), 60)
    k = np.array(sorted(REF_DNU_RATIO))
    kw = dict(rtol=1e-7, atol=1e-11, lane="pk")
    off = S.mnu_sources_grid(k, tau_out, g, bg, dict(fluid="off"), **kw)
    on = S.mnu_sources_grid(k, tau_out, g, bg, dict(fluid="ncdmfa"), **kw)
    assert np.all(np.isfinite(on['obs'])) and np.all(on['steps'][:, 1] > 0)
    for i, kk in enumerate(k):
        o, f = off['obs'][i], on['obs'][i]
        assert abs(f[7, -1] / o[7, -1] - REF_DNU_RATIO[kk]) < 0.01, (kk, f[7, -1] / o[7, -1])
        assert abs(f[5, -1] / o[5, -1] - 1.0) < 1e-3, (kk, f[5, -1] / o[5, -1])