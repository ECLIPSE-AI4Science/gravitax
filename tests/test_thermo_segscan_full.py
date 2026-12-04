"""Full-scan segscan extension.

`recomb_segscan` may set z_saha_end == 2800 (== z_ode_start): NO adaptive prefix -- one fixed-step Rodas5 lax.scan over the
whole [2800, 0] ODE region, with an optional second node-density bump over the He front (he_amp/he_zc/he_w, inert at
he_amp=0.0 via a TRACE-TIME guard).

The default configurations give the same output: he_amp=0.0 builds the same node graph (a test below asserts array
equality against the single-bump formula, evaluated inline).

Constants: n=400, he_amp=3, he_zc=2400, he_w=300.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import (
    solve_recombination_history,
    _compute_recombination_impl,
    _resolve_recomb_segscan,
    _segscan_nodes,
    _SEGSCAN_CLUSTER_A, _SEGSCAN_ZC, _SEGSCAN_W,
)
from gravitax.thermodynamics import CL_SAFE_RECOMB_SEGSCAN_FULL
from gravitax.power_spectrum import PK_PERFORMANCE_RECOMB_SEGSCAN_FULL
from tests._fiducial import FIDUCIAL_THETA, _theta_to_params

_THETA0 = jnp.asarray(np.asarray(FIDUCIAL_THETA, dtype=np.float64))

# Tolerances on xe and Tmat(z>100).
XE_ATOL = 2e-4
TMAT_REL_TOL = 2.5e-2


def _fiducial():
    p = _theta_to_params(_THETA0)
    return p, compute_background(p)


def test_resolver_full_scan_keys():
    cfg = _resolve_recomb_segscan({'n_segments': 200, 'z_saha_end': 1800.0})
    assert cfg['he_amp'] == 0.0  # inert default
    assert cfg['he_zc'] == 2400.0 and cfg['he_w'] == 300.0
    full = _resolve_recomb_segscan(dict(PK_PERFORMANCE_RECOMB_SEGSCAN_FULL))
    assert full['z_saha_end'] == 2800.0 and full['he_amp'] == 3.0
    with pytest.raises(ValueError, match="unknown recomb_segscan keys"):
        _resolve_recomb_segscan({'z_saha_end': 2800.0, 'he_ampp': 1.0})


def test_z_saha_end_range_validation():
    p, bg = _fiducial()
    # 2800 (== z_ode_start) is legal (full-scan mode)...
    _compute_recombination_impl(
        bg, p, recomb_segscan={'n_segments': 50, 'z_saha_end': 2800.0,
                               'he_amp': 3.0})
    # ...but above it, and at/below z_end, must still raise.
    for bad in (2900.0, 0.0):
        with pytest.raises(ValueError, match="out of range"):
            _compute_recombination_impl(
                bg, p, recomb_segscan={'n_segments': 50, 'z_saha_end': bad})


def test_nodes_byte_identical_at_he_amp_zero():
    """he_amp=0.0 must reproduce the single-bump schedule EXACTLY
    For both the default-args call and the
    explicit-0.0 call."""
    z0, z1 = 1800.0, 0.0
    expected = jnp.interp(
        jnp.linspace(0.0, 1.0, 201),
        (lambda cdf: (cdf - cdf[0]) / (cdf[-1] - cdf[0]))(
            jnp.cumsum(1.0 + _SEGSCAN_CLUSTER_A * jnp.exp(
                -0.5 * ((jnp.linspace(z0, z1, 20001) - _SEGSCAN_ZC)
                        / _SEGSCAN_W) ** 2))),
        jnp.linspace(z0, z1, 20001))
    got_default = _segscan_nodes(z0, z1, 200)
    got_explicit = _segscan_nodes(z0, z1, 200, 0.0, 1234.0, 56.0)
    assert np.array_equal(np.asarray(got_default), np.asarray(expected))
    assert np.array_equal(np.asarray(got_explicit), np.asarray(expected))


def test_fullscan_stats_no_prefix_no_rejection():
    p, bg = _fiducial()
    (_, xe, tm), st = _compute_recombination_impl(
        bg, p, recomb_segscan=dict(PK_PERFORMANCE_RECOMB_SEGSCAN_FULL),
        _return_stats=True)
    assert int(st['num_rejected_steps']) == 0
    assert int(st['num_steps']) == PK_PERFORMANCE_RECOMB_SEGSCAN_FULL['n_segments']
    assert int(st['prefix']['num_steps']) == 0
    assert np.isfinite(np.asarray(xe)).all()
    assert np.isfinite(np.asarray(tm)).all()


def test_fullscan_close_to_default():
    """Post-stitch xe/Tmat at the shipped full-scan constants must track the
    default adaptive solve (fiducial).
    """
    p, bg = _fiducial()
    z_r, xe_r, tm_r = _compute_recombination_impl(bg, p)
    z_f, xe_f, tm_f = _compute_recombination_impl(
        bg, p, recomb_segscan=dict(PK_PERFORMANCE_RECOMB_SEGSCAN_FULL))
    z = np.asarray(z_r)
    dxe = np.abs(np.asarray(xe_f) - np.asarray(xe_r))
    assert dxe.max() < XE_ATOL, f"max|dxe|={dxe.max():.2e}"
    zt = z > 100.0
    rel_tm = (np.abs(np.asarray(tm_f)[zt] - np.asarray(tm_r)[zt])
              / np.maximum(np.abs(np.asarray(tm_r)[zt]), 1e-30))
    assert rel_tm.max() < TMAT_REL_TOL, f"max relTmat={rel_tm.max():.2e}"


def test_resample_knob_validation():
    cfg = _resolve_recomb_segscan({'n_segments': 200, 'z_saha_end': 1800.0})
    assert cfg['resample'] == 'linear'  # inert default
    assert CL_SAFE_RECOMB_SEGSCAN_FULL['resample'] == 'cubic'
    with pytest.raises(ValueError, match="resample"):
        _resolve_recomb_segscan({'z_saha_end': 2800.0, 'resample': 'quintic'})


def test_fullscan_cubic_close_to_default():
    """The n=800 cubic-resample constant at thermo level."""
    p, bg = _fiducial()
    z_r, xe_r, tm_r = _compute_recombination_impl(bg, p)
    z_f, xe_f, tm_f = _compute_recombination_impl(
        bg, p, recomb_segscan=dict(CL_SAFE_RECOMB_SEGSCAN_FULL))
    dxe = np.abs(np.asarray(xe_f) - np.asarray(xe_r))
    assert dxe.max() < 5e-5, f"max|dxe|={dxe.max():.2e}"
    z = np.asarray(z_r)
    zt = z > 100.0
    rel_tm = (np.abs(np.asarray(tm_f)[zt] - np.asarray(tm_r)[zt])
              / np.maximum(np.abs(np.asarray(tm_r)[zt]), 1e-30))
    assert rel_tm.max() < 5e-3, f"max relTmat={rel_tm.max():.2e}"




@pytest.mark.slow
@pytest.mark.parametrize("cfg", [
    dict(PK_PERFORMANCE_RECOMB_SEGSCAN_FULL),   # no-prefix branch, LINEAR resample
    dict(CL_SAFE_RECOMB_SEGSCAN_FULL),          # no-prefix branch, CUBIC resample
], ids=["fullscan-linear", "fullscan-cubic"])
def test_fullscan_jacfwd_finite(cfg):
    """Derivatives, also under jit(vmap) with batch=2, through compute_background + the segscan branch of
     _compute_recombination_impl, for BOTH resample modes (no-prefix branch and the CubicSpline stitch)."""
    def obs(theta):
        p = _theta_to_params(theta)
        bg = compute_background(p)
        z, xe, tm = _compute_recombination_impl(bg, p, recomb_segscan=cfg)
        idx = jnp.array([35600, 38000, 39800])  # z = 1100, 500, 50 on z_arr
        return jnp.concatenate([xe[idx], tm[-1:]])

    J = jax.jacfwd(obs)(_THETA0)
    assert np.isfinite(np.asarray(J)).all()

    theta2 = jnp.stack([_THETA0, _THETA0 * 1.01])
    J2 = jax.jit(jax.vmap(jax.jacfwd(obs)))(theta2)
    assert np.isfinite(np.asarray(J2)).all()
    assert np.asarray(J2).shape == (2, 4, 6)
