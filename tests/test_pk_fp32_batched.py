"""fp32 mixed-precision LU for the BATCHED P(k) Rosenbrock solver (Rodas5PBatched passes
the fp32 factor / solve through gradsolve's solve_w= hook).

fp32-LU keeps the ODE state in fp64 and runs only the per-step LU factorize +
back-solve in fp32.
It is also available on the non-batched C_ell solver (`Rodas5TransformedFp32LU`); here it is used on
the P(k) problem, which uses the BATCHED solver (`Rodas5BatchedFast`).

Three checks, all value checks:
  1. accuracy: fp32 vs fp64 delta_c/delta_b at the `_evolve_batch_k_transfer`
     level stay < 3e-4.
  2. identical: the default lu_precision='fp64' is np.array_equal to a call
     that never passes lu_precision.
  3. engages: lu_precision='fp32' DIFFERS from fp64 (not a silent no-op)
     but by < 3e-4 relative on P_k.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import gravitax.solvers as solvers
from gravitax.solvers import _evolve_batch_k_transfer
from gravitax.background import compute_background, conformal_time
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.perturbations import tabulate_perturbation_inputs
from gravitax.power_spectrum import compute_pk

_P = {'h': 0.6736, 'omega_c_h2': 0.1200, 'omega_b_h2': 0.02237, 'tau_reion': 0.0544, 'n_s': 0.9649,
      'A_s': 2.1e-9, 'N_eff': 3.044, 'mnu': 0.0, 'T_cmb': 2.7255, 'Y_He': 0.245, 'n_run': 0.0, 'ell_max': 2500,
      'k_pivot': 0.05}

# Reduced sizes.
_SMOKE = dict(z_arr=[0.0], kmax=0.5, nk=48, lmax_pk=12)
_BATCHED = dict(solver='rodas5p', parallel_mode='batched', err_norm='matter',
                rtol=1e-4, atol=1e-4)


@pytest.fixture(scope="module")
def bg_th():
    bg = compute_background(_P)
    return bg, compute_thermodynamics(bg, _P)


# Separate wrappers keep the fp32 and fp64 traces apart.
def _ev_fp64(*a, **k):
    return _evolve_batch_k_transfer(*a, **k)


def _ev_fp32(*a, **k):
    return _evolve_batch_k_transfer(*a, **k)


def _solve_batch(wrapper, flag, k_batch, tau_out, pgrid, bg):
    """Run one shared-dt batched transfer solve under the given fp32-LU flag,
    jitting the given wrapper so fp32 genuinely re-traces."""
    prev = solvers._RODAS5_USE_FP32_LU
    solvers._RODAS5_USE_FP32_LU = flag
    try:
        fn = jax.jit(
            wrapper,
            static_argnames=('has_massive_nu_pert', 'lmax_pk', 'max_steps',
                             'tca_apply_slip', 'drop_polarization',
                             'de_dynamical', 'de_model', 'err_norm'))
        dc, db, _dn = fn(
            k_batch, tau_out, pgrid['bg_vec'], pgrid['sp_a'],
            pgrid['sp_opacity'], pgrid['sp_cs2'],
            jnp.float64(bg['grhornomass']), jnp.float64(bg['grhob']),
            jnp.float64(bg['grhoc']), jnp.float64(pgrid['grho_rad']),
            logrhonu_spline=pgrid['logrhonu_spline'],
            has_massive_nu_pert=False, lmax_pk=12,
            rtol=1e-4, atol=1e-4, drop_polarization=True, err_norm='matter')
        return np.asarray(dc), np.asarray(db)
    finally:
        solvers._RODAS5_USE_FP32_LU = prev


def test_fp32_batched_solver_is_floor_safe(bg_th):
    """fp32-LU vs fp64-LU delta_c/delta_b at the batched-solve level < 3e-4."""
    bg, th = bg_th
    # Under the flag the batched solver builds Rodas5PBatched with the fp32 solve_w= hook (fails clearly if not).
    prev = solvers._RODAS5_USE_FP32_LU
    solvers._RODAS5_USE_FP32_LU = True
    try:
        assert solvers._rodas5p_solver(batched=True).lu_fp32
    finally:
        solvers._RODAS5_USE_FP32_LU = prev

    pgrid = tabulate_perturbation_inputs(bg, th)
    tau0 = conformal_time(1.0, bg)
    tau_out = jnp.reshape(jnp.asarray(tau0, dtype=jnp.float64), (1,))
    k_batch = jnp.asarray(np.logspace(np.log10(1e-3), np.log10(0.5), 12))

    dc64, db64 = _solve_batch(_ev_fp64, False, k_batch, tau_out, pgrid, bg)
    dc32, db32 = _solve_batch(_ev_fp32, True, k_batch, tau_out, pgrid, bg)

    # The fp32 result differs from the fp64 result.
    assert not np.array_equal(dc32, dc64), "fp32 result equals fp64"

    rel_dc = np.abs(dc32 - dc64) / np.maximum(np.abs(dc64), 1e-300)
    rel_db = np.abs(db32 - db64) / np.maximum(np.abs(db64), 1e-300)
    assert np.all(np.isfinite(dc32)) and np.all(np.isfinite(db32))
    assert rel_dc.max() < 3e-4, f"delta_c fp32-vs-fp64 max rel {rel_dc.max():.2e}"
    assert rel_db.max() < 3e-4, f"delta_b fp32-vs-fp64 max rel {rel_db.max():.2e}"


def test_lu_precision_fp64_default_is_byte_identical(bg_th):
    """The default lu_precision='fp64' is byte-identical to omitting the kwarg."""
    bg, th = bg_th
    base = compute_pk(bg, th, _P, **_BATCHED, **_SMOKE)
    fp64 = compute_pk(bg, th, _P, lu_precision='fp64', **_BATCHED, **_SMOKE)
    assert np.array_equal(np.asarray(base['P_k']), np.asarray(fp64['P_k']))
    assert np.array_equal(np.asarray(base['sigma_8']), np.asarray(fp64['sigma_8']))


def test_lu_precision_fp32_engages_and_is_floor_safe(bg_th):
    """lu_precision='fp32' DIFFERS from fp64 (not a silent no-op) but < 3e-4 rel."""
    bg, th = bg_th
    fp64 = compute_pk(bg, th, _P, lu_precision='fp64', **_BATCHED, **_SMOKE)
    fp32 = compute_pk(bg, th, _P, lu_precision='fp32', **_BATCHED, **_SMOKE)
    P64 = np.asarray(fp64['P_k']).ravel()
    P32 = np.asarray(fp32['P_k']).ravel()
    assert np.all(np.isfinite(P32))
    assert not np.array_equal(P32, P64), "fp32 result equals fp64"
    rel = np.abs(P32 - P64) / np.maximum(np.abs(P64), 1e-300)
    assert rel.max() < 3e-4, f"P_k fp32-vs-fp64 max rel {rel.max():.2e}"


def test_lu_precision_fp32_scoped_to_batched_rodas5(bg_th):
    """fp32 LU applies to the batched Rosenbrock solver."""
    bg, th = bg_th
    # default solver (kvaerno5 + vmap).
    with pytest.raises(ValueError, match="not available in this release"):        # the release's neutral refusal
        compute_pk(bg, th, _P, lu_precision='fp32', **_SMOKE)
    # rodas5p but vmap (per-k independent solves, not the batched LU).
    with pytest.raises(ValueError, match="not available in this release"):
        compute_pk(bg, th, _P, lu_precision='fp32', solver='rodas5p',
                   parallel_mode='vmap', **_SMOKE)
    # an unknown value is rejected too.
    with pytest.raises(ValueError, match="lu_precision"):
        compute_pk(bg, th, _P, lu_precision='fp16', **_BATCHED, **_SMOKE)
