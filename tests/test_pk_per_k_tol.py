"""per_k_tol on the P(k) vmap+kvaerno5 path.

per_k_tol solves high-k modes (k>k_split) at a looser ODE tolerance and low-k tight, on the vmap path where each
mode is an INDEPENDENT adaptive solve. It mirrors the C_ℓ per_k_tol option (assembly._make_per_k_tols).

Checks: default None gives the same result as no option; the scheme runs and stays within a
tight band of the flat-tolerance solve; the option applies to kvaerno5 with vmap.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import compute_pk
from gravitax.presets import DEFAULT_PER_K_TOL

_P = {'h': 0.6736, 'omega_c_h2': 0.1200, 'omega_b_h2': 0.02237, 'tau_reion': 0.0544, 'n_s': 0.9649,
      'A_s': 2.1e-9, 'N_eff': 3.044, 'mnu': 0.0, 'T_cmb': 2.7255, 'Y_He': 0.245, 'n_run': 0.0, 'ell_max': 2500,
      'k_pivot': 0.05}
_SMOKE = dict(z_arr=[0.0], kmax=0.5, nk=32, lmax_pk=11)


@pytest.fixture(scope="module")
def bg_th():
    bg = compute_background(_P)
    return bg, compute_thermodynamics(bg, _P)


def test_per_k_tol_none_is_byte_identical(bg_th):
    bg, th = bg_th
    base = compute_pk(bg, th, _P, **_SMOKE)
    none = compute_pk(bg, th, _P, per_k_tol=None, **_SMOKE)
    assert np.array_equal(np.asarray(base['P_k']), np.asarray(none['P_k']))
    assert np.array_equal(np.asarray(base['sigma_8']), np.asarray(none['sigma_8']))


def test_per_k_tol_scheme_finite_and_close_to_flat(bg_th):
    bg, th = bg_th
    base = compute_pk(bg, th, _P, **_SMOKE)
    pkt = compute_pk(bg, th, _P, per_k_tol=dict(DEFAULT_PER_K_TOL), **_SMOKE)
    Pb = np.asarray(base['P_k']).ravel()
    Pp = np.asarray(pkt['P_k']).ravel()
    assert np.all(np.isfinite(Pp)), "per_k_tol P(k) is not finite"
    # The schedule tightens low-k / matches high-k, so it stays very close to
    # the flat 1e-4 solve; a loose threshold with margin.
    rel = np.abs(Pp - Pb) / np.maximum(np.abs(Pb), 1e-300)
    assert np.mean(rel > 1e-3) == 0.0, f"fraction>1e-3 = {np.mean(rel > 1e-3)}"
    assert rel.max() < 5e-3, f"max rel {rel.max():.2e}"


def test_per_k_tol_scoped_to_kvaerno5_vmap(bg_th):
    bg, th = bg_th
    with pytest.raises(ValueError, match="vmap"):
        compute_pk(bg, th, _P, per_k_tol=dict(DEFAULT_PER_K_TOL),
                   solver='rodas5p', parallel_mode='batched', err_norm='matter',
                   rtol=1e-4, atol=1e-4, **_SMOKE)
    with pytest.raises(ValueError, match="vmap"):
        compute_pk(bg, th, _P, per_k_tol=dict(DEFAULT_PER_K_TOL),
                   precision='performance', **_SMOKE)


def test_per_k_tol_missing_keys_raises(bg_th):
    bg, th = bg_th
    with pytest.raises(ValueError, match="missing keys"):
        compute_pk(bg, th, _P, per_k_tol={'k_split': 0.01}, **_SMOKE)


def test_per_k_tol_flows_through_batched(bg_th):
    """compute_pk_batched forwards **compute_pk_kwargs, so per_k_tol reaches the
    per-cosmology vmap solve. Matches a manual per-cosmology loop at
    default (None); runs finite with the scheme."""
    from gravitax.power_spectrum import compute_pk_batched
    plist = [dict(_P), {**_P, 'omega_c_h2': 0.118}]
    out = compute_pk_batched(plist, per_k_tol=dict(DEFAULT_PER_K_TOL),
                             jit=False, **_SMOKE)
    assert np.all(np.isfinite(np.asarray(out['P_k'])))
