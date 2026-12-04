"""Parity tests: gravitax.grids_jax.place_k_nodes_jax vs gravitax.grids.place_k_nodes."""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp

import gravitax  # noqa: F401 — sets float64
from tests._fiducial import _theta_to_params, FIDUCIAL_THETA
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.grids import place_k_nodes as place_k_nodes_np
from gravitax.grids_jax import place_k_nodes_jax


def _build_fiducial():
    p = {kk: float(v) if hasattr(v, 'item') else v
         for kk, v in _theta_to_params(jnp.asarray(FIDUCIAL_THETA, dtype=jnp.float64)).items()}
    bkg = compute_background(p)
    thermo_hist = compute_thermodynamics(bkg, p)
    return bkg, thermo_hist, p


def test_k_nodes_jax_acoustic_parity_at_fiducial():
    """The JAX "acoustic" nodes match the numpy ones at the fiducial cosmology.
    """
    bkg, thermo_hist, p = _build_fiducial()
    N = 400
    k_np = place_k_nodes_np(purpose="acoustic", n_nodes=N, bg=bkg, thermo=thermo_hist, params=p)
    k_jax = place_k_nodes_jax(purpose="acoustic", n_nodes=N, bg=bkg, thermo=thermo_hist, params=p)
    k_jax_np = np.asarray(k_jax)

    assert k_jax_np.shape == k_np.shape, f"shape mismatch: {k_jax_np.shape} vs {k_np.shape}"
    max_abs_diff = float(np.max(np.abs(k_jax_np - k_np)))
    assert max_abs_diff < 1e-10, f"max abs diff {max_abs_diff:.4e} > 1e-10"

    # Endpoints exactly hit the constants
    assert k_jax_np[0] == 1e-5
    assert k_jax_np[-1] == 0.5


def test_k_nodes_jax_envelope_parity_at_fiducial():
    """The JAX "envelope" nodes match the numpy ones at the fiducial cosmology.

    The nodes agree with the numpy ones.
    """
    bkg, thermo_hist, p = _build_fiducial()
    N = 8000
    k_np = place_k_nodes_np(purpose="envelope", n_nodes=N, bg=bkg, thermo=thermo_hist, params=p)
    k_jax = place_k_nodes_jax(purpose="envelope", n_nodes=N, bg=bkg, thermo=thermo_hist, params=p)
    k_jax_np = np.asarray(k_jax)

    assert k_jax_np.shape == k_np.shape
    max_abs_diff = float(np.max(np.abs(k_jax_np - k_np)))
    assert max_abs_diff < 1e-9, f"max abs diff {max_abs_diff:.4e} > 1e-9"

    assert k_jax_np[0] == 1e-5
    assert k_jax_np[-1] == 0.5
