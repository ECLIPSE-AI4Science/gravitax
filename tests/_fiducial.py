"""Fiducial parameter vector and fixed grids shared by the derivative and thermodynamics tests."""
import jax.numpy as jnp

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics, solve_recombination_history
from gravitax.grids import place_k_nodes, place_tau_nodes

PARAM_NAMES = ['omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion']

# Planck 2018 best-fit (fiducial)
FIDUCIAL_THETA = jnp.array([0.02237, 0.1200, 0.6736, 0.9649, 2.1e-9, 0.0544])

# Fixed parameters (not differentiated)
FIXED_PARAMS = {
    'N_eff': 3.044,
    'T_cmb': 2.7255,
    'Y_He': 0.245,
    'k_pivot': 0.05,
    'ell_max': 2500,
    'mnu': 0.0,
    'n_run': 0.0,
}


def _theta_to_params(theta):
    """Convert a 6-element parameter vector to a dict for compute_cls."""
    return {
        'omega_b_h2': theta[0],
        'omega_c_h2': theta[1],
        'h': theta[2],
        'n_s': theta[3],
        'A_s': theta[4],
        'tau_reion': theta[5],
        **FIXED_PARAMS,
    }


def precompute_scaffolding(N_k_ode=400, N_k_fine=4000, N_tau=1000,
                           theta0=None):
    """Precompute non-traceable scaffolding at the fiducial cosmology.

    Background grids, recombination history, and Bessel table parameters
    are precomputed once and reused for all samples.

    Parameters
    ----------
    N_k_ode : int
        Number of k-modes for ODE evolution.
    N_k_fine : int
        Number of fine k-modes for C_ell integration.
    N_tau : int
        Number of tau output points.
    theta0 : array-like, optional
        Fiducial parameter vector. Defaults to Planck 2018.

    Returns
    -------
    dict with keys: recomb_data, z_re_fixed, k_arr, k_fine, tau_out,
    bessel_xmax, N_k_ode, N_k_fine, N_tau.
    """
    if theta0 is None:
        theta0 = FIDUCIAL_THETA

    print("Precomputing scaffolding at fiducial cosmology...")
    params = _theta_to_params(theta0)
    params_concrete = {k: float(v) if isinstance(v, (jnp.ndarray, float)) else v
                       for k, v in params.items()}

    bg = compute_background(params_concrete)
    recomb_data = solve_recombination_history(bg, params_concrete)
    thermo = compute_thermodynamics(bg, params_concrete)
    z_re_fixed = float(thermo['z_reion'])

    k_arr = place_k_nodes(purpose="acoustic", n_nodes=N_k_ode, bg=bg, thermo=thermo, params=params_concrete)
    k_lo, k_hi = k_arr[0], k_arr[-1]
    k_fine = place_k_nodes(
            purpose="envelope",
            n_nodes=N_k_fine,
            bg=bg,
            thermo=thermo,
            params=params_concrete,
            k_range=(k_lo, k_hi))
    tau_out = place_tau_nodes(
            n_nodes=N_tau,
            k_top=k_arr[-1],
            bg=bg,
            thermo=thermo,
            tau_range=(1.0, bg['tau0'] - 1))

    tau0 = float(bg['tau0'])
    bessel_xmax = float(k_fine[-1]) * (tau0 - float(tau_out[0])) + 2.0

    # Cache grid constants that compute_thermodynamics skips in its traceable
    # branch (recomb_data!=None). compute_cls / compute_cls_fast still need
    # these (e.g. tau_star for the lensing kernel). Since these are
    # grid-building quantities — discrete, non-differentiable choices — it's
    # correct to hold them fixed at the fiducial cosmology across all samples.
    grid_constants = {k: thermo[k] for k in
                      ('r_s', 'z_star', 'tau_star', 'k_D',
                       'delta_tau_rec', 'tau_reion', 'delta_tau_reion')
                      if k in thermo}

    print(f"  z_re = {z_re_fixed:.2f}")
    print(f"  {len(k_arr)} ODE k-modes, {len(k_fine)} fine k-modes, {len(tau_out)} tau steps")
    print(f"  bessel_xmax = {bessel_xmax:.1f}")

    return {
        'recomb_data': recomb_data,
        'z_re_fixed': z_re_fixed,
        'k_arr': k_arr,
        'k_fine': k_fine,
        'tau_out': tau_out,
        'bessel_xmax': bessel_xmax,
        'grid_constants': grid_constants,
        'N_k_ode': N_k_ode,
        'N_k_fine': N_k_fine,
        'N_tau': N_tau,
    }
