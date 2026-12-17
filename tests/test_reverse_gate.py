"""Check of the differentiation interface in the routine suite: a bare jax.grad through the default
compute_cls path raises."""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.grids import place_k_nodes, place_tau_nodes

PARAM_NAMES = ['omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion']
THETA0 = jnp.array([0.02237, 0.1200, 0.6736, 0.9649, 2.1e-9, 0.0544])
FIXED = {'N_eff': 3.044, 'mnu': 0.0, 'T_cmb': 2.7255, 'Y_He': 0.245, 'n_run': 0.0, 'ell_max': 2500,
         'k_pivot': 0.05}


def _make_params(theta):
    return {'omega_b_h2': theta[0], 'omega_c_h2': theta[1], 'h': theta[2],
            'n_s': theta[3], 'A_s': theta[4], 'tau_reion': theta[5], **FIXED}


def _scaffold(N_k_ode=15, N_k_fine=120, N_tau=60, tau_margin=1.0, xmax_factor=1.0):
    pc = {k: (float(v) if isinstance(v, (jnp.ndarray, float)) else v)
          for k, v in _make_params(THETA0).items()}
    bg = compute_background(pc)
    thermo = compute_thermodynamics(bg, pc)
    z_re = float(thermo['z_reion'])
    k_coarse = place_k_nodes(purpose="acoustic", n_nodes=N_k_ode, bg=bg, thermo=thermo, params=pc)
    k_dense = place_k_nodes(
            purpose="envelope",
            n_nodes=N_k_fine,
            bg=bg,
            thermo=thermo,
            params=pc,
            k_range=(k_coarse[0], k_coarse[-1]))
    tau_nodes = place_tau_nodes(
            n_nodes=N_tau,
            k_top=k_coarse[-1],
            bg=bg,
            thermo=thermo,
            tau_range=(1.0, bg['tau0'] - tau_margin))
    x_max = float(k_dense[-1]) * (xmax_factor * float(bg['tau0']) - float(tau_nodes[0])) + 2.0
    return dict(z_re=z_re, k_arr=k_coarse, k_fine=k_dense, tau_out=tau_nodes,
                bessel_xmax=x_max)


def _loss(scaf):
    def loss(theta):
        p = _make_params(theta)
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p, z_re_fixed=scaf['z_re'])
        res = compute_cls(bg, th, p, k_interp='cubic', k_arr=scaf['k_arr'], k_fine=scaf['k_fine'],
                          tau_out=scaf['tau_out'], bessel_xmax=scaf['bessel_xmax'],
                          solver='kvaerno5')
        return jnp.sum(res['Dl_TT'])
    return loss


def test_naive_grad_on_default_raises():
    """The default path refuses jax.grad with an error."""
    scaf = _scaffold()
    with pytest.raises(Exception):
        jax.grad(_loss(scaf))(THETA0)
