"""The Limber C_L^phiphi is continuous in the conformal time today.

The Limber integral runs over the nodes chi = tau0 - tau_out up to the wavenumber cut k = (L + 1/2) / chi <= k_max. Those
nodes move with tau0, so the integral must not jump when a node crosses the cut: the panel at the cut is integrated from the
exact chi of the cut."""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.assembly import _cheb_k_nodes, _compute_cl_pp_limber_jax


def _setup():
    k_arr = jnp.asarray(_cheb_k_nodes(40))
    tau_out = jnp.asarray(np.concatenate([np.geomspace(1.0, 250.0, 60, endpoint=False), np.linspace(250.0, 14000.0, 300)]))
    kk, tt = jnp.meshgrid(k_arr, tau_out, indexing='ij')
    sources = -(1.0 + tt / 3000.0) / (1.0 + (kk / 0.02) ** 2) * jnp.exp(-tt / 2.0e4)      # smooth, one sign
    return k_arr, tau_out, sources


def _cl(tau0, L, k_arr, tau_out, sources):
    return _compute_cl_pp_limber_jax(sources, k_arr, tau_out, tau0, 280.0, jnp.asarray([float(L)]),
                                     2.1e-9, 0.965, 0.05)[0]


def test_limber_continuous_across_a_node_crossing_the_cut():
    k_arr, tau_out, sources = _setup()
    k_max = 1.4
    for L, j in ((60, 330), (500, 250), (2000, 120)):
        # tau0 at which node j sits exactly on the cut: tau0 - tau_out[j] = (L + 1/2) / k_max
        t_star = float(tau_out[j]) + (L + 0.5) / k_max
        eps = 1e-7 * t_star
        lo = float(_cl(t_star - eps, L, k_arr, tau_out, sources))
        hi = float(_cl(t_star + eps, L, k_arr, tau_out, sources))
        slope = float(jax.jacfwd(_cl)(jnp.asarray(t_star - eps), L, k_arr, tau_out, sources))
        # a jump would be of the order of one panel; the smooth change over 2 eps is slope * 2 eps
        assert abs(hi - lo - slope * 2 * eps) <= 1e-9 * abs(lo) + 10 * abs(slope) * 2 * eps, (L, hi, lo, slope)
