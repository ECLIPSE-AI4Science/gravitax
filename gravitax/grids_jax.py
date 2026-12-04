"""JAX-traceable counterpart of ``gravitax.grids.place_k_nodes``.

Makes the cosmology-dependent interior of the k nodes differentiable with respect to the cosmology.
The functions are pure and jit-compatible.

The end points (the two entries of k_range) stay constants, so no boundary term enters the
derivative: only the interior node density depends on the cosmology.

Purposes provided: "acoustic" and "envelope", the two that the assembly code
uses.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from gravitax.grids import K_NODE_DEFAULTS


_CUBE_ROOT = 1.0 / 3.0


def _gaussian_bump(x, centre, width):
    """Unit-height Gaussian exp(-0.5 z^2) with z = (x - centre) / width."""
    z = (x - centre) / width
    return jnp.exp(-0.5 * z ** 2)


def _damped_primordial(k, thermo, params):
    """Tilted primordial power k^(n_s + 2) times the small-scale damping cutoff."""
    tilted = k ** (params['n_s'] + 2)
    cutoff = jnp.exp(-0.5 * (k / thermo['k_D']) ** 2)
    return tilted * cutoff


def _cube_root_density(weight, floor_fraction):
    """Node density (weight + floor)^(1/3), the floor being a fraction of the peak weight."""
    peak = jnp.max(weight)
    return (weight + floor_fraction * peak) ** _CUBE_ROOT


def place_k_nodes_jax(
        *, purpose, n_nodes, bg, thermo, params,
        k_range=K_NODE_DEFAULTS.k_range,
        ell_range=K_NODE_DEFAULTS.ell_range,
        n_ell_samples=K_NODE_DEFAULTS.n_ell_samples,
        n_mesh=K_NODE_DEFAULTS.n_mesh):
    """Differentiable version of `gravitax.grids.place_k_nodes`.

    The algorithm is the one documented in gravitax/grids.py, with numpy calls
    replaced by their jax.numpy equivalents (cumsum, interp, maximum, ...). The
    loop over multipoles used by the "envelope" purpose becomes a jax.vmap over a
    multipole array that is fixed before tracing. The arguments are the same
    keyword-only ones as in the numpy routine.
    """
    k_lo, k_hi = k_range
    ell_lo, ell_hi = ell_range
    ln_k = jnp.linspace(jnp.log(k_lo), jnp.log(k_hi), n_mesh)
    k = jnp.exp(ln_k)

    inv_rs = 1.0 / thermo['r_s']
    acoustic = inv_rs ** 2

    if purpose == 'acoustic':
        damped = _damped_primordial(k, thermo, params)
        kr = k * thermo['r_s']
        smooth = kr ** 2 / bg['tau_eq'] ** 2
        larger = jnp.maximum(acoustic, smooth)
        density = _cube_root_density(larger * damped, 0.005)
    elif purpose == 'envelope':
        damped = _damped_primordial(k, thermo, params)
        inv_width = 1.0 / thermo['delta_tau_rec']
        chi_ls = bg['tau0'] - thermo['tau_star']
        # The multipoles do not depend on the cosmology, so numpy builds them once.
        sampled = np.geomspace(ell_lo, ell_hi, n_ell_samples)
        multipoles = jnp.asarray(np.unique(sampled.astype(int)), dtype=jnp.float64)

        def _weight_of_multipole(ell):
            window = _gaussian_bump(k, ell / chi_ls, 3.0 * inv_width)
            curv_floor = jnp.maximum(acoustic, inv_width ** 2)
            return (curv_floor * window) * damped

        stacked = jax.vmap(_weight_of_multipole)(multipoles)  # shape (n_multipoles, n_mesh)
        weight = jnp.sum(stacked, axis=0)
        density = _cube_root_density(weight, 1e-6)
    else:
        raise NotImplementedError(f"purpose={purpose!r} is not available in place_k_nodes_jax in this release")

    running = jnp.cumsum(density) * (ln_k[1] - ln_k[0])
    running = running - running[0]
    running = running / running[-1]

    quantiles = jnp.linspace(0.0, 1.0, n_nodes)
    nodes = jnp.exp(jnp.interp(quantiles, running, ln_k))
    nodes = nodes.at[0].set(k_lo)
    nodes = nodes.at[-1].set(k_hi)
    return nodes
