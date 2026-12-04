"""Utility functions: quadrature, helpers.

Gauss-Legendre quadrature nodes precomputed once as JAX arrays.
"""

import numpy as np
import jax.numpy as jnp

# Gauss-Legendre quadrature nodes and weights (precomputed once)
_gl_nodes_np, _gl_weights_np = np.polynomial.legendre.leggauss(128)
GL_NODES_128 = jnp.array(_gl_nodes_np, dtype=jnp.float64)
GL_WEIGHTS_128 = jnp.array(_gl_weights_np, dtype=jnp.float64)

# Also keep numpy versions for concrete (non-traced) computations
GL_NODES_128_NP = _gl_nodes_np
GL_WEIGHTS_128_NP = _gl_weights_np


def gauss_legendre_quad(f, a_lo, a_hi, nodes=GL_NODES_128, weights=GL_WEIGHTS_128):
    """Fixed-order Gauss-Legendre quadrature of f over [a_lo, a_hi].

    Fully JAX-traceable: uses jnp.dot.
    """
    mid = 0.5 * (a_hi + a_lo)
    half = 0.5 * (a_hi - a_lo)
    t = mid + half * nodes
    return half * jnp.dot(weights, f(t))
