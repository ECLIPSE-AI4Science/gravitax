"""Primordial scalar power spectrum P_R(k) with running.

P_R(k) = A_s * (k/k_pivot)**((n_s - 1.0) + 0.5*n_run*ln(k/k_pivot))   (standard convention)

Differentiable for k>0. For shape-only use that omits A_s, call with A_s=1.0.
"""
import jax.numpy as jnp


def primordial_pk(A_s, n_s, k_pivot, n_run, k):
    ratio = k / k_pivot
    tilt = (n_s - 1.0) + 0.5 * n_run * jnp.log(ratio)
    return A_s * ratio ** tilt
