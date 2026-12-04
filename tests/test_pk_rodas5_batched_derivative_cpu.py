"""rodas5-batched (parallel_mode='batched') P(k) gives a nonzero derivative of sigma_8 on CPU.

The derivative of sigma_8 through `compute_pk(solver='rodas5p', parallel_mode='batched')` is nonzero on CPU at a smoke
config (nk=16, kmax=0.5, lmax_pk=11), rtol=atol=1e-4. This test checks it.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import compute_pk
from tests._fiducial import FIDUCIAL_THETA, _theta_to_params

_THETA0 = jnp.asarray(np.asarray(FIDUCIAL_THETA, dtype=np.float64))


def _sig8_small(theta):
    p = _theta_to_params(theta)
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    return compute_pk(bg, th, p, z_arr=[0.0], kmax=0.5, nk=16, lmax_pk=11,
                       solver='rodas5p', drop_polarization=True,
                       rtol=1e-4, atol=1e-4,
                       parallel_mode='batched')["sigma_8"][0]


@pytest.mark.slow
def test_rodas5_batched_pk_derivative_cpu():
    """See module docstring: checks that the CPU derivative through the
    batched rodas5 P(k) path (`parallel_mode='batched'`) is nonzero."""
    j = np.asarray(jax.jacfwd(_sig8_small)(_THETA0))
    assert np.all(np.isfinite(j)), f"unexpected batched rodas5 P(k) derivative: {j}"
    assert np.any(j != 0), "expected a nonzero derivative of sigma_8"
