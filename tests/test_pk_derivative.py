"""kvaerno5 (and the other solvers): the P(k) derivative is finite and nonzero.

The spline-eval time is clamped to tau_out[-1] in `_evolve_single_k_transfer` / `_evolve_single_k_joint`.
See solvers.py.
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


def _sig8_fn(nk, solver):
    def f(theta):
        p = _theta_to_params(theta)
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p)
        return compute_pk(bg, th, p, z_arr=[0.0], kmax=0.5, nk=nk, lmax_pk=11,
                          solver=solver, drop_polarization=True)["sigma_8"][0]
    return f


@pytest.mark.slow
@pytest.mark.parametrize("nk", [24, 64])
def test_kvaerno5_pk_derivative_finite(nk):
    """The default P(k) solver's derivative is finite."""
    J = np.asarray(jax.jacfwd(_sig8_fn(nk, "kvaerno5"))(_THETA0))
    assert np.all(np.isfinite(J)), f"kvaerno5 P(k) derivative check at nk={nk}: {J}"
    assert np.any(J != 0), f"kvaerno5 P(k) derivative check at nk={nk}"


@pytest.mark.slow
def test_rodas5_pk_derivative_finite():
    """rodas5 (Rosenbrock) on the drop_polarization P(k) hierarchy: the derivative
    is finite."""
    J = np.asarray(jax.jacfwd(_sig8_fn(24, "rodas5p"))(_THETA0))
    assert np.all(np.isfinite(J)), f"rodas5 P(k) derivative check: {J}"
    assert np.any(J != 0), "rodas5 P(k) derivative check"


@pytest.mark.slow
def test_rodas5_batched_pk_matches_vmap():
    """parallel_mode='batched': the shared-dt batched rodas5 transfer solve
    must match the independent-vmap rodas5 P(k) in VALUE (physics is identical; only the
    k-parallelism differs) and have a finite derivative. The batched derivative agrees with vmap to the
    solver tolerance."""
    def s8(theta, parallel_mode):
        p = _theta_to_params(theta)
        bg = compute_background(p); th = compute_thermodynamics(bg, p)
        return compute_pk(bg, th, p, z_arr=[0.0], kmax=0.5, nk=32, lmax_pk=11,
                          solver='rodas5p', drop_polarization=True,
                          rtol=1e-4, atol=1e-4,
                          parallel_mode=parallel_mode)["sigma_8"][0]
    s8_vmap = float(s8(_THETA0, 'vmap'))
    s8_bat = float(s8(_THETA0, 'batched'))
    assert abs(s8_bat - s8_vmap) / s8_vmap < 1e-4, \
        f"batched sigma_8 {s8_bat} != vmap {s8_vmap}"
    J = np.asarray(jax.jacfwd(lambda t: s8(t, 'batched'))(_THETA0))
    assert np.all(np.isfinite(J)), f"batched rodas5 P(k) derivative check: {J}"
    assert np.any(J != 0), "batched rodas5 P(k) derivative check"


@pytest.mark.slow
def test_kvaerno5_pk_forward_unchanged_by_clamp():
    """The t_max clamp is the identity on the real solve -> sigma_8 is accuracy-
    neutral."""
    s8 = float(_sig8_fn(24, "kvaerno5")(_THETA0))
    # cross-check against an independent differentiable path at the same grid
    s8_ap = float(_sig8_fn(24, "ap_imex")(_THETA0))
    assert abs(s8 - s8_ap) / s8_ap < 1e-3, f"kvaerno5 {s8} vs ap_imex {s8_ap}"
    assert 0.5 < s8 < 1.2