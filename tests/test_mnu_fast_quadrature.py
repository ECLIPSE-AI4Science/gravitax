"""The 15- and 25-node momentum quadrature: Gauss-Laguerre (_nu_quadrature.py).

1. sum_i w_i (-(1/4) dlnf0/dlnq)(q_i) = 1 to 1e-10 (the massless limit of the moment sums).
2. rho_nu and p_nu from the nodes against the background's 128-point quadrature (background.nu_background) over
   a amnu = 1e-4..3e3 to better than 1e-5.
3. Shapes, dtype, positive weights, ascending nodes, jit identical to eager; the massive block runs at 15 nodes.
"""
import numpy as np
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax._nu_quadrature import neutrino_momentum_bins
from gravitax.background import nu_background
from gravitax import perturbations as P

BAR_RP = {15: 1e-5, 25: 1.5e-6}


@pytest.mark.parametrize("n", [15, 25])
def test_massless_normalisation(n):
    q, w = (np.asarray(x) for x in neutrino_momentum_bins(n))
    assert abs(np.sum(w * 0.25 * q / (1.0 + np.exp(-q))) - 1.0) < 1e-10


@pytest.mark.parametrize("n", [15, 25])
def test_density_and_pressure_against_background(n):
    q, w = (np.asarray(x) for x in neutrino_momentum_bins(n))
    worst = 0.0
    for am in np.logspace(-4, 3.5, 76):
        v = 1.0 / np.sqrt(1.0 + (am / q) ** 2)
        R, Pn = np.sum(w / v), np.sum(w * v) / 3.0
        Rb, Pb = (float(x) for x in nu_background(1.0, am))
        worst = max(worst, abs(R / Rb - 1.0), abs(Pn / Pb - 1.0))
    assert worst < BAR_RP[n], worst


@pytest.mark.parametrize("n", [15, 25])
def test_shapes_and_jit(n):
    q, w = neutrino_momentum_bins(n)
    assert q.shape == w.shape == (n,) and q.dtype == w.dtype == jnp.float64
    assert np.all(np.asarray(w) > 0) and np.all(np.diff(np.asarray(q)) > 0)
    qj, wj = jax.jit(neutrino_momentum_bins, static_argnums=0)(n)
    np.testing.assert_array_equal(np.asarray(qj), np.asarray(q))
    np.testing.assert_array_equal(np.asarray(wj), np.asarray(w))


def test_other_counts_still_rejected():
    for bad in (6, 10, 16, 24):
        with pytest.raises(ValueError, match="3, 4, 5, 15, 25"):
            neutrino_momentum_bins(bad)


def test_massive_block_at_15_nodes():
    h = P.make_hierarchy_config(nqmax=15, lmaxnu=15, lmaxg=12, lmaxpol=12, lmaxnr=12, rsa_threshold=1e9,
                                ufa_threshold=1e9, bare_rhs=True)
    y = jnp.asarray(np.random.default_rng(0).standard_normal(h['nvar']))
    bgv = jnp.array([1e-8, 1e-8, 1e-5, 2e-6, 3e-4, 1e-8, 300.0, -1.0, 0.0, 1.0, 0.0])

    class _C:
        def evaluate(self, x):
            return 0.0
    dy, _ = P._boltzmann_rhs_concat_core(0.01, 1.0, 1e-6, 100.0, y, 0.1, bgv, logrhonu_spline=_C(), nvar=h['nvar'],
                                         hier=h)
    assert dy.shape == (h['nvar'],) and bool(jnp.all(jnp.isfinite(dy)))
