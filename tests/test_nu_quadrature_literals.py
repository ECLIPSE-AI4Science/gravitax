"""The momentum-quadrature literals of gravitax/_nu_quadrature.py and the functions that regenerate them.

1. The 3/4/5-node weights and every rule's dlnf0/dlnq equal their regeneration with a correctly rounded exponential
   (50-digit arithmetic), bitwise.
2. The 15- and 25-node Gauss-Laguerre literals agree with a fresh Golub-Welsch computation to 1e-11
   relative, and satisfy the normalisation
   sum_i w_i (-(1/4) dlnf0/dlnq)(x_i) = 1.
3. neutrino_momentum_bins, momentum_bins_py and perturbations._nu_bins_py return the literals bitwise, eagerly and
   under jit.
"""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)
from gravitax import _nu_quadrature as NQ  # noqa: E402
from gravitax.perturbations import _nu_bins_py  # noqa: E402


@pytest.mark.parametrize("n", [3, 4, 5])
def test_published_rules_regenerate_bitwise(n):
    pytest.importorskip("mpmath")
    w, dlf = NQ._reference_weights_computed(n)
    assert w == NQ._WEIGHTS[n] and dlf == NQ._DLNF0_DLNQ[n]


@pytest.mark.parametrize("n", [3, 4, 5, 15, 25])
def test_dlnf0_dlnq_correctly_rounded(n):
    mp = pytest.importorskip("mpmath")
    q, _, dlf = NQ.momentum_bins_py(n)
    with mp.workdps(50):
        want = tuple(-x / (1.0 + float(mp.exp(-mp.mpf(x)))) for x in q)
    assert dlf == want


@pytest.mark.parametrize("n", [15, 25])
def test_laguerre_literals_match_a_fresh_computation(n):
    x, w = NQ._laguerre_rule_computed(n)
    np.testing.assert_allclose(NQ._LAGUERRE_NODES[n], x, rtol=1e-11, atol=0)
    np.testing.assert_allclose(NQ._LAGUERRE_WEIGHTS[n], w, rtol=1e-11, atol=0)
    s = sum(wi * -0.25 * d for wi, d in zip(NQ._LAGUERRE_WEIGHTS[n], NQ._DLNF0_DLNQ[n]))
    assert abs(s - 1.0) < 1e-14


@pytest.mark.parametrize("n", [3, 4, 5, 15, 25])
def test_all_entry_points_return_the_literals(n):
    q, w, dlf = NQ.momentum_bins_py(n)
    qa, wa = NQ.neutrino_momentum_bins(n)
    qj, wj = jax.jit(NQ.neutrino_momentum_bins, static_argnums=0)(n)
    assert tuple(np.asarray(qa).tolist()) == q == tuple(np.asarray(qj).tolist())
    assert tuple(np.asarray(wa).tolist()) == w == tuple(np.asarray(wj).tolist())
    assert tuple(tuple(v) for v in _nu_bins_py(n)) == (q, w, dlf)
