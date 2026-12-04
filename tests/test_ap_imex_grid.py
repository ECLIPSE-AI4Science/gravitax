"""Tests the optional log-a-spaced internal tau grid of the ap_imex fixed-step scan."""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from gravitax.ap_imex import _loga_spaced_tau_grid, _evolve_to_tau_out_ars222_y


class _PowerA:
    """Toy a(tau) = tau (radiation-like): log a = log(tau) is CONCAVE in tau.
    Uniform-in-log-a spacing -> geometric tau spacing (dense early, sparse late)."""
    def evaluate(self, tau):
        return tau


class _ExpLinearA:
    """Toy a(tau) = exp(0.5*tau): log a = 0.5*tau is LINEAR in tau.
    Uniform-in-log-a spacing must then reduce to the uniform-tau grid."""
    def evaluate(self, tau):
        return jnp.exp(0.5 * tau)


def test_loga_grid_monotone_endpoints_and_denser_early():
    g = _loga_spaced_tau_grid(1.0, 100.0, n_ap_steps=20, sp_a=_PowerA())
    g_np = np.asarray(g)
    assert g.shape == (21,)                                  # n_ap_steps + 1 points
    assert float(g[0]) == 1.0                                # start pinned exactly
    assert abs(float(g[-1]) - 100.0) < 1e-9                  # end pinned exactly
    assert np.all(np.diff(g_np) > 0)                         # strictly increasing
    # log-a placement on a concave log a => steps GROW with tau (dense early/near-recomb)
    d = np.diff(g_np)
    assert d[0] < d[-1]


def test_loga_grid_reduces_to_uniform_when_lna_linear_in_tau():
    # When log a is LINEAR in tau, uniform-in-log-a == uniform-in-tau.
    g = _loga_spaced_tau_grid(1.0, 100.0, n_ap_steps=20, sp_a=_ExpLinearA())
    expected = np.linspace(1.0, 100.0, 21)
    np.testing.assert_allclose(np.asarray(g), expected, atol=1e-6)


def test_evolve_signature_accepts_tau_grid_internal_default_none():
    # The evolver takes tau_grid_internal, defaulting to None (the uniform-linspace path).
    import inspect
    sig = inspect.signature(_evolve_to_tau_out_ars222_y)
    assert "tau_grid_internal" in sig.parameters
    assert sig.parameters["tau_grid_internal"].default is None
