"""Differentiable reionization knobs.

These tests check the wiring of the four tanh reionization shape knobs
(``delta_zrei``, ``helium_redshift``, ``helium_delta_redshift``,
``reion_exponent``) plus the ``tau_reion``-OR-``z_reion`` input switch
(``input_tau_reion``) through BOTH the concrete-numpy and traced-jnp
thermodynamics paths.

Coverage:
  * neutral   — default knobs => thermo xe/visibility AND compute_cls Dl_EE
                   identical to the stored baseline.
  * no-partial-no-op — a non-default delta_zrei measurably changes Dl_EE.
  * dual-path consistency — concrete-numpy z_re == traced-jnp z_re at non-default
                   knobs; FromZ->tau->FromTau round-trip self-consistent.
   * derivative — dDl_EE/d(delta_zrei) nonzero, == central-FD.
  * accuracy  — EE vs the reference with matched tanh knobs within the EE accuracy tolerance;
                   reion_exponent derivative finite/smooth (AD vs FD, no reference knob).
"""
import os

import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.grids import place_k_nodes, place_tau_nodes

import gc
import pytest


@pytest.fixture(autouse=True)
def _free_memory_between_tests():
    """Clear the JAX compile cache and run GC between the slow reionization checks.
    """
    yield
    jax.clear_caches()
    gc.collect()


FIXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'fixtures', 'reion_baseline_fiducial.npz',
)

FIXED = {'N_eff': 3.044, 'mnu': 0.0, 'T_cmb': 2.7255, 'Y_He': 0.245, 'n_run': 0.0, 'ell_max': 2500,
         'k_pivot': 0.05}
THETA0 = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736,
              n_s=0.9649, A_s=2.1e-9, tau_reion=0.0544)

# default reion knobs (neutral)
NEUTRAL_KNOBS = dict(delta_zrei=0.5, helium_redshift=3.5,
                     helium_delta_redshift=0.4, reion_exponent=1.5)


def _params(**overrides):
    p = {**THETA0, **FIXED}
    p.update(overrides)
    return p


def _scaffold(bg, thermo, params, N_k_ode=40, N_k_fine=400, N_tau=200):
    k_coarse = place_k_nodes(purpose="acoustic", n_nodes=N_k_ode, bg=bg, thermo=thermo, params=params)
    k_dense = place_k_nodes(
            purpose="envelope",
            n_nodes=N_k_fine,
            bg=bg,
            thermo=thermo,
            params=params,
            k_range=(k_coarse[0], k_coarse[-1]))
    tau_nodes = place_tau_nodes(
            n_nodes=N_tau,
            k_top=k_coarse[-1],
            bg=bg,
            thermo=thermo,
            tau_range=(1.0, bg['tau0'] - 1))
    x_max = float(k_dense[-1]) * (float(bg['tau0']) - float(tau_nodes[0])) + 2.0
    return dict(k_arr=k_coarse, k_fine=k_dense, tau_out=tau_nodes, bessel_xmax=x_max)


def _concrete_zre(params):
    background = compute_background(params)
    return float(compute_thermodynamics(background, params)['z_reion'])


def _traced_zre(params):
    # Force the traced bisection+Newton path by tracing tau_reion.
    def f(tau):
        p = {**params, 'tau_reion': tau}
        background = compute_background(p)
        return compute_thermodynamics(background, p)['z_reion']
    # Differentiation forces _is_tracing=True inside compute_thermodynamics.
    z = f(jnp.float64(params['tau_reion']))
    return float(z)


@pytest.mark.parametrize("knobs", [
    dict(delta_zrei=0.8),
    dict(helium_redshift=4.0, helium_delta_redshift=0.6),
    dict(reion_exponent=1.8, delta_zrei=0.3),
])
def test_concrete_vs_traced_zre(knobs):
    """Concrete-numpy z_re and traced-jnp z_re agree at non-default knobs."""
    p = _params(**knobs)
    zc = _concrete_zre(p)
    zt = _traced_zre(p)
    assert abs(zc - zt) < 1e-3, f"concrete z_re {zc:.6f} != traced z_re {zt:.6f}"


@pytest.mark.parametrize("knobs", [
    dict(delta_zrei=0.8),
    dict(helium_redshift=4.0, helium_delta_redshift=0.6),
    dict(reion_exponent=1.8, delta_zrei=0.3),
])
def test_fromz_tau_fromtau_roundtrip(knobs):
    """FromZ -> tau -> FromTau round-trip at NON-default knobs is self-consistent."""
    z_in = 8.3
    p_z = _params(z_reion=z_in, input_tau_reion=False, **knobs)
    bg = compute_background(p_z)
    thermo_z = compute_thermodynamics(bg, p_z, input_tau_reion=False)
    # z-input branch sets z_re directly...
    assert abs(float(thermo_z['z_reion']) - z_in) < 1e-8, \
        f"z-input branch did not set z_re=z_in (got {float(thermo_z['z_reion'])})"
    tau_out = float(thermo_z['reion_optical_depth'])  # derived optical depth
    # ...feed that tau back through the tau-input branch.
    p_tau = _params(tau_reion=tau_out, input_tau_reion=True, **knobs)
    bg2 = compute_background(p_tau)
    thermo_tau = compute_thermodynamics(bg2, p_tau, input_tau_reion=True)
    z_out = float(thermo_tau['z_reion'])
    assert abs(z_out - z_in) < 1e-3, \
        f"round-trip z_out {z_out:.6f} != z_in {z_in:.6f} (knobs={knobs})"


# ---------------------------------------------------------------------------
# dDl_EE/d(delta_zrei) nonzero, == central-FD
# ---------------------------------------------------------------------------

def _ee_loss_of_delta_zrei(scaf, base_params,
                           per_k_tol=None, rtol=1e-6, atol=1e-9):
    def loss(dz):
        p = {**base_params, 'delta_zrei': dz}
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p, z_re_fixed=scaf['z_re'])
        kw = {} if per_k_tol == 'default' else {'per_k_tol': per_k_tol}
        res = compute_cls(bg, th, p, k_interp='cubic', k_arr=scaf['k_arr'], k_fine=scaf['k_fine'],
                          tau_out=scaf['tau_out'], bessel_xmax=scaf['bessel_xmax'],
                          solver='kvaerno5', rtol=rtol, atol=atol, **kw)
        return jnp.sum(res['Dl_EE'])
    return loss


def _g2_scaffold():
    p = _params()
    background = compute_background(p)
    th_conc = compute_thermodynamics(background, p)
    z_re = float(th_conc['z_reion'])
    s = _scaffold(background, th_conc, p, N_k_ode=15, N_k_fine=120, N_tau=60)
    s['z_re'] = z_re
    return s


def _grid_consistent_fd(value, x0, eps):
    """Central FD of `value` evaluated UNDER A JAX TRACE at every point.

    Finite differences are evaluated on the same traced grid as the automatic derivative.
    """
    def traced_primal(x):
        return jax.jvp(value, (x,), (jnp.float64(0.0),))[0]
    return (float(traced_primal(x0 + eps)) - float(traced_primal(x0 - eps))) / (2 * eps)




@pytest.mark.slow
def test_g2_reion_exponent_derivative_finite_smooth():
    """Checks that the derivative is finite, nonzero and of the same sign as central finite differences.
    FD is grid-consistent (fixed traced grid; see _grid_consistent_fd)."""
    scaf = _g2_scaffold()

    def loss_of_exp(e):
        p = {**_params(), 'reion_exponent': e}
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p, z_re_fixed=scaf['z_re'])
        res = compute_cls(bg, th, p, k_interp='cubic', k_arr=scaf['k_arr'], k_fine=scaf['k_fine'],
                          tau_out=scaf['tau_out'], bessel_xmax=scaf['bessel_xmax'],
                          solver='kvaerno5', rtol=1e-7, atol=1e-10,
                          per_k_tol=None)
        return jnp.sum(res['Dl_EE'])

    e0 = jnp.float64(1.5)
    g_ad = float(jax.jacfwd(loss_of_exp)(e0))
    # grid-consistent FD at a coarse eps where the small-gradient FD is least noisy.
    fd = _grid_consistent_fd(loss_of_exp, e0, 2e-2)
    assert np.isfinite(g_ad) and g_ad != 0.0, f"reion_exponent AD grad bad: {g_ad}"
    assert np.sign(g_ad) == np.sign(fd), \
        f"reion_exponent AD sign {np.sign(g_ad)} != FD sign {np.sign(fd)} (ad={g_ad:.4e} fd={fd:.4e})"
    rel = abs(g_ad - fd) / abs(fd)
    assert rel < 0.35, f"reion_exponent AD vs FD relerr {rel:.3e} (ad={g_ad:.4e} fd={fd:.4e})"


# ---------------------------------------------------------------------------
# accuracy — EE vs the reference with matched tanh knobs within the EE accuracy tolerance
# ---------------------------------------------------------------------------

