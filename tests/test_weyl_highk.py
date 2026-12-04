"""Tests of the high-k Weyl Limber path (gravitax/weyl_highk.py) and the E2E_PP_WEYL=pk option.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax import weyl_highk as WH  # noqa: E402
from gravitax.assembly import _compute_cl_pp_limber_jax, _cheb_panel_nodes, _panel_barycentric_interp1d  # noqa: E402

SPEC = ((0.4, 5.0, 100.0), (20, 10))
SLOPE = -2.3


def _setup():
    """A source that is an exact power law in k (slope SLOPE) times a smooth time profile, on the 149 C_l panel nodes to
    k = 0.5 (assembly.CHEB_PANELS_DEFAULT, the e2e route's nodes), and the same function at the P(k)-panel nodes: the
    power-law tail is then exact, so both paths integrate the same function to k_max."""
    k_lo = _cheb_panel_nodes()
    tau = np.linspace(1.0, 13_500.0, 400)
    env = np.exp(-((tau - 9000.0) / 5000.0) ** 2) + 0.05
    f = lambda k: np.exp(-4.0) * k[:, None] ** SLOPE * env[None, :]   # noqa: E731
    kn = _cheb_panel_nodes(SPEC)
    return k_lo, tau, f(k_lo), kn, f(kn), 14_000.0, 285.0


def test_hi_interp_matrix_is_the_panel_interpolant():
    kn = _cheb_panel_nodes(SPEC)
    kg = WH.hi_grid(0.5, 30.0)
    M = WH.hi_interp_matrix(kn, SPEC, kg)
    v = np.random.default_rng(1).normal(size=(kn.size, 7))
    ref = np.asarray(_panel_barycentric_interp1d(jnp.log(jnp.asarray(kg)), jnp.log(jnp.asarray(kn)), jnp.asarray(v), spec=SPEC))
    assert np.max(np.abs(M @ v - ref)) < 1e-12 * np.max(np.abs(ref))


def test_poisson_weyl_formula_sigma_ratio():
    d = jnp.asarray([[2.0, 4.0]]); k = jnp.asarray([0.7]); a = jnp.asarray([0.5, 1.0])
    w = np.asarray(WH.poisson_weyl(d, k, a, 3.0))
    np.testing.assert_allclose(w, -3.0 * np.array([[2.0 / 0.5, 4.0]]) / 0.49, rtol=1e-15)
    ws = np.asarray(WH.poisson_weyl(d, k, a, 3.0, sigma=jnp.asarray([[1.1, 0.9]]), ratio_nl=jnp.asarray([[4.0, 9.0]])))
    np.testing.assert_allclose(ws, w * np.array([[1.1 * 2.0, 0.9 * 3.0]]), rtol=1e-15)


@pytest.mark.parametrize("k_max", [1.4, 5.0])
def test_split_equals_existing_on_a_power_law_source(k_max):
    k_lo, tau, S_lo, kn, S_n, tau0, tau_star = _setup()
    ells = jnp.asarray([400.0, 1000.0, 2500.0, 4000.0])
    old = np.asarray(_compute_cl_pp_limber_jax(jnp.asarray(S_lo), jnp.asarray(k_lo), jnp.asarray(tau), tau0, tau_star, ells,
                                               2.1e-9, 0.965, 0.05, k_ext_max=k_max, n_ext=400))
    kg, M = WH.hi_table_operator(kn, SPEC, 0.5, k_max, n=400)
    new = np.asarray(WH.cl_pp_limber_split(jnp.asarray(S_lo), jnp.asarray(k_lo), jnp.asarray(tau), tau0, tau_star, ells,
                                           2.1e-9, 0.965, 0.05, jnp.asarray(kg), jnp.asarray(M) @ jnp.asarray(S_n), 0.5))
    assert np.all(np.isfinite(new)) and np.all(new > 0)
    assert np.max(np.abs(new / old - 1)) < 1e-5, new / old - 1


def test_l_batch_equals_vmap():
    k_lo, tau, S_lo, kn, S_n, tau0, tau_star = _setup()
    ells = jnp.asarray(np.arange(380.0, 420.0))
    kg, M = WH.hi_table_operator(kn, SPEC, 0.5, 30.0)
    args = (jnp.asarray(S_lo), jnp.asarray(k_lo), jnp.asarray(tau), tau0, tau_star, ells, 2.1e-9, 0.965, 0.05,
            jnp.asarray(kg), jnp.asarray(M) @ jnp.asarray(S_n), 0.5)
    a = np.asarray(WH.cl_pp_limber_split(*args)); b = np.asarray(WH.cl_pp_limber_split(*args, l_batch=16))
    np.testing.assert_allclose(a, b, rtol=1e-13, atol=0)


def test_jvp_finite_and_matches_central_fd():
    """Derivatives through the Weyl path (sources below and above k_sw, tau0, tau_star, A_s, n_s) against central FD."""
    k_lo, tau, S_lo, kn, S_n, tau0, tau_star = _setup()
    ells = jnp.asarray([500.0, 3000.0, 5000.0])
    kg, M = WH.hi_table_operator(kn, SPEC, 0.5, 30.0)
    Mj = jnp.asarray(M)

    def f(x):
        s_lo, s_n, t0, ts, A, n = x
        return WH.cl_pp_limber_split(s_lo, jnp.asarray(k_lo), jnp.asarray(tau), t0, ts, ells, A, n, 0.05, jnp.asarray(kg),
                                     Mj @ s_n, 0.5)
    rng = np.random.default_rng(3)
    x = (jnp.asarray(S_lo), jnp.asarray(S_n), jnp.asarray(tau0), jnp.asarray(tau_star), jnp.asarray(2.1e-9), jnp.asarray(0.965))
    dx = (jnp.asarray(S_lo * rng.normal(size=S_lo.shape) * 0.1), jnp.asarray(S_n * rng.normal(size=S_n.shape) * 0.1),
          jnp.asarray(30.0), jnp.asarray(2.0), jnp.asarray(1e-10), jnp.asarray(0.01))
    _, t = jax.jvp(f, (x,), (dx,))
    t = np.asarray(t)
    assert np.all(np.isfinite(t))
    h = 1e-3
    xp = jax.tree_util.tree_map(lambda a, b: a + h * b, x, dx); xm = jax.tree_util.tree_map(lambda a, b: a - h * b, x, dx)
    fd = (np.asarray(f(xp)) - np.asarray(f(xm))) / (2 * h)
    assert np.max(np.abs(t / fd - 1)) < 1e-5, t / fd - 1


def _e2e_flags(env_extra):
    code = ("import gravitax.gpu.e2e_kernel as E, numpy as np; from gravitax import kernel_spec as KS;"
            "print(E.PP_WEYL, hasattr(E, 'WEYL_K'), 'E2E_PP_WEYL' in E.LABEL,"
            " (np.array_equal(np.asarray(E.WEYL_K), KS.pk_k_nodes()[-29:]) if E.PP_WEYL else None))")
    env = {k: v for k, v in os.environ.items() if not k.startswith("E2E_PP_WEYL")}
    env.update(E2E_PP_LIMBER="1", JAX_PLATFORMS="cpu", **env_extra)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return out.stdout.split()[-4:]


def test_e2e_opt_in_off_by_default():
    assert _e2e_flags({}) == ["False", "False", "False", "None"]
    assert _e2e_flags({"E2E_PP_WEYL": "1"}) == ["False", "False", "False", "None"]     # any other value: the default path


def test_e2e_opt_in_on_uses_the_pk_lane_nodes():
    assert _e2e_flags({"E2E_PP_WEYL": "pk"}) == ["True", "True", "True", "True"]