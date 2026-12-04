"""Reionization is switched off below the standard threshold.

The standard convention switches reionization off when the input optical depth is < 0.001 (or the input z_re is
< 0.001). Pins:
1. tau_reion = 0 (and 5e-4): z_reion = 0, reionization optical depth 0, and x_e is the recombination history
   (identical to the tau_reion = 0.0544 history above the reionization window, and frozen-out ~2e-4 at z = 0).
2. The same through jit (the traced path the sampler and the GPU route use).
3. z input: z_reion = 0 switches it off too.
4. Above the threshold nothing changes: tau_reion = 0.0544 reproduces its optical depth, and z_reion is ~7.7.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax.background import compute_background  # noqa: E402
from gravitax.thermodynamics import compute_thermodynamics  # noqa: E402

FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}
BASE = {"N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "mnu": 0.0, "k_pivot": 0.05, "n_run": 0.0, "ell_max": 2500}
KEYS = ("xe", "z_arr", "z_reion", "reion_optical_depth")


def _thermo(theta, **kw):
    p = {**BASE, **theta}
    t = compute_thermodynamics(compute_background(p), p, **kw)
    return {k: t[k] for k in KEYS}


_thermo_jit = jax.jit(_thermo)


@pytest.fixture(scope="module")
def on():
    return {k: np.asarray(v) for k, v in _thermo(dict(FID)).items()}


def _check_off(t, on):
    z, xe = np.asarray(t["z_arr"]), np.asarray(t["xe"])
    assert float(t["z_reion"]) == 0.0
    assert float(t["reion_optical_depth"]) == 0.0
    assert xe[np.argmin(z)] < 1e-3, xe[np.argmin(z)]                 # frozen-out x_e ~ 2e-4
    assert np.max(xe[z < 30.0]) < 1e-3
    hi = z > 40.0                                                      # above the reionization window: untouched
    ref = on["xe"][np.asarray(on["z_arr"]) > 40.0]                     # eager; traced agrees to round-off (1e-10)
    assert np.max(np.abs(xe[hi] - ref)) / np.max(ref) < 1e-10


def test_on_unchanged(on):
    assert 7.0 < float(on["z_reion"]) < 8.5
    assert abs(float(on["reion_optical_depth"]) - FID["tau_reion"]) < 1e-6
    assert on["xe"][np.argmin(on["z_arr"])] > 1.0


@pytest.mark.parametrize("tau", [0.0, 5e-4])
def test_tau_below_threshold_eager(tau, on):
    _check_off(_thermo({**FID, "tau_reion": tau}), on)


def test_tau_zero_traced(on):
    _check_off(_thermo_jit({k: jnp.asarray(v) for k, v in {**FID, "tau_reion": 0.0}.items()}), on)


def test_z_input_zero(on):
    t = _thermo({**FID, "z_reion": 0.0}, input_tau_reion=False)
    _check_off(t, on)


def test_jacfwd_finite_both_sides():
    def f(tau):
        t = _thermo({**{k: jnp.asarray(v) for k, v in FID.items()}, "tau_reion": tau})
        return jnp.sum(t["xe"][-1401:])
    for tau in (0.0, 0.0544):
        d = float(jax.jacfwd(f)(jnp.asarray(tau)))
        assert np.isfinite(d), (tau, d)
    assert float(jax.jacfwd(f)(jnp.asarray(0.0))) == 0.0             # off: x_e does not depend on tau_reion
