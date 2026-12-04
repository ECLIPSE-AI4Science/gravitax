"""E2E_TAB_TAU_END (perturbations._TAB_TAU_END, opt-in): the uniform ln-tau table of the hot splines with a FIXED end.

By default the table's knots end at tau0(theta), so they slide with h; with this option the end is fixed. With a fixed end the h tangent of the tables before a = 2e-3 is at the Lambda level.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax import perturbations as P  # noqa: E402
from gravitax.background import compute_background  # noqa: E402
from gravitax.thermodynamics import compute_thermodynamics  # noqa: E402
from gravitax.gpu.cosmo_pool import planck18_fiducial  # noqa: E402
from gravitax.gpu.cosmo_pool import _normalize_theta  # noqa: E402
import pytest

@pytest.fixture(autouse=True, scope="module")
def _earlier_early_opacity():
    """This file runs with the early opacity x_e = 1 + f_He before z = 1e4 (E2E_OPAC_HE2 off)."""
    import gravitax.perturbations as _P
    old = _P._OPAC_HE2
    _P._OPAC_HE2 = False
    yield
    _P._OPAC_HE2 = old


FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}
TAU_EARLY = jnp.geomspace(1e-2, 400.0, 4000)        # a(400 Mpc) ~ 1.6e-3 at the fiducial: all before a = 2e-3


def _log_tables(end, hh, tau):
    old = P._TAB_TAU_END
    P._TAB_TAU_END = end                          # read at trace time by tabulate_perturbation_inputs
    try:
        p = dict(_normalize_theta(planck18_fiducial())); p.update(FID); p["h"] = hh
        bg = compute_background(p)
        g = P.tabulate_perturbation_inputs(bg, compute_thermodynamics(bg, p), uniform_interp=True, n_uniform=16000)
        return jnp.stack([jnp.log(g["sp_a"].evaluate(tau)), jnp.log(g["sp_opacity"].evaluate(tau)),
                          jnp.log(g["sp_cs2"].evaluate(tau))])
    finally:
        P._TAB_TAU_END = old


def _h_tangent(end):
    _, d = jax.jvp(lambda hh: _log_tables(end, hh, TAU_EARLY), (jnp.asarray(FID["h"]),), (jnp.asarray(1.0),))
    return np.abs(np.asarray(d)).max(axis=1)     # max over tau of |d ln a/dh|, |d ln kappa'/dh|, |d ln c_s^2/dh|


def test_fixed_table_end_removes_the_false_h_forcing():
    fixed = _h_tangent(20000.0)
    today = _h_tangent(None)
    assert np.all(fixed < 1e-7), f"fixed end: max |d ln (a, kappa', cs2)/dh| before a = 2e-3 = {fixed}"
    assert today[1] > 1e-2, f"the sliding knots are expected to carry the seam feature in kappa': {today}"


def test_fixed_table_end_keeps_ln_a():
    tau = jnp.geomspace(1e-2, 7000.0, 3000)       # up to ~ tau0 / 2, away from the table's end
    a_fixed = np.asarray(_log_tables(20000.0, FID["h"], tau)[0])
    a_today = np.asarray(_log_tables(None, FID["h"], tau)[0])
    assert np.abs(a_fixed - a_today).max() < 1e-9
