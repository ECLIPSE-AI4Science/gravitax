"""compute_thermodynamics: the eager and the traced (jit) path compute the SAME function, and it is smooth in the
parameters.

Both paths use one fixed window (_reion_fixed_window). Pins: (1) eager == traced to round-off; (2) central
finite differences of window functionals converge to the autodiff derivative as h^2 in tau_reion and omega_c.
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
KEYS = ("xe", "opacity", "cs2_b", "Tmat", "visibility")


def _thermo(theta):
    p = {**BASE, **theta}
    bg = compute_background(p)
    t = compute_thermodynamics(bg, p)
    return {k: t[k] for k in KEYS + ("z_arr", "z_reion")}


_thermo_jit = jax.jit(_thermo)


def test_eager_equals_traced():
    e = _thermo(dict(FID))
    t = _thermo_jit({k: jnp.asarray(v) for k, v in FID.items()})
    assert np.asarray(e["z_arr"]).shape == np.asarray(t["z_arr"]).shape
    for k in KEYS:
        a, b = np.asarray(e[k]), np.asarray(t[k])
        rel = np.max(np.abs(a - b)) / np.max(np.abs(a))
        assert rel < 1e-10, (k, rel)


def _window_functionals(theta):
    t = _thermo(theta)
    n = 1401                                               # the fixed window nodes, z = 35 .. 0
    return jnp.stack([jnp.sum(t["opacity"][-n:]), jnp.sum(t["cs2_b"][-n:]), jnp.sum(t["xe"][-n:])])


@pytest.mark.slow
@pytest.mark.parametrize("name,h0", [("tau_reion", 2e-3), ("omega_c_h2", 2e-3)])
def test_fd_converges_as_h_squared(name, h0):
    ad = np.asarray(jax.jacfwd(lambda x: _window_functionals({**{k: jnp.asarray(v) for k, v in FID.items()}, name: x}))(
        jnp.asarray(FID[name])))
    errs = []
    for h in (h0, h0 / 2):
        up = np.asarray(_window_functionals({**FID, name: FID[name] + h}))
        dn = np.asarray(_window_functionals({**FID, name: FID[name] - h}))
        fd = (up - dn) / (2 * h)
        # relative to |AD|; a functional with an exactly zero derivative (c_s^2 does not depend on tau_reion: its
        # mean molecular weight uses the recombination x_e) passes when FD is zero too
        errs.append(np.where(np.abs(ad) > 0, np.abs(fd - ad) / np.where(np.abs(ad) > 0, np.abs(ad), 1.0), np.abs(fd)))
    ratio = errs[0] / np.maximum(errs[1], 1e-300)
    # h^2 convergence: halving h divides the error by ~4; or both agree to round-off.
    assert np.all(np.isfinite(errs[0]) & np.isfinite(errs[1])), (name, errs)
    assert np.all((ratio > 3.0) | (np.maximum(errs[0], errs[1]) < 1e-5)), (name, errs, ratio)
