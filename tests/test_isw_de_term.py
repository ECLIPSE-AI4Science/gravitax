"""ISW source with dynamical dark energy: (1 + w) rho_de in the (rho + p) of phidot.

phidot is built with k sigma (gpres + grho), the dark energy included in both, in
_compute_source_functions_jax; for w != -1 the late-time phidot carries the (1 + w) rho_de term.
1. LCDM unchanged: the source function on the LCDM path (de_dynamical=False) reproduces a stored fixture
   (agreement to 1e-13).
"""
import os

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax import kernel_spec as K  # noqa: E402
from gravitax.solvers import _compute_source_functions_jax  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data")
FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}


def test_lcdm_sources_unchanged():
    gold = np.load(os.path.join(DATA, "isw_lcdm_sources_golden.npz"))
    arrays, objs = K.build_kernel_inputs([dict(FID)])
    g, H = objs[0]["pgrid"], K.HIER
    f = jax.jit(lambda t, y, k: jnp.stack(_compute_source_functions_jax(
        t, y, k, g["bg_vec"], g["sp_a"], g["sp_opacity"], g["sp_vis"], g["sp_exptau"], None,
        logrhonu_spline=g["logrhonu_spline"], logpnu_spline=g["logpnu_spline"], nqmax=0, ix_nu=H["ix_nu"],
        ix_pol=H["ix_pol"], ix_r=H["ix_r"])))
    got = np.stack([np.asarray(f(float(t), jnp.asarray(y), float(k)))
                    for k, t, y in zip(gold["k"], gold["tau"], gold["y"])])
    # atol: round-off of the values that underflow towards 1e-150 and below
    np.testing.assert_allclose(got, gold["out"], rtol=1e-13, atol=1e-13 * float(np.max(np.abs(gold["out"]))))
