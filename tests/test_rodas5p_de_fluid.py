"""compute_pk with a dynamical dark-energy fluid (w0, wa) on the default Rodas5P lane: runs and agrees with Kvaerno5."""
import numpy as np

from gravitax import compute_pk, set_params
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics


def test_compute_pk_w0wa_default_lane():
    q = set_params(w=-0.9, wa=0.1).to_cosmo_params()
    bg = compute_background(q)
    th = compute_thermodynamics(bg, q)
    p = np.asarray(compute_pk(bg, th, q, nk=8, kmax=0.5)["P_k"])
    ref = np.asarray(compute_pk(bg, th, q, nk=8, kmax=0.5, solver="kvaerno5", rtol=1e-6, atol=1e-10)["P_k"])
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p, ref, rtol=1e-3)
