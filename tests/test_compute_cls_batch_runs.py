"""compute_cls_batch runs end to end.

Two cosmologies on coarse grids: the call must return finite (2, n_ell) arrays that differ between cosmologies.
"""
import numpy as np

from gravitax import compute_cls_batch, default_params


def test_compute_cls_batch_two_cosmologies_runs():
    p0 = dict(default_params)
    p0["ell_max"] = 200
    p1 = dict(p0)
    p1["omega_c_h2"] = p0["omega_c_h2"] * 1.02
    out = compute_cls_batch([p0, p1], N_k_ode=40, N_k_fine=400, N_tau=300, lmax=12)
    for key in ("Dl_TT", "Dl_EE", "Dl_TE", "Dl_pp"):
        a = np.asarray(out[key])
        assert a.shape[0] == 2 and a.shape[1] == len(np.asarray(out["ells"])), key
        assert np.isfinite(a).all(), key
        assert not np.array_equal(a[0], a[1]), key
