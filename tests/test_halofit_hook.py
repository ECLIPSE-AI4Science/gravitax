"""compute_pk's nonlinear='halofit' (alias 'takahashi') selects gravitax.halofit.halofit_table on the total matter spectrum."""
import sys
import types

import numpy as np
import pytest

from gravitax import power_spectrum as PS


def test_names():
    assert PS._nonlinear_variant("halofit", {}) == "halofit"
    assert PS._nonlinear_variant("takahashi", {}) == "halofit"
    assert PS._nonlinear_variant(False, {}) is None
    with pytest.raises(ValueError, match="not available"):
        PS._nonlinear_variant("peacock", {})


def test_dispatch(monkeypatch):
    seen = {}

    def table(k, z, P_lin, params):
        seen.update(k=np.asarray(k), z=np.asarray(z), P=np.asarray(P_lin), params=params)
        return 2.0 * P_lin

    mod = types.ModuleType("gravitax.halofit")
    mod.halofit_table = table
    monkeypatch.setitem(sys.modules, "gravitax.halofit", mod)
    k, z, P, par = np.array([0.01, 0.1, 1.0]), [0.0, 1.0], np.ones((2, 3)), {"h": 0.67}
    out = PS._nonlinear_arr("halofit", k, P, z, par, P_cb_arr=0.5 * P)
    assert np.allclose(np.asarray(out), 2.0)
    assert np.array_equal(seen["k"], k) and np.array_equal(seen["z"], z) and seen["P"].shape == (2, 3)
    assert seen["params"] is par
