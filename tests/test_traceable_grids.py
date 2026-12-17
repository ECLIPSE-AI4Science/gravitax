"""compute_cls with the grids left to it is differentiable with jax.jacfwd: the grids it places itself are placed from the
values of the inputs, so the derivative equals the one with the same grids passed as keywords."""
import numpy as np
import jax
import pytest

from gravitax.assembly import compute_cls, _cheb_k_nodes, _kfine_trapu
from gravitax.background import compute_background
from gravitax.grids import place_tau_nodes
from gravitax.thermodynamics import compute_thermodynamics

GRID = dict(N_k_ode=24, N_k_fine=256, N_tau=256)


def _explicit_grids(params):
    bg = compute_background(params)
    th = compute_thermodynamics(bg, params)
    k_arr = _cheb_k_nodes(GRID["N_k_ode"])
    k_fine, w = _kfine_trapu(k_arr[0], k_arr[-1], GRID["N_k_fine"])
    tau0 = float(bg["tau0"])
    tau_out = place_tau_nodes(n_nodes=GRID["N_tau"], k_top=k_arr[-1], bg=bg, thermo=th, tau_range=(1.0, tau0 - 1))
    xmax = float(k_fine[-1]) * (tau0 - float(tau_out[0])) + 2.0
    return dict(k_arr=k_arr, k_fine=k_fine, k_fine_weights=np.asarray(w), tau_out=tau_out, bessel_xmax=xmax)


@pytest.mark.parametrize("key", ["Dl_TT", "Dl_pp"])
def test_jacfwd_with_placed_grids_equals_explicit_grids(fiducial_params, key):
    p0 = {**fiducial_params, "ell_max": 300}
    grids = _explicit_grids(p0)

    def spectra(omch2, **kw):
        q = {**p0, "omega_c_h2": omch2}
        bg = compute_background(q)
        return compute_cls(bg, compute_thermodynamics(bg, q), q, **GRID, **kw)[key]

    x0 = float(p0["omega_c_h2"])
    np.testing.assert_array_equal(np.asarray(spectra(x0)), np.asarray(spectra(x0, **grids)))
    d_placed = np.asarray(jax.jacfwd(spectra)(x0))
    d_given = np.asarray(jax.jacfwd(lambda x: spectra(x, **grids))(x0))
    assert np.all(np.isfinite(d_placed))
    # The two programs are compiled separately, so the derivatives agree to round-off (a moving grid would differ at ~1e-3).
    np.testing.assert_allclose(d_placed, d_given, rtol=1e-9, atol=0)
