"""The fine-k quadrature rules of compute_cls."""
import inspect
import numpy as np
import jax
import pytest

jax.config.update('jax_enable_x64', True)

from gravitax.assembly import compute_cls, _cheb_k_nodes, _kfine_trapu
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics


def _bt(p):
    bg = compute_background(p)
    return bg, compute_thermodynamics(bg, p)


def test_trapu_rule_nodes_and_weights():
    from gravitax.grids import kfine_nyquist_fraction
    k, w = _kfine_trapu(1e-5, 0.5, 3000)
    assert len(k) == len(w) == 3000 and k[0] == 1e-5 and k[-1] == 0.5
    assert np.all(np.diff(k) > 0) and np.all(w > 0)
    assert abs(np.sum(w) / np.log(0.5 / 1e-5) - 1) < 1e-4          # the weights integrate d ln k
    assert kfine_nyquist_fraction(k, 14000.0) < 1.0                    # alias-free up to chi = 14000 Mpc


def test_compute_cls_defaults_use_the_trapu_rule():
    sig = inspect.signature(compute_cls)
    assert sig.parameters['k_fine_mode'].default == 'trapu'
    assert sig.parameters['N_k_fine'].default == 3000 and sig.parameters['N_tau'].default == 2800


def test_k_fine_weights_need_matching_k_fine(fiducial_params):
    bg, th = _bt(fiducial_params)
    with pytest.raises(ValueError):
        compute_cls(bg, th, fiducial_params, k_fine_weights=np.ones(10))
    with pytest.raises(ValueError):
        compute_cls(bg, th, fiducial_params, k_fine=np.geomspace(1e-5, 0.5, 10), k_fine_weights=np.ones(9))


@pytest.mark.slow
def test_limber_phiphi_independent_of_the_fine_k_rule(fiducial_params):
    """Above the Limber switch the lensing potential is the same with either fine-k rule."""
    from gravitax.grids import place_tau_nodes
    p = fiducial_params
    bg, th = _bt(p)
    k_arr = _cheb_k_nodes(40)
    tau_out = place_tau_nodes(n_nodes=300, k_top=float(k_arr[-1]), bg=bg, thermo=th, tau_range=(1.0, float(bg['tau0']) - 1))
    kw = dict(k_arr=k_arr, tau_out=tau_out, N_k_fine=600)
    a = compute_cls(bg, th, p, k_fine_mode='envelope', **kw)
    b = compute_cls(bg, th, p, k_fine_mode='trapu', **kw)
    m = np.asarray(a['ells']) >= 40
    np.testing.assert_allclose(np.asarray(b['Dl_pp'])[m], np.asarray(a['Dl_pp'])[m], rtol=1e-12, atol=0)
    assert not np.allclose(np.asarray(b['Dl_TT']), np.asarray(a['Dl_TT']), rtol=1e-12, atol=0)   # the rules differ
