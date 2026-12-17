"""compute_cls under a JAX transform: parallel_mode 'sequential' (the k-bucketed hierarchy of a concrete call) is refused;
'chunked' and 'vmap' derivatives match central finite differences of the same function."""
import jax
import jax.numpy as jnp
import pytest

jax.config.update('jax_enable_x64', True)

from gravitax.assembly import compute_cls, _cheb_k_nodes
from gravitax.background import compute_background
from gravitax.grids import place_tau_nodes
from gravitax.thermodynamics import compute_thermodynamics


def _grids(p):
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    k_arr = _cheb_k_nodes(24)
    tau0 = float(bg['tau0'])
    tau_out = place_tau_nodes(n_nodes=200, k_top=float(k_arr[-1]), bg=bg, thermo=th, tau_range=(1.0, tau0 - 1.0))
    return dict(k_arr=k_arr, tau_out=tau_out, N_k_fine=600, bessel_xmax=float(k_arr[-1]) * tau0 * 1.05 + 2.0)


def _loss(p0, grids, mode):
    def f(occ):
        p = {**p0, 'omega_c_h2': occ}
        bg = compute_background(p)
        r = compute_cls(bg, compute_thermodynamics(bg, p), p, parallel_mode=mode, **grids)
        return jnp.sum(r['Dl_TT'][:299])
    return f


def test_sequential_refused_under_a_transform(fiducial_params):
    p = {**fiducial_params, 'ell_max': 300}
    with pytest.raises(ValueError, match='not available'):
        jax.jacfwd(_loss(p, _grids(p), 'sequential'))(p['omega_c_h2'])


@pytest.mark.slow
@pytest.mark.parametrize('mode', ['chunked', 'vmap'])
def test_chunked_and_vmap_derivatives_match_fd(fiducial_params, mode):
    p = {**fiducial_params, 'ell_max': 300}
    f = _loss(p, _grids(p), mode)
    x = p['omega_c_h2']
    J = float(jax.jacfwd(f)(x))
    h = 1e-3 * x
    fd = (float(f(x + h)) - float(f(x - h))) / (2 * h)
    assert abs(J / fd - 1) < 2e-3, (mode, J, fd)
