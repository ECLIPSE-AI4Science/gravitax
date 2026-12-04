"""Check of the recombination right-hand side against recorded values.

`tests/data/recfast_rhs_vectors.npz` holds 7188 (z, x_H, x_He, T_mat) points over six cosmologies
(the fiducial, two corners of the parameter prior and three interior points): points along the recombination
history with jitter, points exactly on it, a broad box (T_mat below the 0.5 K floor, x_He at the 1e-15 switch, x_H at
1 and at the two hydrogen-absorption switches), z up to 1e4 with z_hi = 1e4 and with the clip at z_hi = 2800, and the
edges of the he_fit helium window. For each point it records dy/dz of `recfast_rhs_point` for both
`he_fit` settings and both `tmat_floor_rates_only` settings, and the Jacobian dF/dy of the default
floor setting. It also records the helium-fit correction on a grid of z_scale that includes the window edges.

The implementation follows the published equations and matches the stored float64 values to 1e-10 relative.
"""
import os

import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gravitax import thermodynamics as TH

_DATA = np.load(os.path.join(os.path.dirname(__file__), 'data', 'recfast_rhs_vectors.npz'))
_RTOL = 1e-10      # round-off of the stored vectors across platforms)
_ATOL = 1e-14      # absolute floor near zero crossings


def _flat_rhs(he_fit, floor):
    """jit(vmap) of recfast_rhs_point over the recorded points; the background is the flat matter + radiation +
    Lambda one of `rec_kernel_spec` (p = T_cmb, f_He, Nnow, H0_SI, omega_m, z_eq, grho_rad, grho_m, grhov)."""
    def one(z, y, p, z_hi):
        g = lambda a: p[6] + p[7] * a + p[8] * a ** 4
        return TH.recfast_rhs_point(z, y, p[0], p[1], p[2], p[3], p[4], p[5], g, 0.0, z_hi,
                                    he_fit=he_fit, tmat_floor_rates_only=floor)
    return one


def _inputs():
    d = _DATA
    return (jnp.asarray(d['z']), jnp.asarray(d['y']), jnp.asarray(d['P'][d['cosmo_idx']]), jnp.asarray(d['z_hi']))


def test_vectors_file_is_as_recorded():
    assert _DATA['z'].shape[0] >= 5000
    assert 'recfast_rhs_point' in str(_DATA['source'])
    assert _DATA['P'].shape == (6, 9)


@pytest.mark.parametrize('he_fit', [False, True])
@pytest.mark.parametrize('floor', [True, False])
def test_rhs_matches_recorded_values(he_fit, floor):
    new = np.asarray(jax.jit(jax.vmap(_flat_rhs(he_fit, floor)))(*_inputs()))
    old = _DATA[f'f_he_fit{int(he_fit)}_floor{int(floor)}']
    assert np.all(np.isfinite(new))
    np.testing.assert_allclose(new, old, rtol=_RTOL, atol=_ATOL)


@pytest.mark.parametrize('he_fit', [False, True])
def test_jacobian_matches_recorded_values(he_fit):
    """The Jacobian equals the stored one to 1e-9 of the largest entry of its row."""
    new = np.asarray(jax.jit(jax.vmap(jax.jacfwd(_flat_rhs(he_fit, True), argnums=1)))(*_inputs()))
    old = _DATA[f'J_he_fit{int(he_fit)}']
    finite = np.isfinite(old)
    assert np.array_equal(np.isfinite(new), finite)
    scale = np.max(np.abs(np.where(finite, old, 0.0)), axis=-1, keepdims=True)
    err = np.where(finite, np.abs(new - old), 0.0)
    assert np.all(err <= 1e-9 * np.maximum(scale, 1e-300))


def test_he_fit_correction_matches_recorded_values():
    zs = jnp.asarray(_DATA['zscale'])
    np.testing.assert_allclose(np.asarray(jax.jit(TH._he_fit_correction)(zs)), _DATA['he_factor'],
                               rtol=_RTOL, atol=_ATOL)
    got = np.array([float(TH._he_fit_correction(jnp.float64(v))) for v in _DATA['zscale_eager']])
    np.testing.assert_allclose(got, _DATA['he_factor_eager'], rtol=_RTOL, atol=_ATOL)
