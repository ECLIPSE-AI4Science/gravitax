"""kernel_spec P(k) variant: input invariants and the stand-in solve on three modes."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax import kernel_spec as KS

THETA = dict(omega_b_h2=0.02242, omega_c_h2=0.11933, h=0.6766, n_s=0.9665, A_s=1e-10 * np.exp(3.047), tau_reion=0.0544)


@pytest.fixture(scope="module")
def arrays():
    a, _ = KS.build_pk_inputs([THETA], k_nodes=np.array([0.01, 3.0, 100.0]), z=np.array([0.0, 1.0, 3.6]))
    return a


def test_layout_and_tables(arrays):
    assert KS.NVAR_PK == 79 and KS.HIER_PK['ix_r'] == KS.HIER['ix_r']       # C_ell layout up to the nu block
    assert arrays['y0'].shape == (1, 3, KS.NVAR_PK) and arrays['tau_save'].shape == (1, 3)
    assert np.all(np.diff(arrays['tau_save'][0]) > 0) and arrays['tau_save'][0, -1] == arrays['tau0'][0]
    assert KS.check_pk_tables(arrays) < 1e-10


def test_start_floor(arrays):
    tau_tab0 = np.exp(arrays['tab'][0, 0])
    start = arrays['t0'][0]
    assert np.all(start >= tau_tab0)                                   # never before the tables' first knot
    assert start[0] == pytest.approx(0.001 / 0.01)                      # low k: the C_ell rule
    assert start[2] == pytest.approx(tau_tab0, rel=2e-6)               # k = 100: at the knot (1 + 1e-6)


def test_sources_weighting(arrays):
    p = jnp.asarray(arrays['p'][0, 0])
    y = jnp.zeros(KS.NVAR_PK).at[1].set(2.0).at[2].set(3.0)
    s = np.asarray(KS.sources_flat_pk(1.0, y, p, jnp.zeros(4)))
    fc = THETA['omega_c_h2'] / (THETA['omega_c_h2'] + THETA['omega_b_h2'])
    assert s[1] == 2.0 and s[2] == 3.0
    assert s[0] == pytest.approx(fc * 2.0 + (1 - fc) * 3.0, rel=1e-12)


def test_reference_solve_and_assembly(arrays):
    S, na, nr = KS.reference_pk_sources(arrays, 0)
    assert S.shape == (3, 3, 3) and np.all(np.isfinite(S)) and np.all(na > 0)
    dcb = S[:, :, 0]
    assert np.all(np.abs(dcb[:, -1]) > np.abs(dcb[:, 0]))          # growth from z = 3.6 to z = 0
    k = arrays['k']
    Pr = 2 * np.pi ** 2 / k ** 3 * arrays['A_s'][0] * (k / arrays['k_pivot'][0]) ** (arrays['n_s'][0] - 1)
    P = Pr * dcb[:, -1] ** 2                                          # z = 0 (last save)
    # Reference value at k = 0.01, z = 0 for this cosmology: 80644.68 Mpc^3.
    assert P[0] == pytest.approx(80644.67656794171, rel=1e-4)
