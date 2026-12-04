"""Tests for ``gravitax._nu_quadrature.neutrino_momentum_bins``.

The checks are numbered below. ``scipy.integrate.quad`` and ``scipy.special`` are black-box
oracles."""

import math

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax._nu_quadrature import neutrino_momentum_bins  # noqa: E402

scipy_integrate = pytest.importorskip("scipy.integrate")
scipy_special = pytest.importorskip("scipy.special")

F = 7.0 * math.pi**4 / 120.0
NODES = {
    3: [0.913201, 3.37517, 7.79184],
    4: [0.7, 2.62814, 5.90428, 12.0],
    5: [0.583165, 2.0, 4.0, 7.26582, 13.0],
}
RAW = {
    3: [0.0687359, 3.31435, 2.29911],
    4: [0.0200251, 1.84539, 3.52736, 0.289427],
    5: [0.0081201, 0.689407, 2.8063, 2.05156, 0.12681],
}


def fermi_dirac_moment(n):
    """(1/F) int_0^inf q^(3+n) / (e^q + 1) dq by adaptive quadrature (written with e^-q to avoid overflow)."""
    value, _ = scipy_integrate.quad(lambda q: q ** (3 + n) * np.exp(-q) / (1.0 + np.exp(-q)), 0.0, np.inf,
                                    epsabs=0.0, epsrel=1e-13, limit=200)
    return value / F


# 1. shapes, dtype, allowed values
@pytest.mark.parametrize("nqmax", [3, 4, 5])
def test_shapes_and_dtype(nqmax):
    q, w = neutrino_momentum_bins(nqmax)
    assert q.shape == (nqmax,) and w.shape == (nqmax,)
    assert q.dtype == jnp.float64 and w.dtype == jnp.float64
    assert isinstance(q, jax.Array) and isinstance(w, jax.Array)


def test_default_is_three_nodes():
    q, w = neutrino_momentum_bins()
    np.testing.assert_array_equal(np.asarray(q), NODES[3])


@pytest.mark.parametrize("bad", [2, 6, 0, -3, 3.0, True, "3", None])
def test_rejects_other_values(bad):
    with pytest.raises(ValueError, match="3, 4, 5"):
        neutrino_momentum_bins(bad)


def test_accepts_numpy_integer():
    q, _ = neutrino_momentum_bins(np.int64(4))
    np.testing.assert_array_equal(np.asarray(q), NODES[4])


# 2. nodes exact, weights positive, conversion from the raw weights
@pytest.mark.parametrize("nqmax", [3, 4, 5])
def test_nodes_exact_weights_positive(nqmax):
    q, w = neutrino_momentum_bins(nqmax)
    np.testing.assert_array_equal(np.asarray(q), np.array(NODES[nqmax]))
    assert np.all(np.asarray(w) > 0.0)
    # undo the conversion: r_i = w_i F (1/4) q_i / (1 + e^-q_i)
    qn = np.array(NODES[nqmax])
    r_back = np.asarray(w) * F * 0.25 * qn / (1.0 + np.exp(-qn))
    np.testing.assert_allclose(r_back, RAW[nqmax], rtol=1e-14, atol=0.0)


def test_normalisation_constant():
    assert abs(F - 5.682196976983475) < 1e-15
    # F = (1 - 2^-3) Gamma(4) zeta(4), the Fermi-Dirac integral of q^3
    assert abs(F - (1.0 - 2.0**-3) * math.gamma(4) * scipy_special.zeta(4)) < 1e-14


# 3. sum of weights close to 1
@pytest.mark.parametrize("nqmax", [3, 4, 5])
def test_weight_sum(nqmax):
    _, w = neutrino_momentum_bins(nqmax)
    total = float(jnp.sum(w))
    print(f"\n  nqmax={nqmax}: sum of weights = {total:.6f}")
    assert abs(total - 1.0) < 0.005
    if nqmax == 3:
        assert abs(total - 0.997) < 0.0005


# 4. moments n = 0, 1 against scipy quad
def test_moments_printed():
    for n in (0, 1):
        ref = fermi_dirac_moment(n)
        # check the oracle: int q^(s-1)/(e^q+1) dq = (1 - 2^(1-s)) Gamma(s) zeta(s), s = 4 + n
        s = 4 + n
        closed = (1.0 - 2.0 ** (1 - s)) * math.gamma(s) * scipy_special.zeta(s) / F
        assert abs(ref - closed) < 1e-11 * closed
        for nqmax in (3, 4, 5):
            q, w = neutrino_momentum_bins(nqmax)
            approx = float(jnp.sum(w * q**n))
            assert np.isfinite(approx)
            print(f"\n  moment n={n}, nqmax={nqmax}: quadrature {approx:.8f}, scipy quad {ref:.8f}, "
                  f"relative error {(approx - ref) / ref:+.3e}")


# 5. jit with static nqmax: identical to eager
@pytest.mark.parametrize("nqmax", [3, 4, 5])
def test_jit_identical_to_eager(nqmax):
    q_e, w_e = neutrino_momentum_bins(nqmax)
    q_j, w_j = jax.jit(neutrino_momentum_bins, static_argnums=0)(nqmax)
    np.testing.assert_array_equal(np.asarray(q_j), np.asarray(q_e))
    np.testing.assert_array_equal(np.asarray(w_j), np.asarray(w_e))

    def weighted_mean_momentum(scale):
        q, w = neutrino_momentum_bins(nqmax)
        return scale * jnp.sum(w * q) / jnp.sum(w)

    eager = weighted_mean_momentum(2.0)
    jitted = jax.jit(weighted_mean_momentum)(2.0)
    np.testing.assert_array_equal(np.asarray(jitted), np.asarray(eager))
    assert abs(float(jax.grad(weighted_mean_momentum)(2.0)) - float(eager) / 2.0) <= 1e-15 * float(eager)
