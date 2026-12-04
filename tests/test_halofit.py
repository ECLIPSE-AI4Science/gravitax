"""Checks of gravitax.halofit.halofit_table on a flat LCDM with an analytic no-wiggle linear spectrum."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gravitax import halofit as hf  # noqa: E402

FID = dict(h=0.6736, omega_b_h2=0.02237, omega_c_h2=0.12, n_s=0.9649, mnu=0.06, w0=-1.0, wa=0.0)
K = jnp.asarray(np.geomspace(1e-4, 60.0, 600))          # 1/Mpc
Z = jnp.asarray([0.0, 0.5, 1.0, 2.0])
SIGMA8 = 0.81


def _eh_nowiggle_shape(k, h, wb, wc, ns, tcmb=2.7255):
    """Eisenstein & Hu (1998) no-wiggle transfer function squared times k^n_s (k in 1/Mpc), unnormalised."""
    wm = wb + wc
    fb = wb / wm
    theta = tcmb / 2.7
    s = 44.5 * jnp.log(9.83 / wm) / jnp.sqrt(1.0 + 10.0 * wb ** 0.75)
    ag = 1.0 - 0.328 * jnp.log(431.0 * wm) * fb + 0.38 * jnp.log(22.3 * wm) * fb ** 2
    geff = (wm / h) * (ag + (1.0 - ag) / (1.0 + (0.43 * k * s) ** 4))
    q = (k / h) * theta ** 2 / geff
    L0 = jnp.log(2.0 * jnp.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    T = L0 / (L0 + C0 * q ** 2)
    return k ** ns * T ** 2


def _growth(z, Om):
    """Linear growth factor of flat LCDM normalised to 1 at z = 0 (integral solution)."""
    a = jnp.linspace(1e-6, 1.0, 20001)
    E = jnp.sqrt(Om / a ** 3 + 1.0 - Om)
    f = 1.0 / (a * E) ** 3
    cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (f[1:] + f[:-1]) * jnp.diff(a))])
    D = E * cum
    return jnp.interp(1.0 / (1.0 + z), a, D) / D[-1]


def linear_table(params, k=K, z=Z, sigma8=SIGMA8):
    """P_lin(z, k) in Mpc^3 with sigma_8 = sigma8 at z = 0 (top-hat window of radius 8 Mpc/h)."""
    h = params["h"]
    shape = _eh_nowiggle_shape(k, h, params["omega_b_h2"], params["omega_c_h2"], params["n_s"])
    x = k * 8.0 / h
    W = 3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x ** 3
    wq = hf._log_trapezoid_weights(k)
    s8 = jnp.sum(wq * k ** 3 * shape / (2.0 * jnp.pi ** 2) * W ** 2)
    P0 = shape * sigma8 ** 2 / s8
    Om = (params["omega_b_h2"] + params["omega_c_h2"] + params.get("mnu", 0.0) / 93.14) / h ** 2
    return _growth(z, Om)[:, None] ** 2 * P0[None, :]


@pytest.fixture(scope="module")
def fid():
    P = linear_table(FID)
    return P, hf.halofit_table(K, Z, P, FID)


def test_shape_and_finite(fid):
    P, Pnl = fid
    assert Pnl.shape == (len(Z), len(K))
    assert Pnl.dtype == jnp.float64
    assert bool(jnp.all(jnp.isfinite(Pnl)))
    assert bool(jnp.all(Pnl > 0))


def test_linear_limit(fid):
    P, Pnl = fid
    ratio = np.asarray(Pnl / P)
    assert np.all(np.abs(ratio[:, 0] - 1.0) < 1e-3)           # k = 1e-4 / Mpc
    assert np.all(np.abs(ratio[:, K < 3e-3] - 1.0) < 2e-2).all()


def test_nonlinear_enhancement_at_k_1(fid):
    P, Pnl = fid
    i = int(jnp.argmin(jnp.abs(K - 1.0)))
    r = np.asarray(Pnl[:, i] / P[:, i])
    assert np.all(r > 1.0)
    assert 4.0 < r[0] < 20.0                                  # z = 0, k = 1 /Mpc = 1.48 h/Mpc


def test_redshift_dependence(fid):
    P, Pnl = fid
    i = int(jnp.argmin(jnp.abs(K - 1.0)))
    ratio = np.asarray(Pnl[:, i] / P[:, i])
    assert np.all(np.diff(ratio) < 0)                         # enhancement shrinks with redshift
    assert np.all(np.diff(np.asarray(Pnl[:, i])) < 0)         # power at fixed k falls with redshift


def test_moments_match_finite_differences():
    """Analytic first and second log-derivatives of sigma^2 against central differences in ln R."""
    P = linear_table(FID)[0]
    d2 = K ** 3 * P / (2.0 * jnp.pi ** 2)
    wq = hf._log_trapezoid_weights(K)
    lnR = hf._solve_lnR(K, d2, wq)
    s0, d1, d2l = hf._moments(lnR, K, d2, wq)
    assert abs(float(s0) - 1.0) < 1e-12
    e = 1e-3
    g = lambda x: jnp.log(hf._sigma2(x, K, d2, wq))
    fd1 = (g(lnR + e) - g(lnR - e)) / (2 * e)
    fd2 = (g(lnR + e) - 2 * g(lnR) + g(lnR - e)) / e ** 2
    assert abs(float(d1 - fd1)) < 1e-6
    assert abs(float(d2l - fd2)) < 1e-5
    assert -3.0 < float(-d1 - 3.0) < 0.0                      # effective index at z = 0


def _central_fd(f, x0, step):
    """Central finite difference with one Richardson step (error O(step^4))."""
    d = lambda s: (f(x0 + s) - f(x0 - s)) / (2.0 * s)
    return np.asarray((4.0 * d(step / 2.0) - d(step)) / 3.0)


def test_derivative_omega_c_matches_finite_difference():
    def f(wc):
        p = dict(FID, omega_c_h2=wc)
        return hf.halofit_table(K, Z, linear_table(p), p)

    wc0 = FID["omega_c_h2"]
    jac = np.asarray(jax.jit(jax.jacfwd(f))(wc0))
    fd = _central_fd(f, wc0, 1e-4)
    assert np.all(np.isfinite(jac))
    assert np.max(np.abs(jac - fd) / np.abs(fd)) < 1e-5


def test_derivative_wrt_plin_and_neutrino_mass():
    P = linear_table(FID)
    g = np.asarray(jax.jacfwd(lambda s: hf.halofit_table(K, Z, s * P, FID))(1.0))
    fd = _central_fd(lambda s: hf.halofit_table(K, Z, s * P, FID), 1.0, 1e-3)
    assert np.max(np.abs(g - fd) / np.abs(fd)) < 1e-5

    f = lambda m: hf.halofit_table(K, Z, P, dict(FID, mnu=m))
    j = np.asarray(jax.jacfwd(f)(0.06))
    assert np.all(np.isfinite(j))
    assert np.max(np.abs(j - _central_fd(f, 0.06, 2e-2)) / np.abs(_central_fd(f, 0.06, 2e-2))) < 1e-5


def test_zero_neutrino_mass_and_jit():
    P = linear_table(FID)
    p0 = dict(FID, mnu=0.0)
    a = hf.halofit_table(K, Z, P, p0)
    b = jax.jit(lambda pl: hf.halofit_table(K, Z, pl, p0))(P)
    assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-12)
