"""Parity tests for the vmap-ell + scan-tau LOS kernel.

The kernel must reproduce the lax.map-over-ell LOS implementation (it only changes
HOW ell is iterated and folds Simpson into tau-weights), so the C_l stays
bit-comparable. A smooth stand-in replaces the Bessel evaluator: the kernel is
independent of which j_l evaluator it is handed.
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from gravitax.assembly import _simpson_integrate, _los_transfer_vmap_scan


def _toy_bessel(ells):
    """Smooth stand-in for (j_l(x), j_{l+1}(x)) as a function of x and the knot index."""
    def be(x, il):
        l = ells[il]
        return jnp.sin(x - 0.3 * l) / (1.0 + x * x), jnp.cos(0.7 * x + 0.2 * l) / (1.0 + x)
    return be


def _reference_per_ell(s0, s1, s2, sE, sl, k_fine, tau, tau0, ells, be):
    """The 'map' implementation: (n_k, n_tau) integrand per ell, Simpson over tau."""
    x2d = k_fine[:, None] * (tau0 - tau[None, :])

    def one(il):
        ell = ells[il]
        ef = ell * (ell + 1.0)
        jl, jln = be(x2d, il)
        ix = jnp.where(x2d > 1e-30, 1.0 / x2d, 0.0)
        jd = jnp.where(x2d > 1e-30, ell * ix * jl - jln, 0.0)
        jdd = jnp.where(x2d > 1e-30, -2.0 * ix * jd + (ef * ix * ix - 1.0) * jl, 0.0)
        src_T = s0 * jl + s1 * jd + s2 * jdd
        iE = sE * jnp.where(x2d > 1e-10, jl / (x2d ** 2), 0.0)
        iP = sl * jl
        return (_simpson_integrate(src_T, tau, axis=1),
                _simpson_integrate(iE, tau, axis=1),
                _simpson_integrate(iP, tau, axis=1))

    return jax.vmap(one)(jnp.arange(ells.shape[0]))


def test_los_vmap_scan_parity():
    gen = np.random.default_rng(0)
    n_k, n_tau = 40, 51
    ells = jnp.asarray(np.array([2, 5, 30, 200, 800], dtype=np.float64))
    k_fine = jnp.asarray(np.linspace(1e-4, 0.4, n_k))
    tau = jnp.asarray(np.linspace(1.0, 14000.0, n_tau))
    tau0 = jnp.asarray(14000.0)
    mk = lambda: jnp.asarray(gen.standard_normal((n_k, n_tau)))
    s0, s1, s2, sE, sl = mk(), mk(), mk(), mk(), mk()
    be = _toy_bessel(ells)

    ref = _reference_per_ell(s0, s1, s2, sE, sl, k_fine, tau, tau0, ells, be)
    got = _los_transfer_vmap_scan(s0, s1, s2, sE, sl, k_fine, tau, tau0, ells, be)
    for r, g, nm in zip(ref, got, ["T", "E", "phi"]):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-9, atol=1e-12,
                                   err_msg=f"channel {nm} mismatch")


def test_los_vmap_scan_jacfwd_finite():
    """checkpoint + scan + vmap must be differentiable."""
    gen = np.random.default_rng(1)
    n_k, n_tau = 20, 31
    ells = jnp.asarray(np.array([2, 50, 800], dtype=np.float64))
    k_fine = jnp.asarray(np.linspace(1e-4, 0.4, n_k))
    tau = jnp.asarray(np.linspace(1.0, 14000.0, n_tau))
    tau0 = jnp.asarray(14000.0)
    mk = lambda: jnp.asarray(gen.standard_normal((n_k, n_tau)))
    s1, s2, sE, sl = mk(), mk(), mk(), mk()
    be = _toy_bessel(ells)

    def f(s0):
        T, E, P = _los_transfer_vmap_scan(s0, s1, s2, sE, sl, k_fine, tau, tau0, ells, be)
        return jnp.sum(T) + jnp.sum(E) + jnp.sum(P)

    g = jax.jacfwd(f)(mk())
    assert np.all(np.isfinite(np.asarray(g))), "derivative through vmap_scan LOS is invalid"


def test_compute_cls_vmap_scan_matches_map():
    """Full pipeline: ell_loop='vmap_scan' must match 'map' C_l at the kvaerno5 preset."""
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.assembly import compute_cls
    from tests._params import PARAMS
    from gravitax.presets import resolve_precision
    bkg = compute_background(PARAMS)
    th = compute_thermodynamics(bkg, PARAMS)
    kn = resolve_precision("kvaerno5", {"N_k_ode": 48, "N_k_fine": 600, "N_tau": 300})
    # the preset sets ell_loop='vmap_scan', so override via merge rather than
    # passing ell_loop both explicitly and via **kn (would be a double-kwarg).
    P = dict(PARAMS, ell_max=100)       # small ell_max keeps the uniform Bessel tables small
    a = compute_cls(bkg, th, P, source_cache_dir=None, **{**kn, 'ell_loop': 'map'})
    b = compute_cls(bkg, th, P, source_cache_dir=None, **{**kn, 'ell_loop': 'vmap_scan'})
    for key in ("Dl_TT", "Dl_EE", "Dl_TE", "Dl_pp"):
        np.testing.assert_allclose(np.asarray(b[key]), np.asarray(a[key]),
                                   rtol=1e-8, atol=1e-10, err_msg=key)
