"""UniformLinearSpline — the gather-reduced background interpolator.

UniformLinearSpline does 2 gathers per evaluation (y_lo, y_hi; x_lo computed from
x0+idx*dx). Drop-in for the background
splines inside LogTauUniformSpline.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from gravitax.spline import UniformLinearSpline, UniformCubicSpline


def test_matches_jnp_interp_on_uniform_grid():
    # jnp.interp IS reference linear interpolation -> ground truth.
    x = jnp.linspace(0.0, 10.0, 11)
    y = x ** 2  # arbitrary smooth samples
    sp = UniformLinearSpline(x, y)
    xq = jnp.array([0.0, 2.5, 5.5, 7.0, 9.999, 10.0])
    got = np.asarray(sp.evaluate(xq))
    want = np.asarray(jnp.interp(xq, x, y))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_exact_at_knots():
    x = jnp.linspace(-3.0, 4.0, 8)
    y = jnp.sin(x)
    sp = UniformLinearSpline(x, y)
    np.testing.assert_allclose(np.asarray(sp.evaluate(x)), np.asarray(y), rtol=1e-12, atol=1e-12)


def test_is_jax_pytree_and_jittable():
    x = jnp.linspace(0.0, 1.0, 5)
    y = jnp.array([0.0, 1.0, 0.0, -1.0, 0.0])
    sp = UniformLinearSpline(x, y)

    @jax.jit
    def f(spline, xq):
        return spline.evaluate(xq)

    out = f(sp, jnp.array([0.25, 0.625]))
    assert bool(jnp.isfinite(out).all())


def test_fewer_gathers_than_cubic():
    # Linear evaluation emits fewer gather/dynamic_slice ops than cubic.
    x = jnp.linspace(0.0, 1.0, 100)
    y = jnp.sin(10 * x)
    lin = UniformLinearSpline(x, y)
    cub = UniformCubicSpline(x, y)
    xq = jnp.array([0.137, 0.642, 0.913])

    def count_gathers(fn):
        jaxpr = jax.make_jaxpr(fn)(xq)
        s = str(jaxpr)
        return s.count("gather") + s.count("dynamic_slice")

    n_lin = count_gathers(lin.evaluate)
    n_cub = count_gathers(cub.evaluate)
    assert n_lin < n_cub, f"expected linear<{n_cub} gathers, got {n_lin}"


# --- Integration: thread the linear interpolator through tabulate_perturbation_inputs ---

def _fiducial_bg_thermo():
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from tests._fiducial import _theta_to_params, FIDUCIAL_THETA
    p = _theta_to_params(FIDUCIAL_THETA)
    p = {k: (float(v) if isinstance(v, (jnp.ndarray, float, int)) else v) for k, v in p.items()}
    bg = compute_background(p)
    return bg, compute_thermodynamics(bg, p)


def test_setup_grid_linear_background_is_linear_and_matches_cubic():
    from gravitax.perturbations import tabulate_perturbation_inputs
    from gravitax.spline import LogTauUniformSpline, UniformLinearSpline, UniformCubicSpline

    bg, thermo = _fiducial_bg_thermo()
    grid_cub = tabulate_perturbation_inputs(bg, thermo, uniform_interp=True)  # cubic default
    grid_lin = tabulate_perturbation_inputs(bg, thermo, uniform_interp=True, background_interp='linear')

    # default (cubic) unchanged; linear path swaps the inner interpolator class
    assert isinstance(grid_cub['sp_a'], LogTauUniformSpline)
    assert isinstance(grid_cub['sp_a']._u, UniformCubicSpline)
    for key in ('sp_a', 'sp_opacity', 'sp_cs2'):
        assert isinstance(grid_lin[key], LogTauUniformSpline)
        assert isinstance(grid_lin[key]._u, UniformLinearSpline), key

    # linear ~ cubic on the fine (16000-pt) grid: median rel-diff compared with the cubic spline
    tau = jnp.geomspace(float(thermo['tau_arr'][0]) * 2.0, float(thermo['tau_arr'][-1]) * 0.5, 400)
    for key in ('sp_a', 'sp_opacity', 'sp_cs2'):
        a = np.asarray(grid_cub[key].evaluate(tau))
        b = np.asarray(grid_lin[key].evaluate(tau))
        rel = np.abs(b - a) / (np.abs(a) + 1e-300)
        assert np.median(rel) < 5e-3, f"{key} median rel-diff {np.median(rel):.2e}"


def test_compute_cls_accepts_background_interp_and_tracks_cubic():
    """Threading + accuracy: compute_cls(background_interp='linear') runs and
    agrees with the cubic-background path on a tiny grid."""
    import diffrax
    from gravitax.assembly import compute_cls
    from tests._fiducial import precompute_scaffolding, FIDUCIAL_THETA, _theta_to_params
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics

    scaff = precompute_scaffolding(N_k_ode=16, N_k_fine=32, N_tau=96)
    p = dict(_theta_to_params(jnp.asarray(FIDUCIAL_THETA)), ell_max=100)   # small ell_max keeps the Bessel tables small
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)

    def run(bgi):
        return compute_cls(bg, th, p, k_interp='cubic', k_arr=scaff['k_arr'], k_fine=scaff['k_fine'],
                           tau_out=scaff['tau_out'], bessel_xmax=scaff['bessel_xmax'],
                           solver='kvaerno5', adjoint=diffrax.ForwardMode(), bucketing=False,
                           parallel_mode='chunked', chunk_size=8, bessel_method='table',
                           rhs_concat=True, uniform_interp=True, background_interp=bgi)

    r_cub = run('cubic')
    r_lin = run('linear')
    assert bool(jnp.isfinite(r_lin['Dl_TT']).all())
    a = np.asarray(r_cub['Dl_TT']); b = np.asarray(r_lin['Dl_TT'])
    rel = np.abs(b - a) / (np.abs(a) + 1e-30)
    assert np.median(rel) < 1e-2, f"Dl_TT median rel-diff linear-vs-cubic {np.median(rel):.2e}"
