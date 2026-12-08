# Written from Mead et al. 2021 (MNRAS 502, 1401; HMcode-2020) and the papers it cites.
"""HMcode-2020 nonlinear matter power spectrum with baryonic feedback, tabulated-input path, in JAX.

Halo model of Mead et al. 2021 (MNRAS 502, 1401; "M21"): Sheth-Tormen halos with NFW profiles, the spherical-
collapse fits of Mead 2017 (MNRAS 464, 1282) for delta_c and Delta_v, a de-wiggled two-halo term built on the
Eisenstein & Hu (1998) no-wiggle spectrum, and the response of the AGN-feedback model of M21 sec. 6. The variance
integrals, the linear table, the mass grid, the interpolation rules and the windows are those of the HMcode-2016
module of this package, which this module reuses.

Cold matter (CDM + baryons) sets sigma(R), sigma_8 and the halo population; total matter sets sigma_v, the two-halo
term and the output ratio. Inside the block k is in h/Mpc, lengths in Mpc/h and masses in Msun/h;
Delta^2(k) = k^3 P(k) / (2 pi^2). Every loop has a fixed trip count, so the calculation composes with jit and
automatic differentiation. Requires jax_enable_x64.
"""
import functools
import importlib.util
import math
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax


def _load_shared_scheme():
    try:
        from . import hmcode2016 as mod        # inside a package
        return mod
    except ImportError:
        pass
    if "hmcode2016" in sys.modules:
        return sys.modules["hmcode2016"]
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.path.dirname(here)):
        path = os.path.join(folder, "hmcode2016.py")
        if os.path.exists(path):
            spec = importlib.util.spec_from_file_location("hmcode2016", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["hmcode2016"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("HMcode-2016 module not found")


_h16 = _load_shared_scheme()

_TWO_PI2 = 2.0 * math.pi ** 2
_RHO_CRIT = 2.775e11                      # h^2 Msun / Mpc^3
_NU_MASS_DEN = 93.14                      # omega_nu = sum m_nu / 93.14 eV
_K_LO, _K_HI = 1e-3, 1e2                  # h/Mpc range the linear table needs

# Mead 2017 fits (M21 App. A, Table A1): f_i = p_i0 + p_i1 (1 - x) + p_i2 (1 - x)^2 + p_i3 (1 - y)
_P_DC1 = (-0.0069, -0.0208, 0.0312, 0.0021)
_P_DC2 = (0.0001, -0.0647, -0.0417, 0.0646)
_P_DV1 = (-0.79, -10.17, 2.51, 6.51)
_P_DV2 = (-1.89, 0.38, 18.8, -15.87)
_DC_EDS = (3.0 / 20.0) * (12.0 * math.pi) ** (2.0 / 3.0)
_DV_EDS = 18.0 * math.pi ** 2

# M21 Table 2
_ETA_A, _ETA_B = 0.1281, -0.3644
_KST_A, _KST_B = 0.05618, -1.013
_FD_A, _FD_B = 0.2696, 0.9403
_KD_A, _KD_B = 0.05699, -1.089
_ND = 2.85
_AL_A, _AL_B = 1.875, 1.603
_CONC_A = 5.196

# M21 Table 5 (feedback); beta = 2
_FB_B = (3.44, -0.496, -0.0671, -0.0371)
_FB_FSTAR = (2.01, -0.30, 0.409, 0.0224)
_FB_MB = (13.87, 1.81, -0.108, 0.195)
_C_GRAV = 4.0

_DEWIGGLE_WIDTH = 0.25                    # Gaussian width in ln k


# ---------------------------------------------------------------------------------------------------------------
# growth from the integral solution (Heath 1977), on a logarithmic grid in a

def _eager_a_grid():
    """jax.numpy.geomspace(1e-5, 1, 4000) evaluated eagerly (op by op), as a float64 constant."""
    grid = np.asarray(jnp.geomspace(1e-5, 1.0, 4000))
    return grid if grid.dtype == np.float64 else None


_A_GRID = _eager_a_grid()       # needs jax_enable_x64 at import; otherwise built at the first call


def _a_grid():
    global _A_GRID
    if _A_GRID is None:
        _A_GRID = _eager_a_grid()
        if _A_GRID is None:
            raise RuntimeError("hmcode2020 needs jax_enable_x64")
    return _A_GRID


def _cumulative_trapezoid(f, x):
    steps = (x[1:] - x[:-1]) * (f[1:] + f[:-1]) / 2.0
    return jnp.concatenate([jnp.zeros(1, f.dtype), jnp.cumsum(steps)])


def _growth_arrays(Om, w0, wa):
    """(a, D, G): D = (5/2) Om E int da/(a E)^3 (D -> a early), G = int D/a da, from a = 1e-5."""
    a = jnp.asarray(_a_grid())
    hub = jnp.sqrt(Om * a ** -3 + (1.0 - Om) * _h16._de_factor(a, w0, wa))
    D = 2.5 * Om * hub * _cumulative_trapezoid(1.0 / (a * hub) ** 3, a)
    G = _cumulative_trapezoid(D / a, a)
    return a, D, G


# ---------------------------------------------------------------------------------------------------------------
# cosmology

def _param(params, key, default):
    raw = params.get(key, default)
    return jnp.asarray(raw, dtype=jnp.float64)


def _densities(params):
    h = _param(params, "h", None)
    wb = _param(params, "omega_b_h2", None)
    wc = _param(params, "omega_c_h2", None)
    wnu = _param(params, "mnu", 0.0) / _NU_MASS_DEN
    wm = wb + wc + wnu
    return dict(h=h, omega_b=wb, omega_m=wm, Om=wm / h ** 2, f_nu=wnu / wm, f_b=wb / wm, f_c=wc / wm,
                w0=_param(params, "w0", -1.0), wa=_param(params, "wa", 0.0),
                T_cmb=_param(params, "T_cmb", 2.7255), n_s=_param(params, "n_s", None))


def growth_integral_arrays(params):
    """(a grid, D(a), G(a)) of the growth integrals used for delta_c, Delta_v and the formation epoch."""
    dens = _densities(params)
    return _growth_arrays(dens["Om"], dens["w0"], dens["wa"])


def _omega_m_z(Om, a, w0, wa):
    """Omega_m(z) of a flat background without radiation."""
    zp3 = a ** -3
    return Om * zp3 / (Om * zp3 + (1.0 - Om) * _h16._de_factor(a, w0, wa))


def _collapse(a, Om_z, f_nu, a_grid, D, G):
    """delta_c and Delta_v of Mead 2017 (M21 eqs A1-A3) from the growth integrals at scale factor a."""
    x = jnp.interp(a, a_grid, D) / a
    y = jnp.interp(a, a_grid, G) / a
    lg = jnp.log10(Om_z)

    def fit(p):
        return p[0] + p[1] * (1.0 - x) + p[2] * (1.0 - x) ** 2 + p[3] * (1.0 - y)

    dc = _DC_EDS * (1.0 + fit(_P_DC1) * lg + fit(_P_DC2)) * (1.0 - 0.041 * f_nu)
    dv = _DV_EDS * (1.0 + fit(_P_DV1) * lg + fit(_P_DV2) * lg ** 2) * (1.0 + 0.763 * f_nu)
    return dc, dv


def mead17_dc_Dv(params, z):
    """(delta_c, Delta_v) at redshift z."""
    d = _densities(params)
    a_grid, D, G = _growth_arrays(d["Om"], d["w0"], d["wa"])
    a = 1.0 / (1.0 + jnp.asarray(z, dtype=jnp.float64))
    return _collapse(a, _omega_m_z(d["Om"], a, d["w0"], d["wa"]), d["f_nu"], a_grid, D, G)


# ---------------------------------------------------------------------------------------------------------------
# no-wiggle spectrum and de-wiggling

def _eh_nowiggle(kh, d):
    """Eisenstein & Hu (1998) zero-baryon-oscillation transfer function (eqs 26, 28-31), k in h/Mpc."""
    theta = d["T_cmb"] / 2.7
    wm, wb, fb, h = d["omega_m"], d["omega_b"], d["f_b"], d["h"]
    s = 44.5 * jnp.log(9.83 / wm) / jnp.sqrt(1.0 + 10.0 * wb ** 0.75) * h
    alpha_g = 1.0 - 0.328 * jnp.log(431.0 * wm) * fb + 0.38 * jnp.log(22.3 * wm) * fb ** 2
    gamma = d["Om"] * h * (alpha_g + (1.0 - alpha_g) / (1.0 + (0.43 * kh * s) ** 4))
    q = kh * theta ** 2 / gamma
    l0 = jnp.log(2.0 * math.e + 1.8 * q)
    c0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return l0 / (l0 + c0 * q ** 2)


def eh_nowiggle_T(kh, params):
    return _eh_nowiggle(jnp.asarray(kh), _densities(params))


def smooth_lnk(y, k):
    """Gaussian smoothing in ln k (width 0.25) on the grid k, normalised by the weight sum of each row."""
    lnk = jnp.log(jnp.asarray(k))
    w = jnp.exp(-(lnk[:, None] - lnk[None, :]) ** 2 / (2.0 * _DEWIGGLE_WIDTH ** 2))
    return (w @ jnp.asarray(y)) / jnp.sum(w, axis=1)


# ---------------------------------------------------------------------------------------------------------------
# feedback

def feedback_params(logT, z):
    """(B, f_* before the cap at f_b, M_b [Msun/h]) of the AGN-feedback model, M21 Table 5."""
    th = jnp.asarray(logT, dtype=jnp.float64) - 7.8
    z = jnp.asarray(z, dtype=jnp.float64)
    bnfw = (_FB_B[0] + _FB_B[1] * th) * 10.0 ** (z * (_FB_B[2] + _FB_B[3] * th))
    fstar = (_FB_FSTAR[0] + _FB_FSTAR[1] * th) * 1e-2 * 10.0 ** (z * (_FB_FSTAR[2] + _FB_FSTAR[3] * th))
    mb = 10.0 ** (_FB_MB[0] + _FB_MB[1] * th + z * (_FB_MB[2] + _FB_MB[3] * th))
    return bnfw, fstar, mb


def nfw_window_plain(k, r_v, c):
    """Normalised Fourier transform of a truncated NFW halo, q = k r_v / c, without the small-q series or clip."""
    k, r_v, c = jnp.asarray(k), jnp.asarray(r_v), jnp.asarray(c)
    q = k * r_v / c
    qc = (1.0 + c) * q
    si1, ci1 = _h16.sici(qc)
    si0, ci0 = _h16.sici(q)
    norm = jnp.log(1.0 + c) - c / (1.0 + c)
    return (jnp.cos(q) * (ci1 - ci0) + jnp.sin(q) * (si1 - si0) - jnp.sin(c * q) / qc) / norm


# ---------------------------------------------------------------------------------------------------------------
# one redshift

def _over_population(values, nu):
    """Trapezoid rule over the 256 peak heights (non-uniform): sum over neighbouring pairs of the pair mean times
    the step in nu.  values: (..., 256), last axis along the mass grid."""
    pair_mean = 0.5 * (values[..., :-1] + values[..., 1:])
    return jnp.sum(pair_mean * (nu[1:] - nu[:-1]), axis=-1)


def _halo_population(lnsig, dc, dv, rho_bar):
    """Masses, peak heights nu = delta_c / sigma_cc(r), the Sheth-Tormen M f(nu), virial radii and the variance at the
    formation scale 0.01^(1/3) r."""
    mass = jnp.exp(jnp.asarray(_h16._LNM_HI * np.arange(_h16._NMASS) / (_h16._NMASS - 1)))
    radius = (3.0 * mass / (4.0 * math.pi * rho_bar)) ** _h16._THIRD_SP
    knots = jnp.asarray(_h16._LNR_NODES)
    sigma_of = lambda r: jnp.exp(_h16.cubic_interp_uniform(jnp.log(r), knots, lnsig))
    nu = dc / sigma_of(radius)
    qnu = _h16._ST_Q * nu ** 2
    mass_fn = mass * _h16._ST_A * (1.0 + qnu ** (-_h16._ST_P)) * jnp.exp(-qnu / 2.0)
    return dict(mass=mass, radius=radius, nu=nu, mass_fn=mass_fn, r_vir=radius / dv ** (1.0 / 3.0),
                sigma_form=sigma_of(radius * _h16._FRAC_F_CBRT))


def _formation_factor(dc, a, z, sigma_form, a_grid, g_grid):
    """(1 + z_f)/(1 + z), with g(z_f) = delta_c g(z) / sigma_cc(0.01^(1/3) r) (M21 eqs 20-21) solved on the growth grid."""
    g_now = jnp.interp(a, a_grid, g_grid)
    g_target = dc * g_now / sigma_form
    z_form = jnp.where(g_target > g_now, z, 1.0 / jnp.interp(g_target, g_grid, a_grid) - 1.0)
    return (1.0 + z_form) / (1.0 + z)


def _quasi_linear(kh, L_m, sigv, f_damp, k_damp, d, cp):
    """De-wiggled linear power with the large-scale damping (M21 eqs 14-16), as Delta^2; negative values set to 0."""
    nodes = jnp.asarray(cp["k_nodes"])
    shape = lambda kk: kk ** d["n_s"] * _eh_nowiggle(kk, d) ** 2
    wiggle_ratio = (jnp.exp(L_m) * _TWO_PI2 / nodes ** 3) / shape(nodes)
    smooth_ratio = cp["smooth_w"] @ wiggle_ratio / cp["smooth_norm"]
    p_smooth = jnp.interp(jnp.log(kh), jnp.asarray(_h16._U_NODES), smooth_ratio) * shape(kh)
    p_lin = _h16._d2(L_m, kh) * _TWO_PI2 / kh ** 3
    p_dewiggled = p_lin + (jnp.exp(-(kh * sigv) ** 2) - 1.0) * (p_lin - p_smooth)
    xd = (kh / k_damp) ** _ND
    return jnp.maximum(kh ** 3 * p_dewiggled * (1.0 - f_damp * xd / (1.0 + xd)) / _TWO_PI2, 0.0)


def _baryon_response(kh, z, pop, form_ratio, damping, delta2_lin, d, cp):
    """R = (Delta^2_lin + feedback one-halo term) / (Delta^2_lin + gravity-only one-halo term), M21 sec. 6."""
    b_conc, f_star, m_b = feedback_params(cp["logT"], z)
    f_star = jnp.minimum(f_star, d["f_b"])
    mu = (pop["mass"] / m_b) ** 2
    gas = (d["f_b"] - f_star) * mu / (1.0 + mu)
    r_vir = pop["r_vir"][None, :]
    window_b = nfw_window_plain(kh[:, None], r_vir, (b_conc * form_ratio)[None, :])
    window_g = nfw_window_plain(kh[:, None], r_vir, (_C_GRAV * form_ratio)[None, :])
    weight = pop["mass_fn"][None, :]
    feedback_halos = _over_population(((d["f_c"] + gas)[None, :] * window_b + f_star) ** 2 * weight, pop["nu"])
    gravity_halos = _over_population(((d["f_c"] + d["f_b"]) * window_g) ** 2 * weight, pop["nu"])
    pref = kh ** 3 / (_TWO_PI2 * cp["rho_bar"]) * damping
    return (delta2_lin + pref * feedback_halos) / (delta2_lin + pref * gravity_halos)


def _row(kh, Ph, Pch, z, cp):
    """Delta^2_HM / Delta^2_tab,m at kh for one redshift row."""
    adaptive = cp["reference_quadrature"]
    d = cp["dens"]
    z = jnp.asarray(z, dtype=jnp.float64)
    a = 1.0 / (1.0 + z)

    # linear tables: total matter (L_m) and cold matter (L_c)
    L_m = _h16.linear_table(kh, Ph)
    L_c = L_m if Pch is None else _h16.linear_table(kh, Pch)
    lnsig, _ = _h16._lnsigma_levels(L_c, adaptive)
    sig8 = jnp.sqrt(_h16._sigma2(L_c, jnp.asarray([8.0]), adaptive)[0][0])
    sigv = jnp.sqrt(_h16._sigma_v2(L_m, 0.0, adaptive)[0])

    # amplitudes fixed by sigma_8,cc (M21 Table 2)
    eta = _ETA_A * sig8 ** _ETA_B
    k_star = _KST_A * sig8 ** _KST_B
    f_damp = jnp.clip(_FD_A * sig8 ** _FD_B, 1e-3, 0.99)
    k_damp = _KD_A * sig8 ** _KD_B

    # collapse and halos
    dc, dv = _collapse(a, _omega_m_z(d["Om"], a, d["w0"], d["wa"]), d["f_nu"], cp["a_grid"], cp["D"], cp["G"])
    pop = _halo_population(lnsig, dc, dv, cp["rho_bar"])
    nu, radius = pop["nu"], pop["radius"]

    # nonlinear radius (nu = 1), effective index and the smoothing exponent
    r_nl = jnp.where(nu[0] > 1.0, radius[0],
                     jnp.exp(_h16.cubic_interp_sorted(jnp.asarray(0.0), jnp.log(nu), jnp.log(radius))))
    n_eff = -3.0 - 2.0 * _h16._slope_integral(L_c, r_nl, adaptive)[0] / _h16._sigma2(L_c, r_nl[None], adaptive)[0][0]
    n_eff = jnp.clip(n_eff, d["n_s"] - 4.0, d["n_s"])
    alpha = jnp.clip(_AL_A * _AL_B ** n_eff, 0.5, 2.0)

    # concentrations
    form_ratio = _formation_factor(dc, a, z, pop["sigma_form"], cp["a_grid"], cp["g_grid"])
    conc = _CONC_A * form_ratio
    inv_m, q2 = _h16._nfw_norms(conc)

    s_star = (kh / k_star) ** 2
    damping = s_star ** 2 / (1.0 + s_star ** 2)
    delta2_lin = _h16._d2(L_m, kh)

    pk_quasi = _quasi_linear(kh, L_m, sigv, f_damp, k_damp, d, cp)

    bloated = kh[:, None] * (nu ** eta)[None, :]
    window = _h16._nfw_from_norms(bloated * (pop["r_vir"] / conc)[None, :], conc[None, :], inv_m[None, :], q2[None, :])
    pk_halos = ((1.0 - d["f_nu"]) ** 2 * kh ** 3 / (_TWO_PI2 * cp["rho_bar"]) * damping
                * _over_population(window ** 2 * pop["mass_fn"][None, :], nu))

    delta2_model = (pk_quasi ** alpha + pk_halos ** alpha) ** (1.0 / alpha)
    if cp["feedback"]:
        delta2_model = delta2_model * _baryon_response(kh, z, pop, form_ratio, damping, delta2_lin, d, cp)
    return delta2_model / delta2_lin


# ---------------------------------------------------------------------------------------------------------------
# entry point

@functools.lru_cache(maxsize=None)
def _smoothing_matrix():
    u = _h16._U_NODES
    w = np.exp(-(u[:, None] - u[None, :]) ** 2 / (2.0 * _DEWIGGLE_WIDTH ** 2))
    return w, w.sum(axis=1)


def _concrete(x):
    if isinstance(x, jax.core.Tracer):
        return None
    try:
        return np.asarray(x, dtype=np.float64)
    except Exception:                                  # noqa: BLE001  (abstract value)
        return None


def hmcode2020_table(k, z, P_lin, params, P_cb=None, feedback=False, logT_AGN=7.8, reference_quadrature=False,
                     z_batch=None):
    """HMcode-2020 nonlinear P(k, z) [Mpc^3] from the linear table P_lin (Nz, Nk) at k [1/Mpc] and z.

    P_cb: the cold (CDM + baryon) linear spectrum, default P_lin. feedback: multiply by the AGN-feedback response
    with log10(T_AGN/K) = logT_AGN (params['hmcode_logT_AGN'] replaces it when present). reference_quadrature: adaptive
    Simpson levels. z_batch: rows per batch of the map over redshift rows, each batch evaluated in one vectorised call;
    None (default) means 8 rows per batch.
    """
    dens = _densities(params)
    h = dens["h"]
    kc, hc = _concrete(k), _concrete(h)
    if kc is not None and hc is not None:
        kh_c = kc / hc
        if not (kh_c.min() <= _K_LO and kh_c.max() >= _K_HI):
            raise ValueError("k/h must cover [1e-3, 1e2] h/Mpc")
    logT = params.get("hmcode_logT_AGN", logT_AGN)

    a_grid, D, G = _growth_arrays(dens["Om"], dens["w0"], dens["wa"])
    w, wsum = _smoothing_matrix()
    cp = dict(dens=dens, rho_bar=_RHO_CRIT * dens["Om"], a_grid=a_grid, D=D, G=G, g_grid=D / D[-1],
              reference_quadrature=bool(reference_quadrature), feedback=bool(feedback),
              logT=jnp.asarray(logT, dtype=jnp.float64), k_nodes=np.exp(_h16._U_NODES),
              smooth_w=jnp.asarray(w), smooth_norm=jnp.asarray(wsum))

    k = jnp.asarray(k)
    z = jnp.asarray(z, dtype=jnp.float64)
    P_lin = jnp.asarray(P_lin)
    kh = k / h
    h3 = h ** 3

    if P_cb is None:
        row, xs = (lambda zp: _row(kh, zp[1] * h3, None, zp[0], cp)), (z, P_lin)
    else:
        P_cb = jnp.asarray(P_cb)
        row, xs = (lambda zp: _row(kh, zp[1] * h3, zp[2] * h3, zp[0], cp)), (z, P_lin, P_cb)
    ratio = lax.map(row, xs, batch_size=8 if z_batch is None else z_batch)
    return P_lin * ratio
