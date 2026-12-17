"""Nonlinear CMB lensing for the e2e route (opt-in E2E_PP_NONLIN).

Equations: Lewis & Challinor 2006 (Phys. Rep. 429, 1), Sect. "Non-linear evolution",
eq. Tnonlin: the potential transfer function is scaled by sqrt(P_nl / P_lin) at each (k, z); with the GR Poisson
equation P_Psi^nl / P_Psi^lin = P_m^nl / P_m^lin = R(k, z) (their Limber section).

This module contains no halo model. R(k, z) = P_nl / P_lin comes from an HMcode module given to it (load_model):
GRAVITAX's own HMcode-2020 implementation (with baryonic feedback, one parameter log10 T_AGN) or HMcode-2016.

Pieces, all pure JAX on fixed grids (differentiable; no data-dependent branch except clamps at table edges):

  P_lin table   P_lin(k_g, z_n) = 2 pi^2 / k^3 P_R(k) delta_cb(k, z_n)^2 on the HMcode k grid k_g from delta_cb at the
                P(k) route's nodes (kernel_spec.PK_PANELS) by the route's own rule (panel barycentric interpolation of
                delta / k^2, as kernel_spec.pk_from_sources); delta_cb at the table redshifts z_n by a cubic in ln a over
                the save times of the C_l problem (the nodes are solved at those saves).
  R table       ln R_eff(z_n, k_g), R_eff = 1 + (R - 1) T(z), T = 1 for z <= z_max - 1, 1 - s(x) on [z_max - 1, z_max]
                (s = 6x^5 - 15x^4 + 10x^3, x = z - z_max + 1), 0 above: applied to the table values at the fixed nodes.
  evaluation    cubic spline (not-a-knot) in z with fixed knots: its coefficients are a static linear map of the table
                values (z_spline_tensor), evaluated at the traced query z clipped to [0, z_max]; then a static cubic
                spline (not-a-knot) matrix in ln k (query clipped to the grid). A tensor-product bicubic spline, C^2.

The e2e route uses factors(): sqrt(R_eff) on the C_l k nodes at the saves (it multiplies the kernel's Weyl source once,
feeding the line-of-sight C_L^pp below L = 380 and the Limber part k <= k_sw), and R_eff on the high-k Weyl nodes at the
saves (it goes to weyl_highk.poisson_weyl(..., ratio_nl=R)).
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
import interpax

MODES = ("hmcode2020", "hmcode2016")
Z_MAX_DEFAULT = 10.0
DZ = 0.25
K_GRID_LO, K_GRID_HI, K_PER_DECADE = 2e-4, 100.0, 30     # 1/Mpc; covers [1e-3 h, 100 h] h/Mpc for 0.25 <= h <= 1
H_RANGE = (0.25, 1.0)
LOGT_DEFAULT = 7.8                                       # HMcode-2020 fiducial log10(T_AGN / K)
HM16_C_MIN, HM16_ETA_0 = 3.13, 0.603                    # documented HMcode-2016 defaults (Mead et al. 2016)


# ------------------------------------------------------------------------------------------------ switch and model
def nonlin_mode(environ=None):
    """E2E_PP_NONLIN: 'hmcode2020' or 'hmcode2016', else None (the linear path). Raises if set to a model while
    E2E_PP_WEYL is not 'pk' (the nonlinear Weyl source above k_sw needs the Poisson path of weyl_highk)."""
    env = os.environ if environ is None else environ
    m = env.get("E2E_PP_NONLIN")
    if m not in MODES:
        return None
    if env.get("E2E_PP_WEYL") != "pk":
        raise RuntimeError(f"E2E_PP_NONLIN={m} needs E2E_PP_WEYL=pk (no power-law tail may carry a nonlinear slope)")
    return m


def _load_file(path, name):
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == os.path.abspath(path):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_model(mode, environ=None, z_batch=None):
    """model(k, z, P_lin, prm) -> P_nl (Nz, Nk) [Mpc^3]. prm: dict of per-cosmology scalars h, omega_b_h2, omega_c_h2,
    n_s, T_cmb, logT_AGN (HMcode-2020 only), N_eff (HMcode-2016 only).

    HMcode-2020: hmcode2020_table(..., feedback=True) of the module gravitax/hmcode2020.py, or of
    the file E2E_HMCODE2020_FILE names (an override; loaded the same way, by file). log10 T_AGN is passed as
    params['hmcode_logT_AGN'] (traced). HMcode-2016: hmcode2016_table(..., c_min=3.13, eta_0=0.603) from
    E2E_HMCODE2016_FILE, else from the HMcode-2016 module the HMcode-2020 module loads."""
    env = os.environ if environ is None else environ
    f20 = env.get("E2E_HMCODE2020_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "hmcode2020.py")
    if mode == "hmcode2020":
        hm = _load_file(f20, "gravitax_ext_hmcode2020")

        def model(k, z, P_lin, prm):
            p = dict(h=prm["h"], omega_b_h2=prm["omega_b_h2"], omega_c_h2=prm["omega_c_h2"], n_s=prm["n_s"],
                     T_cmb=prm["T_cmb"], hmcode_logT_AGN=prm["logT_AGN"])
            return hm.hmcode2020_table(k, z, P_lin, p, feedback=True, z_batch=z_batch)
        model.source = os.path.abspath(f20)
        return model
    if mode == "hmcode2016":
        f16 = env.get("E2E_HMCODE2016_FILE")
        if f16:
            h16 = _load_file(f16, "hmcode2016")
        elif f20:
            h16 = _load_file(f20, "gravitax_ext_hmcode2020")._h16
        else:
            raise ImportError("E2E_PP_NONLIN=hmcode2016: set E2E_HMCODE2016_FILE (or E2E_HMCODE2020_FILE)")

        def model(k, z, P_lin, prm):
            p = dict(h=prm["h"], omega_b_h2=prm["omega_b_h2"], omega_c_h2=prm["omega_c_h2"], n_s=prm["n_s"],
                     T_cmb=prm["T_cmb"], N_eff=prm.get("N_eff", 3.044))
            return h16.hmcode2016_table(k, z, P_lin, p, c_min=HM16_C_MIN, eta_0=HM16_ETA_0)
        model.source = os.path.abspath(getattr(h16, "__file__", "?"))
        return model
    raise ValueError(mode)


# ------------------------------------------------------------------------------------------------ fixed grids
Z_GRIDS = ("uniform", "fine")
Z_FINE_TOP, DZ_FINE = 3.6, 0.05                          # the P(k) redshift grid (z 0-3.6, dz 0.05)


def table_z_nodes(z_max=Z_MAX_DEFAULT, dz=DZ, grid="uniform", dz_hi=None, z_join=Z_MAX_DEFAULT):
    """The R table's redshifts. 'uniform': 0 .. z_max in steps of dz (41 at the defaults). 'fine': 0 .. 3.6 in steps
    of 0.05, then the multiples of dz above 3.6 up to z_max (3.75 .. 10; 99 at the defaults).
    dz_hi (opt-in, None = off): above z_join (default 10) the nodes are z_join + dz_hi, .., z_max (the nodes up to
    z_join as without it), for a table that reaches past z = 10 (E2E_PP_NONLIN_DZHI)."""
    if not (grid in Z_GRIDS):
        raise AssertionError(grid)
    if dz_hi is not None and z_max > z_join:
        lo = table_z_nodes(z_join, dz, grid)
        m = int(round((z_max - z_join) / dz_hi))
        if not (m >= 1 and abs(z_join + m * dz_hi - z_max) < 1e-9):
            raise AssertionError((z_max, z_join, dz_hi))
        return np.concatenate([lo, z_join + dz_hi * np.arange(1, m + 1)])
    n = int(round(z_max / dz))
    if not (abs(n * dz - z_max) < 1e-12):
        raise AssertionError((z_max, dz))
    if grid == "uniform":
        return np.linspace(0.0, z_max, n + 1)
    if not (z_max >= Z_FINE_TOP + dz):
        raise AssertionError(z_max)
    lo = np.linspace(0.0, Z_FINE_TOP, int(round(Z_FINE_TOP / DZ_FINE)) + 1)
    j0 = int(np.floor(Z_FINE_TOP / dz + 1e-9)) + 1                 # first multiple of dz above 3.6 (3.75)
    return np.concatenate([lo, dz * np.arange(j0, n + 1)])


def hmcode_k_grid(k_lo=K_GRID_LO, k_hi=K_GRID_HI, per_decade=K_PER_DECADE):
    """The HMcode input grid [1/Mpc], geometric, at least per_decade points per decade."""
    n = 1 + int(math.ceil(per_decade * math.log10(k_hi / k_lo)))
    return np.geomspace(k_lo, k_hi, n)


def taper(z, z_max=Z_MAX_DEFAULT, width=1.0):
    """T(z): 1 for z <= z_max - w, 1 - (6x^5 - 15x^4 + 10x^3) with x = (z - (z_max - w)) / w on [z_max - w, z_max], 0 above
    (w = width)."""
    if width == 1.0:
        x = np.clip(np.asarray(z, dtype=np.float64) - (z_max - 1.0), 0.0, 1.0)
    else:
        if not (0.0 < width <= z_max):
            raise AssertionError(width)
        x = np.clip((np.asarray(z, dtype=np.float64) - (z_max - width)) / width, 0.0, 1.0)
    return 1.0 - x ** 3 * (10.0 - 15.0 * x + 6.0 * x ** 2)


def lnk_spline_matrix(k_grid, k_query):
    """(n_q, n_g) static matrix of the cubic spline (not-a-knot) in ln k from k_grid to k_query (query clipped to the grid)."""
    from scipy.interpolate import CubicSpline
    lg = np.log(np.asarray(k_grid, dtype=np.float64))
    lq = np.clip(np.log(np.asarray(k_query, dtype=np.float64)), lg[0], lg[-1])
    return np.asarray(CubicSpline(lg, np.eye(lg.size), axis=0, bc_type="not-a-knot")(lq))


def z_spline_tensor(z_nodes):
    """(4, n - 1, n) static tensor C: the cubic spline (not-a-knot) through values y (n,) at z_nodes has, on interval i,
    the polynomial sum_p (C[p, i] @ y) (z - z_i)^(3 - p) (scipy's CubicSpline coefficient order)."""
    from scipy.interpolate import CubicSpline
    z = np.asarray(z_nodes, dtype=np.float64)
    return np.asarray(CubicSpline(z, np.eye(z.size), axis=0, bc_type="not-a-knot").c)


def plin_operator(k_nodes, spec, k_grid):
    """(n_g, n_nodes) static matrix: the P(k) route's panel barycentric interpolation (applied to delta / k^2) from the
    P(k) nodes (k_nodes = assembly._cheb_panel_nodes(spec)) to k_grid."""
    from gravitax.assembly import _panel_barycentric_interp1d, _cheb_panel_nodes
    kn = np.asarray(k_nodes, dtype=np.float64)
    if not (np.allclose(kn, _cheb_panel_nodes(spec), rtol=1e-13, atol=0)):
        raise AssertionError("k_nodes are not the nodes of spec")
    kg = np.asarray(k_grid, dtype=np.float64)
    if not (kg[0] >= kn[0] * (1 - 1e-12) and kg[-1] <= kn[-1] * (1 + 1e-12)):
        raise AssertionError("the HMcode grid leaves the node range")
    M = _panel_barycentric_interp1d(jnp.log(jnp.asarray(kg)), jnp.log(jnp.asarray(kn)), jnp.eye(kn.size), spec=spec)
    return np.asarray(M)


# ------------------------------------------------------------------------------------------------ traced pieces
def delta_at_z(delta_saves, a_save, z_nodes):
    """delta (n_nodes, n_z) at the table redshifts from delta_saves (n_nodes, n_save) at scale factors a_save (n_save,,
    ascending): local cubic in ln a; the end polynomial is used if z = 0 lies past the last save."""
    lna = jnp.log(jnp.maximum(a_save, 1e-300))
    lq = jnp.asarray(-np.log1p(np.asarray(z_nodes, dtype=np.float64)))
    return interpax.interp1d(lq, lna, delta_saves.T, method="cubic", extrap=True).T


def plin_table(delta_z, k_nodes, M_pk, k_grid, A_s, n_s, k_pivot=0.05, n_run=0.0):
    """P_lin (n_z, n_g) [Mpc^3] on k_grid from delta (n_nodes, n_z) at the P(k) nodes (kernel_spec.pk_from_sources's
    rule: interpolate delta / k^2, then P = 2 pi^2 / k^3 A_s (k / k_p)^(n_s - 1 + n_run ln(k/k_p) / 2) delta^2)."""
    kn = jnp.asarray(k_nodes); kg = jnp.asarray(k_grid)
    d = (jnp.asarray(M_pk) @ (delta_z / kn[:, None] ** 2)) * kg[:, None] ** 2
    k_ratio = kg / k_pivot
    ln_kr = jnp.log(k_ratio)
    Pr = 2.0 * jnp.pi ** 2 / kg ** 3 * A_s * jnp.exp(((n_s - 1.0) + 0.5 * n_run * ln_kr) * ln_kr)
    return (Pr[:, None] * d ** 2).T


def ln_r_eff(P_nl, P_lin, z_nodes, z_max=Z_MAX_DEFAULT, taper_width=1.0):
    """ln R_eff (n_z, n_g) from the model's P_nl and the input P_lin, tapered (taper) on the fixed z nodes."""
    T = jnp.asarray(taper(z_nodes, z_max, taper_width))[:, None]
    return jnp.log(1.0 + (P_nl / P_lin - 1.0) * T)


def ln_r_at(lnR, z_nodes, z_query, M_k, z_max=Z_MAX_DEFAULT, C_z=None):
    """ln R_eff (n_qk, n_qz) at the static k queries of M_k (n_qk, n_g) and the traced redshifts z_query (n_qz,).
    C_z: z_spline_tensor(z_nodes) (computed here when None; z_nodes must be concrete)."""
    return jnp.asarray(M_k) @ ln_r_z(lnR, z_nodes, z_query, z_max, C_z).T


def ln_r_z(lnR, z_nodes, z_query, z_max=Z_MAX_DEFAULT, C_z=None):
    """ln R_eff (n_qz, n_g) on the table's k grid at the traced redshifts z_query (clipped to [0, z_max])."""
    zn = np.asarray(z_nodes, dtype=np.float64)
    C = jnp.asarray(z_spline_tensor(zn) if C_z is None else C_z)
    coef = jnp.einsum("pij,jk->pik", C, lnR)                                   # (4, n_z - 1, n_g)
    zq = jnp.clip(z_query, 0.0, z_max)
    i = jnp.clip(jnp.searchsorted(jnp.asarray(zn), zq, side="right") - 1, 0, zn.size - 2)
    dx = (zq - jnp.asarray(zn)[i])[:, None]
    c = coef[:, i, :]                                                          # (4, n_qz, n_g)
    return ((c[0] * dx + c[1]) * dx + c[2]) * dx + c[3]


class NonlinearLensing:
    """Static operators + the traced steps of the e2e opt-in. Build OUTSIDE any jit trace (numpy matrices).

    k_pk_nodes / pk_spec: the P(k) route's nodes and panels whose delta_cb the Weyl launch saves at the C_l saves;
    k_cl: the C_l kernel's k nodes; k_weyl: the high-k Weyl nodes; model: load_model(mode) or any callable
    model(k, z, P_lin, prm) -> P_nl."""

    def __init__(self, model, k_pk_nodes, pk_spec, k_cl, k_weyl, z_max=Z_MAX_DEFAULT, dz=DZ, k_grid=None, z_grid="uniform",
                 taper_width=1.0, dz_hi=None):
        self.model = model
        self.z_max = float(z_max)
        self.taper_width = float(taper_width)
        self.z = table_z_nodes(self.z_max, dz, z_grid, dz_hi=dz_hi)
        self.k_grid = hmcode_k_grid() if k_grid is None else np.asarray(k_grid, dtype=np.float64)
        self.k_pk = np.asarray(k_pk_nodes, dtype=np.float64)
        self.M_pk = jnp.asarray(plin_operator(self.k_pk, pk_spec, self.k_grid))
        self.M_cl = jnp.asarray(lnk_spline_matrix(self.k_grid, k_cl))
        self.M_w = jnp.asarray(lnk_spline_matrix(self.k_grid, k_weyl))
        self.C_z = jnp.asarray(z_spline_tensor(self.z))

    def table(self, delta_saves, a_save, prm):
        """(ln R_eff (n_z, n_g), P_lin (n_z, n_g)). delta_saves (n_pk, n_save): delta_cb at the P(k) nodes and the saves;
        a_save (n_save,); prm: per-cosmology scalars (A_s, n_s and the model's keys)."""
        dz_ = delta_at_z(delta_saves, a_save, self.z)
        P_lin = plin_table(dz_, self.k_pk, self.M_pk, self.k_grid, prm["A_s"], prm["n_s"])
        P_nl = self.model(self.k_grid, self.z, P_lin, prm)
        return ln_r_eff(P_nl, P_lin, self.z, self.z_max, self.taper_width), P_lin

    def factors(self, lnR, a_save):
        """(sqrt R_eff on the C_l nodes (n_cl, n_save), R_eff on the high-k Weyl nodes (n_w, n_save)) at the saves."""
        zq = 1.0 / jnp.maximum(a_save, 1e-300) - 1.0
        A = ln_r_z(lnR, self.z, zq, self.z_max, self.C_z).T                     # (n_g, n_save)
        return jnp.exp(0.5 * (self.M_cl @ A)), jnp.exp(self.M_w @ A)
