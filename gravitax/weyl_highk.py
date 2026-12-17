"""High-k Weyl potential for the Limber C_L^phiphi. The GPU setting accurate_cmb uses it; the other settings take the Weyl
source from the C_l sources.

Two pieces, both pure JAX (differentiable):

poisson_weyl(delta, k, a, grho_m0, sigma=None, ratio_nl=None)
    Phi + Psi per unit primordial curvature from the matter density contrast through the sub-horizon Poisson equation
    with the modified-gravity Sigma (gravitax/modified_gravity.py convention, Zucca et al. 2019 eq. 2.10, anisotropic
    stress neglected):
        k^2 (Phi + Psi) = -Sigma(k, a) 8 pi G a^2 rho_m Delta_m = -Sigma(k, a) grho_m0 Delta_m / a,
    grho_m0 = grhoc + grhob (= 3 H0^2 Omega_m in Mpc^-2, the standard grho convention, the kernel rows p[3] + p[4]).
    Delta_m = delta_cb of the P(k) problem (synchronous gauge, CDM frame: equal to the comoving-gauge density of CDM, and of
    the baryons up to a velocity term of order (a H / k)^2; massless neutrinos and photons are not in rho_m).
    ratio_nl (optional) = P_nl / P_lin on the same points; its square root multiplies Phi + Psi (the interface for the
    nonlinear lensing).

cl_pp_limber_split(...)
    The Limber C_L^phiphi of assembly._compute_cl_pp_limber_jax (same chi grid, kernel, measure, primordial power, masks
    and return convention 'raw': C_L^phiphi = 4 pi raw, D_L^pp = 2 [L (L + 1)]^2 raw) with the Weyl source taken from
    two tables split at k_sw:
        k <= k_sw          the line-of-sight kernel's Weyl source on its k nodes (cubic in ln k; no tail),
        k_sw < k <= k_max  Phi + Psi from poisson_weyl at the P(k) nodes, on a dense ln-k grid by panel barycentric
                           interpolation (the P(k) problem's interpolant of delta / k^2; hi_table_operator), then cubic
                           in ln k at the Limber points.
    Nothing above k_max. Flat geometry.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import interpax

from gravitax.primordial import primordial_pk

N_HI_GRID = 256          # dense ln-k grid of the high-k table (k_sw .. k_max)


def poisson_weyl(delta, k, a, grho_m0, sigma=None, ratio_nl=None):
    """Phi + Psi (n_k, n_t) from delta (n_k, n_t) at wavenumbers k (n_k,) [1/Mpc] and scale factors a (n_t,).
    sigma, ratio_nl: None or arrays broadcastable to (n_k, n_t)."""
    out = -grho_m0 * delta / (a[None, :] * k[:, None] ** 2)
    if sigma is not None:
        out = out * sigma
    if ratio_nl is not None:
        out = out * jnp.sqrt(ratio_nl)
    return out


def hi_grid(k_sw, k_max, n=N_HI_GRID):
    """The dense ln-k grid of the high-k table: n points, geometric, k_sw to k_max (numpy, static)."""
    lo, hi, num = float(k_sw), float(k_max), int(n)
    return np.geomspace(lo, hi, num)


def hi_interp_matrix(k_nodes, spec, k_grid):
    """(n_grid, n_nodes) numpy matrix of the panel barycentric interpolation from the P(k) nodes (k_nodes =
    assembly._cheb_panel_nodes(spec)) to k_grid; applied to delta / k^2 (linear, static)."""
    from gravitax.assembly import _panel_barycentric_interp1d, _cheb_panel_nodes
    kn = np.asarray(k_nodes, dtype=np.float64)
    if not (np.allclose(kn, _cheb_panel_nodes(spec), rtol=1e-13, atol=0)):
        raise AssertionError("k_nodes are not the nodes of spec")
    kg = np.asarray(k_grid, dtype=np.float64)
    if not (kg[0] >= kn[0] * (1 - 1e-12) and kg[-1] <= kn[-1] * (1 + 1e-12)):
        raise AssertionError("the grid leaves the node range")
    M = _panel_barycentric_interp1d(jnp.log(jnp.asarray(kg)), jnp.log(jnp.asarray(kn)), jnp.eye(kn.size), spec=spec)
    return np.asarray(M)


def hi_table_operator(k_nodes, spec, k_sw, k_max, n=N_HI_GRID):
    """(k_grid (n,), M (n, n_nodes)), numpy, built OUTSIDE any jit trace: the high-k table is M @ (Phi + Psi at the P(k)
    nodes). Phi + Psi = -Sigma grho_m0 delta / (a k^2) is delta / k^2 times a k-independent factor (for Sigma = 1), so
    interpolating it is the P(k) problem's delta / k^2 rule exactly; a k-dependent Sigma or P_nl / P_lin ratio is applied
    at the nodes (smooth in k on these panels)."""
    kg = hi_grid(k_sw, k_max, n)
    return kg, hi_interp_matrix(k_nodes, spec, kg)


def weyl_hi_table(weyl_nodes, k_nodes, spec, k_sw, k_max, n=N_HI_GRID):
    """Eager convenience: (k_grid, Phi + Psi on (k_grid, saves) (n, n_t)) from Phi + Psi at the P(k) nodes."""
    kg, M = hi_table_operator(k_nodes, spec, k_sw, k_max, n)
    return kg, jnp.asarray(M) @ weyl_nodes


def cl_pp_limber_split(sources_weyl, k_arr, tau_out, tau0, tau_star, ells, A_s, n_s, k_pivot,
                       k_hi_grid, weyl_hi, k_sw, n_run=0.0, l_batch=None):
    """raw C_L^phiphi (n_L,) [C_L = 4 pi raw], Limber at every L in ells.

    sources_weyl (n_k, n_t): the kernel's Phi + Psi on k_arr (n_k,) and the saves tau_out (n_t,, ascending);
    k_hi_grid (n_g,), weyl_hi (n_g, n_t): the high-k table on the same saves (weyl_hi_table); k_sw: the switch
    (static float, k_hi_grid[0] == k_sw). k_max = k_hi_grid[-1]. l_batch: None = vmap over ells
    (as `_compute_cl_pp_limber_jax`); an int = lax.map in batches of that many multipoles."""
    from gravitax.assembly import _limber_cut_panel, _weyl_at_last_k
    chi_ls = tau0 - tau_star
    chi_arr = tau0 - tau_out
    k_sw = float(k_sw)
    kg = jnp.asarray(k_hi_grid)
    lnk_lo, lnk_hi = jnp.log(k_arr), jnp.log(kg)
    chi_valid = (chi_arr > 1.0) & (chi_arr < (chi_ls - 0.5))
    W = jnp.where(chi_arr > 1e-10, (chi_ls - chi_arr) / (chi_ls * chi_arr), 0.0)
    k_lo_top = jnp.minimum(k_arr[-1], k_sw)

    def _one(L):
        L_half = L + 0.5
        k_q = L_half / jnp.maximum(chi_arr, 1e-10)
        lnk_q = jnp.log(jnp.where(k_q > 1e-30, k_q, 1e-30))
        m_lo = chi_valid & (k_q >= k_arr[0]) & (k_q <= k_lo_top)
        m_hi = chi_valid & (k_q > k_sw) & (k_q <= kg[-1])
        w_lo = interpax.interp2d(lnk_q, tau_out, lnk_lo, tau_out, sources_weyl, method='cubic', extrap=False)
        w_hi = interpax.interp2d(lnk_q, tau_out, lnk_hi, tau_out, weyl_hi, method='cubic', extrap=False)
        # zero outside each table's range before any product (as `_compute_cl_pp_limber_jax`)
        weyl = jnp.where(m_lo, w_lo, 0.0) + jnp.where(m_hi, w_hi, 0.0)
        mask = m_lo | m_hi
        P_R = primordial_pk(A_s, n_s, k_pivot, n_run, jnp.where(k_q > 1e-30, k_q, 1.0))
        integrand = jnp.where(mask, chi_arr * P_R * (weyl * W) ** 2, 0.0)
        chi_up, integ_up = chi_arr[::-1], integrand[::-1]
        # lower limit at the exact cut k_max, as _compute_cl_pp_limber_jax (continuous in tau0)
        tau_cut = jnp.clip(tau0 - L_half / kg[-1], tau_out[0], tau_out[-1])
        weyl_cut = _weyl_at_last_k(tau_cut, tau_out, weyl_hi[-1])     # interp2d at (lnk_hi[-1], tau_cut), to round-off
        total = jnp.trapezoid(integ_up, chi_up) + _limber_cut_panel(
            chi_up, integ_up, mask[::-1], L_half / kg[-1], weyl_cut, chi_ls, primordial_pk(A_s, n_s, k_pivot, n_run, kg[-1]))
        return jnp.pi / (2.0 * L_half ** 3) * total

    if l_batch is None:
        return jax.vmap(_one)(ells)
    return jax.lax.map(_one, ells, batch_size=int(l_batch))
