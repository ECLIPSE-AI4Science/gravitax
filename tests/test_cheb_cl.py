"""Chebyshev C_ell k-grid test.

This module checks that the Chebyshev option (``k_interp='cheb'``, ``N_k_ode=160``) gives finite
derivatives with respect to all six cosmological parameters.

"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics, solve_recombination_history
from gravitax.assembly import compute_cls, _cheb_k_nodes
from gravitax.grids import place_k_nodes, place_tau_nodes

_FID = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9,
            tau_reion=0.0544, N_eff=3.044, T_cmb=2.7255, Y_He=0.245, k_pivot=0.05, ell_max=2500)
# A small LOS grid is used.
_NKF, _NTAU = 2000, 800


def test_cheb_cl_jacfwd_finite():
    """Derivatives through the cheb path are finite on all six parameters.

    Frozen grids (cheb nodes + frozen k_fine/tau_out/recomb), the standard recipe
    (solver='kvaerno5').
    """
    names = ['omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion']
    theta0 = jnp.array([_FID[n] for n in names])

    bg0 = compute_background(_FID)
    recomb = solve_recombination_history(bg0, _FID)
    thermo0 = compute_thermodynamics(bg0, _FID)
    z_re = float(thermo0['z_reion'])
    k_nodes = _cheb_k_nodes(160)                                    # cosmology-independent cheb nodes
    k_fine = place_k_nodes(
            purpose="envelope",
            n_nodes=_NKF,
            bg=bg0,
            thermo=thermo0,
            params=_FID,
            k_range=(k_nodes[0], k_nodes[-1]))
    tau_out = place_tau_nodes(
            n_nodes=_NTAU,
            k_top=k_nodes[-1],
            bg=bg0,
            thermo=thermo0,
            tau_range=(1.0, bg0['tau0'] - 1))
    bessel_xmax = float(k_fine[-1]) * (float(bg0['tau0']) - float(tau_out[0])) + 2.0

    def loss(theta):
        p = dict(_FID)
        for n, v in zip(names, theta):
            p[n] = v
        bkg = compute_background(p)
        thermo_hist = compute_thermodynamics(bkg, p, recomb_data=recomb, z_re_fixed=z_re)
        r = compute_cls(bkg, thermo_hist, p, k_arr=k_nodes, k_fine=k_fine, tau_out=tau_out,
                        bessel_xmax=bessel_xmax, solver='kvaerno5', k_interp='cheb')
        return jnp.sum(r['Dl_TT']) + jnp.sum(r['Dl_EE']) + jnp.sum(r['Dl_TE'])

    g = np.asarray(jax.jacfwd(loss)(theta0))
    assert np.all(np.isfinite(g)), f'cheb path derivatives: {g}'
    assert np.all(g != 0.0), f'cheb path derivatives with a zero entry: {g}'
