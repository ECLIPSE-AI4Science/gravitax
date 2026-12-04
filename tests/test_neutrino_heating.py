"""Massive-neutrino non-instantaneous-decoupling heating factor.

The background neutrino block carries the (N_eff/3)^(3/4) heating, so omega_nu and its mnu-derivative include it:
g=(N_eff/3)^(1/4) heating in background.py (amnu -> amnu/g, grho_mnu -> ..*g^4, grhornomass -> N_eff - N_massive*g^4 so the
total relativistic density stays N_eff).

These tests check omega_nu against the heated value.
"""
import numpy as np
import pytest

from gravitax.background import compute_background

BASE = dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9,
            tau_reion=0.0544, N_eff=3.044, T_cmb=2.7255, Y_He=0.245, k_pivot=0.05,
            ell_max=2500, n_run=0.0)


def _omega_nu_h2(mnu):
    """Omega_nu * h^2 = grho_mnu * rhonu(a=1) / grhocrit_h2."""
    bg = compute_background({**BASE, 'mnu': mnu})
    grhocrit_h2 = float(bg['grhoc']) / BASE['omega_c_h2']
    rhonu_today = float(np.exp(bg['logrhonu_spline'].evaluate(0.0)))
    return float(bg['grho_mnu']) * rhonu_today / grhocrit_h2


def test_neutrino_heating_factor_present():
    """omega_nu carries the (N_eff/3)^(3/4) heating: omega_nu*h^2 ~ sum(mnu)/93.1
    (heated), NOT sum(mnu)/94.07 (unheated, instantaneous decoupling)."""
    onh2 = _omega_nu_h2(0.06)
    heated = 0.06 / 93.14           # physical (Mangano-convention) value
    unheated = 0.06 / 94.07         # unheated value
    assert abs(onh2 / heated - 1) < 5e-3, (
        f"omega_nu h2={onh2:.6e}; heated target {heated:.6e}; unheated value {unheated:.6e}")
    # explicitly check that the value is not the unheated one
    assert abs(onh2 / unheated - 1) > 5e-3, "omega_nu does not match the heated value"


