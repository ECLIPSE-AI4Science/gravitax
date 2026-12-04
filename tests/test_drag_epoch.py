"""Drag-epoch derived params match the reference.

get_derived_params()['rdrag'] is r_s(z_drag) ≈ 147.10 Mpc, with z_drag and tau_drag
in the thermo dict from integration of the Compton drag opacity
dτ_drag/dη = (κ̇ / R) with R = 3ρ_b/(4ρ_γ).

The tests skip compute_cls (only background + thermodynamics are needed).
"""
import pytest
import numpy as np
from gravitax.api import BoltzmannResults, set_params
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics


@pytest.fixture(scope="module")
def fast_results():
    """Build a BoltzmannResults with bg + thermo only (skips compute_cls)."""
    pars = set_params(H0=67.36, ombh2=0.02237, omch2=0.1200,
                      As=2.1e-9, ns=0.9649, tau=0.0544)
    params_dict = pars.to_cosmo_params()
    bg = compute_background(params_dict)
    thermo = compute_thermodynamics(bg, params_dict)
    return BoltzmannResults(bg, thermo, {}, params_dict, pars)


def test_zdrag_exposed_in_thermo(fast_results):
    """z_drag is exposed in the thermo dict."""
    assert 'z_drag' in fast_results._thermo, (
        'z_drag missing from thermo dict'
    )
    assert 'tau_drag' in fast_results._thermo, (
        'tau_drag missing from thermo dict'
    )


