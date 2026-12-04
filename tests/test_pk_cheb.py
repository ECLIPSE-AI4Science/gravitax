"""Chebyshev ODE k-grid for compute_pk (opt-in).

k_interp='cheb' solves the transfer on n_k_ode Chebyshev-in-lnk nodes and
barycentric-interpolates up to the output k-grid -- fewer ODE solves at
matched accuracy (as for C_l). Default k_interp='cubic'
solves directly on the output grid (unchanged).

Reduced resolution.
"""
import numpy as np
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import compute_pk
from gravitax.params import default_params

# Small shared cosmology + reduced grid -> fast.
_KW = dict(kmax=0.5, lmax_pk=12, z_arr=np.array([0.0]))


def _bg_thermo():
    P = dict(default_params)
    bg = compute_background(P)
    thermo = compute_thermodynamics(bg, P)
    return bg, thermo, P


def _relmax(a, b):
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1e-30)))


def test_cheb_pk_matches_dense_reduced():
    """cheb on 96 nodes + barycentric interp reproduces a dense solve.

    The transfer (delta/k^2) is what is interpolated.
    """
    bg, thermo, P = _bg_thermo()
    dense = compute_pk(bg, thermo, P, nk=160, k_interp='cubic', **_KW)
    cheb = compute_pk(bg, thermo, P, nk=160, k_interp='cheb', n_k_ode=96, **_KW)
    rel = _relmax(cheb['P_k'], dense['P_k'])
    assert rel < 0.005, f"cheb@96 vs dense@160 P(k) rel diff {rel:.2e} exceeds 0.5%"


def test_cheb_node_count_engages():
    """n_k_ode actually drives the solve: 12 nodes differ from 48 (not a no-op)."""
    bg, thermo, P = _bg_thermo()
    coarse = compute_pk(bg, thermo, P, nk=96, k_interp='cheb', n_k_ode=12, **_KW)
    fine = compute_pk(bg, thermo, P, nk=96, k_interp='cheb', n_k_ode=48, **_KW)
    assert _relmax(coarse['P_k'], fine['P_k']) > 1e-3, \
        "n_k_ode has no effect"


def test_cubic_default_unchanged():
    """Default path gives identical output."""
    bg, thermo, P = _bg_thermo()
    a = compute_pk(bg, thermo, P, nk=64, **_KW)
    b = compute_pk(bg, thermo, P, nk=64, k_interp='cubic', **_KW)
    assert np.array_equal(a['P_k'], b['P_k']), \
        "passing k_interp='cubic' explicitly changed the default output"
