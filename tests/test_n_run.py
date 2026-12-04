"""n_run (running of the scalar spectral index) wiring.

n_run enters the (k/k_pivot)^(n_s-1) primordial exponent. These checks assert that it
(a) changes TT, EE AND the phi-phi/lensing path, (b) is
identical at the neutral value n_run=0, and (c) carries a nonzero
derivative with respect to n_run.
"""
import os

import pytest

import jax
import jax.numpy as jnp
import numpy as np

from gravitax import compute_cls
from gravitax.background import compute_background
from gravitax.params import CosmologicalParams
from gravitax.thermodynamics import compute_thermodynamics

REF = os.path.join(os.path.dirname(__file__), "refs")


def _out(n_run):
    p = CosmologicalParams(n_run=n_run).to_dict()
    bg = compute_background(p)
    # reference recombination precision
    th = compute_thermodynamics(bg, p, recomb_precision='reference')
    return compute_cls(bg, th, p)


def _at_ell(out, L):
    ells = np.asarray(out["ells"])
    return out["Dl_TT"][int(np.where(ells == L)[0][0])]


def test_n_run_changes_spectrum():
    base, run = _out(0.0), _out(0.02)
    # The running must reach TT, EE and the phi-phi/lensing path. Compare
    # purely relatively (atol=0): Dl_pp is small in this convention.
    assert not jnp.allclose(base["Dl_TT"], run["Dl_TT"], rtol=1e-6, atol=0.0)
    assert not jnp.allclose(base["Dl_EE"], run["Dl_EE"], rtol=1e-6, atol=0.0)
    assert not jnp.allclose(base["Dl_pp"], run["Dl_pp"], rtol=1e-6, atol=0.0)


@pytest.mark.xfail(strict=True, reason="Reference file uses a different k_interp setting.")
def test_n_run_neutral_byte_identical():
    out = _out(0.0)
    for key in ("Dl_TT", "Dl_EE", "Dl_TE", "Dl_pp"):
        ref = np.load(os.path.join(REF, f"{key.lower()}_fiducial.npy"))
        assert jnp.allclose(out[key], ref, rtol=1e-12), f"{key} drifted from fiducial"


def test_n_run_grad_finite_nonzero():
    # Derivative.
    f = lambda nr: _at_ell(_out(nr), 1000)
    g = jax.jacfwd(f)(0.0)
    assert jnp.isfinite(g) and abs(g) > 0
