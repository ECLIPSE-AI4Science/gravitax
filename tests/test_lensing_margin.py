"""get_results with lensing: the unlensed spectra reach lmax + 1000 inside, so the lensed spectra up to lmax do not miss the
power that lensing moves from above lmax. Units: the cosmic-variance error per multipole, sigma_l (TT, EE: sqrt(2 / (2l + 1)) C_l;
TE: sqrt((C_TT C_EE + C_TE^2) / (2l + 1)))."""
import numpy as np
import pytest

import gravitax
from gravitax.api import LENS_MARGIN
from gravitax.assembly import compute_cls
from gravitax.background import compute_background
from gravitax.lensing import compute_lensed_cls
from gravitax.thermodynamics import compute_thermodynamics


def _lensed(lmax):
    r = gravitax.get_results(gravitax.set_params(lmax=lmax, lens_potential_accuracy=1)).get_cmb_power_spectra()
    assert r["total"].shape == (lmax + 1, 4) and r["unlensed_scalar"].shape == (lmax + 1, 4)
    return r["total"]


def _worst_sigma(a, b, lmax):
    """max over 2 <= l <= lmax of |a - b| / sigma_l(b) for TT, EE, TE (columns 0, 1, 3)."""
    l = np.arange(2, lmax + 1)
    tt, ee, te = b[2:lmax + 1, 0], b[2:lmax + 1, 1], b[2:lmax + 1, 3]
    s = {0: np.sqrt(2.0 / (2 * l + 1)) * tt, 1: np.sqrt(2.0 / (2 * l + 1)) * ee, 3: np.sqrt((tt * ee + te ** 2) / (2 * l + 1))}
    return {c: float(np.max(np.abs(a[2:lmax + 1, c] - b[2:lmax + 1, c]) / s[c])) for c in (0, 1, 3)}


def test_margin_is_1000():
    assert LENS_MARGIN == 1000


@pytest.mark.slow
def test_lensed_1500_agrees_with_the_2500_run():
    worst = _worst_sigma(_lensed(1500), _lensed(2500), 1500)
    assert max(worst.values()) < 0.1, worst


@pytest.mark.slow
def test_lensed_default_lmax_agrees_with_a_larger_margin():
    """The default lmax 2500 against unlensed spectra to lmax + 1500, lensed and cut at 2500."""
    lmax = 2500
    got = _lensed(lmax)
    p = gravitax.set_params(lmax=lmax + 1500).to_cosmo_params()
    bg = compute_background(p)
    c = compute_cls(bg, compute_thermodynamics(bg, p), p)
    o = compute_lensed_cls(c["ells"], c["Dl_TT"], c["Dl_EE"], c["Dl_TE"], c["Dl_pp"])
    ells = np.asarray(c["ells"])
    ref = np.zeros((lmax + 1, 4))
    keep = ells <= lmax
    for col, key in ((0, "Dl_TT_lensed"), (1, "Dl_EE_lensed"), (3, "Dl_TE_lensed")):
        ref[ells[keep], col] = np.asarray(o[key])[keep]
    worst = _worst_sigma(got, ref, lmax)
    assert max(worst.values()) < 0.1, worst
