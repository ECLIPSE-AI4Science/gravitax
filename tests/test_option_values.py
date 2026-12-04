"""Tests validation of option values."""
import pytest

from gravitax.params import default_params


@pytest.mark.parametrize("value", ["recfast_cosmorec", "hyrec", "RECFAST", ""])
def test_unknown_recombination_raises(value):
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    p = dict(default_params, recombination=value)
    with pytest.raises(ValueError, match="recfast_he_fit"):
        compute_thermodynamics(compute_background(p), p)


@pytest.mark.parametrize("value", ["class", "fluid", "", None])
def test_unknown_fluid_kind_raises(value):
    from gravitax.solvers import resolve_mnu_options
    with pytest.raises(ValueError, match="ncdmfa"):
        resolve_mnu_options(dict(fluid=value))


@pytest.mark.parametrize("value", [True, "peacock", "mead2020", "HMcode2020"])
def test_unknown_nonlinear_model_raises_before_the_solve(value):
    from gravitax.power_spectrum import compute_pk
    with pytest.raises(ValueError, match="hmcode2020"):
        compute_pk(None, None, dict(default_params), nonlinear=value)


def test_hmcode2016_with_massive_neutrinos_raises():
    from gravitax.power_spectrum import compute_pk
    with pytest.raises(ValueError, match="not available"):
        compute_pk(None, None, dict(default_params, mnu=0.06), nonlinear="hmcode2016")


def test_hmcode2020_needs_the_wide_k_range():
    from gravitax.power_spectrum import compute_pk
    with pytest.raises(ValueError, match="kmax"):
        compute_pk(None, None, dict(default_params), kmax=10.0, nonlinear="hmcode2020")
