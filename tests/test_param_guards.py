"""Tests of the parameter checks (omk, neutrino_hierarchy), through `api.get_results` and `compute_cls`."""
import pytest

from gravitax import compute_cls
from gravitax.api import get_results, set_params
from gravitax.background import compute_background
from gravitax.params import CosmologicalParams
from gravitax.thermodynamics import compute_thermodynamics


def test_omk_nonzero_supported_via_api():
    from gravitax.params import _check_supported_params
    pars = set_params(omk=0.05)
    _check_supported_params({"omk": 0.05, "neutrino_hierarchy": "degenerate"}, pars)


def test_neutrino_hierarchy_nondegenerate_raises_via_api():
    pars = set_params(neutrino_hierarchy="normal")
    with pytest.raises(NotImplementedError, match="not available in this release"):
        get_results(pars)


def test_neutrino_hierarchy_nondegenerate_raises_via_compute_cls():
    # Direct compute_cls path: neutrino_hierarchy IS carried in CosmologicalParams.to_dict().
    p = CosmologicalParams(neutrino_hierarchy="inverted").to_dict()
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p)
    with pytest.raises(NotImplementedError, match="not available in this release"):
        compute_cls(bg, th, p)


def test_degenerate_and_flat_do_not_raise():
    pars = set_params(omk=0.0, neutrino_hierarchy="degenerate")
    from gravitax.params import _check_supported_params
    _check_supported_params(pars.to_cosmo_params(), pars=pars)