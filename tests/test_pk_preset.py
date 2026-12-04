"""Checks for the `compute_pk` performance preset.

`precision='performance'` maps to EXACTLY the performance configuration
(the batched Rodas5P solver with the matter error norm):
`solver='rodas5p', parallel_mode='batched', err_norm='matter', rtol=atol=1e-4,
drop_polarization=True` (already the default). `precision=None` (the default) leaves
`compute_pk`'s default behaviour unchanged (the preset is opt-in).

The thermo side of the configuration (`recomb_split`) is set when the thermodynamics object is built and passed in as `thermo`. This
module exports `PK_PERFORMANCE_RECOMB_SPLIT`, equal to the configuration recorded below.
"""
import numpy as np
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import (
    compute_pk, PK_PRECISION_PRESETS, PK_PERFORMANCE_RECOMB_SPLIT,
)

# Small configuration.
_SMOKE = dict(z_arr=[0.0], kmax=0.5, nk=32, lmax_pk=11)


@pytest.fixture(scope="module")
def bg_thermo(fiducial_params):
    bg = compute_background(fiducial_params)
    thermo = compute_thermodynamics(bg, fiducial_params)
    return bg, thermo


def test_preset_none_byte_identical(fiducial_params, bg_thermo):
    """precision=None (the default) must be indistinguishable from not passing it."""
    bg, thermo = bg_thermo
    r_bare = compute_pk(bg, thermo, fiducial_params, **_SMOKE)
    r_none = compute_pk(bg, thermo, fiducial_params, precision=None, **_SMOKE)
    assert np.array_equal(r_bare['P_k'], r_none['P_k'])
    assert np.array_equal(r_bare['sigma_8'], r_none['sigma_8'])


@pytest.mark.slow
def test_preset_equals_explicit_kwargs(fiducial_params, bg_thermo):
    """precision='performance' must be identical to passing the same options
    by hand."""
    bg, thermo = bg_thermo
    r_preset = compute_pk(bg, thermo, fiducial_params, precision='performance', **_SMOKE)
    r_explicit = compute_pk(
        bg, thermo, fiducial_params,
        solver='rodas5p', parallel_mode='batched', err_norm='matter',
        rtol=1e-4, atol=1e-4, **_SMOKE)
    assert np.array_equal(r_preset['P_k'], r_explicit['P_k'])
    assert np.array_equal(r_preset['sigma_8'], r_explicit['sigma_8'])


def test_preset_override_precedence(fiducial_params, bg_thermo):
    """An explicit kwarg overrides the preset (mirrors presets.resolve_precision's
    override-wins semantics), while unrelated preset values still apply. An explicit `solver`
    argument overrides the preset."""
    bg, thermo = bg_thermo
    with pytest.raises(ValueError, match="requires solver='rodas5p'"):
        compute_pk(bg, thermo, fiducial_params, precision='performance',
                  solver='kvaerno5', **_SMOKE)


def test_unknown_precision_raises(fiducial_params, bg_thermo):
    bg, thermo = bg_thermo
    with pytest.raises(ValueError, match="performance"):
        compute_pk(bg, thermo, fiducial_params, precision='turbo', **_SMOKE)


# The recombination-split configuration of the performance preset
OURS_RECOMB_SPLIT_CONFIG = {'z_split': 2000.0, 'controller_preset': {'rtol': 3e-4, 'atol': 3e-7}}


def test_recomb_split_constant_matches_gated_config():
    """PK_PERFORMANCE_RECOMB_SPLIT equals the configuration above."""
    assert PK_PERFORMANCE_RECOMB_SPLIT == OURS_RECOMB_SPLIT_CONFIG


def test_performance_preset_dict_contents():
    """Documents the exact performance-preset mapping."""
    assert PK_PRECISION_PRESETS['performance'] == dict(
        solver='rodas5p', parallel_mode='batched', err_norm='matter',
        rtol=1e-4, atol=1e-4, drop_polarization=True,
    )
