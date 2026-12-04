"""Parity test for the channel_mask plumbing.

compute_cls(channel_mask=jnp.array([True,True,True,True])) must reproduce
the default (no channel_mask kwarg) bit-identically. Confirms the kwarg
threading is identity at default.
"""
from __future__ import annotations

import numpy as np
import pytest
import jax.numpy as jnp

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.presets import resolve_precision
from gravitax.source_cache import default_cache_dir

# This parity test uses precision='reference'.
_REF = resolve_precision('reference')


@pytest.fixture(scope="module")
def cls_default(fiducial_params):
    bg = compute_background(fiducial_params)
    # recomb_precision='reference' selects the adaptive thermo.
    thermo = compute_thermodynamics(bg, fiducial_params, recomb_precision='reference')
    return compute_cls(bg, thermo, fiducial_params,
                      source_cache_dir=default_cache_dir(), **_REF)


def test_explicit_default_mask_matches_default(cls_default, fiducial_params):
    """compute_cls(channel_mask=[T,T,T,T]) must match compute_cls(no kwarg)
    bit-identically. Confirms threading correctness at default."""
    bg = compute_background(fiducial_params)
    # recomb_precision='reference' selects the adaptive thermo.
    thermo = compute_thermodynamics(bg, fiducial_params, recomb_precision='reference')
    explicit = compute_cls(bg, thermo, fiducial_params,
                          channel_mask=jnp.array([True, True, True, True]),
                          source_cache_dir=default_cache_dir(), **_REF)
    for spec in ("Dl_TT", "Dl_EE", "Dl_TE"):
        ours = np.asarray(explicit[spec])
        ref = np.asarray(cls_default[spec])
        np.testing.assert_allclose(
            ours, ref, rtol=1e-12, atol=0,
            err_msg=f"{spec}: explicit channel_mask=[T,T,T,T] differs from default",
        )
