"""Source-cache whitelist for opt-in params.

The source-cache key is a hash of a whitelist of cosmology params. Cosmologies
differing in an opt-in param have different cache keys. Opt-in params are hashed
only when non-neutral. Tested directly on the key builder.
"""
import pytest

from gravitax.assembly import _build_cache_cosmology
from gravitax.params import CosmologicalParams
from gravitax.source_cache import make_cache_key

_GRID = {"N_k_ode": 400, "N_k_fine": 4000, "N_tau": 1400}
_SOLVER = {"solver": "kvaerno5", "rtol": 1e-5}

_OPT_IN = [
    ("omk", 0.05), ("w0", -0.9), ("wa", 0.1), ("cs2_fld", 0.8), ("r", 0.05),
    ("n_t", -0.01), ("pivot_tensor", 0.06), ("delta_zrei", 0.7),
    ("helium_redshift", 3.6), ("helium_delta_redshift", 0.5), ("reion_exponent", 1.7),
    ("nonlinear", True), ("neutrino_hierarchy", "normal"),
]


def _key(params):
    return make_cache_key(_build_cache_cosmology(params), _GRID, _SOLVER)


def test_neutral_cache_key_byte_stable():
    # A neutral cosmology's cache dict contains only the base whitelist.
    cc = _build_cache_cosmology(CosmologicalParams().to_dict())
    for field, _ in _OPT_IN:
        assert field not in cc, f"neutral '{field}' leaked into the cache key (opt-in key in the neutral cache dict)"


@pytest.mark.parametrize("field,value", _OPT_IN)
def test_optin_param_changes_cache_key(field, value):
    base = CosmologicalParams().to_dict()
    mod = CosmologicalParams(**{field: value}).to_dict()
    assert _key(base) != _key(mod), \
        f"'{field}' does not change the source-cache key"
