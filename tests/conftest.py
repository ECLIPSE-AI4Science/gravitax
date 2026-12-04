"""Shared fixtures for gravitax tests."""

import numpy as np
import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "slow: extended tests (run with `-m slow`)",
    )


def _read_max_map_count():
    try:
        with open("/proc/sys/vm/max_map_count") as f:
            return int(f.read())
    except (OSError, ValueError):
        return None  # not Linux


_MAX_MAP_COUNT = _read_max_map_count()


def pytest_runtest_teardown(item, nextitem):
    if _MAX_MAP_COUNT is None:
        return
    try:
        with open("/proc/self/maps") as f:
            n_maps = sum(1 for _ in f)
    except OSError:
        return
    if n_maps > _MAX_MAP_COUNT // 2:
        import gc
        import jax
        jax.clear_caches()
        gc.collect()


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `slow` unless selected with `-m slow` (or `-m "slow or ..."`)."""
    mark_expr = config.getoption("-m", default="")
    if mark_expr and "slow" in mark_expr:
        return  # user opted in
    skip = pytest.mark.skip(reason="extended test — run with `-m slow`")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)

@pytest.fixture(scope="session")
def fiducial_params():
    """Return Planck 2018 fiducial parameters as a dict."""
    return {
        'h': 0.6736,
        'omega_c_h2': 0.1200,
        'omega_b_h2': 0.02237,
        'tau_reion': 0.0544,
        'n_s': 0.9649,
        'A_s': 2.1e-9,
        'N_eff': 3.044,
        'T_cmb': 2.7255,
        'Y_He': 0.245,
        'ell_max': 2500,
        'k_pivot': 0.05,
    }


@pytest.fixture(scope="session")
def source_cache_dir():
    """Shared SHA-keyed source cache for tests.

    Enables cache reuse across test files: the first test to run compute_cls
    at a given (cosmology, grid, solver) config fills the cache; subsequent
    tests (and subsequent pytest runs) hit the cache and skip the ODE solve.

    Returns the default cache dir (~/.cache/gravitax/sources, or $GRAVITAX_SOURCE_CACHE_DIR).
    """
    from gravitax.source_cache import default_cache_dir
    return default_cache_dir()
