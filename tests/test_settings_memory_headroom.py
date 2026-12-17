"""Card-memory headroom of the shipped GPU settings: with XLA's allocator preallocating its pool, the
GPU route also needs memory OUTSIDE that pool (CUDA context, library workspaces, the gradsolve kernels). The public balanced
massive route preallocated 95 % of an H200 (the setting's fraction 0.95) and failed at B 1 for want of it; at XLA's 0.75 it
ran B 1, 128 and 512 bitwise equal to the paper driver, using about 9.8 GiB outside the pool at B 128 and at B 512 (card 0,
13 Dec).
Every shipped setting that preallocates must leave at least HEADROOM_GIB outside the pool on an 80 GB and on a 141 GB card."""
from pathlib import Path

import pytest

from gravitax import gpu_api as G

HEADROOM_GIB = 12.0          # measured 9.75 GiB outside the pool (balanced massive, B 128 and B 512) plus about 20 %
CARDS_MIB = {"80 GB card": 81559, "141 GB card": 143771}     # the smaller 80 GB part (H100 80 GB) and the H200 NVL of the gate
XLA_DEFAULT_FRACTION = 0.75
SETTINGS = sorted(p.stem for p in (Path(G.__file__).resolve().parent / "data" / "gpu_settings" / "settings").glob("*.env"))


def _pool(env):
    """(preallocated, fraction) of XLA's pool under a setting's environment (XLA's defaults where the setting is silent)."""
    pre = (env.get("XLA_PYTHON_CLIENT_PREALLOCATE") or "true").strip().lower() not in ("false", "0", "no")
    return pre, float(env.get("XLA_PYTHON_CLIENT_MEM_FRACTION") or XLA_DEFAULT_FRACTION)


def _headroom_ok(fraction):
    return all((1.0 - fraction) * mib >= HEADROOM_GIB * 1024.0 for mib in CARDS_MIB.values())


def test_the_check_rejects_the_fraction_that_failed():
    assert not _headroom_ok(0.95) and _headroom_ok(XLA_DEFAULT_FRACTION)


@pytest.mark.parametrize("name", SETTINGS)
def test_every_shipped_setting_leaves_headroom_outside_the_pool(name):
    env = G.setting_environment(name)
    pre, fraction = _pool(env)
    if pre:
        assert _headroom_ok(fraction), (name, fraction, {k: round((1.0 - fraction) * v / 1024.0, 1) for k, v in CARDS_MIB.items()})
