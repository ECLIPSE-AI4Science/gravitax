"""gravitax.gpu.bessel_device.tabulate_jl_device against the scipy build (los_integration._tabulate_jl): the same grid, the same zero
regions, values at round-off, in both recurrence branches, with l = 0 and 1, an overlapping last chunk; statics' choice of build."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("ells,x_max,chunk", [
    ([0, 1, 2, 3, 5, 9, 30, 77, 150], 300.0, 4093),
    ([2, 3, 4, 10, 30, 100, 250, 400, 600, 1200, 2000], 2600.0, 1 << 16),
])
def test_device_tables_equal_the_scipy_tables_at_round_off(ells, x_max, chunk, tmp_path, monkeypatch):
    monkeypatch.setenv("BOLTZMANN_BESSEL_CACHE_DIR", str(tmp_path))
    from gravitax import los_integration as LI
    from gravitax.gpu.bessel_device import tabulate_jl_device
    ells = np.asarray(ells, dtype=int)
    LI._jl_memo.clear()
    ref = LI._tabulate_jl(ells, x_max, 0.01)
    dev = tabulate_jl_device(ells, x_max, 0.01, chunk=chunk)
    assert LI.LAST_BESSEL_BUILD["source"] == "device" and not list(tmp_path.iterdir())   # nothing written
    assert ref[0] == dev[0] and ref[1] == dev[1] and ref[2] == dev[2] and ref[7] == dev[7]
    for a, b in zip(ref[3:7], dev[3:7]):
        b = np.asarray(b)
        assert a.shape == b.shape and np.array_equal(a == 0, b == 0)
        row_max = np.max(np.abs(a), axis=1, keepdims=True)
        assert np.max(np.abs(a - b)) < 1e-13 and np.max(np.abs(a - b) / row_max) < 1e-11


def _build_choice(value, user=None):
    """E2E_BESSEL_BUILD is internal (the routes clear E2E_ variables a caller sets; a settings file can set it): set here after the
    setting is applied, before e2e_kernel is imported."""
    code = textwrap.dedent(f"""
        import json, os
        from gravitax import gpu_api_grad as G
        G.apply_environment("default_derivatives_b1", "cpu")
        if {value!r} is not None:
            os.environ["E2E_BESSEL_BUILD"] = {value!r}
        import gravitax.gpu.e2e_kernel as E
        print(json.dumps(E.BESSEL_BUILD))
    """)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "PRE_", "PK_", "MNU_", "CMB_", "PRESET_", "HIGHL_"))}
    e.update(JAX_PLATFORMS="cpu")
    e.pop("BOLTZMANN_BESSEL_BUILD", None)
    if user is not None:
        e["BOLTZMANN_BESSEL_BUILD"] = user
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_statics_build_the_tables_with_scipy_unless_asked_for_the_device():
    """Default scipy (the build the package and the paper drivers share); the device build is opt-in, from a settings file
    (E2E_BESSEL_BUILD) or from the caller's environment (BOLTZMANN_BESSEL_BUILD, which the routes keep)."""
    pytest.importorskip("gradsolve")
    assert _build_choice(None) == "scipy"
    assert _build_choice("device") == "device"
    assert _build_choice("scipy") == "scipy"
    assert _build_choice(None, user="device") == "device"


def test_unknown_build_choice_raises():
    pytest.importorskip("gradsolve")
    with pytest.raises(AssertionError, match="must be 'scipy' or 'device'"):
        _build_choice(None, user="gpu")
