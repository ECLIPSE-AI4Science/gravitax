"""Every module of the package imports in a fresh CPU process without side effects.

Modules that need the GPU extra (gradsolve) are skipped when it is not installed."""
import os
import pkgutil
import subprocess
import sys

import pytest

import gravitax

MODULES = sorted(m.name for m in pkgutil.walk_packages(gravitax.__path__, "gravitax."))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(gravitax.__file__)))


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, "-c", f"import {module}"], env=env, capture_output=True, text=True, cwd=ROOT,
                       timeout=600)
    if r.returncode and "No module named 'gradsolve'" in r.stderr:
        pytest.skip("needs the gpu extra")
    assert r.returncode == 0, r.stderr[-2000:]
