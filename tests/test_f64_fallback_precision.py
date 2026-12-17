"""gravitax.gpu_api's float64 fallback really builds a float64 kernel: e2e_kernel.make_kernel takes the precision from KPREC at the
call (the fallback sets KPREC = None around it), not from the import-time KLAYOUT_KW."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PROG = """
import json, os
from gravitax import gpu_api as A
for k, v in A.setting_environment("default").items():
    os.environ[k] = v
os.environ["E2E_KERNEL_DEVICE"] = "cpu"
import gravitax.gpu.e2e_kernel as E
from gradsolve.cuda import cuda_rodas5p as C
import functools
seen = []
class Stop(Exception):
    pass
_orig = C.build
@functools.wraps(_orig)          # keeps the signature, which the step-option check reads
def build(*a, **k):
    seen.append(k.get("precision"))
    raise Stop()
C.build = build
for kprec in ("float32", None):
    E.KPREC = kprec
    try:
        E.make_kernel(1, route="plain")
    except Stop:
        pass
print(json.dumps(seen))
"""


def test_the_float64_fallback_builds_float64():
    pytest.importorskip("gradsolve")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "PRE_", "PK_", "MNU_", "CMB_", "PRESET_", "HIGHL_"))}
    e["JAX_PLATFORMS"] = "cpu"
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", _PROG], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == ["float32", None]
