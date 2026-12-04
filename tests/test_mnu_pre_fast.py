"""MNU_PRE_FAST (gravitax/gpu/mnu_e2e.py): the switch is read at import and sets the loop-free pre switches; unset leaves the
defaults (thermodynamics bisect / searches 'scan' / spline 'scan' / tridiagonal 'lax')."""
import os
import subprocess
import sys

import pytest

CODE = ("from gravitax.gpu import mnu_e2e; from gravitax import thermodynamics as TH, spline as SPL; "
        "print(TH._REION_ROOT, TH._REION_LOOPFREE, TH._INTERP_SEARCH, SPL._SEARCH, SPL._TRIDIAG)")


@pytest.mark.parametrize("val,expect", [(None, ["bisect", "False", "scan", "scan", "lax"]),
                                        ("1", ["grid_newton", "True", "scan_unrolled", "scan_unrolled", "pcr"])])
def test_mnu_pre_fast_env(val, expect):
    env = {k: v for k, v in os.environ.items() if k not in ("MNU_PRE_FAST", "E2E_TRIDIAG", "E2E_REION")}
    if val:
        env["MNU_PRE_FAST"] = val
    out = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == expect
