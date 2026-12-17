"""The Weyl lane's residual check (e2e_kernel.WEYL_RESIDUAL_CHECK) follows the P(k) route's rule: 'componentwise' at the
default hierarchy of the P(k) problem, 'normwise_cheap' when GX_PK_LMAXG or GX_PK_LMAXNR raises it."""
import os
import subprocess
import sys

import pytest

CODE = "import gravitax.gpu.e2e_kernel as E; print(E.WEYL_RESIDUAL_CHECK)"


@pytest.mark.parametrize("env,want", [({}, "componentwise"), ({"GX_PK_LMAXNR": "100"}, "normwise_cheap"),
                                      ({"GX_PK_LMAXG": "30", "GX_PK_LMAXNR": "100"}, "normwise_cheap"),
                                      ({"GX_PK_LMAXG": "12", "GX_PK_LMAXNR": "50"}, "componentwise")])
def test_weyl_residual_check_rule(env, want):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GX_PK_", "E2E_"))}
    e.update(env, JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env=e)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == want
