"""e2e_kernel.statics computes the donor's background and recombination history only where a setting reads them: with a fine-k
grid of its own (every public setting), statics runs without either (they are replaced here by functions that raise)."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("setting", ["default_derivatives_b1", "default_derivatives"])
def test_statics_skips_the_donor_history(setting, tmp_path):
    code = textwrap.dedent(f"""
        import json, numpy as np
        from gravitax import gpu_api_grad as G
        G.apply_environment({setting!r}, "cpu")
        import gravitax.gpu.e2e_kernel as E
        import gravitax.lensing as LZ
        def boom(*a, **k):
            raise AssertionError("statics computed the donor history")
        E.compute_background = E.compute_thermodynamics = boom
        def tabs(ells, x_max, dx):
            n = int(np.asarray(ells).shape[0]); t = np.zeros((n, 8))
            return 0.0, 1.0 / dx, 8, t, t, t, t, dx
        E.tabulate_jl_cached = tabs
        E.kernel_tables = lambda st: None
        E.kernel_chunk_fn = lambda st: (None, 1)
        LZ.lensing_tables = lambda *a, **k: np.zeros(3)
        from gravitax import gpu_api as API
        st = E.statics(API.CENTRE)
        print(json.dumps(dict(n_kf=int(np.asarray(st["kf"]).shape[0]), keys=sorted(k for k in st))))
    """)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "PRE_", "PK_", "MNU_", "CMB_", "PRESET_", "HIGHL_"))}
    env.update(JAX_PLATFORMS="cpu", BOLTZMANN_CACHE_DIR=str(tmp_path / "jax"))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=900)
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["n_kf"] > 100 and "tabs" in out["keys"]
