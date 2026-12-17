"""E2E_KMID without E2E_HIGHL (gravitax.gpu.highl.apply_kmid): the k-panel split of the l <= 2500 route, as gpu_spectra and
gpu_derivatives apply it; off and with E2E_HIGHL it changes nothing / refuses."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "gravitax", "data", "reference_preset")
HD = os.path.join(ROOT, "gravitax", "data", "highl5000_preset")


def _env(extra=None):
    """The environment after sourcing the preset environment file (bash), with JAX on the CPU, plus EXTRA."""
    cmd = f"export PRESET_DIR={shlex.quote(P1)} HIGHL_DIR={shlex.quote(HD)}; source {shlex.quote(P1 + '/preset.env')}; env -0"
    base = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "PRESET_", "HIGHL_"))}
    out = subprocess.run(["bash", "-c", cmd], env=base, capture_output=True, check=True).stdout.decode()
    env = dict(kv.split("=", 1) for kv in out.split("\0") if "=" in kv)
    env.update(JAX_PLATFORMS="cpu", **(extra or {}))
    return env


PROBE = """
import json, sys, numpy as np
import gravitax.gpu.e2e_kernel as E
from gravitax import assembly as A
from gravitax.gpu import highl as HL
nk0, tols0 = int(E.N_K), E.TOLS_FILE
try:
    rec = HL.apply_kmid(sys.argv[1]); err = None
except ValueError as e:
    rec, err = None, str(e)
out = dict(rec=None if rec is None else {k: v for k, v in rec.items()}, err=err, nk0=nk0, tols0=tols0, nk=int(E.N_K),
           tols=E.TOLS_FILE, nodes=np.asarray(E.K_NODES).tolist(), panels=[list(map(float, A.CHEB_PANELS_DEFAULT[0])),
           list(map(int, A.CHEB_PANELS_DEFAULT[1]))], label=E.LABEL)
print("PROBE" + json.dumps(out, default=str))
"""


def _probe(env, tmp):
    out = subprocess.run([sys.executable, "-c", PROBE, str(tmp)], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.split("PROBE")[-1])


def test_unset_changes_nothing(tmp_path):
    r = _probe(_env(), tmp_path)
    assert r["rec"] is None and r["err"] is None and r["nk"] == r["nk0"] == 149 and r["tols"] == r["tols0"]
    assert not os.listdir(tmp_path)


def test_kmid_without_highl_splits_the_panel(tmp_path):
    r = _probe(_env({"E2E_KMID": "0.1:132:68"}), tmp_path)
    assert r["err"] is None and r["rec"]["kmid"] == "0.1:132:68" and r["nk"] == r["rec"]["n_k"] == 260
    assert r["panels"] == [[1e-5, 1e-4, 7e-4, 8e-3, 0.1, 0.5], [8, 16, 40, 132, 68]]
    assert r["tols"] == os.path.join(str(tmp_path), "tols_kmid.npz")
    t, b = np.load(r["tols"]), np.load(os.path.join(P1, "tols_panels149.npz"))
    assert np.array_equal(t["k"], np.asarray(r["nodes"]))
    assert np.allclose(t["k"][:62], b["k"][:62], rtol=1e-12, atol=0) and np.array_equal(t["rtol"][:62], b["rtol"][:62])
    assert np.array_equal(t["atol"][:62], b["atol"][:62])
    assert np.all(t["rtol"][t["k"] > 0.045] == b["rtol"][-1]) and np.all(t["atol"][t["k"] > 0.045] == b["atol"][-1])
    assert "E2E_KMID=0.1:132:68" in r["label"]


def test_kmid_with_highl_is_refused_here(tmp_path):
    r = _probe(_env({"E2E_KMID": "0.1:132:68", "E2E_HIGHL": "1"}), tmp_path)
    assert r["rec"] is None and "highl.apply applies E2E_KMID" in r["err"] and r["nk"] == 149
