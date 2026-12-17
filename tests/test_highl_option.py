"""The l <= 5000 option (E2E_HIGHL, gravitax/gpu/highl.py, gravitax/data/highl5000_preset): off by default, the setting it
applies when on, the preset's files, and the packaged HMcode modules."""
from __future__ import annotations

import hashlib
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


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _env(files, extra=None):
    """The environment after sourcing the preset environment file and then the given preset files (bash), with JAX on the CPU."""
    cmd = (f"export PRESET_DIR={shlex.quote(P1)} HIGHL_DIR={shlex.quote(HD)}; source {shlex.quote(P1 + '/preset.env')}; "
           + "".join(f"source {shlex.quote(f)}; " for f in files) + "env -0")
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
before = dict(ell=E.ELL_MAX, base=E.BASE["ell_max"], nk=int(E.N_K), tols=E.TOLS_FILE, interp=A._interp_cl_to_all_ell,
              lim=A._compute_cl_pp_limber_jax, panels=A.CHEB_PANELS_DEFAULT, label=E.LABEL)
rec = HL.apply(sys.argv[1])
out = dict(rec=None if rec is None else {k: v for k, v in rec.items() if k != "env"},
           ell=E.ELL_MAX, base=E.BASE["ell_max"], nk=int(E.N_K), tols=E.TOLS_FILE,
           interp_same=A._interp_cl_to_all_ell is before["interp"], lim_same=A._compute_cl_pp_limber_jax is before["lim"],
           panels_same=A.CHEB_PANELS_DEFAULT == before["panels"], label_same=E.LABEL == before["label"],
           before=dict(ell=before["ell"], nk=before["nk"], tols=before["tols"]))
print("PROBE" + json.dumps(out, default=str))
"""


def _probe(env, tmp):
    out = subprocess.run([sys.executable, "-c", PROBE, str(tmp)], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.split("PROBE")[-1])


@pytest.mark.parametrize("flag", [None, "0"])
def test_off_changes_nothing(tmp_path, flag):
    extra = {} if flag is None else {"E2E_HIGHL": flag}
    r = _probe(_env([], extra), tmp_path)
    assert r["rec"] is None
    assert r["ell"] == r["before"]["ell"] == 2500 and r["nk"] == r["before"]["nk"] == 149 and r["tols"] == r["before"]["tols"]
    assert r["interp_same"] and r["lim_same"] and r["panels_same"] and r["label_same"]
    assert not os.listdir(tmp_path)


def test_on_applies_the_setting(tmp_path):
    r = _probe(_env([os.path.join(HD, "highl5000.env")]), tmp_path)
    rec = r["rec"]
    assert rec["ell_max"] == 5000 and rec["spline"] == "cubic2" and rec["kext"] == 5.0
    assert r["ell"] == r["base"] == 5000 and r["nk"] == 180 and not r["interp_same"] and not r["lim_same"]
    kt = rec["ktop"]
    assert kt["ktop"] == 0.7 and kt["ktop_n"] == 32 and kt["new_nodes"] == 31 and kt["n_k"] == 180
    assert kt["base_tols_sha256"] == json.load(open(os.path.join(P1, "preset.json")))["files"]["tols_panels149.npz"]["sha256"]
    assert r["tols"] == os.path.join(str(tmp_path), "tols_ktop.npz")
    t, b = np.load(r["tols"]), np.load(os.path.join(P1, "tols_panels149.npz"))
    assert np.array_equal(t["rtol"][:149], b["rtol"]) and np.array_equal(t["atol"][:149], b["atol"])
    assert np.all(t["rtol"][149:] == b["rtol"][-1]) and np.all(t["atol"][149:] == b["atol"][-1])
    assert np.allclose(t["k"][:149], b["k"], rtol=1e-12, atol=0)     # the nodes as e2e_kernel computes them
    assert os.path.exists(os.path.join(str(tmp_path), "highl_setting.txt"))


def test_linear_env_has_the_weyl_source():
    env = _env([os.path.join(HD, "highl5000.env")])
    assert env["E2E_HIGHL"] == "1" and env["E2E_PP_WEYL"] == "pk" and "E2E_PP_NONLIN" not in env
    assert env["E2E_PP_WEYL_TOL"] == "0.0033333333333333335" and env["E2E_PP_WEYL_LBATCH"] == "64"


def test_nl_env_adds_nonlinear_lensing():
    env = _env([os.path.join(HD, "highl5000_nl.env")])
    assert env["E2E_HIGHL"] == "1" and env["E2E_PP_WEYL"] == "pk" and env["E2E_PP_NONLIN"] == "hmcode2020"
    assert env["E2E_PP_NONLIN_ZMAX"] == "30" and env["E2E_PP_NONLIN_DZHI"] == "1"
    assert env["E2E_KFINE_FILE"] == os.path.join(HD, "kf_p4_k07.npy") and env["E2E_CHI_FILE"] == os.path.join(HD, "chi_E2.npy")
    assert env["E2E_LENS_HEADROOM"] == "3000" and env["E2E_HIGHL_TOL_FACTOR"] == "0.001"


def test_preset_files_and_generators(tmp_path):
    pj = json.load(open(os.path.join(HD, "preset.json")))
    for name, rec in pj["files"].items():
        assert _sha(os.path.join(HD, name)) == rec["sha256"], name
    py = sys.executable
    subprocess.run([py, os.path.join(HD, "make_kfine_l5000.py"), P1, str(tmp_path / "kf.npy"), "4", "0.7"], check=True,
                   capture_output=True)
    subprocess.run([py, os.path.join(HD, "make_chi_reion.py"), os.path.join(P1, "chi_box.npy"), str(tmp_path / "chi.npy"), "2"],
                   check=True, capture_output=True)
    assert _sha(tmp_path / "kf.npy") == _sha(os.path.join(HD, "kf_p4_k07.npy"))
    assert _sha(tmp_path / "chi.npy") == _sha(os.path.join(HD, "chi_E2.npy"))