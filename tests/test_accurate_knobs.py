"""Opt-in knobs of the accurate settings: each one unset gives the default layout; set, the layout of the
accurate settings. GX_PK_EDGES / GX_PK_NCOUNTS (kernel_spec, read at import: checked in a subprocess), MNU_LMAX_PHOTON_CL / _PK, MNU_PK_RESIDUAL (mnu_e2e._pk_residual)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from gravitax import solvers as S

_PROBE = ("import json, numpy as np; from gravitax import kernel_spec as K; "
          "print(json.dumps([K.PK_PANELS[0], K.PK_PANELS[1], int(np.asarray(K.pk_k_nodes()).size)]))")


def _pk_layout(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GX_PK_")}
    env.update(extra, JAX_PLATFORMS="cpu")
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_pk_panels_default_and_accurate():
    edges, counts, n = _pk_layout({})
    assert edges == [1e-4, 3e-3, 0.02, 0.4, 5.0, 100.0] and counts == [8, 12, 60, 20, 10] and n == 106
    edges, counts, n = _pk_layout({"GX_PK_NCOUNTS": "16,24,120,40,30,20,20", "GX_PK_EDGES": "1e-4,3e-3,0.02,0.4,0.8,1.6,5,100"})
    assert edges == [1e-4, 3e-3, 0.02, 0.4, 0.8, 1.6, 5.0, 100.0] and counts == [16, 24, 120, 40, 30, 20, 20] and n == 264


def test_pk_edges_must_match_counts():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GX_PK_")}
    env.update(GX_PK_EDGES="1e-4,3e-3,0.02,0.4,0.8,1.6,5,100", JAX_PLATFORMS="cpu")     # 7 panels, default 5 counts
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode != 0 and "AssertionError" in out.stderr


def test_massive_photon_hierarchy(monkeypatch):
    monkeypatch.delenv("MNU_LMAX_PHOTON_CL", raising=False)
    monkeypatch.delenv("MNU_LMAX_PHOTON_PK", raising=False)
    assert S.mnu_lane_lmax_photon("cl") == 15 and S.mnu_lane_lmax_photon("pk") == 12
    opts = S.resolve_mnu_options()
    n0 = S.mnu_hiers(opts, "cl")[0]["nvar"]
    monkeypatch.setenv("MNU_LMAX_PHOTON_CL", "60")
    assert S.mnu_lane_lmax_photon("cl") == 60 and S.mnu_lane_lmax_photon("pk") == 12
    assert S.mnu_hiers(opts, "cl")[0]["nvar"] == n0 + 2 * (60 - 15)
    monkeypatch.setenv("MNU_LMAX_PHOTON_PK", "3")
    with pytest.raises(ValueError, match="MNU_LMAX_PHOTON_PK"):
        S.mnu_lane_lmax_photon("pk")


def test_massive_pk_residual():
    ME = pytest.importorskip("gravitax.gpu.mnu_e2e")
    assert ME._pk_residual({}) is None and ME._pk_residual({"MNU_PK_RESIDUAL": ""}) is None
    assert ME._pk_residual({"MNU_PK_RESIDUAL": "normwise_cheap"}) == "normwise_cheap"
    with pytest.raises(ValueError, match="MNU_PK_RESIDUAL"):
        ME._pk_residual({"MNU_PK_RESIDUAL": "loose"})
