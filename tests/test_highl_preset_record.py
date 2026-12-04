"""The k-top base-tolerance check of gravitax/gpu/highl.py (_preset_tols_sha): the preset record comes from the preset record directory when that
folder holds preset.json, else from the package data. CPU, no JAX
work (the module imports only hashlib, json, os, numpy)."""
import hashlib
import json

import pytest

from gravitax.data import reference_preset_file
from gravitax.gpu import highl as HL


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_package_data_standalone(monkeypatch):
    monkeypatch.delenv("PRESET_DIR", raising=False)
    monkeypatch.delenv("GRAVITAX_PRESET_DIR", raising=False)
    pj, want = HL._preset_tols_sha(None)
    assert pj == reference_preset_file("preset.json")
    assert want == _sha(reference_preset_file("tols_panels149.npz"))       # the packaged file is the recorded one


def test_external_dir_without_preset_uses_package(tmp_path):
    pj, want = HL._preset_tols_sha(str(tmp_path))                      # an empty folder: the package data
    assert pj == reference_preset_file("preset.json") and want == _sha(reference_preset_file("tols_panels149.npz"))


def test_external_dir_record_is_used(tmp_path):
    rec = json.load(open(reference_preset_file("preset.json")))
    rec["files"]["tols_panels149.npz"] = {"sha256": "0" * 64}
    (tmp_path / "preset.json").write_text(json.dumps(rec))
    pj, want = HL._preset_tols_sha(str(tmp_path))
    assert pj == str(tmp_path / "preset.json") and want == "0" * 64


def test_missing_entry_raises(tmp_path):
    rec = json.load(open(reference_preset_file("preset.json")))
    del rec["files"]["tols_panels149.npz"]
    (tmp_path / "preset.json").write_text(json.dumps(rec))
    with pytest.raises(KeyError, match="tols_panels149.npz"):
        HL._preset_tols_sha(str(tmp_path))
