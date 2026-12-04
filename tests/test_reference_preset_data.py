"""The preset files are package data.

The sha256 map in preset.json matches the packaged copies; the resolver prefers GRAVITAX_PRESET_DIR and reports the variable
and the file.
"""
import hashlib
import json
import os

import pytest

from gravitax import data as D

FILES = ("preset.json", "preset_mnu.json", "tols_panels149.npz", "preset.env", "box_grids.json", "chi_box.npy", "k_fine_box.npy")


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv(D.PRESET_ENV, raising=False)


def test_default_folder_is_inside_the_package():
    d = D.reference_preset_dir()
    assert os.path.realpath(d).startswith(os.path.realpath(os.path.join(os.path.dirname(D.__file__))))
    for n in FILES:
        assert os.path.isfile(D.reference_preset_file(n)), n


def test_preset_json_file_hashes_match_the_package_copies():
    with open(D.reference_preset_file("preset.json")) as f:
        listed = json.load(f)["files"]
    assert listed, "preset.json lists no files"
    for path, rec in listed.items():
        assert _sha(D.reference_preset_file(os.path.basename(path))) == rec["sha256"], path


def test_override_variable_wins(monkeypatch, tmp_path):
    (tmp_path / "preset_mnu.json").write_text("{}")
    monkeypatch.setenv(D.PRESET_ENV, str(tmp_path))
    assert D.reference_preset_dir() == str(tmp_path)
    assert D.reference_preset_file("preset_mnu.json") == str(tmp_path / "preset_mnu.json")


def test_missing_file_error_names_the_variable_and_the_file(monkeypatch, tmp_path):
    monkeypatch.setenv(D.PRESET_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError) as e:
        D.reference_preset_file("tols_panels149.npz")
    assert D.PRESET_ENV in str(e.value) and "tols_panels149.npz" in str(e.value)


def test_mnu_e2e_resolves_its_files_from_the_package():
    pytest.importorskip("gradsolve.cuda.cuda_rodas5p")
    from gravitax.gpu import mnu_e2e as ME
    here = os.path.realpath(os.path.dirname(D.__file__))
    for p in (ME.PRESET_MNU, ME.CL_TOLS, ME.PRESET_JSON):
        assert os.path.realpath(p).startswith(here), p
    assert ME.preset_options()["fluid"] == "dfa"