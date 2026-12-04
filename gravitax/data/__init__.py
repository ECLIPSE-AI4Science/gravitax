"""Data files shipped with GRAVITAX (package data).

The forecast preset folder holds preset.json, preset_mnu.json, tols_panels149.npz, box_grids.json, chi_box.npy, k_fine_box.npy
and the settings file; the sha256 values in preset.json pin the other files.

The preset folder is resolved by reference_preset_dir(): the environment variable GRAVITAX_PRESET_DIR when set (override),
else this package's own folder (importlib.resources, so it works from a wheel as from a checkout).
"""
import os
from importlib.resources import files

PRESET_ENV = "GRAVITAX_PRESET_DIR"


def reference_preset_dir():
    """Folder holding the forecast preset files: $GRAVITAX_PRESET_DIR if set, else the copy inside the package."""
    d = os.environ.get(PRESET_ENV)
    if d:
        return os.path.abspath(d)
    return os.fspath(files("gravitax.data") / "reference_preset")


def reference_preset_file(name):
    """Path of one preset file; raises FileNotFoundError naming the file, the folder and GRAVITAX_PRESET_DIR when it is missing."""
    d = reference_preset_dir()
    p = os.path.join(d, name)
    if not os.path.isfile(p):
        src = f"{PRESET_ENV}={d!r}" if os.environ.get(PRESET_ENV) else "the copy inside the installed package"
        raise FileNotFoundError(
            f"preset file {name!r} not found in {d} (from {src}). Set the environment variable {PRESET_ENV} to a folder "
            f"that holds it (a copy of the packaged preset folder), or reinstall gravitax.")
    return p
