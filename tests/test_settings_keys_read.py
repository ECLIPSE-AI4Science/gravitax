"""Every variable that a setting of the public routes sets (its settings file and the base preset file) is read by the package's own
code, outside the research scripts, or by a named outside reader (gradsolve, XLA, JAX, CUDA), or by another settings file that
sources it (\$NAME). A setting that only a research driver reads would otherwise be dropped without a word by the public route.
Settings files that no public route runs (runner-only copies of benchmarks/paper1) are not checked here."""
import re
from pathlib import Path

import pytest

import gravitax
from gravitax import gpu_api as G
from gravitax import gpu_api_grad as GG
from gravitax import gpu_api_pk as GP

PKG = Path(gravitax.__file__).resolve().parent
SDIR = PKG / "data" / "gpu_settings" / "settings"
PUBLIC = sorted(set(G.SPECTRA_SETTINGS) | set(getattr(G, "MASSIVE_SETTINGS", {}).values()) | set(GG.SETTINGS) | set(GP.SETTINGS))
FILES = [SDIR / f"{s}.env" for s in PUBLIC if (SDIR / f"{s}.env").is_file()] + [PKG / "data" / "reference_preset" / "preset.env"]
OUTSIDE = ("GRADSOLVE_", "OMP_NUM_THREADS", "XLA_", "TF_", "JAX_", "CUDA_")      # read by gradsolve, XLA, JAX or CUDA
# The base preset file also records two values that the package takes from preset.json instead; they are kept for the research
# drivers that read the file directly.
RECORD_ONLY = {"preset.env": {"CMB_TOL_FACTOR", "PRESET_REC_NSEG"}}
CODE = "\n".join(p.read_text() for p in PKG.rglob("*.py") if "scripts" not in p.relative_to(PKG).parts)
SHELL = "\n".join(p.read_text() for p in PKG.rglob("*.env"))


def _keys(path):
    keys = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("export "):
            keys += re.findall(r"(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)=", s[len("export "):])
    return keys


def test_public_settings_found():
    assert len(FILES) >= len(G.SPECTRA_SETTINGS) + len(GG.SETTINGS) + len(GP.SETTINGS) - 1


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_every_setting_of_a_public_route_is_read(path):
    keys = _keys(path)
    assert keys, path
    skip = RECORD_ONLY.get(path.name, set())
    unread = [k for k in keys if k not in skip and not k.startswith(OUTSIDE)
              and not re.search(r"\b" + re.escape(k) + r"\b", CODE) and not re.search(r"\$\{?" + re.escape(k) + r"\b", SHELL)]
    assert not unread, f"{path.name}: set but read nowhere in the package: {unread}"
