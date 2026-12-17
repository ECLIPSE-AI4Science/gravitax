"""Refusals ('This configuration is not available in this release.') are raised exceptions, never asserts: an assert disappears under
python -O and the unsupported configuration would then run silently."""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MSG = "not available in this release"
# A data generator, run by hand to rebuild a shipped grid, never imported by the package; its bytes are pinned by the preset's
# provenance record (sha256 in highl5000_preset), so it keeps the text that produced the grid.
EXEMPT = {"gravitax/data/highl5000_preset/make_kfine_l5000.py"}


def test_no_refusal_is_an_assert():
    found = []
    for p in sorted((ROOT / "gravitax").rglob("*.py")):
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Assert) and n.msg is not None and MSG in ast.unparse(n.msg) \
                    and str(p.relative_to(ROOT)) not in EXEMPT:
                found.append(f"{p.relative_to(ROOT)}:{n.lineno}")
    assert not found, "refusals written as asserts (they vanish under python -O): " + ", ".join(found)


_UNDER_O = """
import sys
assert sys.flags.optimize >= 1
from gravitax import kernel_spec as K
from gravitax.gpu import mnu_e2e as ME
out = []
for name, f in (("make_flat_mnu nr_fluid without a fluid", lambda: K.make_flat_mnu("cl", 4, 20, False, nr_fluid=True)),
                ("massive driver P(k) lane", lambda: ME._driver("pk", ME.preset_options(), [0.01], "cpu"))):
    try:
        f()
        out.append(name + ": ran (no refusal)")
    except (NotImplementedError, ValueError) as e:
        out.append(name + (": refused" if "not available in this release" in str(e) else ": other error " + repr(e)))
print("\\n".join(out))
"""


def test_refusals_raise_under_python_O():
    pytest.importorskip("gradsolve")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "PRE_", "PK_", "MNU_", "CMB_", "PRESET_", "HIGHL_"))}
    e["JAX_PLATFORMS"] = "cpu"
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-O", "-c", _UNDER_O], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    lines = p.stdout.strip().splitlines()
    assert len(lines) == 2 and all(l.endswith(": refused") for l in lines), lines


# Every assert in library code is an explicit raise (an assert vanishes under python -O); the exceptions, each with its reason:
ALLOWED_ASSERTS = {
    "gravitax/data/highl5000_preset/make_kfine_l5000.py": "hand-run grid generator, never imported; sha256-pinned in the preset record",
    "gravitax/data/highl5000_preset/make_chi_reion.py": "hand-run grid generator, never imported; sha256-pinned in the preset record",
}


def test_no_bare_assert_in_library_code():
    found = []
    for p in sorted((ROOT / "gravitax").rglob("*.py")):
        rel = str(p.relative_to(ROOT))
        if "/scripts/" in rel or rel in ALLOWED_ASSERTS:
            continue
        try:
            tree = ast.parse(p.read_text())
        except SyntaxError:
            continue
        found += [f"{rel}:{n.lineno}" for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert not found, "asserts in library code (they vanish under python -O): " + ", ".join(found[:20])
