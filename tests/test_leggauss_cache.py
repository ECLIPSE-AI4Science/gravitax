"""gravitax.utils.leggauss_cached: numpy's Gauss-Legendre rule bit for bit, from memory, from the disk cache in a fresh process,
again after a damaged file, with the write turned off, and with a directory that cannot be written."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gravitax import utils as U

ROOT = Path(__file__).resolve().parents[1]
N = 1024


def _fresh(tmp, extra=None):
    """leggauss_cached(N) in a fresh interpreter; returns (bitwise equal to numpy, whether the rule came from the file)."""
    code = ("import numpy as np, time\n"
            "from unittest import mock\n"
            "from gravitax import utils as U\n"
            "calls = []\n"
            "real = np.polynomial.legendre.leggauss\n"
            "with mock.patch.object(np.polynomial.legendre, 'leggauss', lambda n: calls.append(n) or real(n)):\n"
            "    x, w = U.leggauss_cached(%d)\n"
            "rx, rw = real(%d)\n"
            "print(int(np.array_equal(x, rx) and np.array_equal(w, rw)), int(not calls))\n" % (N, N))
    env = dict(os.environ, BOLTZMANN_BESSEL_CACHE_DIR=str(tmp), JAX_PLATFORMS="cpu", **(extra or {}))
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=str(ROOT))
    assert p.returncode == 0, p.stderr[-3000:]
    a, b = p.stdout.split()[-2:]
    return a == "1", b == "1"


def test_equal_to_numpy_and_reused_by_a_fresh_process(tmp_path):
    assert _fresh(tmp_path) == (True, False)                 # computed, then saved
    files = list((tmp_path / "quadrature").glob("leggauss_%d_*.npy" % N))
    assert len(files) == 1 and oct(files[0].stat().st_mode & 0o777) == "0o644"
    assert _fresh(tmp_path) == (True, True)                  # read from the file, the same bits
    assert not list((tmp_path / "quadrature").glob(".*tmp"))


def test_damaged_file_is_computed_again_and_replaced(tmp_path):
    _fresh(tmp_path)
    f = next((tmp_path / "quadrature").glob("leggauss_%d_*.npy" % N))
    f.write_bytes(f.read_bytes()[:100])
    assert _fresh(tmp_path) == (True, False)
    assert _fresh(tmp_path) == (True, True)
    a = np.load(f)
    a[0, 3] = 2.0                                             # a node outside [-1, 1]: refused
    np.save(f, a)
    assert _fresh(tmp_path) == (True, False)


def test_write_off_and_unwritable_directory(tmp_path):
    assert _fresh(tmp_path, {"BOLTZMANN_BESSEL_CACHE_WRITE": "0"}) == (True, False)
    assert not (tmp_path / "quadrature").exists()
    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(ro, 0o500)
    try:
        if os.access(ro, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        assert _fresh(ro) == (True, False)
    finally:
        os.chmod(ro, 0o700)


def test_small_rules_stay_in_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("BOLTZMANN_BESSEL_CACHE_DIR", str(tmp_path))
    x, w = U.leggauss_cached(64)
    rx, rw = np.polynomial.legendre.leggauss(64)
    assert np.array_equal(x, rx) and np.array_equal(w, rw) and not (tmp_path / "quadrature").exists()
    x[0] = 5.0                                                # the caller's copy: the cache is not changed
    assert U.leggauss_cached(64)[0][0] == rx[0]
