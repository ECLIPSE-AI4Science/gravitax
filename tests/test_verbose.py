"""Quiet by default: progress messages and kernel-build output only when verbose."""
import os
import subprocess
import sys

import pytest

import gravitax
from gravitax import _verbose as V


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("GRAVITAX_VERBOSE", raising=False)
    V.set_verbose(None)
    yield
    V.set_verbose(None)


def test_default_is_quiet(capsys):
    assert not V.verbose()
    V.vprint("hello")
    assert capsys.readouterr().out == ""


def test_set_verbose_and_environment(capsys, monkeypatch):
    gravitax.set_verbose(True)
    V.vprint("hello")
    assert capsys.readouterr().out == "hello\n"
    V.set_verbose(None)
    monkeypatch.setenv("GRAVITAX_VERBOSE", "1")
    assert V.verbose()
    monkeypatch.setenv("GRAVITAX_VERBOSE", "0")
    assert not V.verbose()


def test_quiet_output_hides_file_descriptor_output(capfd):
    with V.quiet_output():
        print("python level")
        os.write(1, b"fd level\n")
        subprocess.run([sys.executable, "-c", "print('child')"], check=True)
    out, err = capfd.readouterr()
    assert "python level" not in out and "fd level" not in out and "child" not in out


def test_quiet_output_shows_the_text_on_an_error(capfd):
    with pytest.raises(RuntimeError):
        with V.quiet_output():
            os.write(1, b"build log line\n")
            raise RuntimeError("build failed")
    out, err = capfd.readouterr()
    assert "build log line" in err


def test_wrapping_is_idempotent():
    import types
    mod = types.ModuleType("gravitax_fake_builder")
    calls = []
    mod.build = lambda *a, **k: calls.append(1) or "handle"
    sys.modules["gravitax_fake_builder"] = mod
    try:
        old = V._BUILDERS
        V._BUILDERS = (("gravitax_fake_builder", ("build",)),)
        V.quiet_kernel_builds(); V.quiet_kernel_builds()
        assert mod.build() == "handle" and calls == [1] and mod.build._gravitax_quiet
        assert not getattr(mod.build.__wrapped__, "_gravitax_quiet", False)
    finally:
        V._BUILDERS = old
        del sys.modules["gravitax_fake_builder"]
