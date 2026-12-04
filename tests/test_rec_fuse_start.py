"""E2E_REC_FUSE_START (gravitax/gpu/e2e_kernel.py REC_FUSE_KW; opt-in): gradsolve's fuse_start on the recombination builds, those of
e2e_kernel (_make_pre_rec, both routes, and the host build of E2E_REC_DEVICE=cpu) and the P(k) route's (gravitax/gpu/pk_speed.make_pre_rec).
Unset: the option is not passed, so the builds and their kernel keys are the default ones. Only the generated source is built (gradsolve's
compile and FFI registration are stubbed: no compiler). Requires a gradsolve with fuse_start."""
import functools
import inspect
import os
import subprocess
import sys

import pytest

C = pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from gradsolve.cuda import _build, _ffi_bridge  # noqa: E402

from gravitax.gpu import e2e_kernel as E  # noqa: E402

HAS_FUSE = "fuse_start" in inspect.signature(C.build).parameters


def test_unset_is_the_default():
    if os.environ.get("E2E_REC_FUSE_START"):
        pytest.skip("E2E_REC_FUSE_START is set in this environment")
    assert E.REC_FUSE_KW == {}


@pytest.mark.parametrize("val, want", [("", {}), ("0", {}), ("1", {"fuse_start": True})])
def test_read_at_import(val, want):
    env = {k: v for k, v in os.environ.items() if k != "E2E_REC_FUSE_START"}
    if val:
        env["E2E_REC_FUSE_START"] = val
    code = "from gravitax.gpu import e2e_kernel as E; print(repr(E.REC_FUSE_KW))"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert eval(r.stdout.strip().splitlines()[-1]) == want


@pytest.fixture
def builds(monkeypatch):
    monkeypatch.setattr(_build, "compile_rodas5p", lambda src, key, dev, **kw: {"so": "dry-" + key, "log": "", "cmd": ""})
    monkeypatch.setattr(_ffi_bridge, "register_rodas5p", lambda so, tkey, dev: {})
    log = []
    orig = C.build

    @functools.wraps(orig)
    def rec(*a, **k):
        h = orig(*a, **k)
        log.append(dict(fuse=k.get("fuse_start", "absent"), key=h.gen.key))
        return h
    monkeypatch.setattr(C, "build", rec)
    return log


@pytest.mark.skipif(not HAS_FUSE, reason="requires a gradsolve with fuse_start")
def test_e2e_recombination_build(monkeypatch, builds):
    if E.MNU > 0:
        pytest.skip("not applicable")
    got = {}
    for name, kw in (("unset", {}), ("unset_again", {}), ("fuse", {"fuse_start": True})):
        monkeypatch.setattr(E, "REC_FUSE_KW", kw)
        builds.clear()
        E._make_pre_rec("cpu")
        got[name] = builds[0]
    assert got["unset"]["fuse"] == "absent" and got["fuse"]["fuse"] is True
    assert got["unset"]["key"] == got["unset_again"]["key"] != got["fuse"]["key"]


@pytest.mark.skipif(not HAS_FUSE, reason="requires a gradsolve with fuse_start")
def test_pk_route_recombination_build(monkeypatch, builds):
    from gravitax.gpu import pk_speed as PS
    got = {}
    for name, kw in (("unset", {}), ("fuse", {"fuse_start": True})):
        monkeypatch.setattr(E, "REC_FUSE_KW", kw)
        builds.clear()
        PS.make_pre_rec("cpu", None, None, he_fit=True, rec_device="cpu")
        got[name] = builds[0]
    assert got["unset"]["fuse"] == "absent" and got["fuse"]["fuse"] is True
    assert got["unset"]["key"] != got["fuse"]["key"]
