"""E2E_LU_RECIPROCAL_FWD (opt-in): lu_reciprocal on the massless route's two forward builds, the C_l build of
e2e_kernel.make_kernel and the E2E_REC=gpu recombination build of _make_pre_rec. Unset: the option is not passed (the builds and
their kernel keys are the default ones). Only the generated source is built (gradsolve's compile and FFI registration are stubbed:
no compiler, no GPU). Skipped when gradsolve is not importable."""
import functools

import pytest

C = pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from gradsolve.cuda import _build, _ffi_bridge  # noqa: E402

from gravitax.gpu import e2e_kernel as E  # noqa: E402


@pytest.fixture
def builds(monkeypatch):
    monkeypatch.setattr(_build, "compile_rodas5p", lambda src, key, dev, **kw: {"so": "dry-" + key, "log": "", "cmd": ""})
    monkeypatch.setattr(_ffi_bridge, "register_rodas5p", lambda so, tkey, dev: {})
    log = []
    orig = C.build

    @functools.wraps(orig)
    def rec(*a, **k):
        h = orig(*a, **k)
        log.append(dict(lu=k.get("lu_reciprocal", "absent"), key=h.gen.key, has_tangents="tangents" in k))
        return h
    monkeypatch.setattr(C, "build", rec)
    return log


def _rec(builds):
    builds.clear()
    E._make_pre_rec("cpu")
    return builds[0]


@pytest.mark.parametrize("mode, want", [("", "absent"), ("1", True), ("exact", "exact")])
def test_recombination_build_option(monkeypatch, builds, mode, want):
    if E.MNU > 0:
        pytest.skip("massless-neutrino configuration only")
    monkeypatch.setattr(E, "LU_RECIP_FWD", mode)
    got = _rec(builds)
    assert got["lu"] == want and not got["has_tangents"]


def test_recombination_key_changes_only_with_the_option(monkeypatch, builds):
    if E.MNU > 0:
        pytest.skip("massless-neutrino configuration only")
    monkeypatch.setattr(E, "LU_RECIP_FWD", "")
    k0, k0b = _rec(builds)["key"], _rec(builds)["key"]
    monkeypatch.setattr(E, "LU_RECIP_FWD", "1")
    k1 = _rec(builds)["key"]
    monkeypatch.setattr(E, "LU_RECIP_FWD", "exact")
    k2 = _rec(builds)["key"]
    assert k0 == k0b and len({k0, k1, k2}) == 3


def test_value_is_validated():
    assert E.LU_RECIP_FWD in ("", "1", "exact")      # the module assertion; the unset default is ""
