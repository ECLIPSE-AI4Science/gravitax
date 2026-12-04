"""Checks that an unsupported configuration reports 'not available in this release'."""
import pytest

from gravitax.gpu import mnu_e2e as ME


def test_guard_refuses_under_highl():
    with pytest.raises(NotImplementedError, match="not available in this release"):
        ME.highl_tangent_guard({"E2E_HIGHL": "1"})


@pytest.mark.parametrize("env", [{}, {"E2E_HIGHL": "0"}, {"E2E_HIGHL": "1", ME.HIGHL_TANGENTS_ENV: "1"}])
def test_guard_passes_otherwise(env):
    ME.highl_tangent_guard(env)


@pytest.mark.parametrize("method", ["pre_tangents", "kernel_tangents"])
def test_entry_points_check_first(monkeypatch, method):
    """The check runs first in both entry points."""
    monkeypatch.setenv("E2E_HIGHL", "1")
    monkeypatch.delenv(ME.HIGHL_TANGENTS_ENV, raising=False)
    with pytest.raises(NotImplementedError, match="not available in this release"):
        getattr(ME.MassiveSpectra, method)(object(), {}, None)
    monkeypatch.setenv(ME.HIGHL_TANGENTS_ENV, "1")
    with pytest.raises(AttributeError):
        getattr(ME.MassiveSpectra, method)(object(), {}, None)
