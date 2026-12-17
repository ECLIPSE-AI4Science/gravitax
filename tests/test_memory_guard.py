"""The batch-size check of the GPU route (gravitax.gpu.memory_guard). CPU only: the pool size is mocked."""
import inspect
import json
import re
import tomllib
from pathlib import Path

import pytest

from gravitax.gpu import memory_guard as MG

GIB = 2 ** 30
ROOT = Path(__file__).resolve().parent.parent
POOLS = {"80 GB card": 59.49 * GIB, "141 GB card": 104.86 * GIB}   # bytes_limit at JAX's default 75 % (141 GB: measured; 80 GB: scaled)
SYNTH = {"measured": {"commit": "0123abcd", "date": "2026-12-14", "device": "test"}, "margin": 0.10,
         "settings": {"small": {"a": 2.0 * GIB, "b": 0.05 * GIB}, "large": {"a": 6.0 * GIB, "b": 0.21 * GIB},
                      "huge_tables": {"a": 200.0 * GIB, "b": 1.0 * GIB},
                      # three-term entries: post chunk 128, calls split in 2 from B 16 (as 'balanced'), and no split (as 'balanced_massive')
                      "piped": {"a": 40.0 * GIB, "c": 0.10 * GIB, "d": 0.04 * GIB, "shape": {"n": 2, "bmin": 16, "chunk": 128}},
                      "capped": {"a": 50.0 * GIB, "c": 0.08 * GIB, "d": 0.12 * GIB, "shape": {"n": 1, "bmin": 0, "chunk": 128}}}}


def _public_keys():
    from gravitax import gpu_api as G
    from gravitax import gpu_api_grad as GG
    from gravitax import gpu_api_pk as GP
    return (list(G.SPECTRA_SETTINGS) + ["massive:" + s for s in G.MASSIVE_SETTINGS] + list(GG.SETTINGS) + list(GP.SETTINGS))


@pytest.fixture
def synth(monkeypatch):
    monkeypatch.setattr(MG, "table", lambda: SYNTH)
    monkeypatch.delenv(MG.CHECK_ENV, raising=False)
    return SYNTH


def test_every_public_setting_has_an_entry():
    keys = set(MG.table()["settings"])
    missing = [k for k in _public_keys() if k not in keys]
    assert not missing, missing


def test_table_records_commit_date_and_device():
    m = MG.table()["measured"]
    assert re.fullmatch(r"[0-9a-f]{8,40}", m["commit"]), m
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", m["date"]), m
    assert m["device"]
    assert 0.0 < float(MG.table()["margin"]) < 0.5


def test_entries_are_usable():
    for k, e in MG.table()["settings"].items():
        a, c, d, n, bmin, chunk = MG._coef(e)
        assert d > 0, k                        # every setting's memory grows with B; a flat fit means a missing measurement
        assert a >= 0 and c >= 0 and n >= 1, k


def test_the_table_is_package_data():
    pd = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["gravitax.data"]
    assert "gpu_settings/memory_fit.json" in pd


@pytest.mark.parametrize("pool", sorted(POOLS))
@pytest.mark.parametrize("key", ["small", "large", "piped", "capped"])
def test_largest_batch_is_the_boundary(synth, key, pool):
    L = POOLS[pool]
    bmax = MG.largest_batch(key, L)
    assert bmax >= 1
    assert MG.need_bytes(key, bmax) <= L < MG.need_bytes(key, bmax + 1)


def test_the_margin_applies_to_the_batch_part_only(synth):
    e = synth["settings"]["large"]
    assert MG.need_bytes("large", 100) == pytest.approx(e["a"] + 1.10 * e["b"] * 100)
    assert MG.need_bytes("large", 0) == pytest.approx(e["a"])


def test_no_limit_when_the_estimate_does_not_grow(monkeypatch):
    T = {"margin": 0.1, "settings": {"flat": {"a": 1.0 * GIB, "b": 0.0}}}
    monkeypatch.setattr(MG, "table", lambda: T)
    assert MG.largest_batch("flat", 10 * GIB) == MG.NO_LIMIT
    assert MG.largest_batch("flat", 0.5 * GIB) == 0


def test_refuses_above_the_limit_only(synth, monkeypatch):
    L = POOLS["141 GB card"]
    monkeypatch.setattr(MG, "bytes_limit", lambda: int(L))
    bmax = MG.largest_batch("large", L)
    MG.check("large", 1, "'large'", "gravitax.test")
    MG.check("large", bmax, "'large'", "gravitax.test")
    with pytest.raises(ValueError) as err:
        MG.check("large", bmax + 1, "'large'", "gravitax.test")
    msg = str(err.value)
    assert f"a batch of {bmax + 1} cosmologies at the 'large' setting" in msg
    assert f"The largest batch that fits is {bmax}" in msg
    assert f"{MG.CHECK_ENV}=0" in msg


def test_not_even_one_cosmology(synth, monkeypatch):
    monkeypatch.setattr(MG, "bytes_limit", lambda: int(POOLS["80 GB card"]))
    assert MG.largest_batch("huge_tables", POOLS["80 GB card"]) == 0
    with pytest.raises(ValueError, match="Not even one cosmology fits"):
        MG.check("huge_tables", 1, "'huge_tables'", "gravitax.test")


def test_bypass(synth, monkeypatch):
    monkeypatch.setattr(MG, "bytes_limit", lambda: int(POOLS["80 GB card"]))
    for off in ("0", "false", "OFF", "no"):
        monkeypatch.setenv(MG.CHECK_ENV, off)
        MG.check("large", 10 ** 6, "'large'", "gravitax.test")
    monkeypatch.setenv(MG.CHECK_ENV, "1")
    with pytest.raises(ValueError):
        MG.check("large", 10 ** 6, "'large'", "gravitax.test")


def test_no_check_without_a_gpu(synth, monkeypatch):
    monkeypatch.setattr(MG, "bytes_limit", lambda: None)
    MG.check("large", 10 ** 6, "'large'", "gravitax.test")


class _Dev:
    def __init__(self, platform, stats):
        self.platform, self._stats = platform, stats

    def memory_stats(self):
        return self._stats


@pytest.mark.parametrize("dev, expected", [(_Dev("cpu", {"bytes_limit": 5}), None), (_Dev("gpu", None), None),
                                           (_Dev("gpu", {"bytes_in_use": 1}), None), (_Dev("gpu", {"bytes_limit": 123}), 123)])
def test_bytes_limit_from_the_device(monkeypatch, dev, expected):
    import jax
    monkeypatch.setattr(jax, "devices", lambda *a, **k: [dev])
    assert MG.bytes_limit() == expected


def test_every_route_calls_the_check():
    from gravitax import gpu_api as G
    from gravitax import gpu_api_grad as GG
    from gravitax import gpu_api_pk as GP
    for fn in (G.GPUSpectra.__call__, G.GPUMassiveSpectra.__call__, GG.GPUDerivatives.__call__, GG.GPUDerivatives._mixed_forward,
               GP.GPUPkDerivatives.__call__):
        assert "_memory_check(" in inspect.getsource(fn), fn.__qualname__


def test_post_width():
    assert MG.post_width(2, 16, 128, 8) == 8          # below BMIN: the whole batch in one call
    assert MG.post_width(2, 16, 128, 64) == 32        # sub-batch B / 2
    assert MG.post_width(2, 16, 128, 512) == 128      # capped at the chunk
    assert MG.post_width(1, 0, 0, 300) == 300         # no split, no chunk
    assert MG.post_width(1, 0, 128, 64) == 64 and MG.post_width(1, 0, 128, 1024) == 128


def test_three_term_estimate(synth):
    e = synth["settings"]["piped"]
    assert MG.need_bytes("piped", 512) == pytest.approx(e["a"] + 1.10 * (e["c"] * 128 + e["d"] * 512))
    assert MG.need_bytes("piped", 64) == pytest.approx(e["a"] + 1.10 * (e["c"] * 32 + e["d"] * 64))
    assert MG.need_bytes("piped", 0) == pytest.approx(e["a"])


def test_largest_batch_holds_for_every_smaller_batch(synth):
    for key in ("piped", "capped", "large"):
        for L in POOLS.values():
            bmax = MG.largest_batch(key, L)
            assert all(MG.need_bytes(key, B) <= L for B in range(1, min(bmax, 4096) + 1)), key


def test_negative_fitted_slopes_count_as_zero(monkeypatch):
    T = {"margin": 0.1, "settings": {"neg": {"a": 1.0 * GIB, "c": -0.01 * GIB, "d": 0.02 * GIB, "shape": {"n": 1, "chunk": 64}}}}
    monkeypatch.setattr(MG, "table", lambda: T)
    assert MG.need_bytes("neg", 32) == pytest.approx(1.0 * GIB + 1.1 * 0.02 * GIB * 32)


def test_80gb_card_balanced_accurate_128_accurate_cmb_refused(monkeypatch):
    """The fitted table on a mocked 80 GB pool (59.49 GiB): balanced and accurate are allowed up to their largest clean batch within that
    pool (B 128, 51.79 and 55.14 GiB measured) and larger batches are refused naming it; accurate_cmb's constant part alone
    exceeds the pool, so it is refused at any B."""
    monkeypatch.delenv(MG.CHECK_ENV, raising=False)
    L = POOLS["80 GB card"]
    monkeypatch.setattr(MG, "bytes_limit", lambda: int(L))
    assert MG.largest_batch("balanced", L) == 128
    MG.check("balanced", 128, "'balanced'", "gravitax.gpu_spectra")
    with pytest.raises(ValueError, match="128"):
        MG.check("balanced", 512, "'balanced'", "gravitax.gpu_spectra")
    assert MG.largest_batch("accurate", L) == 128
    MG.check("accurate", 128, "'accurate'", "gravitax.gpu_spectra")
    with pytest.raises(ValueError, match="128"):
        MG.check("accurate", 256, "'accurate'", "gravitax.gpu_spectra")
    assert MG.largest_batch("accurate_cmb", L) == 0
    with pytest.raises(ValueError, match="Not even one cosmology fits"):
        MG.check("accurate_cmb", 1, "'accurate_cmb'", "gravitax.gpu_spectra")


def test_bmax_validated_caps_the_largest_batch(monkeypatch):
    T = {"margin": 0.1, "settings": {"capd": {"a": 2.0 * GIB, "d": 0.01 * GIB, "bmax_validated": 512},
                                     "nocap": {"a": 2.0 * GIB, "d": 0.01 * GIB}}}
    monkeypatch.setattr(MG, "table", lambda: T)
    L = POOLS["141 GB card"]
    assert MG._model_largest("capd", L) > 512 and MG.largest_batch("capd", L) == 512
    assert MG.largest_batch("nocap", L) == MG._model_largest("nocap", L)
    small = 4.0 * GIB                                              # a pool where the model's own value is the lower one
    assert MG.largest_batch("capd", small) == MG._model_largest("capd", small) < 512


def test_refuses_above_bmax_validated_with_its_message(monkeypatch):
    T = {"margin": 0.1, "settings": {"capd": {"a": 2.0 * GIB, "d": 0.01 * GIB, "bmax_validated": 512}}}
    monkeypatch.setattr(MG, "table", lambda: T)
    monkeypatch.delenv(MG.CHECK_ENV, raising=False)
    monkeypatch.setattr(MG, "bytes_limit", lambda: int(POOLS["141 GB card"]))
    MG.check("capd", 512, "'capd'", "gravitax.test")
    with pytest.raises(ValueError, match="the largest batch validated for this setting, which is 512"):
        MG.check("capd", 513, "'capd'", "gravitax.test")
    monkeypatch.setenv(MG.CHECK_ENV, "0")
    MG.check("capd", 10 ** 6, "'capd'", "gravitax.test")


def test_every_entry_has_bmax_validated():
    for k, e in MG.table()["settings"].items():
        assert int(e.get("bmax_validated") or 0) >= 1, k


def test_clean_points_set_the_validated_batch_per_pool(monkeypatch):
    T = {"margin": 0.1, "settings": {"cp": {"a": 1.0 * GIB, "d": 0.01 * GIB, "bmax_validated": 256,
                                            "clean_points": [[64, int(30 * GIB)], [128, int(58 * GIB)], [256, int(70 * GIB)]]}}}
    monkeypatch.setattr(MG, "table", lambda: T)
    assert MG.validated_max("cp", 104.86 * GIB) == 256 and MG.largest_batch("cp", 104.86 * GIB) == 256
    assert MG.validated_max("cp", 59.49 * GIB) == 128 and MG.largest_batch("cp", 59.49 * GIB) == 128
    assert MG.validated_max("cp", 40 * GIB) == 64
    assert MG.validated_max("cp", 20 * GIB) == 0 and MG.largest_batch("cp", 20 * GIB) == 0
    monkeypatch.delenv(MG.CHECK_ENV, raising=False)
    monkeypatch.setattr(MG, "bytes_limit", lambda: int(20 * GIB))
    with pytest.raises(ValueError, match="Not even one cosmology fits"):
        MG.check("cp", 1, "'cp'", "gravitax.test")


def test_every_entry_has_clean_points_and_the_80gb_values_are_measured_points():
    L = POOLS["80 GB card"]
    for k, e in MG.table()["settings"].items():
        pts = e.get("clean_points") or []
        assert pts and max(b for b, _ in pts) == int(e["bmax_validated"]), k
        v = MG.largest_batch(k, L)
        assert v == 0 or any(int(p) <= L and b >= v for b, p in pts), k   # never above a clean point that fits this pool
