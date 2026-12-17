"""gravitax.gpu_spectra with massive neutrinos, without a GPU: the dispatch on 'mnu', the input checks, the settings' massive
options, and the output, status and float64 re-run logic with a stand-in for the massive route (no kernel builds)."""
import json
import os
import warnings

import numpy as np
import pytest

from gravitax import gpu_api as G


def _cols(B=3, mnu=0.06):
    d = {k: np.full(B, G.CENTRE[k]) for k in G.SAMPLED}
    d["mnu"] = np.full(B, mnu)
    return d


def test_mnu_settings_map():
    assert G.MASSIVE_SETTINGS == {"default": "default_massive", "balanced": "balanced_massive", "accurate_cmb": "accurate_massive_cmb"}
    assert G.MNU_RANGE == (0.0, 0.3)
    for f in G.MASSIVE_SETTINGS.values():
        assert f in G._setting_files()


@pytest.mark.parametrize("setting", ["analysis", "default_massive", "no_such"])
def test_mnu_refused_at_other_settings(setting):
    with pytest.raises(ValueError, match="not available in this release"):
        G.gpu_spectra(_cols(), setting=setting)
    assert G._ACTIVE["setting"] is None


@pytest.mark.parametrize("n", [0, 2, 4])
def test_num_massive_nu_refused(n):
    with pytest.raises(ValueError, match="not available in this release"):
        G.gpu_spectra(_cols(), num_massive_nu=n)
    with pytest.raises(ValueError):
        G.gpu_spectra({k: v for k, v in _cols().items() if k != "mnu"}, num_massive_nu=3)
    assert G._ACTIVE["setting"] is None


def test_theta_with_mnu():
    d = _cols(2)
    a = G._theta(d, mnu=True)
    b = G._theta([{k: v[i] for k, v in d.items()} for i in range(2)], mnu=True)
    for k in G.SAMPLED + ("mnu",):
        assert np.array_equal(a[k], b[k])
    assert G._has_mnu(d) and G._has_mnu([{k: v[0] for k, v in d.items()}]) and not G._has_mnu(np.zeros((2, 6)))
    with pytest.raises(ValueError, match=">= 0"):
        G._theta(_cols(2, mnu=-0.01), mnu=True)
    with pytest.raises(ValueError):
        G._theta(np.zeros((2, 7)), mnu=True)
    with pytest.raises(KeyError):
        G._theta({k: v for k, v in d.items() if k != "mnu"}, mnu=True)


def test_mnu_options_of_the_settings():
    from gravitax.gpu import mnu_e2e as ME
    from gravitax.solvers import resolve_mnu_options
    d = G._mnu_options(G.setting_environment("default_massive"))
    assert d == resolve_mnu_options(dict(ME.preset_options(), n_q=3, l_max_nu=12, trigger_ktau=20, k_fluid=0.02, nu_ur="ufa",
                                         lmax_nu_massless=15))
    assert G._mnu_options(G.setting_environment("balanced_massive")) is None
    a = G._mnu_options(G.setting_environment("accurate_massive_cmb"))
    assert a["fluid"] == "off" and a["l_max_nu"] == 50
    with pytest.raises(ValueError):
        G._mnu_options({"GX_MNU_OPTS": json.dumps({"n_q": 3}), "MNU_OPTS_JSON": json.dumps({"n_q": 4})})


@pytest.mark.parametrize("name, factor", [("default_massive", 5.0), ("balanced_massive", 1.0), ("accurate_massive_cmb", 0.001)])
def test_massive_tolerance_factors_pinned(name, factor):
    """The C_l tolerance factor each massive setting resolves to (the paper's drivers' factors); a change is deliberate."""
    assert G._mnu_tol_factor(G.setting_environment(name)) == factor


def test_massive_default_falls_back_without_float32():
    with pytest.warns(RuntimeWarning, match="balanced_massive"):
        assert G.resolve_setting("default_massive", has_float32=False) == "balanced_massive"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert G.resolve_setting("default_massive", has_float32=True) == "default_massive"
        assert G.resolve_setting("accurate_massive_cmb", has_float32=False) == "accurate_massive_cmb"


def test_status_rows():
    """Per cosmology from the per-mode window flags: status 4 alone (saves left to another launch) is not a failure; a flagged
    mode marks its cosmology only; a launch without flags counts its batch pattern; the recombination status and the Weyl table
    start mark their rows."""
    B = 3
    st4 = np.full((B, 4), 4)                                             # every mode leaves saves to launch 2: expected
    bad1 = np.zeros((B, 4), bool)
    bad1[2, 1] = True
    diag = dict(rec_status=np.array([0, 1, 0]), cl=dict(status1=st4, bad1=bad1, status2=np.zeros((B, 2), int), bad2=np.zeros((B, 2), bool),
                                                     status3=None))
    s = G._mnu_status_rows(diag, B)
    assert s.shape == (B, 3) and s[0].sum() == 0 and list(s[1]) == [1, 0, 0] and list(s[2]) == [0, 1, 0]
    diag2 = dict(cl=dict(status1=st4, pattern=dict(launch1=np.array([0, 0, 0]))), weyl=dict(status1=np.zeros((B, 2), int),
                                                                                          pattern=dict(launch1=np.array([0, 1, 0])),
                                                                                          tau_tab0=np.array([1.0, 5.0, 1.0])))
    s2 = G._mnu_status_rows(diag2, B, weyl_floor=2.0)
    assert list(s2[:, 0]) == [0, 0, 0] and list(s2[:, 1]) == [1, 1, 1] and list(s2[:, 2]) == [0, 1, 0]


def test_pattern_rows_against_counts():
    """mnu_two_launch._pattern_rows: per mode, the three checks of _pattern (planted: status 0 where the window leaves saves empty,
    status 4 where it does not, a NaN inside the window)."""
    import jax.numpy as jnp
    from gravitax.gpu import mnu_two_launch as M
    n, ns = 5, 6
    t_save = jnp.tile(jnp.linspace(1.0, 6.0, ns), (n, 1))
    t0 = jnp.full((n,), 1.0)
    t1 = jnp.asarray([6.0, 3.5, 3.5, 6.0, 3.5])                          # modes 1, 2, 4: saves after 3.5 left empty
    live = jnp.ones((n, ns), bool)
    exp = np.asarray(M._expected_nan(t_save, t0, t1, live))
    S = np.where(exp[..., None], np.nan, 1.0) * np.ones((n, ns, 2))
    status = np.where(exp.any(axis=1), 4, 0)
    rows = np.asarray(M._pattern_rows(jnp.asarray(S), t_save, t0, t1, live, jnp.asarray(status)))
    assert not rows.any()
    status[1] = 0                                                         # planted: 0 where 4 is expected
    status[3] = 4                                                         # planted: 4 where 0 is expected
    S[4, 0, 1] = np.nan                                                   # planted: a NaN inside the window
    rows = np.asarray(M._pattern_rows(jnp.asarray(S), t_save, t0, t1, live, jnp.asarray(status)))
    assert list(rows) == [False, True, False, True, True]
    counts = np.asarray(M._pattern(jnp.asarray(S), t_save, t0, t1, live, jnp.asarray(status)))
    assert counts[1] == 2 and counts[0] + counts[2] >= 1


class _FakeMS:
    """MassiveSpectra's interface: out['cl'] (8 x (B, n_l)) and out['diag']; row 1 fails unless built without variants."""
    built = []

    def __init__(self, nm, lanes, st, post, cl_tol_factor, opts, kernel_variants=None):
        self.f64 = kernel_variants == {}
        _FakeMS.built.append(dict(nm=nm, lanes=lanes, factor=cl_tol_factor, opts=opts, f64=self.f64))

    def __call__(self, th):
        B = int(np.shape(th["mnu"])[0])
        base = np.asarray(th["mnu"])[:, None] + np.arange(9)[None, :]
        cl = tuple(base * (i + 1) for i in range(8))
        st1 = np.full((B, 4), 4)                       # the real kernels' status 4 (saves left to the next launch) everywhere
        bad1 = np.zeros((B, 4), bool)
        if not self.f64 and B > 1:
            bad1[1, 0] = True                          # row 1's mode 0 disagrees with its window
        return dict(cl=cl, diag=dict(rec_status=np.zeros(B, int), cl=dict(status1=st1, bad1=bad1, status2=None, status3=None)))


def test_route_with_a_stand_in(monkeypatch):
    class _E:
        ELL_MAX = 10
        GPU_API = dict(tolerance_factor=5.0, preset_factor=0.1)

        @staticmethod
        def statics(d):
            return {"donor": d}

        @staticmethod
        def make_post(st):
            return "post"
    monkeypatch.setattr(G, "apply_setting", lambda name: G._ACTIVE.__setitem__("setting", name))
    monkeypatch.setattr(G, "_configure", lambda: _E)
    monkeypatch.setattr(G, "resolve_setting", lambda name, has_float32=None: name)
    from gravitax.gpu import mnu_e2e as ME
    monkeypatch.setattr(ME, "MassiveSpectra", _FakeMS)
    monkeypatch.setattr(G, "_INSTANCES", {})
    monkeypatch.setattr(G, "_MASSIVE_STATICS", {})
    monkeypatch.setitem(G._ACTIVE, "setting", None)
    monkeypatch.setenv("GX_TOL_FACTOR", "5")             # default_massive's, as apply_setting would put it
    monkeypatch.delenv("E2E_HIGHL", raising=False)
    _FakeMS.built.clear()
    with pytest.warns(RuntimeWarning, match="float64 kernel"):
        out = G.gpu_spectra(_cols(3), setting="default", unlensed=True)
    assert out["setting"] == "default" and out["num_massive_nu"] == 1
    assert list(out["status"]) == [0, 0, 0]                               # row 1 re-run with the float64 builds
    assert out["tt"].shape == (3, 9) and np.array_equal(out["pp"][0], (0.06 + np.arange(9)) * 4)
    assert np.array_equal(out["tt_unlensed"][0], 0.06 + np.arange(9))
    assert [b["f64"] for b in _FakeMS.built] == [False, True]
    assert _FakeMS.built[0]["factor"] == 5.0 and _FakeMS.built[1]["factor"] == 1.0   # balanced_massive's factor
    assert _FakeMS.built[0]["opts"] == _FakeMS.built[1]["opts"]
    with pytest.warns(RuntimeWarning, match="outside the supported range"):
        G.gpu_spectra(_cols(1, mnu=0.5), setting="default")
    out3 = G.gpu_spectra(_cols(1), setting="default", num_massive_nu=3)
    assert out3["num_massive_nu"] == 3 and len(G._MASSIVE_STATICS) == 1   # the shared tables are built once


# The post stage's batch chunks (out of memory: split the batch instead of failing)

def _post_fits(limit, calls):
    def post(S, pr):
        calls.append(S.shape[0])
        if S.shape[0] > limit:
            raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate 54.01GiB.")
        return S * 2.0, S + pr["x"]
    return post


def _batch(B=8):
    S = np.arange(B * 3, dtype=np.float64).reshape(B, 3)
    return S, {"x": np.arange(B, dtype=np.float64)[:, None] * 0.5}


def test_post_chunked_halves_from_the_whole_batch_when_no_chunk_is_set():
    S, pr = _batch(8)
    calls, chunks = [], {}
    out = G.post_chunked(_post_fits(2, calls), S, pr, 8, chunks, 0)
    np.testing.assert_array_equal(np.asarray(out[0]), S * 2.0)
    np.testing.assert_array_equal(np.asarray(out[1]), S + pr["x"])
    assert chunks == {8: 2} and calls == [8, 4, 2, 2, 2, 2]
    calls.clear()
    G.post_chunked(_post_fits(2, calls), S, pr, 8, chunks, 0)       # the next call at B 8 goes straight to chunks of 2
    assert calls == [2, 2, 2, 2]


def test_post_chunked_keeps_the_whole_batch_when_it_fits():
    S, pr = _batch(8)
    calls, chunks = [], {}
    G.post_chunked(_post_fits(8, calls), S, pr, 8, chunks, 0)
    assert chunks == {8: 0} and calls == [8]


@pytest.mark.parametrize("why", ["fixed chunk", "one cosmology", "other error"])
def test_post_chunked_raises(why):
    S, pr = _batch(8)
    if why == "fixed chunk":                                         # a chunk fixed for this B is not changed
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            G.post_chunked(_post_fits(2, []), S, pr, 8, {8: 4}, 0)
    elif why == "one cosmology":
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            G.post_chunked(_post_fits(0, []), S[:1], {"x": pr["x"][:1]}, 1, {}, 0)
    else:
        def post(S, pr):
            raise ValueError("not a memory error")
        with pytest.raises(ValueError):
            G.post_chunked(post, S, pr, 8, {}, 0)


@pytest.mark.skipif(os.environ.get("GRAVITAX_GPU_API_MNU_CHUNK") != "1",
                    reason="card test (GRAVITAX_GPU_API_MNU_CHUNK=1): accurate_cmb massive route at B 4, whole batch against chunks")
def test_card_post_chunks_change_the_spectra_only_at_round_off():
    # Chunking the post stage is not bitwise: XLA compiles the post for each batch size (2.5e-15 on the unlensed
    # spectra, up to 7e-11 on TE near its zeros and on the lensed spectra). The halving fallback is a safety net for memory.
    ms = G.GPUMassiveSpectra("accurate_cmb", 1)
    rng = np.random.default_rng(1)
    params = {k: np.asarray(G.CENTRE[k]) * (1 + 2e-3 * rng.uniform(-1, 1, 4)) for k in G.SAMPLED}
    params["mnu"] = np.full(4, 0.06)
    E = ms.E
    out = []
    for c in (0, 2):                                    # 0: the whole batch of 4 (fixed, so an out-of-memory error raises)
        E.post_chunks[4] = c
        out.append(ms(params, unlensed=True))
    a, b = out
    keys = [k for k in a if hasattr(a[k], "shape") and np.asarray(a[k]).dtype.kind == "f"]
    assert keys
    for k in keys:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-12 * float(np.max(np.abs(x))), err_msg=k)
