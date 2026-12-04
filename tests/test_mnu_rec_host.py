"""mnu_e2e.MassiveSpectra(rec_device='cpu'): the recombination kernel of the massive build on the host, the rest of the pre on the device.

On the CPU build the two placements differ only by the jit split (recombination kernel in
its own jit, then rec_post and the pre body in another, against ONE jit): every pre output agrees to round-off and both
report recombination status 0. Also:
  - the C_l post gets the scale factor at the saves (column 0 of the source table) exactly when E2E_LOS_LATE_TAPER is on
    (e2e_kernel.make_post reads pr['src'][..., 0] then), and the unchanged keys otherwise.
P(k) problem for the pre comparison (the C_l problem needs e2e_kernel at the preset's settings; its pre body is the same code with
another table). Skipped when gradsolve's CUDA-module package is not importable.
"""
import numpy as np
import pytest

pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax.gpu import mnu_e2e as ME  # noqa: E402

TH = dict(omega_b_h2=[0.02237, 0.0226], omega_c_h2=[0.1200, 0.118], h=[0.6736, 0.68], n_s=[0.9649, 0.97],
          A_s=[2.1e-9, 2.05e-9], tau_reion=[0.0544, 0.06], mnu=[0.06, 0.12])


@pytest.fixture(scope="module")
def routes():
    th = {k: jnp.asarray(v, jnp.float64) for k, v in TH.items()}
    ms_d = ME.MassiveSpectra(1, lanes=("pk",), device="cpu", rec="gpu", pre_device="gpu", rec_device=None)
    ms_h = ME.MassiveSpectra(1, lanes=("pk",), device="cpu", rec="gpu", pre_device="gpu", rec_device="cpu")
    yield dict(th=th, ms_d=ms_d, ms_h=ms_h, d=ms_d.pre(th), h=ms_h.pre(th))


def test_statuses_zero(routes):
    for k in ("d", "h"):
        assert np.all(np.asarray(routes[k]["rec_status"]) == 0)


def test_pre_outputs_equal_to_round_off(routes):
    d, h = routes["d"]["pk"], routes["h"]["pk"]
    assert set(d) == set(h)
    worst = {}
    for k in d:
        a, b = np.asarray(d[k], dtype=np.float64), np.asarray(h[k], dtype=np.float64)
        assert a.shape == b.shape, k
        scale = np.max(np.abs(a))
        worst[k] = float(np.max(np.abs(a - b)) / scale) if scale > 0 else float(np.max(np.abs(b)))
    print({k: f"{v:.2e}" for k, v in worst.items()})
    bad = {k: v for k, v in worst.items() if v > 1e-9}
    assert not bad, bad


def test_check_records_the_host_build(routes):
    rk = routes["ms_h"].check["rec_kernel"]
    assert rk["device"] == "cpu (rec_device)" and rk["residual_check"] == "componentwise"
    assert "device" not in routes["ms_d"].check["rec_kernel"]            # the default record is unchanged


def test_rec_device_needs_gpu_rec_and_gpu_pre():
    with pytest.raises(AssertionError, match="rec_device='cpu'"):
        ME.MassiveSpectra(1, lanes=("pk",), device="cpu", rec="segscan", rec_device="cpu")
    with pytest.raises(AssertionError, match="rec_device='cpu'"):
        ME.MassiveSpectra(1, lanes=("pk",), device="cpu", rec="gpu", pre_device="cpu", rec_device="cpu")


def test_tangent_mode_refuses_rec_device(routes):
    with pytest.raises(NotImplementedError, match="not available in this release"):
        routes["ms_h"].pre_tangents(routes["th"], ME.KDIRS)


class _E:
    def __init__(self, late):
        self.LATE_K0 = late

    @staticmethod
    def post_chunked(post, S, pr, B):
        return post(S, pr)


def _post_keys(late):
    seen = {}
    ms = ME.MassiveSpectra.__new__(ME.MassiveSpectra)
    ms.E, ms.lanes = _E(late), ("cl",)
    ms.post_cl = lambda S, pr: seen.update(pr) or (S,)
    B, n = 2, 5
    pr = dict(cl={k: jnp.zeros((B, n)) for k in ME.CL_POST_KEYS}, rec_status=None)
    pr["cl"]["src"] = jnp.arange(B * n * 7, dtype=jnp.float64).reshape(B, n, 7)
    pr["cl"]["t_save"] = jnp.zeros((B, n))
    out = ms.post(pr, dict(cl=dict(S=jnp.zeros((B, 3)))))
    assert len(out["cl"]) == 1
    return seen


def test_post_gets_the_scale_factor_only_with_the_late_taper():
    off = _post_keys(None)
    assert set(off) == set(ME.CL_POST_KEYS)
    on = _post_keys(0.02)
    assert set(on) == set(ME.CL_POST_KEYS) | {"src"}
    assert on["src"].shape == (2, 5, 1)
    np.testing.assert_array_equal(np.asarray(on["src"][..., 0]), np.arange(2 * 5 * 7, dtype=np.float64).reshape(2, 5, 7)[..., 0])
