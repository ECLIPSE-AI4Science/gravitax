"""The massive pre stage's recombination tangent kernel on host threads, the rest of
the pre (rec_post, the bodies and their jvp) on the pre device. On a CPU-only machine both devices are the CPU, so the split path must give
the default path's numbers: make_pre_tangents_rec's primal_rest after rec_tan equals primal (the same arithmetic), and
MassiveSpectra._tan_setup / _pre_tangents_batch take the split only when the knob is set."""
import inspect

import numpy as np
import pytest

pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
import gravitax.gpu.e2e_kernel as E  # noqa: E402
from gravitax.gpu import mnu_e2e as ME  # noqa: E402


def test_knob_parse():
    assert ME._pre_rec_host({}) is False and ME._pre_rec_host({"MNU_PRE_REC_HOST": "0"}) is False
    assert ME._pre_rec_host({"MNU_PRE_REC_HOST": "1"}) is True
    with pytest.raises(ValueError, match="MNU_PRE_REC_HOST"):
        ME._pre_rec_host({"MNU_PRE_REC_HOST": "yes"})


def test_wiring_in_source():
    """The split is taken only with the knob (and a recombination direction)."""
    s = inspect.getsource(ME.MassiveSpectra._tan_setup)
    assert "hyb = _pre_rec_host() and bool(rk)" in s and 't["pre_rec_host"], t["pre_rec_rest"]' in s
    b = inspect.getsource(ME.MassiveSpectra._pre_tangents_batch)
    assert b.index('"pre_rec_host" in t') < b.index('t["pre_rec"](th)')


@pytest.mark.slow
def test_split_equals_one_jit_primal():
    """primal_rest(th, *rec_tan(th)[:3]) == primal(th)[:3] for a 2-cosmology batch (both on the CPU here)."""
    opts = ME.preset_options()
    base = ME.base_params(1)
    kc = np.array([0.01, 0.1])
    chi = jnp.asarray(np.linspace(14200.0, 6000.0, 48))
    body = ME.make_pre_cl_rd(base, kc, np.maximum(np.minimum(0.001 / kc, 0.1), 1e-5), chi, dead_scale=300.0,
                             n_q=opts["n_q"], l_max_nu=opts["l_max_nu"])
    th = {kk: jnp.full((2,), float(v)) for kk, v in ME.FID.items()}
    th["omega_c_h2"] = th["omega_c_h2"] * jnp.asarray([1.0, 1.02])
    kd = ("omega_b_h2", "omega_c_h2", "h")
    rec = ME.make_rec_massive(base, "cpu", E.REC_RTOL, E.REC_ATOL)
    rk = tuple(d for d in kd if d in ME.REC_KDIRS)
    rec_tan = ME.make_rec_massive_tangents(base, "cpu", E.REC_RTOL, E.REC_ATOL, rk, handle=rec.handle)
    f_p, f_t = ME.make_pre_tangents_rec({"cl": body}, base, rec_tan, kd)
    p1, ys1, ysd1, st1, tst1 = jax.jit(f_p)(th)
    rp, ys, dys, st, tst = jax.jit(rec_tan)(th)
    p2, ys2, ysd2 = jax.jit(f_p.rest)(th, rp, ys, dys)
    np.testing.assert_array_equal(np.asarray(st1), np.asarray(st))
    np.testing.assert_allclose(np.asarray(ys2), np.asarray(ys1), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(ysd2), np.asarray(ysd1), rtol=1e-12, atol=0)
    for kk in p1["cl"]:
        a, b = np.asarray(p1["cl"][kk]), np.asarray(p2["cl"][kk])
        if a.dtype == bool:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(b, a, rtol=1e-11, atol=1e-300, err_msg=kk)
    d1 = jax.jit(f_t)(th, ys1, ysd1)["cl"]
    d2 = jax.jit(f_t)(th, ys2, ysd2)["cl"]
    for kk in d1:
        np.testing.assert_allclose(np.asarray(d2[kk]), np.asarray(d1[kk]), rtol=1e-11, atol=1e-300, err_msg=kk)
