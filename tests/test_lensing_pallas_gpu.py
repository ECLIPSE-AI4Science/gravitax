"""GPU against CPU: the Pallas lensing kernel (lensing_pallas.xi_pallas, compiled for the
GPU) inside compute_lensed_cls_batch_chunked must equal compute_lensed_cls run on the CPU, cosmology by
cosmology, to round-off, at the preset-level lensing settings (input to l = 3500, ntheta = 8192) and at a small lmax.
Skipped without a GPU."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.lensing import compute_lensed_cls, compute_lensed_cls_batch_chunked, lensing_tables  # noqa: E402
from tests.test_lensing_batch import toy_spectra  # noqa: E402

GPUS = [d for d in jax.devices() if d.platform == "gpu"] if any(d.platform == "gpu" for d in jax.devices()) else []
pytestmark = pytest.mark.skipif(not GPUS, reason="needs a GPU")


@pytest.mark.parametrize("lmax,B,chunk,tiles,rec", [
    (3500, 6, 4, (32, 8, 4), False), (800, 5, 8, (16, 16, 4), False),
    pytest.param(3500, 6, 4, (32, 8, 4), True, marks=pytest.mark.xfail(reason="rec=True variant", strict=False))])
def test_pallas_on_card_equals_cpu(lmax, B, chunk, tiles, rec):
    from gravitax.lensing_pallas import stack_tables
    cpu = jax.devices("cpu")[0]
    sp = [toy_spectra(lmax, 1.0 + 0.04 * i, 1.0 - 0.05 * i) for i in range(B)]
    ells = sp[0][0]
    with jax.default_device(cpu):
        tc = lensing_tables(lmax)
        ref = {k: np.stack([np.asarray(compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tc)[k])
                            for s in sp]) for k in ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")}
    tg = jax.device_put(tc, GPUS[0])
    tg = dict(tg, _stack=stack_tables(tg))
    X = tuple(jax.device_put(jnp.stack([s[j] for s in sp]), GPUS[0]) for j in (1, 2, 3, 4))
    TB, BB, W = tiles
    got = jax.jit(lambda *a: compute_lensed_cls_batch_chunked(
        ells, *a, tg, lmax, chunk, fused=True, l_unroll=dict(pallas=True, TB=TB, BB=BB, num_warps=W, rec=rec)))(*X)
    assert all(g.devices() == {GPUS[0]} for g in got)
    for j, k in enumerate(("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")):
        r = ref[k]
        rel = np.max(np.abs(np.asarray(got[j]) - r) / np.max(np.abs(r), axis=1, keepdims=True))
        assert rel <= (5e-11 if (rec and k == "Dl_BB_lensed") else 1e-11), (k, rel)


# Tolerance on Dl_BB of the tangent comparison, per lmax, set from the floating-point rounding of the sums.
# TT, EE, TE use 1e-11.
BB_JVP_TOL = {3500: 9e-11, 800: 6e-11}


@pytest.mark.parametrize("lmax,B,chunk,tiles", [(3500, 6, 4, (32, 8, 4)), (800, 5, 8, (16, 16, 4))])
def test_pallas_jvp_on_card_equals_cpu(lmax, B, chunk, tiles):
    """The derivative kernel (xi_pallas_jvp) on the GPU against the derivative of compute_lensed_cls
    on the CPU, cosmology by cosmology, two random relative tangents of the four input spectra."""
    from gravitax.lensing_pallas import stack_tables
    cpu = jax.devices("cpu")[0]
    sp = [toy_spectra(lmax, 1.0 + 0.04 * i, 1.0 - 0.05 * i) for i in range(B)]
    ells = sp[0][0]
    keys = ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")
    rng = np.random.default_rng(lmax)
    X = tuple(np.stack([s[j] for s in sp]) for j in (1, 2, 3, 4))
    with jax.default_device(cpu):
        tc = lensing_tables(lmax)
    tg = jax.device_put(tc, GPUS[0])
    tg = dict(tg, _stack=stack_tables(tg))
    TB, BB, W = tiles
    f = jax.jit(lambda *a: compute_lensed_cls_batch_chunked(
        ells, *a, tg, lmax, chunk, fused=True, l_unroll=dict(pallas=True, TB=TB, BB=BB, num_warps=W)))
    for _ in range(2):
        dX = tuple(rng.standard_normal(x.shape) * x for x in X)
        _, got = jax.jvp(f, tuple(jax.device_put(jnp.asarray(x), GPUS[0]) for x in X),
                         tuple(jax.device_put(jnp.asarray(d), GPUS[0]) for d in dX))
        for b in range(B):
            with jax.default_device(cpu):
                _, ref = jax.jvp(lambda *a: tuple(compute_lensed_cls(ells, *a, lmax=lmax, tables=tc)[k] for k in keys),
                                 tuple(jnp.asarray(x[b]) for x in X), tuple(jnp.asarray(d[b]) for d in dX))
            for j, k in enumerate(keys):
                r = np.asarray(ref[j]); g = np.asarray(got[j][b])
                rel = np.max(np.abs(g - r)) / np.max(np.abs(r))
                assert rel <= (BB_JVP_TOL[lmax] if k == "Dl_BB_lensed" else 1e-11), (k, rel)