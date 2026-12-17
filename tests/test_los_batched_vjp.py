"""Reverse mode of the batched line-of-sight step (gravitax/los_batched_vjp.py): dot tests against los_batched's jvp
(<Ibar, dI> = <sbar, ds> + <qbar, dq>) and equality with JAX's own reverse mode of the primal, on the stand-in grids of
test_los_batched_jvp.py."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.los_batched import los_cl_chi_nodes_jvp  # noqa: E402
from gravitax.los_batched_vjp import los_cl_chi_nodes_vjp  # noqa: E402
from gravitax.los_gemm import los_kernel_tables  # noqa: E402
from tests.test_los_batched_jvp import _bessel, _case  # noqa: E402

CHUNK = 50          # 203 fine k: 5 chunks, the last one padded


def _late(B, n_chi, seed=3):
    keep = jnp.asarray((np.random.default_rng(seed).uniform(size=(B, n_chi)) > 0.3).astype(np.float64))
    return (0.01, 0.03, False), keep


def _dot_case(B=2, kernel_tables=False, late=False, seed=0, **proj):
    kf, chi, w, Wk, s, ds, ells, q, dq = _case(B=B, n_t=1, n_d=1, seed=seed)
    kt = los_kernel_tables(kf, chi, w, ells, _bessel, CHUNK, proj.get("proj_dtype")) if kernel_tables else None
    lt, keep = _late(B, chi.shape[0]) if late else (None, None)
    kw = dict(kernel_tables=kt, late=lt, keep=keep, **proj)
    Ibar = jnp.asarray(np.random.default_rng(seed + 7).standard_normal((B, 4, ells.shape[0])))
    _, dI = los_cl_chi_nodes_jvp(s, ds, Wk, kf, chi, w, ells, _bessel, q, dq, CHUNK, **kw)
    sbar, qbar = los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, **kw)
    lhs = float(jnp.sum(Ibar * dI[:, 0]))
    rhs = float(jnp.sum(sbar * ds[:, 0]) + jnp.sum(qbar * dq[:, 0]))
    scale = float(jnp.sum(jnp.abs(Ibar * dI[:, 0])))
    return lhs, rhs, scale, (s, q, Ibar, sbar, qbar, kf, chi, w, Wk, ells, kw)


@pytest.mark.parametrize("kernel_tables,late", [(False, False), (True, False), (False, True), (True, True)])
def test_dot_float64(kernel_tables, late):
    lhs, rhs, scale, _ = _dot_case(kernel_tables=kernel_tables, late=late)
    assert abs(lhs - rhs) <= 1e-13 * scale, (lhs, rhs, scale)


def test_equals_jax_reverse_of_primal():
    _, _, _, (s, q, Ibar, sbar, qbar, kf, chi, w, Wk, ells, kw) = _dot_case(late=True)
    B = s.shape[0]
    zt, zd = jnp.zeros((B, 0) + s.shape[1:]), jnp.zeros((B, 0, q.shape[1]))
    prim = lambda s_, q_: los_cl_chi_nodes_jvp(s_, zt, Wk, kf, chi, w, ells, _bessel, q_, zd, CHUNK, **kw)[0]
    _, pull = jax.vjp(prim, s, q)
    s0, q0 = pull(Ibar)
    for a, b in ((sbar, s0), (qbar, q0)):
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-12 * float(jnp.max(jnp.abs(b)))


def test_float32_highest_matches_float64():
    *_, (s, q, Ibar, sbar64, qbar64, kf, chi, w, Wk, ells, kw) = _dot_case(kernel_tables=True)
    kt32 = los_kernel_tables(kf, chi, w, ells, _bessel, CHUNK, jnp.float32)
    sbar, qbar = los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, proj_dtype=jnp.float32,
                                      proj_precision="highest", kernel_tables=kt32)
    assert sbar.dtype == jnp.float64
    for a, b in ((sbar, sbar64), (qbar, qbar64)):
        assert float(jnp.max(jnp.abs(a - b))) <= 3e-5 * float(jnp.max(jnp.abs(b)))


def test_bf16x3_one_cosmology_padded():
    """B = 1 with bf16x3: a zero cosmology keeps two columns; the result agrees with float64 at the bf16x3 level."""
    lhs, rhs, scale, (s, q, Ibar, sbar64, qbar64, kf, chi, w, Wk, ells, kw) = _dot_case(B=1)
    sbar, qbar = los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, proj_dtype=jnp.float32,
                                      proj_precision="bf16x3")
    assert sbar.shape == sbar64.shape and qbar.shape == qbar64.shape
    for a, b in ((sbar, sbar64), (qbar, qbar64)):
        assert float(jnp.max(jnp.abs(a - b))) <= 2e-2 * float(jnp.max(jnp.abs(b)))
    with pytest.raises(ValueError):
        los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, proj_precision="bf16x3")


def test_stored_transfers_equal_recompute_and_primal():
    """los_cl_chi_nodes_fwd: I equal to los_batched's primal; the VJP from its stored transfers equal to the recomputing VJP."""
    from gravitax.los_batched_vjp import los_cl_chi_nodes_fwd
    _, _, _, (s, q, Ibar, sbar, qbar, kf, chi, w, Wk, ells, kw) = _dot_case(late=True, kernel_tables=True)
    B = s.shape[0]
    zt, zd = jnp.zeros((B, 0) + s.shape[1:]), jnp.zeros((B, 0, q.shape[1]))
    I0 = los_cl_chi_nodes_jvp(s, zt, Wk, kf, chi, w, ells, _bessel, q, zd, CHUNK, **kw)[0]
    I1, tr = los_cl_chi_nodes_fwd(s, Wk, kf, chi, w, ells, _bessel, q, CHUNK, **kw)
    assert float(jnp.max(jnp.abs(I1 - I0))) <= 1e-13 * float(jnp.max(jnp.abs(I0)))
    sb2, qb2 = los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, transfers=tr, **kw)
    for a, b in ((sb2, sbar), (qb2, qbar)):
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-13 * float(jnp.max(jnp.abs(b)))


def test_stored_transfers_one_cosmology_bf16x3():
    """B = 1 with bf16x3: los_cl_chi_nodes_fwd pads inside; I at the bf16x3 level of the float64 primal; the VJP from the stored
    transfers equals the recomputing bf16x3 VJP."""
    from gravitax.los_batched_vjp import los_cl_chi_nodes_fwd
    _, _, _, (s, q, Ibar, sbar64, qbar64, kf, chi, w, Wk, ells, kw) = _dot_case(B=1)
    kw32 = dict(proj_dtype=jnp.float32, proj_precision="bf16x3")
    I1, tr = los_cl_chi_nodes_fwd(s, Wk, kf, chi, w, ells, _bessel, q, CHUNK, **kw32)
    I0, _ = los_cl_chi_nodes_fwd(s, Wk, kf, chi, w, ells, _bessel, q, CHUNK)
    assert I1.shape == I0.shape == (1, 4, ells.shape[0]) and tr[0].shape[1] == 1
    assert float(jnp.max(jnp.abs(I1 - I0))) <= 2e-2 * float(jnp.max(jnp.abs(I0)))
    sb_r, qb_r = los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, **kw32)
    sb_t, qb_t = los_cl_chi_nodes_vjp(s, Ibar, Wk, kf, chi, w, ells, _bessel, q, CHUNK, transfers=tr, **kw32)
    for a, b in ((sb_t, sb_r), (qb_t, qb_r)):
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-6 * float(jnp.max(jnp.abs(b)))
