"""los_kernel_groups' keep map computed per slice of rows equals the whole-chunk computation it replaces,
bitwise: same groups, same blocks, for float32 and float64 tables, with and without the lensing-potential groups (phi_full)."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from gravitax import los_gemm as LG


def _reference(kernel_tables, n_groups, eps, min_cols, t_max_chunks=None, phi_full=False):
    """The pre-fix los_kernel_groups (7e6cb433): the float64 magnitudes of the whole chunk at once."""
    blocks, meta, pblocks, pmeta = [], [], [], []
    for c in range(kernel_tables.shape[0]):
        K = kernel_tables[c]
        n_l, n_chi = K.shape[1], K.shape[3]
        A = jnp.abs(K.astype(jnp.float64) if K.dtype != jnp.float64 else K)
        row = jnp.max(A, axis=(2, 3), keepdims=True)
        keep = np.asarray(jnp.any(A > eps * row, axis=(0, 2)))
        if t_max_chunks is not None:
            keep = keep.copy(); keep[:, int(t_max_chunks[c]):] = False
        groups = LG._col_groups(keep, n_chi, n_groups, min_cols)
        blocks.append(tuple(K[:, a:b, :, lo:hi] for (a, b, lo, hi) in groups if hi > lo)); meta.append(tuple(groups))
        if phi_full:
            if int(t_max_chunks[c]) < n_chi:
                kp = np.asarray(jnp.any(A[0] > eps * row[0], axis=1))
                pg = LG._col_groups(kp, n_chi, n_groups, min_cols)
                pblocks.append(tuple(K[0, a:b, :, lo:hi] for (a, b, lo, hi) in pg if hi > lo)); pmeta.append(tuple(pg))
            else:
                pblocks.append(()); pmeta.append(None)
    return blocks, meta, pblocks, pmeta


def _tables(dtype, seed=0, nc=3, n_l=23, kc=6, n_chi=90):
    rng = np.random.default_rng(seed)
    t = np.arange(n_chi)
    # rows whose kernels decay over chi at row-dependent rates, spanning many orders of magnitude, plus exact zeros and denormals
    K = rng.standard_normal((nc, 4, n_l, kc, n_chi)) * np.exp(-((t[None, None, None, None, :] - 3.0 * np.arange(n_l)[None, None, :, None, None]) / 6.0) ** 2 * 3.0)
    K[:, :, 5] = 0.0
    K[:, 1, 7, :, :40] = 1e-310
    return jnp.asarray(K, dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("eps", [1e-12, 1e-3])
@pytest.mark.parametrize("rows", [5, 32])
def test_keep_per_row_slice_is_bitwise_the_whole_chunk(monkeypatch, dtype, eps, rows):
    monkeypatch.setattr(LG, "_KEEP_ROWS", rows)
    kt = _tables(dtype)
    kg = LG.los_kernel_groups(kt, n_groups=3, eps=eps, min_cols=8)
    rb, rm, _, _ = _reference(kt, 3, eps, 8)
    assert kg.meta == tuple(rm)
    for a, b in zip(kg.blocks, rb):
        assert len(a) == len(b) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


def test_phi_full_groups_are_bitwise_the_whole_chunk(monkeypatch):
    monkeypatch.setattr(LG, "_KEEP_ROWS", 4)
    kt = _tables(jnp.float32, seed=1)
    t_max = [90, 50, 30]
    kg = LG.los_kernel_groups(kt, n_groups=2, eps=1e-6, min_cols=8, t_max_chunks=t_max, phi_full=True)
    rb, rm, rpb, rpm = _reference(kt, 2, 1e-6, 8, t_max_chunks=t_max, phi_full=True)
    assert kg.meta == tuple(rm) and kg.pmeta == tuple(rpm)
    for a, b in zip(kg.pblocks, rpb):
        assert len(a) == len(b) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b))


def test_keep_rows_never_forms_the_whole_chunk_in_float64():
    """The keep map's float64 work is per slice of _KEEP_ROWS rows: the compiled helper takes a slice, not the chunk."""
    kt = _tables(jnp.float32, n_l=70)
    seen = []
    orig = LG._keep_rows
    LG._keep_rows = lambda Ks, eps: (seen.append(Ks.shape), orig(Ks, eps))[1]
    try:
        LG.los_kernel_groups(kt, n_groups=2, eps=1e-12, min_cols=8)
    finally:
        LG._keep_rows = orig
    assert seen and max(s[1] for s in seen) <= LG._KEEP_ROWS
