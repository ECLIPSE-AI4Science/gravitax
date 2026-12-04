"""E2E_LOS_LATE_FOLD (los_gemm._LATE_FOLD): the dense-table route of los_cl_chi_nodes with the late taper folded
into the k interpolation of the chunks it covers fully equals the masked route BITWISE, under jax.vmap over cosmologies, with chunks
below ('none'), across ('mixed') and above ('full') the taper, float32 projection with k_split (the form used for the CMB spectra)."""
import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax import los_gemm as LG  # noqa: E402

B, N, NCHI, NL, KC, NKF = 3, 12, 45, 20, 20, 55
K0, K1 = 0.055, 0.085
CHI = jnp.linspace(100.0, 1.0, NCHI)


def _inputs(seed):
    r = np.random.default_rng(seed)
    kf = np.linspace(0.01, 0.12, NKF)
    ktab = r.standard_normal((-(-NKF // KC), 4, NL, KC, NCHI)).astype(np.float32)
    S = r.standard_normal((B, 5, N, NCHI))
    Wk = r.standard_normal((NKF, N)) / np.sqrt(N)
    q = np.abs(r.standard_normal((B, NKF))) + 0.1
    keep = (r.random((B, NCHI)) < 0.7).astype(float)
    return kf, ktab, S, Wk, q, keep


def _run(kf, ktab, S, Wk, q, keep, prec, late_pp):
    f = lambda s, qq, kp: LG.los_cl_chi_nodes(s, jnp.asarray(Wk), jnp.asarray(kf), CHI, CHI, jnp.arange(NL), None, qq, KC,   # noqa: E731
                                              proj_dtype=jnp.float32, proj_precision=prec, kernel_tables=jnp.asarray(ktab),
                                              k_split=True, late_k0=K0, late_keep=kp, late_k1=K1, late_pp=late_pp)
    return [np.asarray(x) for x in jax.jit(jax.vmap(f))(jnp.asarray(S), jnp.asarray(q), jnp.asarray(keep))]


@pytest.mark.parametrize("late_pp", [False, True])
@pytest.mark.parametrize("prec", ["highest", "bf16x3"])
def test_fold_equals_masked_bitwise(prec, late_pp):
    inp = _inputs(3)
    kinds = LG.late_fold_kinds(inp[0], KC, K0, K1)
    assert kinds == ("none", "mixed", "full"), kinds
    try:
        LG._LATE_FOLD = None
        ref = _run(*inp, prec, late_pp)
        LG._LATE_FOLD = kinds
        out = _run(*inp, prec, late_pp)
    finally:
        LG._LATE_FOLD = None
    for a, b in zip(ref, out):
        assert np.array_equal(a, b), float(np.max(np.abs(a - b)) / np.max(np.abs(a)))


def test_fold_refuses_wrong_chunk_count():
    inp = _inputs(4)
    try:
        LG._LATE_FOLD = ("full",)
        with pytest.raises(ValueError, match="E2E_LOS_LATE_FOLD"):
            _run(*inp, "highest", False)
    finally:
        LG._LATE_FOLD = None
