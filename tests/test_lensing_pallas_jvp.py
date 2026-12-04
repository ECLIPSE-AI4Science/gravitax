"""Derivative of the Pallas lensing (lensing_pallas.xi_diff / xi_pallas_jvp), in Pallas interpret
mode on the CPU: the derivative of compute_lensed_cls_batch_chunked(fused=True, l_unroll={'pallas': True, ...}) must equal
the derivative of the jnp reference compute_lensed_cls, cosmology by cosmology, for random tangents of the four input spectra,
to round-off. Cases as the value tests: lmax 800 (ntheta 4096) and lmax 3500 (ntheta 8192)."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.lensing import compute_lensed_cls, compute_lensed_cls_batch_chunked, lensing_tables  # noqa: E402
from tests.test_lensing_batch import toy_spectra  # noqa: E402

KEYS = ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")


def _check(lmax, B, n_tan, TB, BB, bar=1e-11, bar_bb=5e-11):
    from gravitax.lensing_pallas import stack_tables
    tabs = lensing_tables(lmax)
    tabs = dict(tabs, _stack=stack_tables(tabs))
    sp = [toy_spectra(lmax, 1.0 + 0.04 * i, 1.0 - 0.05 * i) for i in range(B)]
    ells = sp[0][0]
    X = tuple(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4))
    f_pal = jax.jit(lambda *a: compute_lensed_cls_batch_chunked(
        ells, *a, tabs, lmax, B, fused=True, l_unroll=dict(pallas=True, TB=TB, BB=BB, interpret=True)))

    def f_ref(tt, ee, te, pp):
        L = compute_lensed_cls(ells, tt, ee, te, pp, lmax=lmax, tables=tabs)
        return tuple(L[k] for k in KEYS)
    f_ref = jax.jit(f_ref)
    rng = np.random.default_rng(lmax)
    worst = {}
    for t in range(n_tan):
        dX = tuple(jnp.asarray(rng.standard_normal(x.shape)) * x for x in X)      # relative perturbations of each spectrum
        _, got = jax.jvp(f_pal, X, dX)
        for b in range(B):
            _, ref = jax.jvp(f_ref, tuple(x[b] for x in X), tuple(d[b] for d in dX))
            for j, k in enumerate(KEYS):
                r = np.asarray(ref[j]); g = np.asarray(got[j][b])
                rel = float(np.max(np.abs(g - r)) / np.max(np.abs(r)))
                worst[k] = max(worst.get(k, 0.0), rel)
    for k, v in worst.items():
        assert v <= (bar_bb if k == "Dl_BB_lensed" else bar), (k, v, worst)
    return worst


def test_pallas_jvp_interpret_lmax800():
    _check(800, 3, 3, TB=256, BB=4)


@pytest.mark.slow
def test_pallas_jvp_interpret_lmax3500():
    _check(3500, 2, 2, TB=512, BB=2)