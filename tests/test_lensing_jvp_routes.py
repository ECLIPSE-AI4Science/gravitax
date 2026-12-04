"""Consistency of the two lensing derivative routes (gravitax/lensing_jvp.py): the batched route and the per-cosmology route give the same values and derivatives, for several random tangent directions."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from gravitax.lensing import lensing_tables  # noqa: E402
from gravitax.lensing_jvp import lens_jvp_batched, lens_jvp_per_cosmology  # noqa: E402
from gravitax.lensing_pallas import stack_tables  # noqa: E402
from tests.test_lensing_batch import toy_spectra  # noqa: E402


def test_batched_route_equals_per_cosmology_route():
    lmax, B = 800, 5
    tabs = lensing_tables(lmax)
    tabs = dict(tabs, _stack=stack_tables(tabs))
    sp = [toy_spectra(lmax, 1.0 + 0.04 * i, 1.0 - 0.05 * i) for i in range(B)]
    ells_all = jnp.asarray(sp[0][0])
    U = jnp.stack([jnp.stack([jnp.asarray(s[j]) for j in (1, 2, 3, 4)]) for s in sp])          # (B, 4, n)
    old = jax.jit(lambda u, ud: lens_jvp_per_cosmology(u, ud, ells_all, tabs, lmax, 2))
    new = jax.jit(lambda u, ud: lens_jvp_batched(u, ud, ells_all, tabs, lmax, 4,
                                                 dict(TB=256, BB=4, num_warps=4, interpret=True)))
    gen = np.random.default_rng(7)
    for _ in range(3):
        Ud = jnp.asarray(gen.standard_normal(U.shape)) * U                                  # relative tangents
        (L0, D0), (L1, D1) = old(U, Ud), new(U, Ud)
        for A0, A1, what in ((L0, L1, "value"), (D0, D1, "tangent")):
            A0, A1 = np.asarray(A0), np.asarray(A1)
            assert A0.shape == A1.shape == (B, 4, ells_all.shape[0])
            rel = np.max(np.abs(A1 - A0) / np.max(np.abs(A0), axis=2, keepdims=True), axis=(0, 2))   # per spectrum
            assert np.all(rel[:3] <= 1e-11) and rel[3] <= 5e-11, (what, rel)
