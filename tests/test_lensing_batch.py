"""compute_lensed_cls_batch (opt-in): the batched lensing with the cosmology axis last must equal
compute_lensed_cls, cosmology by cosmology, to round-off, on the same precomputed tables."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.lensing import compute_lensed_cls, compute_lensed_cls_batch, lensing_tables  # noqa: E402


def toy_spectra(lmax, amp, amp_pp):
    """Smooth spectra of CMB-like shape and size (muK^2; pp as [L(L+1)]^2 C_L / 2pi), for a numerical comparison only."""
    l = np.arange(2, lmax + 1, dtype=float)
    damp = np.exp(-(l / 1400.0) ** 2)
    tt = amp * (1000.0 + 5000.0 * np.exp(-((l - 220) / 120) ** 2) + 2500.0 * np.exp(-((l - 540) / 100) ** 2)
                + 2400.0 * np.exp(-((l - 810) / 110) ** 2) + 900.0 * np.cos(l / 47.0) ** 2) * damp + 30.0
    ee = amp * (0.5 + 40.0 * np.exp(-((l - 400) / 200) ** 2) * (1.0 + 0.5 * np.sin(l / 40.0))) * damp + 0.3
    te = 0.6 * np.sqrt(tt * ee) * np.cos(l / 55.0)
    pp = amp_pp * 1.4e-7 * np.sqrt(l / 50.0) / (1.0 + (l / 60.0) ** 2)
    return l, tt, ee, te, pp


@pytest.mark.parametrize("lmax", [800, 3000])
def test_batch_equals_per_cosmology(lmax):
    tabs = lensing_tables(lmax)
    amps = [(1.0, 1.0), (1.05, 1.1), (0.95, 0.9)]
    sp = [toy_spectra(lmax, a, b) for a, b in amps]
    ells = sp[0][0]
    one = [compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tabs) for s in sp]
    bat = jax.jit(lambda tt, ee, te, pp: compute_lensed_cls_batch(ells, tt, ee, te, pp, tabs, lmax=lmax))(
        *(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4)))
    for k in ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed"):
        ref = np.stack([np.asarray(o[k]) for o in one]); got = np.asarray(bat[k])
        assert got.shape == ref.shape
        scale = np.max(np.abs(ref), axis=1, keepdims=True)
        rel = np.max(np.abs(got - ref) / scale)
        assert rel <= 1e-11, (k, rel)


def test_chunked_passes_with_padding():
    """B = 5 in passes of 2 (the last pass padded) equals compute_lensed_cls cosmology by cosmology."""
    from gravitax.lensing import compute_lensed_cls_batch_chunked
    lmax = 600
    tabs = lensing_tables(lmax)
    sp = [toy_spectra(lmax, 1.0 + 0.03 * i, 1.0 - 0.04 * i) for i in range(5)]
    ells = sp[0][0]
    got = jax.jit(lambda *a: compute_lensed_cls_batch_chunked(ells, *a, tabs, lmax, 2))(
        *(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4)))
    for j, k in enumerate(("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")):
        ref = np.stack([np.asarray(compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tabs)[k]) for s in sp])
        assert np.asarray(got[j]).shape == ref.shape
        assert np.max(np.abs(np.asarray(got[j]) - ref) / np.max(np.abs(ref), axis=1, keepdims=True)) <= 1e-11, k


@pytest.mark.parametrize("lmax,theta_tile", [(800, None), (800, 256), (3000, 1024)])
def test_fused_equals_per_cosmology(lmax, theta_tile):
    """compute_lensed_cls_batch_fused (one variadic reduction over l, optional theta tiles) equals
    compute_lensed_cls cosmology by cosmology to round-off."""
    from gravitax.lensing import compute_lensed_cls_batch_fused
    tabs = lensing_tables(lmax)
    sp = [toy_spectra(lmax, a, b) for a, b in [(1.0, 1.0), (1.05, 1.1), (0.95, 0.9)]]
    ells = sp[0][0]
    one = [compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tabs) for s in sp]
    bat = jax.jit(lambda tt, ee, te, pp: compute_lensed_cls_batch_fused(ells, tt, ee, te, pp, tabs, lmax=lmax,
                                                                         theta_tile=theta_tile))(
        *(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4)))
    for k in ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed"):
        ref = np.stack([np.asarray(o[k]) for o in one]); got = np.asarray(bat[k])
        assert got.shape == ref.shape
        rel = np.max(np.abs(got - ref) / np.max(np.abs(ref), axis=1, keepdims=True))
        assert rel <= 1e-11, (k, rel)


def test_fused_chunked_passes_with_padding():
    from gravitax.lensing import compute_lensed_cls_batch_chunked
    lmax = 600
    tabs = lensing_tables(lmax)
    sp = [toy_spectra(lmax, 1.0 + 0.03 * i, 1.0 - 0.04 * i) for i in range(5)]
    ells = sp[0][0]
    args = tuple(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4))
    ref = jax.jit(lambda *a: compute_lensed_cls_batch_chunked(ells, *a, tabs, lmax, 2))(*args)
    got = jax.jit(lambda *a: compute_lensed_cls_batch_chunked(ells, *a, tabs, lmax, 2, fused=True, theta_tile=1024))(*args)
    for j in range(4):
        r = np.asarray(ref[j])
        assert np.max(np.abs(np.asarray(got[j]) - r) / np.max(np.abs(r), axis=1, keepdims=True)) <= 1e-11, j


@pytest.mark.parametrize("lmax,unroll", [(800, 8), (3000, 16)])
def test_lloop_equals_per_cosmology(lmax, unroll):
    """compute_lensed_cls_batch_fused(l_unroll=U) (the sums as a loop over l) equals compute_lensed_cls
    cosmology by cosmology to round-off; lmax + 1 not a multiple of U exercises the zero padding."""
    from gravitax.lensing import compute_lensed_cls_batch_fused
    tabs = lensing_tables(lmax)
    sp = [toy_spectra(lmax, a, b) for a, b in [(1.0, 1.0), (1.05, 1.1), (0.95, 0.9)]]
    ells = sp[0][0]
    one = [compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tabs) for s in sp]
    bat = jax.jit(lambda tt, ee, te, pp: compute_lensed_cls_batch_fused(ells, tt, ee, te, pp, tabs, lmax=lmax,
                                                                         l_unroll=unroll))(
        *(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4)))
    for k in ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed"):
        ref = np.stack([np.asarray(o[k]) for o in one]); got = np.asarray(bat[k])
        rel = np.max(np.abs(got - ref) / np.max(np.abs(ref), axis=1, keepdims=True))
        assert rel <= 1e-11, (k, rel)


def test_pallas_kernel_interpret_equals_per_cosmology():
    """lensing_pallas.xi_pallas (the l sums as one Pallas kernel), run in interpret mode on the CPU, through
    compute_lensed_cls_batch_chunked: equal to compute_lensed_cls cosmology by cosmology to round-off; B = 5 in passes
    of 4 with tiles of 4 cosmologies exercises the pass padding and the kernel's own column padding."""
    from gravitax.lensing import compute_lensed_cls_batch_chunked
    from gravitax.lensing_pallas import stack_tables
    lmax = 600
    tabs = lensing_tables(lmax)
    tabs = dict(tabs, _stack=stack_tables(tabs))
    sp = [toy_spectra(lmax, 1.0 + 0.03 * i, 1.0 - 0.04 * i) for i in range(5)]
    ells = sp[0][0]
    got = compute_lensed_cls_batch_chunked(ells, *(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4)), tabs, lmax, 4,
                                           fused=True, l_unroll=dict(pallas=True, TB=64, BB=4, interpret=True))
    for j, k in enumerate(("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")):
        ref = np.stack([np.asarray(compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tabs)[k]) for s in sp])
        assert np.max(np.abs(np.asarray(got[j]) - ref) / np.max(np.abs(ref), axis=1, keepdims=True)) <= 1e-11, k


def test_pallas_kernel_recurrence_interpret():
    """xi_pallas(rec=True) (exp(-l(l+1) sigma^2/4) by recurrence in l, exact restart every 8), interpret mode:
    compute_lensed_cls to <= 1e-11 in TT, EE, TE; BB to <= 5e-11 of its maximum."""
    from gravitax.lensing import compute_lensed_cls_batch_chunked
    from gravitax.lensing_pallas import stack_tables
    lmax = 600
    tabs = lensing_tables(lmax)
    tabs = dict(tabs, _stack=stack_tables(tabs))
    sp = [toy_spectra(lmax, 1.0 + 0.03 * i, 1.0 - 0.04 * i) for i in range(3)]
    ells = sp[0][0]
    got = compute_lensed_cls_batch_chunked(ells, *(jnp.stack([s[j] for s in sp]) for j in (1, 2, 3, 4)), tabs, lmax, 4,
                                           fused=True, l_unroll=dict(pallas=True, TB=64, BB=4, interpret=True, rec=True))
    for j, k in enumerate(("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")):
        ref = np.stack([np.asarray(compute_lensed_cls(ells, s[1], s[2], s[3], s[4], lmax=lmax, tables=tabs)[k]) for s in sp])
        bar = 5e-11 if k == "Dl_BB_lensed" else 1e-11
        assert np.max(np.abs(np.asarray(got[j]) - ref) / np.max(np.abs(ref), axis=1, keepdims=True)) <= bar, k
