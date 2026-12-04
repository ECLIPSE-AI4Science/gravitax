"""los_gemm.los_cl_chi_nodes (opt-in E2E_LOS_CL): the k integrals summed chunk by chunk inside the
shared-chi line of sight must equal los_transfer_chi_nodes followed by assembly's Simpson integral in ln k, to round-off,
with and without precomputed kernel tables, in float64 and in the float32 projection."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from gravitax.assembly import _simpson_integrate  # noqa: E402
from gravitax.los_gemm import (chi_simpson_weights, k_simpson_weights, los_cl_chi_nodes, los_kernel_tables,  # noqa: E402
                                los_transfer_chi_nodes)


def _bessel(x, il):   # any smooth stand-in: the identity under test does not depend on the evaluator
    return jnp.sin(x + 0.3 * il) / (1.0 + x), jnp.cos(0.5 * x + il) / (1.0 + x)


def _case(n_kf=257, n_ode=17, n_chi=61, n_l=9, seed=0):
    gen = np.random.default_rng(seed)
    kf = jnp.asarray(np.geomspace(1e-3, 0.3, n_kf))
    chi = jnp.asarray(np.linspace(14000.0, 10.0, n_chi))
    Wk = jnp.asarray(gen.standard_normal((n_kf, n_ode)) / n_ode)
    s = jnp.asarray(gen.standard_normal((5, n_ode, n_chi)))
    ells = jnp.asarray(np.linspace(2.0, 400.0, n_l))
    wkPk = k_simpson_weights(jnp.log(kf)) * jnp.asarray(2e-9 * (np.asarray(kf) / 0.05) ** -0.035)
    return kf, chi, chi_simpson_weights(chi), Wk, s, ells, wkPk


@pytest.mark.parametrize("tables", [False, True])
@pytest.mark.parametrize("proj", [None, "f32"])
def test_los_cl_equals_transfer_then_simpson(tables, proj):
    kf, chi, w, Wk, s, ells, wkPk = _case()
    chunk = 50                                   # 257 fine k: 6 chunks, the last one padded
    pdt = jnp.float32 if proj else None
    prec = "highest" if proj else None
    kt = los_kernel_tables(kf, chi, w, ells, _bessel, chunk, pdt) if tables else None
    T, E, P = los_transfer_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, chunk, proj_dtype=pdt, proj_precision=prec,
                                     kernel_tables=kt)
    Pk = wkPk / k_simpson_weights(jnp.log(kf))
    lnk = jnp.log(kf)
    ref = [_simpson_integrate(Pk * A, lnk, axis=1) for A in (T * T, E * E, T * E, P * P)]
    got = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, wkPk, chunk, proj_dtype=pdt, proj_precision=prec,
                           kernel_tables=kt)
    for r, g in zip(ref, got):
        r, g = np.asarray(r), np.asarray(g)
        assert g.shape == r.shape == (ells.shape[0],)
        assert np.max(np.abs(g - r)) <= 1e-12 * np.max(np.abs(r)), np.max(np.abs(g - r)) / np.max(np.abs(r))


def test_k_simpson_weights_reproduce_simpson():
    gen = np.random.default_rng(1)
    for n in (10, 11):                            # even n ends with a trapezoid panel
        x = jnp.asarray(np.sort(gen.uniform(0, 3, n)))
        y = jnp.asarray(gen.standard_normal((4, n)))
        np.testing.assert_allclose(np.asarray(y @ k_simpson_weights(x)), np.asarray(_simpson_integrate(y, x, axis=1)),
                                   rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("n_groups", [1, 3])
def test_los_cl_kernel_groups(n_groups):
    """KernelGroups (non-negligible blocks of the hoisted kernels) give the dense tables' integrals to round-off when
    the cut drops only exact zeros, and the cut really drops columns when the kernels vanish on part of the chi range."""
    from gravitax.los_gemm import los_kernel_groups

    def bessel_cut(x, il):   # vanishes for x < 300 (il + 1): a staircase in (multipole, chi) like j_l(k chi)
        on = x > 300.0 * (il + 1)
        return jnp.where(on, jnp.sin(x + 0.3 * il) / (1.0 + x), 0.0), jnp.where(on, jnp.cos(0.5 * x + il) / (1.0 + x), 0.0)
    kf, chi, w, Wk, s, ells, wkPk = _case(n_kf=203, n_chi=80)
    kf = kf * 30.0                                  # x = k chi from ~0.3 to ~1e5: the cut bites in the low-k chunks
    wkPk = k_simpson_weights(jnp.log(kf)) * jnp.ones_like(kf)
    chunk = 40
    kt = los_kernel_tables(kf, chi, w, ells, bessel_cut, chunk, None)
    kg = los_kernel_groups(kt, n_groups=n_groups, eps=0.0)
    ref = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, bessel_cut, wkPk, chunk, kernel_tables=kt)
    got = jax.jit(lambda s_, g_: los_cl_chi_nodes(s_, Wk, kf, chi, w, ells, bessel_cut, wkPk, chunk, kernel_tables=g_))(s, kg)
    for r, g in zip(ref, got):
        r, g = np.asarray(r), np.asarray(g)
        assert np.max(np.abs(g - r)) <= 1e-12 * np.max(np.abs(r))
    if n_groups > 1:
        assert kg.kept_fraction(chi.shape[0]) < 0.9, kg.kept_fraction(chi.shape[0])


def test_los_cl_kernel_groups_k_ranges():
    """KernelGroups.with_k_ranges (each chunk's k interpolation over only its nonzero ODE-node columns) gives the full
    contraction's integrals to round-off, on a block-sparse interpolation matrix like 'cheb_panels'."""
    from gravitax.los_gemm import los_kernel_groups
    kf, chi, w, Wk, s, ells, wkPk = _case(n_kf=200, n_ode=17)
    W = np.asarray(Wk).copy()
    W[:60, 9:] = 0.0                       # the first fine k use nodes 0-8 only, the rest nodes 6-16 only
    W[60:, :6] = 0.0
    Wk = jnp.asarray(W)
    chunk = 40
    kt = los_kernel_tables(kf, chi, w, ells, _bessel, chunk, None)
    kg = los_kernel_groups(kt, n_groups=2, eps=0.0)
    kr = kg.with_k_ranges(Wk, chunk)
    assert kr.k_ranges[0] == (0, 9) and kr.k_ranges[2] == (6, 17), kr.k_ranges
    ref = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, wkPk, chunk, kernel_tables=kg)
    got = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, wkPk, chunk, kernel_tables=kr)
    for r, g in zip(ref, got):
        r, g = np.asarray(r), np.asarray(g)
        assert np.max(np.abs(g - r)) <= 1e-12 * np.max(np.abs(r))


def test_los_cl_jvp_equals_transfer_then_simpson_jvp():
    """The derivative of the chunked k integrals equals that of the transfer
    functions followed by Simpson, along a source tangent and a P(k) tangent, kernels built in the call (lax.scan path)."""
    kf, chi, w, Wk, s, ells, wkPk = _case()
    gen = np.random.default_rng(3)
    ds = jnp.asarray(gen.standard_normal(s.shape))
    dq = wkPk * jnp.asarray(gen.standard_normal(wkPk.shape))
    lnk = jnp.log(kf)
    sw = k_simpson_weights(lnk)

    def ref(s_, q_):
        T, E, P = los_transfer_chi_nodes(s_, Wk, kf, chi, w, ells, _bessel, 50)
        Pk = q_ / sw
        return jnp.stack([_simpson_integrate(Pk * A, lnk, axis=1) for A in (T * T, E * E, T * E, P * P)])

    def via_chunks(s_, q_):
        return jnp.stack(los_cl_chi_nodes(s_, Wk, kf, chi, w, ells, _bessel, q_, 50))
    (r0, r1), (g0, g1) = jax.jvp(ref, (s, wkPk), (ds, dq)), jax.jvp(via_chunks, (s, wkPk), (ds, dq))
    for a, b in ((r0, g0), (r1, g1)):
        a, b = np.asarray(a), np.asarray(b)
        assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(a))


def test_los_cl_k_split_equals_joint():
    """k_split=True (the k interpolation per source) gives the joint product's integrals to round-off, dense tables."""
    kf, chi, w, Wk, s, ells, wkPk = _case()
    kt = los_kernel_tables(kf, chi, w, ells, _bessel, 50, jnp.float32)
    a = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, wkPk, 50, proj_dtype=jnp.float32, proj_precision="highest",
                         kernel_tables=kt, k_split=False)
    b = jax.jit(lambda s_: los_cl_chi_nodes(s_, Wk, kf, chi, w, ells, _bessel, wkPk, 50, proj_dtype=jnp.float32,
                                            proj_precision="highest", kernel_tables=kt, k_split=True))(s)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert np.max(np.abs(x - y)) <= 1e-6 * np.max(np.abs(x))


def test_los_cl_groups_k_split():
    """KernelGroups with k_split=True equals the dense tables' integrals to round-off."""
    from gravitax.los_gemm import los_kernel_groups
    kf, chi, w, Wk, s, ells, wkPk = _case(n_chi=80)
    kt = los_kernel_tables(kf, chi, w, ells, _bessel, 40, None)
    kg = los_kernel_groups(kt, n_groups=3, eps=0.0, min_cols=16)
    a = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, wkPk, 40, kernel_tables=kt)
    b = los_cl_chi_nodes(s, Wk, kf, chi, w, ells, _bessel, wkPk, 40, kernel_tables=kg, k_split=True)
    for x, y in zip(a, b):
        x, y = np.asarray(x), np.asarray(y)
        assert np.max(np.abs(x - y)) <= 1e-12 * np.max(np.abs(x))


def test_kernel_groups_from_chunk_function_equal_dense():
    """los_kernel_groups from a chunk-by-chunk builder (the dense table never formed) equals the dense path bitwise."""
    from gravitax.los_gemm import los_kernel_groups

    def bessel_cut(x, il):
        on = x > 300.0 * (il + 1)
        return jnp.where(on, jnp.sin(x + 0.3 * il) / (1.0 + x), 0.0), jnp.where(on, jnp.cos(0.5 * x + il) / (1.0 + x), 0.0)
    kf, chi, w, Wk, s, ells, wkPk = _case(n_kf=203, n_chi=80)
    kf = kf * 30.0
    m = 40
    kt = los_kernel_tables(kf, chi, w, ells, bessel_cut, m, jnp.float32)
    n_pad = (-kf.shape[0]) % m
    kp = jnp.concatenate([kf, jnp.full((n_pad,), kf[-1])])
    one = lambda c: los_kernel_tables(kp[c * m:(c + 1) * m], chi, w, ells, bessel_cut, m, jnp.float32)[0]   # noqa: E731
    a = los_kernel_groups(kt, 3, 0.0, min_cols=16)
    b = los_kernel_groups(one, 3, 0.0, min_cols=16, n_chunks=kp.shape[0] // m)
    assert a.meta == b.meta
    for xa, xb in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        assert np.array_equal(np.asarray(xa), np.asarray(xb))
