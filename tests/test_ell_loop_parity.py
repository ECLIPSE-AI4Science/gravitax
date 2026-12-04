"""Per-mode parity tests for the LOS ell loop and k-chunking helpers.

Parity tests for the LOS ell loop and k-chunking: every ell_loop and los_k_chunk_size mode agrees with the others on identical inputs.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from gravitax.assembly import _apply_over_ells, _chunked_vmap


class TestApplyOverEllsHelper:
    """Helper-level parity: vmap == lax.map == lax.scan for the same fn."""

    @pytest.fixture
    def fn(self):
        # PyTree-returning fn so we exercise scan_body's tuple handling
        def f(il):
            x = jnp.float64(il)
            return (x, x * x, jnp.sin(x))
        return f

    def test_vmap_map_scan_agree_on_pytree_output(self, fn):
        n = 17
        out_vmap = _apply_over_ells(fn, n, 'vmap')
        out_map  = _apply_over_ells(fn, n, 'map')
        out_scan = _apply_over_ells(fn, n, 'scan')

        # Same PyTree structure
        assert jax.tree.structure(out_vmap) == jax.tree.structure(out_map)
        assert jax.tree.structure(out_vmap) == jax.tree.structure(out_scan)
        # Same numerical values, bit-tight
        for a, b, c in zip(jax.tree.leaves(out_vmap),
                           jax.tree.leaves(out_map),
                           jax.tree.leaves(out_scan)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            np.testing.assert_array_equal(np.asarray(a), np.asarray(c))

    def test_invalid_mode_raises(self, fn):
        with pytest.raises(ValueError, match="ell_loop"):
            _apply_over_ells(fn, 5, 'banana')


class TestChunkedVmapHelper:
    """`_chunked_vmap(fn, n, chunk_size)` matches plain vmap(fn)(arange(n))."""

    def test_chunked_matches_full_vmap_exact_divisor(self):
        def f(ik):
            return jnp.float64(ik) ** 3
        n = 100
        out_full = jax.vmap(f)(jnp.arange(n))
        out_chunked = _chunked_vmap(f, n, chunk_size=25)
        np.testing.assert_array_equal(np.asarray(out_full),
                                      np.asarray(out_chunked))

    def test_chunked_matches_full_vmap_non_divisor(self):
        def f(ik):
            return jnp.float64(ik) ** 3
        n = 97  # not divisible by chunk_size
        out_full = jax.vmap(f)(jnp.arange(n))
        out_chunked = _chunked_vmap(f, n, chunk_size=16)
        np.testing.assert_array_equal(np.asarray(out_full),
                                      np.asarray(out_chunked))


class TestLosAssemblyEllLoopWiring:
    """`_los_assembly` produces identical output across ell_loop modes.

    Uses a tiny grid.
    """

    @pytest.fixture(scope="class")
    def los_inputs(self):
        """Build tiny synthetic inputs accepted by _los_assembly."""
        n_k_ode, n_k_fine, n_tau, n_ell = 16, 32, 64, 12
        rng = np.random.default_rng(0)

        sources_j0 = jnp.asarray(rng.standard_normal((n_k_ode, n_tau)))
        sources_j1 = jnp.asarray(rng.standard_normal((n_k_ode, n_tau)))
        sources_j2 = jnp.asarray(rng.standard_normal((n_k_ode, n_tau)))
        sources_E  = jnp.asarray(rng.standard_normal((n_k_ode, n_tau)))
        sources_weyl = jnp.asarray(rng.standard_normal((n_k_ode, n_tau)))

        k_arr  = jnp.geomspace(1e-4, 1.0, n_k_ode)
        k_fine = jnp.geomspace(1e-4, 1.0, n_k_fine)
        lnk_fine = jnp.log(k_fine)
        tau_out = jnp.linspace(50.0, 14000.0, n_tau)
        tau0 = jnp.asarray(14000.0)
        tau_star = jnp.asarray(280.0)

        # ells_compute must be a numpy array (not jax) for precompute_bessel_tables
        ells_compute_np = np.linspace(2, 200, n_ell)
        ells_compute = jnp.asarray(ells_compute_np)
        ells_all = jnp.arange(2, 201, dtype=jnp.float64)

        # precompute_bessel_tables returns:
        #   (x0_tab, inv_dx_tab, n_x_tab, jl_tab, jl1_tab, djl_tab, djl1_tab, dx)
        # which matches the arg order _los_assembly expects:
        #   x0_tab, inv_dx_tab, n_x_tab  (scalars)
        #   jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax  (arrays)
        #   bessel_dx  (scalar)
        from gravitax import precompute_bessel_tables
        bessel_dx = 0.05
        x_max = float(np.max(k_fine) * float(tau0) * 1.05)
        tabs = precompute_bessel_tables(ells_compute_np, x_max=x_max, dx=bessel_dx, save=False)
        x0_tab, inv_dx_tab, n_x_tab, jl_tab_np, jl1_tab_np, djl_tab_np, djl1_tab_np, _ = tabs
        # Convert numpy bessel tables to JAX arrays (matches assembly.py usage)
        jl_tab_jax  = jnp.array(jl_tab_np)
        jl1_tab_jax = jnp.array(jl1_tab_np)
        djl_tab_jax = jnp.array(djl_tab_np)
        djl1_tab_jax = jnp.array(djl1_tab_np)

        return dict(
            sources=(sources_j0, sources_j1, sources_j2, sources_E, sources_weyl),
            k_arr=k_arr, k_fine=k_fine, lnk_fine=lnk_fine, tau_out=tau_out,
            tau0=tau0, tau_star=tau_star,
            ells_compute=ells_compute, ells_all=ells_all,
            bessel=(jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
                    x0_tab, inv_dx_tab, n_x_tab, bessel_dx),
            params=dict(A_s=2.1e-9, n_s=0.9649, k_pivot=0.05, T_cmb=2.7255),
        )

    def _run(self, inputs, ell_loop):
        from gravitax.assembly import _los_assembly
        s0, s1, s2, sE, sw = inputs['sources']
        jl, jl1, djl, djl1, x0, idx, nx, dx = inputs['bessel']
        return _los_assembly(
            s0, s1, s2, sE, sw,
            inputs['k_arr'], inputs['tau_out'], inputs['k_fine'], inputs['lnk_fine'],
            jl, jl1, djl, djl1,
            inputs['ells_compute'], inputs['tau0'], inputs['tau_star'],
            x0, idx, nx, dx,
            inputs['params']['A_s'], inputs['params']['n_s'],
            inputs['params']['k_pivot'], inputs['params']['T_cmb'],
            inputs['ells_all'],
            ell_loop=ell_loop,
        )

    def test_vmap_map_scan_agree(self, los_inputs):
        out_vmap = self._run(los_inputs, 'vmap')
        out_map  = self._run(los_inputs, 'map')
        out_scan = self._run(los_inputs, 'scan')
        for a, b, c in zip(out_vmap, out_map, out_scan):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(np.asarray(a), np.asarray(c),
                                       atol=1e-12, rtol=1e-12)

    def test_use_vmap_ell_backcompat(self, los_inputs):
        """The `use_vmap_ell=True` kwarg equals `ell_loop='vmap'`."""
        from gravitax.assembly import _los_assembly
        s0, s1, s2, sE, sw = los_inputs['sources']
        jl, jl1, djl, djl1, x0, idx, nx, dx = los_inputs['bessel']
        common = dict(
            k_arr_jax=los_inputs['k_arr'], tau_out_jax=los_inputs['tau_out'],
            k_fine_jax=los_inputs['k_fine'], lnk_fine=los_inputs['lnk_fine'],
            jl_tab_jax=jl, jl1_tab_jax=jl1, djl_tab_jax=djl, djl1_tab_jax=djl1,
            ells_compute_jax=los_inputs['ells_compute'],
            tau0_jax=los_inputs['tau0'], tau_star_jax=los_inputs['tau_star'],
            x0_tab=x0, inv_dx_tab=idx, n_x_tab=nx, bessel_dx=dx,
            A_s=los_inputs['params']['A_s'], n_s=los_inputs['params']['n_s'],
            k_pivot=los_inputs['params']['k_pivot'],
            T_cmb=los_inputs['params']['T_cmb'],
            ells_all_f=los_inputs['ells_all'],
        )
        out_old = _los_assembly(s0, s1, s2, sE, sw, **common, use_vmap_ell=True)
        out_new = _los_assembly(s0, s1, s2, sE, sw, **common, ell_loop='vmap')
        for a, b in zip(out_old, out_new):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class TestLosKChunking:
    """`los_k_chunk_size=None` and a positive int produce identical output."""

    @pytest.fixture(scope="class")
    def inputs(self):
        cls = TestLosAssemblyEllLoopWiring()
        # Access the underlying fixture function (the fixture is wrapped)
        return cls.los_inputs.__wrapped__(cls)

    def _run(self, inputs, ell_loop, los_k_chunk_size):
        from gravitax.assembly import _los_assembly
        s0, s1, s2, sE, sw = inputs['sources']
        jl, jl1, djl, djl1, x0, idx, nx, dx = inputs['bessel']
        return _los_assembly(
            s0, s1, s2, sE, sw,
            inputs['k_arr'], inputs['tau_out'], inputs['k_fine'], inputs['lnk_fine'],
            jl, jl1, djl, djl1,
            inputs['ells_compute'], inputs['tau0'], inputs['tau_star'],
            x0, idx, nx, dx,
            inputs['params']['A_s'], inputs['params']['n_s'],
            inputs['params']['k_pivot'], inputs['params']['T_cmb'],
            inputs['ells_all'],
            ell_loop=ell_loop, los_k_chunk_size=los_k_chunk_size,
        )

    @pytest.mark.parametrize('ell_loop', ['vmap', 'map', 'scan'])
    @pytest.mark.parametrize('los_k_chunk_size', [8, 16])
    def test_k_chunking_matches_no_chunking(self, inputs, ell_loop,
                                            los_k_chunk_size):
        out_none = self._run(inputs, ell_loop, None)
        out_chunk = self._run(inputs, ell_loop, los_k_chunk_size)
        # The chunked and monolithic LOS paths agree to floating-point round-off.
        for a, b in zip(out_none, out_chunk):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       atol=1e-12, rtol=1e-9)


class TestComputeClsInnerWiring:
    """End-to-end `compute_cls` parity across ell_loop modes.

    These tests check the wiring at small grids (the kwarg plumbing reaches
    `_los_assembly`) and that the modes agree.
    """

    def test_chunked_vs_inner_modes_agree(self, fiducial_params,
                                          source_cache_dir):
        from gravitax.background import compute_background
        from gravitax.thermodynamics import compute_thermodynamics
        from gravitax.assembly import compute_cls

        bg = compute_background(fiducial_params)
        thermo = compute_thermodynamics(bg, fiducial_params)
        kwargs = dict(N_k_ode=50, N_k_fine=200, N_tau=200,
                      parallel_mode='chunked', chunk_size=8,
                      source_cache_dir=source_cache_dir)
        r_map  = compute_cls(bg, thermo, fiducial_params, ell_loop='map',  **kwargs)
        r_scan = compute_cls(bg, thermo, fiducial_params, ell_loop='scan', **kwargs)
        np.testing.assert_allclose(np.asarray(r_map['Dl_TT']),
                                   np.asarray(r_scan['Dl_TT']),
                                   atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(r_map['Dl_EE']),
                                   np.asarray(r_scan['Dl_EE']),
                                   atol=1e-12, rtol=1e-12)
