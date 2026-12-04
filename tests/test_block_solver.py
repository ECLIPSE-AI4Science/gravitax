"""Tests for the block-structured Schur complement solver."""

import jax
import jax.numpy as jnp
import pytest

from gravitax.block_solver import (
    get_block_config, _thomas_factor, _thomas_solve,
    block_factorize, block_solve,
)
from gravitax.perturbations import make_hierarchy_config
from gravitax.sparse_jac import build_sparsity_pattern


class TestThomasAlgorithm:
    """Thomas algorithm correctness tests."""

    def test_random_tridiag(self):
        """Thomas matches dense solve on random tridiagonal system."""
        root_key = jax.random.PRNGKey(42)
        n = 23
        keys = jax.random.split(root_key, 4)
        diag = jax.random.normal(keys[0], (n,)) + 5.0
        lower = jax.random.normal(keys[1], (n - 1,)) * 0.5
        upper = jax.random.normal(keys[2], (n - 1,)) * 0.5
        rhs = jax.random.normal(keys[3], (n,))

        T = jnp.diag(diag) + jnp.diag(lower, -1) + jnp.diag(upper, 1)
        x_dense = jnp.linalg.solve(T, rhs)

        mod_diag, mults = _thomas_factor(diag, lower, upper)
        x_thomas = _thomas_solve(mod_diag, mults, upper, rhs)

        assert jnp.allclose(x_thomas, x_dense, atol=1e-12)

    def test_small_tridiag(self):
        """Thomas works on a 3x3 system."""
        diag = jnp.array([4.0, 5.0, 6.0])
        lower = jnp.array([1.0, 2.0])
        upper = jnp.array([2.0, 1.0])
        rhs = jnp.array([1.0, 2.0, 3.0])

        T = jnp.diag(diag) + jnp.diag(lower, -1) + jnp.diag(upper, 1)
        x_dense = jnp.linalg.solve(T, rhs)

        mod_diag, mults = _thomas_factor(diag, lower, upper)
        x_thomas = _thomas_solve(mod_diag, mults, upper, rhs)

        assert jnp.allclose(x_thomas, x_dense, atol=1e-13)

    def test_multiple_rhs(self):
        """Thomas solve works when vmapped over multiple RHS columns."""
        root_key = jax.random.PRNGKey(99)
        n, m = 15, 5
        keys = jax.random.split(root_key, 4)
        diag = jax.random.normal(keys[0], (n,)) + 5.0
        lower = jax.random.normal(keys[1], (n - 1,)) * 0.5
        upper = jax.random.normal(keys[2], (n - 1,)) * 0.5
        rhs_mat = jax.random.normal(keys[3], (n, m))

        T = jnp.diag(diag) + jnp.diag(lower, -1) + jnp.diag(upper, 1)
        x_dense = jnp.linalg.solve(T, rhs_mat)

        mod_diag, mults = _thomas_factor(diag, lower, upper)
        x_thomas = jax.vmap(
            lambda r: _thomas_solve(mod_diag, mults, upper, r),
            in_axes=1, out_axes=1
        )(rhs_mat)

        assert jnp.allclose(x_thomas, x_dense, atol=1e-12)


class TestBlockConfig:
    """Block config partitioning tests."""

    def test_nvar80_partition(self):
        """NVAR=80 partitions into 11 interface + 3 blocks of 23."""
        hier = make_hierarchy_config(lmaxnu=0, nqmax=0)
        cfg = get_block_config(hier)
        assert cfg['nvar'] == 80
        assert cfg['n_iface'] == 11
        assert cfg['n_internal'] == 69
        assert cfg['n_blocks'] == 3
        assert cfg['block_sizes'] == [23, 23, 23]

    def test_nvar160_partition(self):
        """NVAR=160 (NQMAX=5) partitions into 26 interface + 8 blocks."""
        hier = make_hierarchy_config()
        cfg = get_block_config(hier)
        assert cfg['nvar'] == 160
        assert cfg['n_iface'] == 26
        assert cfg['n_internal'] == 134
        assert cfg['n_blocks'] == 8
        assert cfg['block_sizes'] == [23, 23, 23, 13, 13, 13, 13, 13]

    def test_permutation_is_valid(self):
        """Permutation covers all indices exactly once."""
        for kwargs in [{}, {'lmaxnu': 0, 'nqmax': 0}]:
            hier = make_hierarchy_config(**kwargs)
            cfg = get_block_config(hier)
            perm = cfg['perm']
            assert len(jnp.unique(perm)) == cfg['nvar']

    def test_reduced_lmax(self):
        """Reduced LMAX (for P(k)) produces correct partition."""
        hier = make_hierarchy_config(lmaxg=11, lmaxpol=11, lmaxnr=11,
                                      lmaxnu=0, nqmax=0)
        cfg = get_block_config(hier)
        assert cfg['n_iface'] == 11
        assert cfg['block_sizes'] == [9, 9, 9]


class TestBlockSolver:
    """Block solver vs dense LU correctness tests."""

    @pytest.mark.parametrize("hier_kwargs", [
        {'lmaxnu': 0, 'nqmax': 0},
        {},
    ], ids=["NVAR=80", "NVAR=128"])
    def test_vs_dense_lu(self, hier_kwargs):
        """Block solver matches dense LU on W with Boltzmann sparsity."""
        hier = make_hierarchy_config(**hier_kwargs)
        nvar = hier['nvar']
        S = build_sparsity_pattern(hier)

        root_key = jax.random.PRNGKey(123)
        k1, k2 = jax.random.split(root_key)
        J_rand = jax.random.normal(k1, (nvar, nvar)) * jnp.array(S, dtype=jnp.float64)
        dtgamma = 0.5
        W = jnp.eye(nvar) / dtgamma - J_rand
        rhs = jax.random.normal(k2, (nvar,))

        LU, piv = jax.scipy.linalg.lu_factor(W)
        x_dense = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        cfg = get_block_config(hier)
        fact = block_factorize(W, cfg)
        x_block = block_solve(fact, rhs, cfg=cfg)

        assert jnp.allclose(x_block, x_dense, atol=1e-11), \
            f"Max diff: {jnp.max(jnp.abs(x_block - x_dense)):.2e}"

    @pytest.mark.parametrize("hier_kwargs", [
        {'lmaxnu': 0, 'nqmax': 0},
        {},
    ], ids=["NVAR=80", "NVAR=128"])
    def test_multiple_solves(self, hier_kwargs):
        """Multiple solves with same factorization all match dense."""
        hier = make_hierarchy_config(**hier_kwargs)
        nvar = hier['nvar']
        S = build_sparsity_pattern(hier)

        root_key = jax.random.PRNGKey(456)
        k1, k2 = jax.random.split(root_key)
        J_rand = jax.random.normal(k1, (nvar, nvar)) * jnp.array(S, dtype=jnp.float64)
        W = jnp.eye(nvar) / 0.3 - J_rand

        cfg = get_block_config(hier)
        fact = block_factorize(W, cfg)
        LU, piv = jax.scipy.linalg.lu_factor(W)

        for i in range(4):
            rhs = jax.random.normal(jax.random.PRNGKey(i), (nvar,))
            x_dense = jax.scipy.linalg.lu_solve((LU, piv), rhs)
            x_block = block_solve(fact, rhs, cfg=cfg)
            assert jnp.allclose(x_block, x_dense, atol=1e-11)

    def test_reduced_lmax(self):
        """Block solver works with reduced LMAX for P(k) mode."""
        hier = make_hierarchy_config(lmaxg=11, lmaxpol=11, lmaxnr=11,
                                      lmaxnu=0, nqmax=0)
        nvar = hier['nvar']
        S = build_sparsity_pattern(hier)

        root_key = jax.random.PRNGKey(789)
        k1, k2 = jax.random.split(root_key)
        J_rand = jax.random.normal(k1, (nvar, nvar)) * jnp.array(S, dtype=jnp.float64)
        W = jnp.eye(nvar) / 0.4 - J_rand
        rhs = jax.random.normal(k2, (nvar,))

        LU, piv = jax.scipy.linalg.lu_factor(W)
        x_dense = jax.scipy.linalg.lu_solve((LU, piv), rhs)

        cfg = get_block_config(hier)
        fact = block_factorize(W, cfg)
        x_block = block_solve(fact, rhs, cfg=cfg)

        assert jnp.allclose(x_block, x_dense, atol=1e-11)
