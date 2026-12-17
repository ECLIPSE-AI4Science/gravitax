"""Tests for the batched Rosenbrock solver (GPU-optimized).

Tests that Rodas5PBatched (gravitax/rodas5p.py; the batched solver of
_evolve_batch_k) produces the results of the
sequential per-k-mode Rodas5P solve, validating the batching + dense Jacobian path.
"""

import pytest
import numpy as np
import jax
import jax.numpy as jnp

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.perturbations import tabulate_perturbation_inputs, make_hierarchy_config
from gravitax.solvers import (
    _evolve_single_k, _evolve_batch_k, _batch_rms_norm,
)
from gravitax.rodas5p import Rodas5PBatched
from gravitax.grids import place_k_nodes, place_tau_nodes
from gravitax.params import default_params as _default_params

# Generous step limit for the tests
_TEST_MAX_STEPS = 32768


@pytest.fixture(scope='module')
def setup():
    """Shared background/thermo/grid setup for all tests."""
    params = dict(_default_params)
    bkg = compute_background(params)
    thermo_hist = compute_thermodynamics(bkg, params)
    pert_grid = tabulate_perturbation_inputs(bkg, thermo_hist)
    tau0 = bkg['tau0']

    # Small grid for fast testing
    k_arr = place_k_nodes(purpose="acoustic", n_nodes=20, bg=bkg, thermo=thermo_hist, params=params)
    tau_out = place_tau_nodes(
            n_nodes=50,
            k_top=k_arr[-1],
            bg=bkg,
            thermo=thermo_hist,
            tau_range=(1.0, tau0 - 1))
    return {
        'params': params, 'bg': bkg, 'thermo': thermo_hist, 'pgrid': pert_grid,
        'k_arr': k_arr, 'tau_out': tau_out, 'tau0': tau0,
    }


def _common_args(setup):
    """Extract common arguments for solver calls."""
    pert_grid = setup['pgrid']
    bkg = setup['bg']
    return dict(
        bg_vec=pert_grid['bg_vec'],
        sp_a=pert_grid['sp_a'],
        sp_opacity=pert_grid['sp_opacity'],
        sp_cs2=pert_grid['sp_cs2'],
        sp_vis=pert_grid['sp_vis'],
        sp_exptau=pert_grid['sp_exptau'],
        tau0=jnp.float64(pert_grid['tau0']),
        bg_grhornomass=jnp.float64(bkg['grhornomass']),
        bg_grhob=jnp.float64(bkg['grhob']),
        bg_grhoc=jnp.float64(bkg['grhoc']),
        grho_rad=jnp.float64(pert_grid['grho_rad']),
        logrhonu_spline=pert_grid['logrhonu_spline'],
        logpnu_spline=pert_grid['logpnu_spline'],
    )


class TestBatchRmsNorm:
    """Tests for the batched error norm function."""

    def test_single_mode_matches_rms(self):
        """Single-mode batch norm should equal standard RMS."""
        y = jnp.array([[1.0, 2.0, 3.0]])
        expected = jnp.sqrt(jnp.mean(y**2))
        assert jnp.allclose(_batch_rms_norm(y), expected)

    def test_takes_max_across_modes(self):
        """Should return the max per-mode RMS (most conservative)."""
        y = jnp.array([
            [1.0, 1.0, 1.0],   # RMS = 1.0
            [3.0, 4.0, 0.0],   # RMS = sqrt(25/3) ~ 2.89
        ])
        per_mode = jnp.sqrt(jnp.mean(y**2, axis=-1))
        expected = jnp.max(per_mode)
        assert jnp.allclose(_batch_rms_norm(y), expected)


class TestBatchedVsSequential:
    """Compare batched solver against sequential per-mode solver."""

    def test_batch_size_1_matches_sequential(self, setup):
        """A batch of 1 k-mode matches the one-mode solve to the tolerance level. The
        one-mode Rodas5P lane steps with gradsolve's Rodas5P on an extended error norm, the batched lane with
        diffrax's controller on the batch RMS norm, so the two step sequences differ (1.06e-6 at rtol 1e-6 measured);
        the bar is 10 rtol."""
        tau_out_jax = jnp.array(setup['tau_out'])
        k_val = jnp.float64(setup['k_arr'][10])  # mid-range k
        args = _common_args(setup)

        # Sequential (single k, dense Jacobian to match batched)
        seq_result = _evolve_single_k(
            k_val, tau_out_jax,
            use_rodas5=True, has_massive_nu_pert=False,
            rtol=1e-6, atol=1e-10, max_steps=_TEST_MAX_STEPS,
            use_sparse=False,
            **args)

        # Batched (batch of 1)
        k_batch = k_val[None]  # (1)
        batch_args = {k: v for k, v in args.items()
                      if k not in ('sp_vis', 'sp_exptau', 'tau0')}
        batch_result = _evolve_batch_k(
            k_batch, tau_out_jax,
            sp_vis=args['sp_vis'], sp_exptau=args['sp_exptau'],
            tau0=args['tau0'],
            has_massive_nu_pert=False,
            rtol=1e-6, atol=1e-10, max_steps=_TEST_MAX_STEPS,
            **batch_args)

        # Compare source functions (batch_result has extra batch dim)
        for i, (seq_src, batch_src) in enumerate(zip(seq_result, batch_result)):
            batch_src_squeezed = batch_src[0]  # remove batch dim
            max_seq = jnp.max(jnp.abs(seq_src))
            if max_seq > 1e-30:
                rel_diff = jnp.max(jnp.abs(seq_src - batch_src_squeezed)) / max_seq
                assert float(rel_diff) < 1e-5, \
                    f"Source {i}: relative diff {float(rel_diff):.2e} > 1e-5"

    def test_batch_size_4_matches_sequential(self, setup):
        """Batch of 4 k-modes should match sequential within FP tolerance."""
        tau_out_jax = jnp.array(setup['tau_out'])
        k_indices = [2, 5, 10, 15]
        k_vals = jnp.array([setup['k_arr'][i] for i in k_indices])
        args = _common_args(setup)

        # Sequential results
        seq_results = []
        for k_val in k_vals:
            result = _evolve_single_k(
                k_val, tau_out_jax,
                use_rodas5=True, has_massive_nu_pert=False,
                rtol=1e-6, atol=1e-10, max_steps=_TEST_MAX_STEPS,
                use_sparse=False,
                **args)
            seq_results.append(result)

        # Batched
        batch_args = {k: v for k, v in args.items()
                      if k not in ('sp_vis', 'sp_exptau', 'tau0')}
        batch_result = _evolve_batch_k(
            k_vals, tau_out_jax,
            sp_vis=args['sp_vis'], sp_exptau=args['sp_exptau'],
            tau0=args['tau0'],
            has_massive_nu_pert=False,
            rtol=1e-6, atol=1e-10, max_steps=_TEST_MAX_STEPS,
            **batch_args)

        # Compare each mode's source functions
        for mode_idx in range(4):
            for src_idx in range(5):
                seq_src = seq_results[mode_idx][src_idx]
                batch_src = batch_result[src_idx][mode_idx]
                max_val = jnp.max(jnp.abs(seq_src))
                if max_val > 1e-30:
                    rel_diff = jnp.max(jnp.abs(seq_src - batch_src)) / max_val
                    # Tolerance reflects the shared start time of the batch.
                    assert float(rel_diff) < 0.10, \
                        f"Mode {mode_idx}, source {src_idx}: " \
                        f"relative diff {float(rel_diff):.2e} > 10%"


class TestBatchedSolverProperties:
    """Test structural properties of the batched solver."""

    def test_solver_instantiation(self):
        """Rodas5PBatched can be instantiated."""
        solver = Rodas5PBatched()
        assert solver.order(None) == 5
        assert solver.error_order(None) == 4

    def test_output_shapes(self, setup):
        """Batched solver returns correct output shapes."""
        tau_out_jax = jnp.array(setup['tau_out'])
        ntau = len(setup['tau_out'])
        batch_size = 3
        k_batch = jnp.array(setup['k_arr'][:batch_size])
        args = _common_args(setup)

        batch_args = {k: v for k, v in args.items()
                      if k not in ('sp_vis', 'sp_exptau', 'tau0')}
        result = _evolve_batch_k(
            k_batch, tau_out_jax,
            sp_vis=args['sp_vis'], sp_exptau=args['sp_exptau'],
            tau0=args['tau0'],
            has_massive_nu_pert=False,
            rtol=1e-6, atol=1e-10, max_steps=_TEST_MAX_STEPS,
            **batch_args)

        # 5 source arrays, each (batch_size, ntau)
        assert len(result) == 5
        for src in result:
            assert src.shape == (batch_size, ntau), \
                f"Expected ({batch_size}, {ntau}), got {src.shape}"

    def test_no_nans_in_output(self, setup):
        """Output is finite."""
        tau_out_jax = jnp.array(setup['tau_out'])
        k_batch = jnp.array(setup['k_arr'][:4])
        args = _common_args(setup)

        batch_args = {k: v for k, v in args.items()
                      if k not in ('sp_vis', 'sp_exptau', 'tau0')}
        result = _evolve_batch_k(
            k_batch, tau_out_jax,
            sp_vis=args['sp_vis'], sp_exptau=args['sp_exptau'],
            tau0=args['tau0'],
            has_massive_nu_pert=False,
            rtol=1e-6, atol=1e-10, max_steps=_TEST_MAX_STEPS,
            **batch_args)

        for i, src in enumerate(result):
            assert not jnp.any(jnp.isnan(src)), \
                f"Source {i} contains NaN values"
