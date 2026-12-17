"""Rodas5P as the default Rosenbrock solver.

Every Rosenbrock solve runs gradsolve's Rodas5P. These tests pin the public consequences:
the presets resolve to 'rodas5p', the error norms are the RMS of their definition,
and the one-mode lanes apply gradsolve's jac= / solve_w= hooks (fp32 LU,
coloured Jacobian, block solver) as the module flags say.
"""
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

import gravitax.solvers as S


def test_rodas5_alias_warns_and_maps_to_rodas5p():
    with pytest.warns(DeprecationWarning, match="rodas5p"):
        assert S.resolve_solver_alias('rodas5') == 'rodas5p'
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in ('rodas5p', 'kvaerno5', 'ap_imex'):
            assert S.resolve_solver_alias(name) == name
    assert S._rodas_name('rodas5') == 'rodas5p' and S._rodas_name('kvaerno5') == 'kvaerno5'


def test_presets_resolve_to_rodas5p():
    from gravitax.presets import resolve_precision
    from gravitax.power_spectrum import PK_PRECISION_PRESETS
    from gravitax.params import PrecisionPreset
    for name in ('reference', 'high', 'floor_fast'):
        assert resolve_precision(name)['solver'] == 'rodas5p', name
    assert PK_PRECISION_PRESETS['performance']['solver'] == 'rodas5p'
    assert PrecisionPreset().solver == "rodas5p"


def test_public_defaults_are_rodas5p():
    import inspect
    from gravitax.assembly import compute_cls_batch
    from gravitax.joint import compute_cls_and_pk
    assert inspect.signature(compute_cls_batch).parameters['solver'].default == 'rodas5p'
    assert inspect.signature(compute_cls_and_pk).parameters['solver'].default == 'rodas5p'
    assert inspect.signature(S._evolve_batch_k).parameters['solver_name'].default == 'rodas5p'


def test_removed_solver_classes_are_gone():
    for name in ('Rodas5Transformed', 'Rodas5TransformedFp32LU', 'Rodas5BatchedFast', 'Rodas5BatchedFastFp32LU'):
        assert not hasattr(S, name), name


def test_rms_norm_is_its_definition():
    rng = np.random.default_rng(0)
    e = jnp.asarray(rng.standard_normal(30))
    np.testing.assert_allclose(S._filtered_norm(e), np.sqrt(np.mean(np.asarray(e)[:6] ** 2)), rtol=1e-15)
    idx = (0, 2, 7)
    np.testing.assert_allclose(S._rms_norm(idx)(e), np.sqrt(np.mean(np.asarray(e)[list(idx)] ** 2)), rtol=1e-15)
    E = jnp.asarray(rng.standard_normal((5, 30)))
    per_mode = np.sqrt(np.mean(np.asarray(E)[:, :6] ** 2, axis=1))
    np.testing.assert_allclose(S._batch_rms_norm(E), per_mode.max(), rtol=1e-15)
    matter = S._make_batch_err_norm('matter', None)
    np.testing.assert_allclose(matter(E), np.sqrt(np.mean(np.asarray(E)[:, :4] ** 2, axis=1)).max(), rtol=1e-15)
    assert S._make_batch_err_norm('fluid', None) is S._batch_rms_norm


def test_kweighted_norm_removed_with_reason():
    with pytest.raises(ValueError, match="not available in this release"):
        S._make_batch_err_norm('kweighted', jnp.ones(3))
    with pytest.raises(ValueError):
        S._make_batch_err_norm('bogus', jnp.ones(3))


def test_solver_hooks_follow_the_module_flags():
    """The one-mode lanes take their hooks from _rodas5p_hooks: automatic differentiation and one LU per step by
    default; the coloured Jacobian and the block solver under _RODAS5P_SPARSE_HOOKS; the float32 LU under
    _RODAS5_USE_FP32_LU. The factory _rodas5p_solver serves the shared-step batch only."""
    from gradsolve.solvers.rodas5p_step import lu_solve_w
    from gravitax.rodas5p import solve_w_fp32
    from gravitax.perturbations import make_hierarchy_config
    hier = make_hierarchy_config(lmaxnu=0, nqmax=0, lmaxg=8, lmaxpol=8, lmaxnr=8)
    f = lambda t, y, p: -y      # noqa: E731
    prev = (S._RODAS5_USE_FP32_LU, S._RODAS5P_SPARSE_HOOKS)
    try:
        S._RODAS5_USE_FP32_LU, S._RODAS5P_SPARSE_HOOKS = False, False
        jac, solve_w = S._rodas5p_hooks(f, hier, True)
        assert jac is None and solve_w is lu_solve_w
        S._RODAS5P_SPARSE_HOOKS = True
        jac, solve_w = S._rodas5p_hooks(f, hier, True)
        assert jac is not None and solve_w is not lu_solve_w and solve_w is not solve_w_fp32
        jac, solve_w = S._rodas5p_hooks(f, hier, False)
        assert jac is None and solve_w is lu_solve_w
        S._RODAS5_USE_FP32_LU = True
        jac, solve_w = S._rodas5p_hooks(f, hier, True)
        assert jac is not None and solve_w is solve_w_fp32
        assert S._rodas5p_solver(batched=True).lu_fp32
        with pytest.raises(ValueError):
            S._rodas5p_solver(hier, use_sparse=True)
    finally:
        S._RODAS5_USE_FP32_LU, S._RODAS5P_SPARSE_HOOKS = prev


def test_batched_vector_field_is_vmapped_rhs():
    f = lambda t, y, p: -p * y + t      # noqa: E731
    y = jnp.arange(6.0).reshape(3, 2)
    p = jnp.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(S._batched_vector_field(0.5, y, (f, p)), -p[:, None] * y + 0.5)
