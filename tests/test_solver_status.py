"""Status of an ODE solve that stops before the end of the integration (CPU, toy ODEs).

A solve that stops early returns NaN in place of its arrays and a status code (0 complete, 1 max_steps reached,
2 step size too small, 3 other failure). No host callback is compiled, so the programs are written to JAX's persistent
compilation cache. The public functions read the status on the host and raise when it is concrete.

The tests marked slow run the full pipeline (compute_cls and others) and are not run with the toy tests.
"""
import json
import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gravitax.solvers import _check_status, _kvaerno5_lane_solve, _rodas5p_ys

TS = jnp.linspace(0.1, 10.0, 5)


def _solve(a, max_steps):
    """y' = -a (y - cos t), stiff for a = 1e3; one mode through the lane helper of the C_l, P(k) and joint routes."""
    rhs = lambda t, y, p: -a * (y - jnp.cos(t))  # noqa: E731
    return _rodas5p_ys(rhs, 0.01, TS, jnp.array([1.0]), 1e-8, 1e-10, max_steps, norm_idx=None)


def test_enough_steps_is_finite_status_zero():
    ys, st = _solve(1e3, 100000)
    assert int(st) == 0
    assert np.all(np.isfinite(np.asarray(ys)))
    np.testing.assert_allclose(np.asarray(ys)[-1, 0], np.cos(10.0), rtol=0, atol=2e-3)


@pytest.mark.parametrize("how", ["eager", "jit", "vmap", "jacfwd"])
def test_too_few_steps_gives_nan_and_status_one(how):
    if how == "eager":
        ys, st = _solve(1e3, 5)
    elif how == "jit":
        ys, st = jax.jit(lambda a: _solve(a, 5))(1e3)
    elif how == "vmap":
        ys, st = jax.vmap(lambda a: _solve(a, 5))(jnp.array([1e3, 2e3]))
    else:
        _, (ys, st) = jax.jacfwd(lambda a: (lambda o: (o[0], o))(_solve(a, 5)), has_aux=True)(1e3)
    assert np.all(np.asarray(st) == 1)
    assert np.all(np.isnan(np.asarray(ys)))


def test_status_array_under_vmap_is_per_mode():
    """Only the stiff mode runs out of steps."""
    rhs_of = lambda a: (lambda t, y, p: -a * (y - jnp.cos(t)))  # noqa: E731

    def one(a):
        return _rodas5p_ys(rhs_of(a), 0.01, TS, jnp.array([1.0]), 1e-8, 1e-10, 60, norm_idx=None)
    ys, st = jax.vmap(one)(jnp.array([1e3, 1e-2]))
    assert list(np.asarray(st)) == [1, 0]
    assert np.all(np.isnan(np.asarray(ys)[0])) and np.all(np.isfinite(np.asarray(ys)[1]))


def test_check_status_messages():
    _check_status(np.array([0, 0]))
    with pytest.raises(RuntimeError) as e:
        _check_status(np.array([0, 1]))
    assert str(e.value) == "The solver reached max_steps before the end of the integration; increase max_steps."
    with pytest.raises(RuntimeError) as e:
        _check_status(np.array([2, 0]))
    assert str(e.value) == "The solver step size became too small before the end of the integration."
    with pytest.raises(RuntimeError) as e:
        _check_status(np.array(3))
    assert str(e.value) == "The solver failed before the end of the integration."


def test_check_status_names_first_failing_mode():
    with pytest.raises(RuntimeError) as e:
        _check_status(np.array([0, 0, 1, 1]), k=np.array([0.001, 0.01, 0.0312, 0.1]))
    assert str(e.value) == ("The solver reached max_steps before the end of the integration; increase max_steps."
                            " (first failing mode: k = 0.0312 Mpc^-1)")


def _lane(a, max_steps):
    rhs = lambda t, y, p: -a * (y - jnp.cos(t))  # noqa: E731
    sol, st = _kvaerno5_lane_solve(rhs, 0.01, 10.0, jnp.ones(6), TS, 1e-8, 1e-10, max_steps, return_status=True)
    return sol.ys, st


def test_diffrax_lane_finite_and_status_zero():
    ys, st = _lane(1e3, 100000)
    assert int(st) == 0 and np.all(np.isfinite(np.asarray(ys)))


@pytest.mark.parametrize("how", ["eager", "jit", "vmap"])
def test_diffrax_lane_max_steps_gives_nan_and_status_one_without_exception(how):
    if how == "eager":
        ys, st = _lane(1e3, 5)
    elif how == "jit":
        ys, st = jax.jit(lambda a: _lane(a, 5))(1e3)
    else:
        ys, st = jax.vmap(lambda a: _lane(a, 5))(jnp.array([1e3, 2e3]))
    assert np.all(np.asarray(st) == 1)
    assert np.all(np.isnan(np.asarray(ys)))


def test_diffrax_lane_default_return_is_solution_with_nan():
    rhs = lambda t, y, p: -1e3 * (y - jnp.cos(t))  # noqa: E731
    sol = _kvaerno5_lane_solve(rhs, 0.01, 10.0, jnp.ones(6), TS, 1e-8, 1e-10, 5)
    assert np.all(np.isnan(np.asarray(sol.ys)))


_CACHE_SCRIPT = textwrap.dedent("""
    import json, os, sys
    import jax, jax.numpy as jnp
    cache = sys.argv[1]
    from gravitax.solvers import _rodas5p_ys, _kvaerno5_lane_solve   # importing gravitax sets its own cache dir
    jax.config.update("jax_compilation_cache_dir", cache)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    from jax._src import compilation_cache as _cc
    _cc.reset_cache()                                              # re-read the directory just set
    TS = jnp.linspace(0.1, 10.0, 5)
    def f_rodas(a):
        rhs = lambda t, y, p: -a * (y - jnp.cos(t))
        return _rodas5p_ys(rhs, 0.01, TS, jnp.array([1.0]), 1e-8, 1e-10, 5, norm_idx=None)
    def f_diffrax(a):
        rhs = lambda t, y, p: -a * (y - jnp.cos(t))
        sol, st = _kvaerno5_lane_solve(rhs, 0.01, 10.0, jnp.ones(6), TS, 1e-8, 1e-10, 5, return_status=True)
        return sol.ys, st
    out = {}
    for name, f in (("rodas5p", f_rodas), ("diffrax", f_diffrax)):
        before = len(os.listdir(cache))
        jf = jax.jit(f)
        text = jf.lower(1e3).as_text()
        jax.block_until_ready(jf(1e3))
        out[name] = {"callback": "callback" in text.lower(), "new_files": len(os.listdir(cache)) - before}
    print(json.dumps(out))
""")


def _cache_run(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env.pop("EQX_ON_ERROR", None)
    r = subprocess.run([sys.executable, "-c", _CACHE_SCRIPT, str(tmp_path)], capture_output=True, text=True, env=env,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_rodas5p_program_is_written_to_the_persistent_cache_and_holds_no_host_callback(tmp_path):
    out = _cache_run(tmp_path)["rodas5p"]
    assert out["callback"] is False
    assert out["new_files"] >= 1


def test_diffrax_program_is_written_to_the_persistent_cache_and_holds_no_host_callback(tmp_path):
    # diffrax checks its inputs with equinox error_if whatever throw is; gravitax.solver_status.diffeqsolve traces those
    # checks as NaN, so the program carries no host callback and is cached, with EQX_ON_ERROR unset.
    out = _cache_run(tmp_path)["diffrax"]
    assert out["callback"] is False
    assert out["new_files"] >= 1


def test_diffrax_scope_leaves_the_users_equinox_setting():
    import equinox as eqx
    import equinox._errors as eqx_errors
    from gravitax.solvers import _kvaerno5_lane_solve
    before = eqx_errors.EQX_ON_ERROR
    rhs = lambda t, y, p: -2.0 * y                                          # noqa: E731
    jax.block_until_ready(jax.jit(lambda: _kvaerno5_lane_solve(rhs, 0.01, 1.0, jnp.ones(6), jnp.linspace(0.1, 1.0, 3),
                                                               1e-6, 1e-9, 4096).ys)())
    assert eqx_errors.EQX_ON_ERROR == before
    if before == "raise":
        with pytest.raises(Exception):
            jax.block_until_ready(jax.jit(lambda x: eqx.error_if(x, x > 0, "user check"))(1.0))


def test_import_does_not_set_eqx_on_error():
    env = {k: v for k, v in os.environ.items() if k != "EQX_ON_ERROR"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env["JAX_PLATFORMS"] = "cpu"
    r = subprocess.run([sys.executable, "-c", "import os, gravitax; print('EQX_ON_ERROR' in os.environ)"],
                       capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False"


# ---------------------------------------------------------------------------------------------------------------
# Full pipeline (slow): a solve that stops early raises when the function is called directly, and gives NaN with a
# status under jax.jit and in the batched functions. Too large for a small machine: run with `-m slow`.
# ---------------------------------------------------------------------------------------------------------------
_SMALL = dict(N_k_ode=24, N_k_fine=300, N_tau=300)


def _setup(fiducial_params, ell_max=150):
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    params = {**fiducial_params, 'ell_max': ell_max}
    bg = compute_background(params)
    return bg, compute_thermodynamics(bg, params), params


@pytest.mark.slow
def test_compute_cls_complete_has_status_zero(fiducial_params):
    from gravitax.assembly import compute_cls
    bg, thermo, params = _setup(fiducial_params)
    out = compute_cls(bg, thermo, params, **_SMALL)
    assert float(out['solver_status']) == 0.0
    assert out['solver_status'].dtype == np.float64
    assert np.all(np.isfinite(np.asarray(out['Dl_TT'])))


@pytest.mark.slow
def test_compute_cls_eager_raises_and_names_the_first_failing_mode(fiducial_params):
    from gravitax.assembly import compute_cls
    bg, thermo, params = _setup(fiducial_params)
    with pytest.raises(RuntimeError, match=r"max_steps.*\(first failing mode: k = "):
        compute_cls(bg, thermo, params, max_steps=3, **_SMALL)


def _fixed_grids(bg, thermo, params, **kw):
    """The k, fine-k and time grids and the Bessel range of compute_cls at this cosmology, built as compute_cls builds
    them (as a traced driver does): compute_cls cannot place its grids from a traced cosmology."""
    import inspect
    from gravitax.assembly import compute_cls, _place_k_nodes_traceable, _cheb_k_nodes, _cheb_panel_nodes
    from gravitax.grids import place_tau_nodes
    d = {k: v.default for k, v in inspect.signature(compute_cls).parameters.items() if v.default is not inspect.Parameter.empty}
    o = {**d, **kw}
    if o.get("ode_on_fine_grid"):
        k_fine = _place_k_nodes_traceable(purpose=o["k_fine_mode"], n_nodes=o["N_k_fine"], bg=bg, thermo=thermo, params=params)
        k_arr = k_fine
    else:
        ki = o.get("k_interp")
        k_arr = (_cheb_k_nodes(o["N_k_ode"]) if ki == "cheb" else _cheb_panel_nodes() if ki == "cheb_panels" else
                 _place_k_nodes_traceable(purpose="acoustic", n_nodes=o["N_k_ode"], bg=bg, thermo=thermo, params=params))
        if o["k_fine_mode"] == "trapu":                  # the default rule (as compute_cls builds it): nodes and weights
            from gravitax.assembly import _kfine_trapu
            k_fine, w = _kfine_trapu(k_arr[0], k_arr[-1], o["N_k_fine"])
            extra = {"k_fine_weights": np.asarray(w)}
        else:
            k_fine = _place_k_nodes_traceable(purpose=o["k_fine_mode"], n_nodes=o["N_k_fine"], bg=bg, thermo=thermo,
                                              params=params, k_range=(k_arr[0], k_arr[-1]))
    tau0 = float(bg["tau0"])
    tau_out = place_tau_nodes(n_nodes=o["N_tau"], k_top=float(np.asarray(k_arr)[-1]), bg=bg, thermo=thermo,
                              tau_range=(1.0, tau0 - 1))
    xmax = float(np.asarray(k_fine)[-1]) * (tau0 - float(np.asarray(tau_out)[0])) + 2.0
    return dict(k_arr=np.asarray(k_arr), k_fine=np.asarray(k_fine), tau_out=np.asarray(tau_out), bessel_xmax=xmax,
                **(extra if "extra" in locals() else {}))


@pytest.mark.slow
@pytest.mark.parametrize("ell_max,sampling", [(150, None), (2500, "seg_6_12_20_h30s3")])   # both take the C2 spline
@pytest.mark.parametrize("transform", ["jit", "jvp", "jacfwd"])
def test_compute_cls_traced_returns_nan_and_status_one(transform, ell_max, sampling):
    # A traced call (jax.jit, or jax.jvp / jax.jacfwd along omega_c_h2, which enters the ODE) does not raise: the spectra
    # are NaN and 'solver_status' says why. Built as a traced driver builds its compute_cls: background
    # and thermodynamics from the traced cosmology, z_reion and the grids fixed at the fiducial. ell_max 150 and the
    # 'forecast' preset's knots (seg_6_12_20_h30s3) at 2500 take the C2 spline from the knots to every l, whose linear
    # solve raised on NaN input before 1.1's fix in assembly._interp_cl_to_all_ell.
    from gravitax.assembly import compute_cls
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.params import default_params
    p0 = {**dict(default_params), 'ell_max': ell_max}
    bg0 = compute_background(p0)
    th0 = compute_thermodynamics(bg0, p0)
    z_re = float(th0['z_reion'])
    small = dict(_SMALL, **({'ell_sampling': sampling} if sampling else {}))
    grids = _fixed_grids(bg0, th0, p0, **small)

    from gravitax.presets import resolve_precision
    kw = {**resolve_precision('default', dict(small)), **grids, 'max_steps': 3}

    def f(oc):
        p = {**p0, 'omega_c_h2': oc}
        b = compute_background(p)
        o = compute_cls(b, compute_thermodynamics(b, p, z_re_fixed=z_re), p, **kw)
        return {'Dl_TT': o['Dl_TT'], 'solver_status': o['solver_status']}       # array leaves only
    x = jnp.asarray(p0['omega_c_h2'])
    if transform == "jit":
        out = jax.jit(f)(x)
    elif transform == "jvp":
        out, _ = jax.jvp(f, (x,), (jnp.asarray(1.0),))
    else:                                    # the value and status come along as jacfwd's auxiliary output (traced)
        def g(oc):
            o = f(oc)
            return o['Dl_TT'], o
        jac, out = jax.jacfwd(g, has_aux=True)(x)
        assert np.all(np.isnan(np.asarray(jac)))
    assert float(out['solver_status']) == 1.0
    assert np.all(np.isnan(np.asarray(out['Dl_TT'])))


@pytest.mark.slow
def test_vmapped_batch_under_jacfwd_only_the_failing_row_is_nan():
    # jax.jacfwd of jax.vmap of the traced compute_cls (the batched-derivative route; compute_cls_batch itself places its
    # grids from concrete parameters): a row whose solve fails (here omega_c_h2 = NaN: step size too small) is NaN in its
    # values and its Jacobian row; the other rows, values and Jacobian, are bitwise those of the same batch with a finite row
    # in its place. (Against a batch of another size the Jacobian may differ at round-off: jacfwd pushes one tangent per row.)
    from gravitax.assembly import compute_cls
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.params import default_params
    from gravitax.presets import resolve_precision
    p0 = {**dict(default_params), 'ell_max': 150}
    bg0 = compute_background(p0)
    th0 = compute_thermodynamics(bg0, p0)
    z_re = float(th0['z_reion'])
    kw = {**resolve_precision('default', dict(_SMALL)), **_fixed_grids(bg0, th0, p0, **_SMALL)}

    def f(oc):
        p = {**p0, 'omega_c_h2': oc}
        b = compute_background(p)
        o = compute_cls(b, compute_thermodynamics(b, p, z_re_fixed=z_re), p, **kw)
        return o['Dl_TT'], o['solver_status']

    def jac_and_value(x):
        def g(x_):
            d, s = jax.vmap(f)(x_)
            return d, (d, s)
        jac, (d, s) = jax.jacfwd(g, has_aux=True)(x)
        return np.asarray(jac), np.asarray(d), np.asarray(s)
    jb, db, sb = jac_and_value(jnp.asarray([0.118, np.nan, 0.122]))
    jo, do, so = jac_and_value(jnp.asarray([0.118, 0.120, 0.122]))
    assert sb[0] == 0.0 and sb[1] != 0.0 and sb[2] == 0.0 and np.all(so == 0.0)
    assert np.all(np.isnan(db[1])) and np.all(np.isnan(jb[1]))
    assert np.array_equal(db[[0, 2]], do[[0, 2]]) and np.array_equal(jb[[0, 2]], jo[[0, 2]])
    assert np.all(np.isfinite(db[[0, 2]])) and np.all(np.isfinite(jb[[0, 2]]))


@pytest.mark.slow
def test_compute_cls_batch_one_failing_row_others_unchanged(fiducial_params):
    # compute_cls_batch with a row that cannot be solved (omega_c_h2 = NaN) among finite ones: only that row is NaN and has
    # a status other than 0; the other rows are bitwise those of the same batch with a finite row in its place, and equal to
    # round-off to the batch without it (a batch of another size may differ in the last digits, with or without a failure).
    from gravitax.assembly import compute_cls_batch
    p0 = {**fiducial_params, 'ell_max': 150}
    p1 = {**p0, 'omega_c_h2': 0.118}
    kw = dict(N_k_ode=24, N_k_fine=300, N_tau=300, rtol=1e-3, atol=1e-6)      # loose: the test stays short
    bad = compute_cls_batch([p0, {**p0, 'omega_c_h2': float('nan')}, p1], **kw)
    same = compute_cls_batch([p0, {**p0, 'omega_c_h2': 0.12}, p1], **kw)
    two = compute_cls_batch([p0, p1], **kw)
    st = np.asarray(bad['solver_status'])
    assert st[0] == 0.0 and st[1] != 0.0 and st[2] == 0.0 and np.all(np.asarray(same['solver_status']) == 0.0)
    for k in ('Dl_TT', 'Dl_EE', 'Dl_TE', 'Dl_pp'):
        v, s, t = np.asarray(bad[k]), np.asarray(same[k]), np.asarray(two[k])
        assert np.all(np.isnan(v[1])) and np.array_equal(v[[0, 2]], s[[0, 2]]), k
        assert np.allclose(v[[0, 2]], t, rtol=1e-10, atol=1e-10 * float(np.abs(t).max())), k


@pytest.mark.slow
def test_compute_cls_batch_gives_per_row_status_and_does_not_raise(fiducial_params):
    from gravitax.assembly import compute_cls_batch
    p0 = {**fiducial_params, 'ell_max': 150}
    p1 = {**p0, 'omega_c_h2': 0.118}
    out = compute_cls_batch([p0, p1], max_steps=3, N_k_ode=24, N_k_fine=300, N_tau=300)
    st = np.asarray(out['solver_status'])
    assert st.shape == (2,) and np.all(st == 1.0)
    assert np.all(np.isnan(np.asarray(out['Dl_TT'])))


@pytest.mark.slow
def test_source_cache_is_written_after_a_complete_solve_and_not_after_a_failed_one(fiducial_params, tmp_path):
    from gravitax.assembly import compute_cls
    bg, thermo, params = _setup(fiducial_params)
    failed, complete = tmp_path / "failed", tmp_path / "complete"
    from gravitax.presets import resolve_precision
    # the bucketed trapezoid path, the one with the source cache: parallel_mode 'sequential' with bucketing (the presets now
    # solve 'chunked', which never writes the cache); looser tolerances so that the complete call finishes within the
    # per-bucket step caps at these small grids
    kw = resolve_precision('reference', dict(_SMALL, rtol=1e-4, atol=1e-6, parallel_mode='sequential', bucketing=True))
    with pytest.raises(RuntimeError):
        compute_cls(bg, thermo, params, **{**kw, 'max_steps': 3}, source_cache_dir=str(failed))
    assert not failed.exists() or not any(failed.iterdir())
    compute_cls(bg, thermo, params, **kw, source_cache_dir=str(complete))
    assert any(complete.iterdir())


@pytest.mark.slow
def test_compute_pk_eager_raises_and_under_jit_gives_nan_and_status(fiducial_params):
    from gravitax.power_spectrum import compute_pk
    bg, thermo, params = _setup(fiducial_params)
    kw = dict(kmax=1.0, nk=12, lmax_pk=12, max_steps=3)
    with pytest.raises(RuntimeError, match="max_steps"):
        compute_pk(bg, thermo, params, **kw)
    out = jax.jit(lambda A_s: compute_pk(bg, thermo, {**params, 'A_s': A_s}, **kw))(2.1e-9)
    assert float(out['solver_status']) == 1.0
    assert np.all(np.isnan(np.asarray(out['P_k'])))


@pytest.mark.slow
def test_compute_pk_batched_gives_per_row_status_and_does_not_raise(fiducial_params):
    from gravitax.power_spectrum import compute_pk_batched
    p0 = dict(fiducial_params)
    batch = [p0, {**p0, 'omega_c_h2': 0.118}]
    out = compute_pk_batched(batch, kmax=1.0, nk=12, lmax_pk=12, max_steps=3)
    st = np.asarray(out['solver_status'])
    assert st.shape == (2,) and np.all(st == 1.0)
    assert np.all(np.isnan(np.asarray(out['P_k'])))


@pytest.mark.slow
def test_compute_cls_and_pk_raises_and_both_dicts_carry_the_status(fiducial_params):
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.joint import compute_cls_and_pk
    params = {**fiducial_params, 'ell_max': 150}
    bg = compute_background(params)
    thermo = compute_thermodynamics(bg, params)
    with pytest.raises(RuntimeError, match="max_steps"):
        compute_cls_and_pk(bg, thermo, params, nk_joint=40, N_k_fine=300, N_tau=300, max_steps=3)
    cls_d, pk_d = compute_cls_and_pk(bg, thermo, params, nk_joint=40, N_k_fine=300, N_tau=300)
    assert float(cls_d['solver_status']) == 0.0 and float(pk_d['solver_status']) == 0.0
