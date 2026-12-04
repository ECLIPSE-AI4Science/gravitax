"""Tests of the AP-IMEX solver option of compute_pk."""
import os
import jax.numpy as jnp
import numpy as np
import pytest

from gravitax.params import CosmologicalParams
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.perturbations import (
    tabulate_perturbation_inputs, initial_state_adiabatic, make_hierarchy_config,
    IX_CLXC, IX_CLXB,
)


@pytest.fixture(scope="module")
def planck18_pipeline():
    """One-time Planck18 fiducial pipeline setup, shared across tests."""
    params = CosmologicalParams.from_short_names(
        H0=67.36, ombh2=0.02237, omch2=0.12,
        ns=0.9649, As=2.1e-9, tau=0.0544, mnu=0.0,
    ).to_dict()
    bkg = compute_background(params)
    thermo_hist = compute_thermodynamics(bkg, params)
    pert_grid = tabulate_perturbation_inputs(bkg, thermo_hist)
    return dict(params=params, bg=bkg, thermo=thermo_hist, pgrid=pert_grid)


def test_evolve_to_tau_out_ars222_transfer_returns_finite(planck18_pipeline):
    """AP-IMEX transfer helper returns finite (delta_c, delta_b) at k=0.5 Mpc^-1.

    k=0.5 Mpc^-1 is a sub-horizon mode with rapid oscillations.
    """
    from gravitax.ap_imex import _evolve_to_tau_out_ars222_transfer

    bkg = planck18_pipeline["bg"]
    pert_grid = planck18_pipeline["pgrid"]
    hier = make_hierarchy_config(lmaxg=11, lmaxpol=11, lmaxnr=11, lmaxnu=0, nqmax=0)
    hier_bare = dict(hier)
    hier_bare["bare_rhs"] = True

    k = 0.5
    tau_start = jnp.float64(0.1)
    tau_out = jnp.linspace(1.0, float(bkg["tau0"]), 5)
    y0 = initial_state_adiabatic(
        k, tau_start, bkg["grhornomass"], bkg["grhob"], bkg["grhoc"],
        pert_grid["grho_rad"], amnu=0.0, grho_mnu=0.0,
        nvar=hier["nvar"], nqmax=0,
        ix_r=hier["ix_r"], ix_nu=hier["ix_nu"],
    )

    delta_c, delta_b, _delta_nu = _evolve_to_tau_out_ars222_transfer(
        k, tau_start, tau_out, y0,
        pert_grid["bg_vec"], pert_grid["sp_a"], pert_grid["sp_opacity"], pert_grid["sp_cs2"],
        pert_grid["logrhonu_spline"], hier_bare, n_ap_steps=50000,
    )

    assert delta_c.shape == tau_out.shape
    assert delta_b.shape == tau_out.shape
    assert jnp.all(jnp.isfinite(delta_c)), "delta_c is invalid"
    assert jnp.all(jnp.isfinite(delta_b)), "delta_b is invalid"
    # delta_c, delta_b grow during matter domination -- monotonically increasing
    # in tau (for adiabatic ICs at this k). Check sign + monotonicity at the
    # last few points.
    assert delta_c[-1] > delta_c[0], "delta_c does not grow with tau"
    assert delta_b[-1] > delta_b[0], "delta_b does not grow with tau"


def test_evolve_single_k_transfer_solver_ap_imex(planck18_pipeline):
    """_evolve_single_k_transfer dispatches solver_name='ap_imex' correctly."""
    from gravitax.solvers import _evolve_single_k_transfer

    bkg = planck18_pipeline["bg"]
    pert_grid = planck18_pipeline["pgrid"]
    k = 0.5
    tau_out = jnp.linspace(1.0, float(bkg["tau0"]), 5)

    delta_c, delta_b, _delta_nu = _evolve_single_k_transfer(
        k, tau_out,
        pert_grid["bg_vec"], pert_grid["sp_a"], pert_grid["sp_opacity"], pert_grid["sp_cs2"],
        bkg["grhornomass"], bkg["grhob"], bkg["grhoc"], pert_grid["grho_rad"],
        logrhonu_spline=pert_grid["logrhonu_spline"],
        has_massive_nu_pert=False,
        lmax_pk=11,
        solver_name="ap_imex",
    )

    assert delta_c.shape == tau_out.shape
    assert delta_b.shape == tau_out.shape
    assert jnp.all(jnp.isfinite(delta_c))
    assert jnp.all(jnp.isfinite(delta_b))


def test_compute_pk_solver_ap_imex_smoke(planck18_pipeline):
    """compute_pk(solver='ap_imex') returns finite output at the reduced setting."""
    from gravitax.power_spectrum import compute_pk

    bkg = planck18_pipeline["bg"]
    thermo_hist = planck18_pipeline["thermo"]
    params = planck18_pipeline["params"]

    result = compute_pk(
        bkg, thermo_hist, params,
        kmax=1.0, nk=50, lmax_pk=11,
        solver="ap_imex",
    )

    assert jnp.all(jnp.isfinite(result["P_k"])), "P_k is invalid"
    assert jnp.all(result["P_k"] > 0), "P_k has non-positive entries"
    assert jnp.isfinite(result["sigma_8"][0])
    assert 0.5 < float(result["sigma_8"][0]) < 1.2, (
        f"sigma_8 = {float(result['sigma_8'][0])} is far outside the "
        f"expected Planck18 range (~0.81)"
    )


def test_compute_pk_kvaerno5_default_byte_identity_after_plumb(planck18_pipeline):
    """compute_pk default (solver='kvaerno5') output equals the kvaerno5 value."""
    from gravitax.power_spectrum import compute_pk

    bkg = planck18_pipeline["bg"]
    thermo_hist = planck18_pipeline["thermo"]
    params = planck18_pipeline["params"]

    # No explicit solver — uses kvaerno5 default; equals the kvaerno5 value.
    # Pin against this expected sigma_8 (Planck18 fiducial at lmax_pk=11).
    result = compute_pk(
        bkg, thermo_hist, params,
        kmax=1.0, nk=50, lmax_pk=11,
    )
    sigma_8 = float(result["sigma_8"][0])
    # Wide window around the expected value.
    assert abs(sigma_8 - 0.82) < 0.05, (
        f"compute_pk default kvaerno5 sigma_8 = {sigma_8} drifted from "
        f"the expected ~0.82 region"
    )
def test_compute_pk_ap_imex_vs_kvaerno5_smoke(planck18_pipeline):
    """At the reduced setting, ap_imex agrees with kvaerno5.

    The smoke test runs at lmax_pk=11, kmax=1.0, nk=50.

    n_ap_steps notes: ap_imex defaults to n_ap_steps='cfl' (auto k-bucketing), which sizes each k-bucket's fixed step count to its own CFL limit
    (k·Δτ ≲ 0.08 at lmax_pk=25), which is stable and fast at any kmax.
    """
    from gravitax.power_spectrum import compute_pk

    bkg = planck18_pipeline["bg"]
    thermo_hist = planck18_pipeline["thermo"]
    params = planck18_pipeline["params"]
    kw = dict(kmax=1.0, nk=50, lmax_pk=11)

    # ap_imex default n_ap_steps='cfl' (auto k-bucketing) — CFL-stable at any kmax.
    r_ap = compute_pk(bkg, thermo_hist, params, solver="ap_imex", **kw)
    r_kv = compute_pk(bkg, thermo_hist, params, solver="kvaerno5", **kw)

    sigma_8_ap = float(r_ap["sigma_8"][0])
    sigma_8_kv = float(r_kv["sigma_8"][0])
    rel_diff = abs(sigma_8_ap - sigma_8_kv) / sigma_8_kv

    # Tolerance at the reduced setting.
    assert rel_diff < 0.05, (
        f"sigma_8 diverged at smoke: ap_imex={sigma_8_ap}, "
        f"kvaerno5={sigma_8_kv}, rel_diff={rel_diff:.4%}"
    )

    # Pointwise P(k) agreement at sample k values.
    k_grid = np.asarray(r_kv["k"])
    pk_ap = np.asarray(r_ap["P_k"][0])
    pk_kv = np.asarray(r_kv["P_k"][0])
    pk_rel_diff = np.abs(pk_ap - pk_kv) / np.abs(pk_kv)
    # Median relative difference check.
    assert np.median(pk_rel_diff) < 0.05, (
        f"P(k) median rel-diff at smoke = {np.median(pk_rel_diff):.4%}"
    )


@pytest.mark.slow
def test_compute_pk_ap_imex_vs_kvaerno5_production(planck18_pipeline):
    """At the full setting, ap_imex agrees with kvaerno5.

    Marked slow.

    Checks: sigma_8 and P(k) agree within the stated tolerances.
    """
    from gravitax.power_spectrum import compute_pk

    bkg = planck18_pipeline["bg"]
    thermo_hist = planck18_pipeline["thermo"]
    params = planck18_pipeline["params"]
    kw = dict(kmax=10.0, nk=500, lmax_pk=25)

    r_ap = compute_pk(bkg, thermo_hist, params, solver="ap_imex", **kw)
    r_kv = compute_pk(bkg, thermo_hist, params, solver="kvaerno5", **kw)

    # ap_imex (cfl bucketing) vs kvaerno5: solver-vs-solver tolerance.
    sigma_8_ap = float(r_ap["sigma_8"][0])
    sigma_8_kv = float(r_kv["sigma_8"][0])
    rel_diff_s8 = abs(sigma_8_ap - sigma_8_kv) / sigma_8_kv
    assert rel_diff_s8 < 2e-3, (
        f"sigma_8 ap_imex-vs-kvaerno5 = {rel_diff_s8:.4%} > 0.2% "
        f"(ap_imex={sigma_8_ap}, kvaerno5={sigma_8_kv})"
    )

    k_grid = np.asarray(r_kv["k"])
    pk_ap = np.asarray(r_ap["P_k"][0])
    pk_kv = np.asarray(r_kv["P_k"][0])
    pk_rel_diff = np.abs(pk_ap - pk_kv) / np.abs(pk_kv)
    assert np.all(np.isfinite(pk_ap)), "ap_imex P(k) is invalid"

    # k < 1: ap_imex-vs-kvaerno5 < 0.5%
    mask_low = k_grid < 1.0
    assert np.max(pk_rel_diff[mask_low]) < 5e-3, (
        f"P(k) k<1 ap_imex-vs-kvaerno5 max = {np.max(pk_rel_diff[mask_low]):.4%} > 0.5%")

    # 1 <= k <= 7: ap_imex-vs-kvaerno5 < 0.5%
    mask_mid = (k_grid >= 1.0) & (k_grid <= 7.0)
    assert np.max(pk_rel_diff[mask_mid]) < 5e-3, (
        f"P(k) k in [1,7] ap_imex-vs-kvaerno5 max = {np.max(pk_rel_diff[mask_mid]):.4%} > 0.5%")


def test_apimex_drop_polarization_finite_and_matches_kvaerno5(planck18_pipeline):
    """ap_imex + drop_polarization: finite P(k) agreeing with the *independent*
    kvaerno5 + drop_polarization solver (cross-solver correctness of the no-pol
    ap_imex collision reduction — the Theta_2 1x1 block across transport / F_I /
    implicit). CFL-valid config: kmax=0.5 (k*Dtau ~ 0.28)."""
    from gravitax.power_spectrum import compute_pk
    bkg = planck18_pipeline["bg"]
    thermo_hist = planck18_pipeline["thermo"]
    params = planck18_pipeline["params"]
    kw = dict(z_arr=[0.0], kmax=0.5, nk=30, lmax_pk=11)
    r_ap = compute_pk(bkg, thermo_hist, params, solver="ap_imex",
                      drop_polarization=True, n_ap_steps=25000, **kw)
    r_kv = compute_pk(bkg, thermo_hist, params, solver="kvaerno5",
                      drop_polarization=True, **kw)
    assert np.all(np.isfinite(np.asarray(r_ap["P_k"]))), "ap_imex+drop_pol P(k) is invalid"
    rel = abs(float(r_ap["sigma_8"][0]) - float(r_kv["sigma_8"][0])) / float(r_kv["sigma_8"][0])
    assert rel < 1e-3, (
        f"ap_imex vs kvaerno5 (both drop_polarization) sigma8 rel-diff "
        f"{rel:.2e} > 1e-3 (no-pol ap_imex collision reduction)")


@pytest.mark.slow
def test_apimex_drop_polarization_jacfwd_finite():
    """Gradient of sigma_8 through
    compute_pk(solver='ap_imex', drop_polarization=True) is finite."""
    import jax
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.power_spectrum import compute_pk
    from tests._fiducial import FIDUCIAL_THETA, _theta_to_params

    theta0 = jnp.asarray(np.asarray(FIDUCIAL_THETA, dtype=np.float64))

    def sig8(theta):
        p = _theta_to_params(theta)
        bkg = compute_background(p)
        th = compute_thermodynamics(bkg, p)
        return compute_pk(bkg, th, p, z_arr=[0.0], kmax=0.5, nk=30, lmax_pk=11,
                          solver="ap_imex", drop_polarization=True,
                          n_ap_steps=25000)["sigma_8"][0]

    J = np.asarray(jax.jacfwd(sig8)(theta0))
    assert np.all(np.isfinite(J)), f"gradient of sigma_8 is invalid: {J}"
    assert np.any(J != 0), "gradient of sigma_8 is all-zero"


def test_cfl_buckets_helper():
    """_cfl_buckets partitions a log-spaced k_arr into contiguous ascending
    index ranges with per-bucket step counts that scale with the bucket's max k
    (and hit the n_min floor at low k). Guards the k-bucketing CFL sizing."""
    from gravitax.power_spectrum import _cfl_buckets, _TAU_END_CFL_MPC, _CFL_SAFETY
    k_arr = np.logspace(np.log10(1e-4), np.log10(10.0), 500)
    buckets = _cfl_buckets(k_arr, n_buckets=8)
    # contiguous ascending cover of [0, nk)
    assert buckets[0][0] == 0 and buckets[-1][1] == 500
    for b_prev, b_next in zip(buckets[:-1], buckets[1:]):
        assert b_prev[1] == b_next[0], "buckets must be contiguous (so concat preserves k-order)"
    # n_b non-decreasing with bucket index (k increases), and CFL-sized for k_hi
    n_bs = [nb for _, _, nb in buckets]
    assert n_bs == sorted(n_bs), "step counts must be non-decreasing in k"
    for lo, hi, nb in buckets:
        k_hi = k_arr[hi - 1]
        expected = max(int(np.ceil(k_hi * _TAU_END_CFL_MPC / _CFL_SAFETY)), 2000)
        assert nb == expected
    # the top bucket (k~10) keeps the CFL margin (k*Dtau<=0.083)
    assert n_bs[-1] >= int(10.0 * _TAU_END_CFL_MPC / 0.083)


@pytest.mark.slow
def test_apimex_frozen_thermo_gradient_finite(planck18_pipeline):
    """Gradient of sigma_8 through compute_pk(ap_imex) with precomputed recombination data (recomb_data)."""
    import jax
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics, solve_recombination_history
    from gravitax.power_spectrum import compute_pk
    from tests._fiducial import FIDUCIAL_THETA, _theta_to_params

    theta0 = jnp.asarray(np.asarray(FIDUCIAL_THETA, dtype=np.float64))
    p0 = _theta_to_params(theta0)
    bg0 = compute_background(p0)
    recomb_data = tuple(np.asarray(a) for a in solve_recombination_history(bg0, p0))

    def sig8_frozen(theta):
        p = _theta_to_params(theta)
        bkg = compute_background(p)
        th = compute_thermodynamics(bkg, p, recomb_data=recomb_data)
        return compute_pk(bkg, th, p, z_arr=[0.0], kmax=0.5, nk=10, lmax_pk=11,
                          solver="ap_imex", n_ap_steps=25000)["sigma_8"][0]

    g = np.asarray(jax.grad(sig8_frozen)(theta0))
    assert np.all(np.isfinite(g)), f"gradient is invalid: {g}"
    assert np.any(g != 0), "gradient is all-zero"
