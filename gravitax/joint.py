"""Joint compute_cls_and_pk entry point.

ONE perturbation solve shared between C_ℓ (line-of-sight integration)
and P(k) (matter extraction).
"""
from __future__ import annotations

import numpy as np
import time as _time
import warnings

import jax
import jax.numpy as jnp

from gravitax.background import conformal_time
from gravitax.grids import place_tau_nodes
from gravitax.perturbations import tabulate_perturbation_inputs
from gravitax.solvers import _evolve_single_k_joint
from gravitax.assembly import _los_and_assemble_from_sources, _make_per_k_tols
from gravitax.primordial import primordial_pk
from gravitax.los_integration import _tabulate_jl


_SUPPORTED_LMAX = (25, 50)
_SUPPORTED_SOLVERS = ('rodas5p', 'kvaerno5')


from gravitax._verbose import vprint as _vprint  # noqa: E402


def _validate_joint_kwargs(lmax_joint, solver, kmax_joint, kmax_pk):
    if lmax_joint not in _SUPPORTED_LMAX:
        raise ValueError(
            f"lmax_joint={lmax_joint!r}; supported values are "
            f"{set(_SUPPORTED_LMAX)}.")
    if solver not in _SUPPORTED_SOLVERS:
        raise ValueError(
            f"solver={solver!r}; joint API supports {_SUPPORTED_SOLVERS}.")
    if kmax_pk is not None and kmax_pk > kmax_joint:
        raise ValueError(
            f"kmax_pk={kmax_pk!r} > kmax_joint={kmax_joint!r}; "
            f"P(k) output range cannot exceed the joint solve range.")


def _compute_cls_and_pk_inner(
        # k / tau grids
        k_joint_jax, k_cls_jax, tau_save_jax, k_fine_jax, lnk_fine,
        cls_idx_jax, pk_idx_jax,
        # background scalars + splines
        bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
        tau0_jax, tau_star_jax,
        bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
        # bessel + ell tables
        jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
        ells_compute_jax, ells_all_f,
        x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
        # primordial / units
        A_s, n_s, k_pivot, T_cmb,
        # P(k) inputs
        inv_sort_jax, h, f_b, f_c, fm_c, fm_b, fm_nu,
        # static kwargs (passed via static_argnames at JIT level)
        n_cls=None,
        logrhonu_spline=None, logpnu_spline=None,
        use_rodas5=False, has_massive_nu_pert=False, lmax=None,
        rtol_arr=None, atol_arr=None, max_steps=262144,
        solver_name=None,
        ell_loop='map', los_k_chunk_size=None,
        n_run=0.0):
    """JIT-compiled inner: joint ODE solve + C_ℓ projection + P(k) projection.

    Mirrors ``_compute_cls_inner`` in ``assembly.py``: every input is a JAX
    array or a CubicSpline PyTree; no Python control flow, no print
    statements, no numpy. Static knobs that affect tracing live in
    ``_compute_cls_and_pk_inner_jit``'s ``static_argnames`` set.

    Returns a 12-tuple of JAX arrays:
        (Dl_TT, Dl_EE, Dl_TE, Dl_pp,
         P_k, P_cb, P_m, T_cdm, T_b, T_total, sigma_8, sigma_8_cb)

    The wrapper ``compute_cls_and_pk`` packs these into the two result
    dicts in numpy or JAX form depending on whether it's under tracing.
    """
    # --- 1. Joint ODE solve via lax.map over (k, rtol_k, atol_k) ---
    # Per-k ODE tolerance: high-k P(k) modes run at a looser rtol than the tight
    # low-k / C_ℓ modes (built by the wrapper via _make_per_k_tols).
    def _solve_one_k(k, rtol_k, atol_k):
        return _evolve_single_k_joint(
            k, tau_save_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
            sp_vis, sp_exptau, tau0_jax,
            bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            use_rodas5=use_rodas5,
            logrhonu_spline=logrhonu_spline,
            logpnu_spline=logpnu_spline,
            has_massive_nu_pert=has_massive_nu_pert,
            lmax=lmax,
            rtol=rtol_k, atol=atol_k, max_steps=max_steps,
            solver_name=solver_name,
        )

    out = jax.lax.map(lambda a: _solve_one_k(a[0], a[1], a[2]),
                      (k_joint_jax, rtol_arr, atol_arr))
    (src_j0_all, src_j1_all, src_j2_all, src_E_all, weyl_all,
     delta_c_all, delta_b_all, delta_nu_all) = out

    # --- 2. Split tau axis: C_ℓ slice (cls_idx) and P(k) slice (pk_idx).
    #       Also slice k-axis for C_ℓ to the first n_cls modes (k ≤ 0.5). ---
    src_j0_cls = src_j0_all[:n_cls, cls_idx_jax]   # (n_cls, N_tau)
    src_j1_cls = src_j1_all[:n_cls, cls_idx_jax]
    src_j2_cls = src_j2_all[:n_cls, cls_idx_jax]
    src_E_cls  = src_E_all[:n_cls,  cls_idx_jax]
    weyl_cls   = weyl_all[:n_cls,   cls_idx_jax]

    delta_c_pk = delta_c_all[:, pk_idx_jax]   # (nk_joint, nz)
    delta_b_pk = delta_b_all[:, pk_idx_jax]
    delta_nu_pk = delta_nu_all[:, pk_idx_jax]

    # --- 3. C_ℓ projection ---
    # The joint k-grid spans [k_min_joint, kmax_joint]; C_ℓ only needs k ≤ 0.5.
    # We pass k_cls_jax (the clipped joint k-grid) into the LOS pipeline.
    tau_cls_jax = tau_save_jax[cls_idx_jax]   # (N_tau,)
    Dl_TT, Dl_EE, Dl_TE, Dl_pp, _Delta_T, _Delta_E, _weyl_pass = \
        _los_and_assemble_from_sources(
            src_j0_cls, src_j1_cls, src_j2_cls, src_E_cls, weyl_cls,
            k_cls_jax, tau_cls_jax, k_fine_jax, lnk_fine,
            tau0_jax, tau_star_jax,
            jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
            ells_compute_jax,
            x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
            A_s, n_s, k_pivot, T_cmb, ells_all_f,
            ell_loop=ell_loop,
            los_k_chunk_size=los_k_chunk_size,
            n_run=n_run,
        )

    # --- 4. P(k) projection (JIT-friendly traced path) ---
    # Re-order z axis from sorted-tau order back to user-z order.
    dc_o = delta_c_pk[:, inv_sort_jax]       # (nk, nz)
    db_o = delta_b_pk[:, inv_sort_jax]
    dnu_o = delta_nu_pk[:, inv_sort_jax]
    # cold-matter (cdm + baryon) contrast; this is the P_k input
    cdm_part = f_c * dc_o
    dcb_o = cdm_part + f_b * db_o
    # total-matter contrast including the massive neutrinos (P_m input)
    c_part = fm_c * dc_o
    b_part = fm_b * db_o
    dtot_o = c_part + b_part + fm_nu * dnu_o

    ksq = k_joint_jax ** 2
    ref_c = dc_o[0, :] / ksq[0]
    ref_b = db_o[0, :] / ksq[0]
    ref_m = dcb_o[0, :] / ksq[0]
    T_cdm_j = (dc_o / ksq[:, None]) / ref_c
    T_b_j   = (db_o / ksq[:, None]) / ref_b
    T_total_j = (dcb_o / ksq[:, None]) / ref_m

    P_primordial = (2.0 * jnp.pi**2 / k_joint_jax**3
                    * primordial_pk(A_s, n_s, k_pivot, n_run, k_joint_jax))
    P_k_j = P_primordial[:, None] * dcb_o ** 2
    P_cb_j = P_k_j                                       # cb == P_k
    P_m_j = P_primordial[:, None] * dtot_o ** 2    # nu-inclusive

    P_k_arr     = P_k_j.T          # (nz, nk)
    P_cb_arr    = P_cb_j.T
    P_m_arr     = P_m_j.T
    T_cdm_arr   = T_cdm_j.T
    T_b_arr     = T_b_j.T
    T_total_arr = T_total_j.T

    def _sigma8_jax(P_row):
        R = 8.0 / h
        x = k_joint_jax * R
        W = jnp.where(x < 1e-3, 1.0 - x**2 / 10.0,
                      3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x**3)
        integrand = k_joint_jax ** 2 * P_row * W ** 2 / (2.0 * jnp.pi ** 2)
        return jnp.sqrt(jnp.trapezoid(integrand, k_joint_jax))
    sigma8_arr = jax.vmap(_sigma8_jax)(P_k_arr)
    sigma8_cb_arr = jax.vmap(_sigma8_jax)(P_cb_arr)

    return (Dl_TT, Dl_EE, Dl_TE, Dl_pp,
            P_k_arr, P_cb_arr, P_m_arr, T_cdm_arr, T_b_arr, T_total_arr,
            sigma8_arr, sigma8_cb_arr)


# JIT-compiled inner. The set of static_argnames mirrors
# ``_compute_cls_inner_jit``.
_compute_cls_and_pk_inner_jit = jax.jit(
    _compute_cls_and_pk_inner,
    static_argnames=('n_cls', 'use_rodas5', 'has_massive_nu_pert', 'max_steps',
                     'lmax', 'solver_name',
                     'ell_loop', 'los_k_chunk_size'),
)


def compute_cls_and_pk(
    bg, thermo, params,
    *,
    # Joint solve knobs
    lmax_joint: int = 25,
    solver: str = 'rodas5p',
    nk_joint: int = 600,
    k_min_joint: float = 1e-5,
    kmax_joint: float = 10.0,
    # P(k)-specific
    z_arr=None,
    kmax_pk=None,
    nk_pk_out=None,
    # C_ℓ-specific (subset of compute_cls kwargs we explicitly forward;
    # rest stay at compute_cls defaults inside _compute_cls_and_pk_inner)
    N_k_fine: int = 6000,
    N_tau: int = 2000,
    los_method: str = 'trapezoid',
    lens_method: str = 'limber_hybrid',
    bessel_dx: float = 0.01,
    # Shared
    rtol: float = 1e-5,
    atol: float = 1e-8,
    max_steps: int = 262144,
):
    """Joint C_ℓ + P(k) from a single shared perturbation solve.


    Returns
    -------
    (cls_dict, pk_dict)
        ``cls_dict`` has the same shape as ``compute_cls``'s return value.
        ``pk_dict``  has the same shape as ``compute_pk``'s return value.
    """
    from gravitax.solvers import resolve_solver_alias
    solver = resolve_solver_alias(solver)
    _validate_joint_kwargs(lmax_joint, solver, kmax_joint, kmax_pk)

    if (params.get('dark_energy_model', 'fluid') != 'fluid'
            or float(params.get('w0', -1.0)) != -1.0
            or float(params.get('wa', 0.0)) != 0.0):
        raise NotImplementedError(
            "This configuration is not available in this release.")

    if float(params.get('omk', 0.0)) != 0.0:
        raise NotImplementedError(
            "This configuration is not available in this release.")

    if los_method != 'trapezoid':
        raise NotImplementedError(
            "This configuration is not available in this release.")

    # --- 1. Build joint k-grid (single log-spaced, nk_joint pts) ---
    k_joint = np.logspace(np.log10(k_min_joint), np.log10(kmax_joint), nk_joint)
    k_joint_jax = jnp.asarray(k_joint, dtype=jnp.float64)

    # Per-k ODE tolerance: low-k stays tight
    # (the public rtol/atol); k>0.01 runs the P(k)-adequate rtol=1e-4.
    # The k_split=0.01 and
    # rtol schedule match compute_cls's DEFAULT_PER_K_TOL (presets.py),
    # so the joint's C_ℓ modes are rtol-consistent with compute_cls; the
    # atol here stays the joint's uniform value (not DEFAULT_PER_K_TOL's split
    # 1e-10/1e-6), since rtol*|y| dominates error control.
    per_k_tol = dict(k_split=0.01, rtol_lo=rtol, atol_lo=atol,
                     rtol_hi=1e-4, atol_hi=atol)
    rtol_arr, atol_arr = _make_per_k_tols(k_joint_jax, per_k_tol)

    # --- 2. Build z_arr conformal times ---
    if z_arr is None:
        z_arr_local = np.array([0.0])
    else:
        z_arr_local = np.atleast_1d(np.asarray(z_arr, dtype=np.float64))
    # Sort descending in z (= ascending in tau), mirror compute_pk.
    neg_z = -z_arr_local
    zorder = np.argsort(neg_z)
    z_sorted = z_arr_local[zorder]
    a_sorted = 1.0 / (1.0 + z_sorted)
    # conformal_time(a, bg) may carry tracers from bg; stack as
    # jnp scalars (as in compute_pk).
    tau_pk_list = [conformal_time(float(a), bg) for a in a_sorted]
    tau_pk = (jnp.stack(tau_pk_list) if len(tau_pk_list) > 1
              else jnp.reshape(tau_pk_list[0], (1,)))
    # For the merge-sort + index-bookkeeping we need a concrete tau_pk; build
    # a numpy mirror by casting (matches compute_cls's mix of numpy grids +
    # JAX tau_out). Under tracing, bg['tau0'] is a tracer; concrete-shape
    # bookkeeping uses a stop_gradient'd shadow.
    try:
        tau_pk_np = np.asarray(tau_pk, dtype=np.float64)
    except (jax.errors.TracerArrayConversionError, TypeError):
        tau_pk_np = np.array([float(jax.lax.stop_gradient(t)) for t in tau_pk_list])

    # --- 3. Build C_ℓ τ-grid (mirrors compute_cls: log-spaced from 1.0 to
    #       tau0-1 with k-mode-aware refinement). Uses gravitax.grids.place_tau_nodes,
    #       the same helper compute_cls uses. ---
    def _freeze(x):
        # Concrete float, tangent severed (matches the tau_pk_np shadow above).
        try:
            return float(x)
        except (jax.errors.TracerArrayConversionError, TypeError):
            return float(jax.lax.stop_gradient(x))
    tau0_concrete = _freeze(bg['tau0'])
    # k_top for place_tau_nodes: use the C_ℓ k-range upper bound (k <= 0.5).
    kmax_cls = min(0.5, kmax_joint)
    # place_tau_nodes is pure numpy and reads 5 thermo scalars (tau_star/delta_tau_rec/r_s/
    # tau_reion/delta_tau_reion). The C_ℓ tau nodes are concrete; derivatives flow through
    # the traced source functions and tau0 (chi = tau0 - tau in the LOS). bg is not read by
    # place_tau_nodes when the upper end of tau_range is given, so it needn't be frozen.
    thermo_grid = {k: _freeze(thermo[k]) for k in
                   ('tau_star', 'delta_tau_rec', 'r_s', 'tau_reion', 'delta_tau_reion')}
    tau_cls = place_tau_nodes(
            n_nodes=N_tau,
            k_top=kmax_cls,
            bg=bg,
            thermo=thermo_grid,
            tau_range=(1.0, tau0_concrete - 1.0))

    # --- 4. Merge-sort tau_cls + tau_pk; record gather indices ---
    tau_save = np.concatenate([tau_cls, tau_pk_np])
    sort_order = np.argsort(tau_save)
    tau_save_sorted = tau_save[sort_order]
    # Positions of cls / pk entries in the sorted array:
    cls_positions_unsorted = np.arange(0, N_tau)
    pk_positions_unsorted = np.arange(N_tau, N_tau + len(tau_pk_np))
    # inverse permutation: where each original index landed after sort
    inv_sort = np.argsort(sort_order)
    cls_idx = inv_sort[cls_positions_unsorted]
    pk_idx = inv_sort[pk_positions_unsorted]
    # The sort/index bookkeeping above stays concrete (built from the tau_pk_np shadow),
    # but the SOLVER save array must carry the TRACED P(k) save times so the ODE solver
    # differentiates sol.ys wrt them (d(ys)/d(tau_pk) = local-interpolant slope ≈ RHS;
    # this is what captures the d(tau0)/d(param) structure-growth term). Scatter the live
    # traced tau_pk into the pk positions; the C_ℓ positions keep the concrete
    # tau_save_sorted values (so C_ℓ matches compute_cls's concrete-node approach). As in
    # standalone compute_pk, tau_out is kept traced. The forward values are unchanged:
    # when not tracing, tau_pk == tau_pk_np == tau_save_sorted[pk_idx]
    # elementwise, so .set is a numeric no-op that only attaches the tangent. pk_idx[j] is
    # the sorted slot of the j-th pk time and tau_pk[j] is its traced twin (both in
    # a_sorted/z_sorted order), so the scatter is order-consistent with the pk_idx gather +
    # inv_sort_jax z-restore downstream.
    tau_save_jax = (jnp.asarray(tau_save_sorted, dtype=jnp.float64)
                    .at[pk_idx].set(tau_pk))
    cls_idx_jax = jnp.asarray(cls_idx)
    pk_idx_jax  = jnp.asarray(pk_idx)

    # --- 5. Perturbation grid + background scalars (mirror compute_cls /
    #       compute_pk setup) ---
    _vprint("Setting up perturbation grid (joint)...")
    pg_setup = tabulate_perturbation_inputs(bg, thermo)
    bg_state = pg_setup['bg_vec']
    sp_a, sp_opacity, sp_cs2 = pg_setup['sp_a'], pg_setup['sp_opacity'], pg_setup['sp_cs2']
    sp_vis, sp_exptau = pg_setup['sp_vis'], pg_setup['sp_exptau']
    logrhonu_spline = pg_setup['logrhonu_spline']
    logpnu_spline = pg_setup['logpnu_spline']
    has_massive_nu_pert = params.get('mnu', 0.0) > 0

    bg_grhornomass = jnp.float64(bg['grhornomass'])
    bg_grhob = jnp.float64(bg['grhob'])
    bg_grhoc = jnp.float64(bg['grhoc'])
    grho_rad = jnp.float64(pg_setup['grho_rad'])
    tau0_jax = jnp.float64(pg_setup['tau0'])
    tau_star_jax = jnp.float64(thermo['tau_star'])

    # --- 6. C_ℓ-side scaffolding: clip joint k-grid to k ≤ 0.5, build
    #       k_fine + ell grid + Bessel tables (numpy/scipy — outside JIT). ---
    k_joint_np = np.asarray(jax.lax.stop_gradient(k_joint_jax))
    mask_cls_np = k_joint_np <= 0.5
    n_cls = int(mask_cls_np.sum())
    if n_cls < 16:
        raise ValueError(
            f"Joint k-grid yielded only {n_cls} modes with k≤0.5; "
            f"increase nk_joint or lower k_min_joint to get enough C_ℓ k-coverage.")
    # k_joint is sorted log-spaced so the mask is a contiguous prefix.
    cls_slice = slice(0, n_cls)
    k_cls_jax = k_joint_jax[cls_slice]
    k_cls_np = k_joint_np[cls_slice]

    # k_fine for LOS: log-spaced over the C_ℓ k-range, N_k_fine points.
    k_fine_np = np.logspace(np.log10(k_cls_np[0]),
                            np.log10(k_cls_np[-1]),
                            N_k_fine)
    k_fine_jax = jnp.asarray(k_fine_np, dtype=jnp.float64)
    lnk_fine = jnp.log(k_fine_jax)

    # Build ell grid (same as compute_cls).
    lmax_out = params['ell_max']
    ells_compute = np.unique(np.concatenate([
        np.arange(2, 100, 1),
        np.arange(100, 500, 2),
        np.arange(500, 1000, 4),
        np.arange(1000, lmax_out + 1, 4),
        np.array([lmax_out]),
    ]))
    ells_compute = ells_compute[ells_compute <= lmax_out]

    # Bessel tables (numpy/scipy — uses disk cache via _tabulate_jl).
    chi_max = float(tau0_concrete) - float(tau_cls[0])
    bessel_xmax = float(k_fine_np[-1]) * chi_max + 2.0
    (x0_tab, inv_dx_tab, n_x_tab,
     jl_tab, jl1_tab, djl_tab, djl1_tab, _bessel_dx_ret) = _tabulate_jl(
        ells_compute, bessel_xmax, bessel_dx)
    assert _bessel_dx_ret == bessel_dx

    jl_tab_jax = jnp.asarray(jl_tab)
    jl1_tab_jax = jnp.asarray(jl1_tab)
    djl_tab_jax = jnp.asarray(djl_tab)
    djl1_tab_jax = jnp.asarray(djl1_tab)
    ells_compute_jax = jnp.asarray(ells_compute, dtype=jnp.float64)
    ells_out = np.arange(2, 1 + lmax_out)
    ells_out_f = jnp.asarray(ells_out, dtype=jnp.float64)

    # --- 7. P(k) bookkeeping: order indices + fractions for inner ---
    # The inner re-orders along the z-axis (sort-tau -> user-z) using inv_sort.
    inv_sort_z = np.argsort(zorder)
    inv_sort_jax = jnp.asarray(inv_sort_z)

    hubble = params['h']
    hsq = hubble**2
    om_b, om_c = params['omega_b_h2'] / hsq, params['omega_c_h2'] / hsq
    om_cb = om_b + om_c
    frac_b = om_b / om_cb
    frac_c = om_c / om_cb

    # Massive-neutrino comoving-density weight for the nu-inclusive
    # P_m (omega_mnu_h2 = grho_mnu * rhonu(a=1) / grhocrit_h2). Zero when mnu=0.
    # JAX-native (no float()): keeps the weights differentiable wrt mnu.
    from gravitax.constants import c_km_s as _c_km_s
    _grhocrit_h2 = 3.0 * (100.0 / _c_km_s) ** 2
    if has_massive_nu_pert and logrhonu_spline is not None:
        _rhonu_today = jnp.exp(logrhonu_spline.evaluate(jnp.float64(0.0)))
        nu_dens = bg['grho_mnu'] * _rhonu_today
        omega_mnu_h2 = nu_dens / _grhocrit_h2
    else:
        omega_mnu_h2 = jnp.float64(0.0)
    w_cdm = params['omega_c_h2']
    w_bar = params['omega_b_h2']
    w_tot_m = w_cdm + w_bar + omega_mnu_h2
    fm_c = w_cdm / w_tot_m
    fm_b = w_bar / w_tot_m
    fm_nu = omega_mnu_h2 / w_tot_m

    # --- 8. Detect tracing + dispatch ---
    _is_tracing = (
        isinstance(params['A_s'], jax.core.Tracer)
        or any(isinstance(v, jax.core.Tracer) for v in bg.values()
               if hasattr(v, 'dtype'))
    )

    use_rodas5 = (solver == 'rodas5p')     # the evolve function maps use_rodas5=True to Rodas5P
    _vprint(f"Joint solve: {nk_joint} k-modes in [{k_min_joint:.0e}, {kmax_joint:.1f}] Mpc^-1, "
          f"lmax_joint={lmax_joint}, solver={solver}, N_tau={N_tau}, nz={len(tau_pk_np)}, "
          f"n_cls={n_cls}...")
    t0 = _time.time()

    # The joint solve runs on ALL k_joint_jax (P(k) needs the full range).
    # The inner slices the first n_cls k-modes for C_ℓ (k ≤ 0.5). n_cls is
    # static so JIT can slice with a Python int.
    inner_fn = _compute_cls_and_pk_inner_jit if not _is_tracing else _compute_cls_and_pk_inner
    (Dl_TT, Dl_EE, Dl_TE, Dl_pp, P_k_arr_j, P_cb_arr_j, P_m_arr_j,
     T_cdm_j, T_b_j, T_total_j, sigma8_j, sigma8_cb_j) = inner_fn(
        # k / tau
        k_joint_jax, k_cls_jax, tau_save_jax, k_fine_jax, lnk_fine,
        cls_idx_jax, pk_idx_jax,
        # background scalars + splines
        bg_state, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
        tau0_jax, tau_star_jax,
        bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
        # bessel + ell
        jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
        ells_compute_jax, ells_out_f,
        x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
        # primordial / units
        params['A_s'], params['n_s'], params['k_pivot'], params['T_cmb'],
        # P(k) inputs
        inv_sort_jax, hubble, frac_b, frac_c, fm_c, fm_b, fm_nu,
        # static kwargs
        n_cls=n_cls,
        logrhonu_spline=logrhonu_spline, logpnu_spline=logpnu_spline,
        use_rodas5=use_rodas5,
        has_massive_nu_pert=has_massive_nu_pert,
        lmax=lmax_joint,
        rtol_arr=rtol_arr, atol_arr=atol_arr, max_steps=max_steps,
        solver_name=None,
        ell_loop='map', los_k_chunk_size=None,
        n_run=params.get('n_run', 0.0),
    )
    if not _is_tracing:
        Dl_TT.block_until_ready()
        # Optional output check.
        for _nm, _a in (('P_k', P_k_arr_j), ('sigma_8', sigma8_j), ('Dl_TT', Dl_TT)):
            if not bool(np.all(np.isfinite(np.asarray(_a)))):
                raise ValueError(
                    f"compute_cls_and_pk returned an invalid {_nm}.")
    t1 = _time.time()
    _vprint(f"  joint inner done in {t1 - t0:.1f}s")

    # --- 9. Pack result dicts ---
    if _is_tracing:
        cls_dict = {
            'ells': ells_out,
            'Dl_TT': Dl_TT,
            'Dl_EE': Dl_EE,
            'Dl_TE': Dl_TE,
            'Dl_pp': Dl_pp,
        }
        pk_dict = {
            'k': np.asarray(k_joint),
            'z': z_arr_local,
            'P_k': P_k_arr_j,
            'P_cb': P_cb_arr_j,
            'P_m': P_m_arr_j,
            'T_cdm': T_cdm_j,
            'T_b': T_b_j,
            'T_total': T_total_j,
            'sigma_8': sigma8_j,
            'sigma_8_cb': sigma8_cb_j,
        }
    else:
        cls_dict = {
            'ells': ells_out,
            'Dl_TT': np.asarray(Dl_TT),
            'Dl_EE': np.asarray(Dl_EE),
            'Dl_TE': np.asarray(Dl_TE),
            'Dl_pp': np.asarray(Dl_pp),
        }
        pk_dict = {
            'k': np.asarray(k_joint),
            'z': z_arr_local,
            'P_k': np.asarray(P_k_arr_j),
            'P_cb': np.asarray(P_cb_arr_j),
            'P_m': np.asarray(P_m_arr_j),
            'T_cdm': np.asarray(T_cdm_j),
            'T_b': np.asarray(T_b_j),
            'T_total': np.asarray(T_total_j),
            'sigma_8': np.asarray(sigma8_j),
            'sigma_8_cb': np.asarray(sigma8_cb_j),
        }

    return cls_dict, pk_dict
