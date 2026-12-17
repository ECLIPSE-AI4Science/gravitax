"""ODE solvers and single-k evolution for the Boltzmann hierarchy.

The stiff solver of every Rosenbrock lane is Rodas5P (Steinebach 2023): gradsolve's step (MIT, vendored in
``gradsolve.solvers.rodas5p_step``) inside the adaptive step loop, through the solver classes of
``gravitax/rodas5p.py``. ``solver='rodas5'`` is accepted as ``'rodas5p'`` (``resolve_solver_alias``).
"""

import warnings

import numpy as np
import jax
import jax.numpy as jnp
import diffrax
from gravitax.solver_status import diffeqsolve as _diffeqsolve
import equinox as eqx
import lineax
from gravitax.perturbations import (NVAR, IX_ETAK, IX_CLXC, IX_CLXB, IX_VB,
    IX_G, IX_POL, IX_R, IX_NU, LMAXG, LMAXPOL, LMAXNR, LMAXNU, NQMAX,
    initial_state_adiabatic, _mode_equations, _boltzmann_rhs_concat,
    _metric_and_fluid_terms, make_hierarchy_config)
from gravitax.spline import CubicSpline
from gravitax.solver_status import (_STATUS_MESSAGES, _check_status, _diffrax_status, _mask_failed, _solve_lane,  # noqa: F401
                                    _with_status)


# --- Rodas5P lanes: dispatch flags and the solver alias ---

def resolve_solver_alias(solver, stacklevel=3):
    """Map ``'rodas5'`` to ``'rodas5p'``.

    Every Rosenbrock lane runs gradsolve's Rodas5P.
    ``solver='rodas5'`` is accepted as ``'rodas5p'``. Any other value is
    returned unchanged.
    """
    if solver == 'rodas5':
        warnings.warn(
            "solver='rodas5' is treated as solver='rodas5p' (Rodas5P).", DeprecationWarning, stacklevel=stacklevel)
        return 'rodas5p'
    return solver


def _rodas_name(solver_name):
    """Internal form of resolve_solver_alias for the _evolve_* functions (no warning; 'rodas5' is treated as Rodas5P)."""
    return 'rodas5p' if solver_name == 'rodas5' else solver_name


# Mixed-precision LU (lu_precision='fp32'): set by assembly / power_spectrum before tracing their fp32 jit
# variants and read at trace time by the Rosenbrock lanes: W = I - gamma dt J is factorised and solved in float32,
# the state staying float64, through gradsolve's solve_w= hook (gravitax.rodas5p.solve_w_fp32).
_RODAS5_USE_FP32_LU: bool = False

# Coloured sparse Jacobian (gravitax/sparse_jac.py, gradsolve's jac= hook) and block Schur-complement solver
# (gravitax/block_solver.py, solve_w=) on the one-mode Rosenbrock lanes where the caller sets use_sparse (compute_cls:
# the 'sequential' / 'map' CPU paths, and the one-mode P(k) transfer lane).  True (default) = both
# hooks; 'jac' or 'block' = one of them; False = gradsolve's defaults (a Jacobian from automatic differentiation, dense
# LU). Read at trace time.
_RODAS5P_SPARSE_HOOKS = True


def _rodas5p_solver(hier=None, use_sparse=False, batched=False):
    """The Rosenbrock solver of a shared-step batch lane: Rodas5PBatched, with lu_fp32 under _RODAS5_USE_FP32_LU. The one-mode
    lanes run gradsolve's Rodas5P through _rodas5p_ys instead."""
    from gravitax.rodas5p import Rodas5PBatched
    if not batched:
        raise ValueError("This configuration is not available in this release.")
    kw = {}
    if _RODAS5_USE_FP32_LU:
        kw['lu_fp32'] = True
    return Rodas5PBatched(**kw)


def _rosenbrock_controller(rtol, atol, norm):
    """Step-size controller of the Rosenbrock lanes: a PI controller (proportional 0.25, integral 0.8) with the
    step change clipped to [0.3, 20] per step."""
    return diffrax.PIDController(rtol=rtol, atol=atol, norm=norm, pcoeff=0.25, icoeff=0.80, dcoeff=0.0,
                                 factormax=20.0, factormin=0.3)


def _rosenbrock_dt0(tau_start, t1):
    """Initial step size for the Rosenbrock lanes: one quarter of the starting time,
    capped at half of the integration span."""
    span_cap = 0.5 * (t1 - tau_start)
    return jnp.minimum(tau_start / 4.0, span_cap)


# --- Error norms of the step-size controller ---
# the PID step-size controller hands its norm the SCALED error e_i = err_i / (atol + rtol max(|y0_i|, |y1_i|)) and
# accepts the step when norm(e) < 1. Our norms are root-mean-squares of e over a subset of the state: by default
# the fluid variables (eta k, delta_c, delta_b, v_b, Theta_0, Theta_1 = state indices 0-5). The high multipoles
# The controller norm is taken over the fluid variables.

_FLUID_IDX = (0, 1, 2, 3, 4, 5)        # eta k, delta_c, delta_b, v_b, Theta_0, Theta_1
_MATTER_IDX = (0, 1, 2, 3)             # eta k, delta_c, delta_b, v_b


def _rms_over(e, idx):
    """sqrt( mean over i in idx of e_i^2 ), taken over the last axis (idx: a tuple of state indices)."""
    idx = tuple(int(i) for i in idx)
    if idx == tuple(range(len(idx))):
        sub = e[..., :len(idx)]
    else:
        sub = e[..., np.asarray(idx)]
    return jnp.sqrt(jnp.mean(sub ** 2, axis=-1))


def _rms_norm(idx=_FLUID_IDX):
    """Controller norm for one mode, state (nvar,): the RMS of the scaled error over ``idx``."""
    return lambda e: _rms_over(e, idx)


_filtered_norm = _rms_norm(_FLUID_IDX)


def _rodas5p_hooks(f, hier, use_sparse):
    """(jac, solve_w) for gradsolve's Rodas5P step on one mode, ``f(t, y, p)`` the one-mode right-hand side: the
    coloured sparse Jacobian and (float64 only) the block solver when use_sparse and _RODAS5P_SPARSE_HOOKS, the
    float32 LU under _RODAS5_USE_FP32_LU, otherwise automatic differentiation and one LU factorisation per step."""
    from gradsolve.solvers.rodas5p_step import lu_solve_w
    from gravitax.rodas5p import coloured_jacobian, solve_w_block, solve_w_fp32
    if _RODAS5P_SPARSE_HOOKS not in (False, None, True, 'jac', 'block'):
        raise ValueError(f"_RODAS5P_SPARSE_HOOKS must be False, True, 'jac' or 'block', got {_RODAS5P_SPARSE_HOOKS!r}")
    hooks = {True: ('jac', 'block'), 'jac': ('jac',), 'block': ('block',)}.get(_RODAS5P_SPARSE_HOOKS, ())
    jac, solve_w = None, lu_solve_w
    # The coloured Jacobian and the block solver are built for the hierarchy without the dark-energy fluid variables;
    # with them (w0 / wa), automatic differentiation and one LU factorisation per step.
    if use_sparse and hooks and hier is not None and hier.get('ix_fld') is None:
        if 'jac' in hooks:
            from gravitax.sparse_jac import get_sparse_jacobian_config
            seed, colors, mask = get_sparse_jacobian_config(hier)
            jac = lambda t, y, p: coloured_jacobian(lambda yy: f(t, yy, p), y, seed, colors, mask)  # noqa: E731
        if 'block' in hooks and not _RODAS5_USE_FP32_LU:
            from gravitax.block_solver import get_block_config
            solve_w = solve_w_block(get_block_config(hier))
    if _RODAS5_USE_FP32_LU:
        solve_w = solve_w_fp32
    return jac, solve_w


def _rodas5p_norm_idx(hier):
    """State indices in the error norm of the C_l Rodas5P lane: the fluid variables (eta k, delta_c, delta_b, v_b,
    Theta_0, Theta_1), the photon quadrupole, the first polarisation multipole and the massless-neutrino density,
    velocity and quadrupole. The quadrupoles set the anisotropic stress, hence the difference of the two potentials,
    which the fluid variables alone leave uncontrolled."""
    idx = list(_FLUID_IDX) + [hier['ix_g'] + 2]
    if hier.get('has_pol', True):
        idx.append(hier['ix_pol'])
    idx += [hier['ix_r'], hier['ix_r'] + 1, hier['ix_r'] + 2]
    return tuple(sorted({int(i) for i in idx}))


# Gains of the step-size controller of the one-mode Rosenbrock lanes (gradsolve's convention: an accepted step
# multiplies the step size by 0.9 err**-beta1 err_prev**beta2, clipped to [0.2, 5]).
_RODAS5P_BETA1, _RODAS5P_BETA2 = 0.2, 0.0


def _rodas5p_ys(rhs, tau_start, ts, y0, rtol, atol, max_steps, *, hier=None, use_sparse=False,
                norm_idx=_FLUID_IDX, dt0=None):
    """One mode from tau_start to ts[-1] with gradsolve's adaptive Rodas5P; the state at each time of ts,
    shape (len(ts), nvar). ``rhs(t, y, args)`` is the one-mode right-hand side; rtol and atol may be traced (per-k
    tolerances). Returns (ys, status): status 0 when the mode reached ts[-1], 1 when it used max_steps, 2 when the step size
    became too small; ys is NaN where status != 0. No host callback is compiled."""
    from gradsolve.solvers.rodas5p_saveat import rodas5p_solve_saveat
    f = lambda t, y, p: rhs(t, y, p)  # noqa: E731
    jac, solve_w = _rodas5p_hooks(f, hier, use_sparse)
    if dt0 is None:
        dt0 = _rosenbrock_dt0(tau_start, ts[-1])
    r = rodas5p_solve_saveat(f, tau_start, y0, ts, None, rtol=rtol, atol=atol, norm_idx=norm_idx, dt0=dt0,
                             max_steps=max_steps, beta1=_RODAS5P_BETA1, beta2=_RODAS5P_BETA2,
                             jac=jac, solve_w=solve_w)
    return _mask_failed(r.ys, r.status), r.status


def _batch_rms_norm(e):
    """Controller norm for a batch of modes sharing one step, state (B, nvar): the largest over the modes of each
    mode's RMS over the fluid variables, so that the shared step meets the tolerance in every mode."""
    return jnp.max(_rms_over(e, _FLUID_IDX))


def _make_batch_err_norm(err_norm, k_batch):
    """Error norm of the shared-step batched P(k) transfer solve.

    'fluid'  -- ``_batch_rms_norm``: RMS over the fluid variables (indices 0-5), largest over the modes.
    'matter' -- the same over indices 0-3 only (eta k, delta_c, delta_b, v_b). Theta_0 and Theta_1 are left out:
                under the radiation-streaming blend they keep oscillating at k/sqrt(3) to tau_0; they are left out because
                they do not affect the matter power spectrum.
    """
    del k_batch
    if err_norm == 'fluid':
        return _batch_rms_norm
    if err_norm == 'matter':
        return lambda e: jnp.max(_rms_over(e, _MATTER_IDX))
    if err_norm == 'kweighted':
        raise ValueError("This configuration is not available in this release.")
    raise ValueError(f"err_norm must be 'fluid' or 'matter', got {err_norm!r}")


def _batched_vector_field(t, y_batch, args):
    """dy/dt of a batch of modes, state (B, nvar), for the shared-step solves: ``args = (f_scalar, p_batch)``
    with ``f_scalar(t, y, p)`` the one-mode right-hand side and ``p_batch`` the per-mode parameter (the wavenumber).
    Rodas5PBatched's step does not call it (it vmaps its own step over the modes); the integrator uses it outside the
    step, for its shape checks."""
    f_scalar, p_batch = args
    return jax.vmap(f_scalar, in_axes=(None, 0, 0))(t, y_batch, p_batch)


def _evolve_batch_k(k_batch, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                     sp_vis, sp_exptau,
                     tau0, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                     logrhonu_spline=None, logpnu_spline=None,
                     has_massive_nu_pert=False,
                     rtol=1e-5, atol=1e-9, max_steps=4096,
                     adjoint=None, lmax=None, channel_mask=None,
                     de_dynamical=False, de_model='fluid', curved=False,
                     solver_name='rodas5p', return_status=False):
    """Evolve batch_size k-modes together with one shared adaptive step (Rodas5P, ``gravitax.rodas5p.Rodas5PBatched``).

    The step is gradsolve's Rodas5P applied to every mode at the shared (t, dt); the controller accepts a step when
    the largest per-mode RMS error over the fluid variables is within tolerance (``_batch_rms_norm``).
    ``solver_name`` is 'rodas5p' ('rodas5' is accepted as 'rodas5p').

    Parameters
    ----------
    k_batch : array (batch_size,)
        Wavenumbers for this batch.
    tau_out : array (ntau,)
        Output conformal times.

    Returns
    -------
    src_j0, src_j1, src_j2, src_E, weyl : arrays of shape (batch_size, ntau)
        With return_status=True a sixth array follows: the status of every row, shape (batch_size,). The batch shares one
        solve, so the rows share one status (0 complete, 1 max_steps reached, 2 step size too small, 3 other failure);
        where it is not 0 every array is NaN.
    """
    lmax_kwargs = _lmax_kwargs(lmax)
    if has_massive_nu_pert:
        hier = make_hierarchy_config(de_dynamical=de_dynamical, de_model=de_model,
                                     curved=curved, **lmax_kwargs)
    else:
        hier = make_hierarchy_config(lmaxnu=0, nqmax=0, de_dynamical=de_dynamical,
                                     de_model=de_model, curved=curved, **lmax_kwargs)
    nvar = hier['nvar']
    nqmax = hier['nqmax']
    ix_fld = hier['ix_fld']

    # Common start time: use the standard per-k start time (min(0.001/k, 0.1)),
    # take the MINIMUM across the batch so all modes have a valid starting
    # point. High-k modes need an early start: the adiabatic IC formula's (1-ωτ/5)
    # correction is an expansion in ωτ, which holds up to about τ=0.1 for the
    # fiducial cosmology.
    tau_starts = jnp.minimum(0.001 / k_batch, 0.1)
    tau_start = jnp.min(tau_starts)
    tau_start = jnp.maximum(tau_start, 1e-5)

    # Batched ICs
    amnu = bg_vec[6]
    grho_mnu = bg_vec[5]
    y0_batch = jax.vmap(
        lambda k: initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob,
                                 bg_grhoc, grho_rad,
                                 amnu=amnu, grho_mnu=grho_mnu,
                                 nvar=nvar, nqmax=nqmax,
                                 ix_r=hier['ix_r'], ix_nu=hier['ix_nu'],
                                 de_dynamical=de_dynamical, ix_fld=ix_fld,
                                 w0_de=bg_vec[7], wa_de=bg_vec[8], de_model=de_model, K_curv=(bg_vec[10] if curved else None))
    )(k_batch)  # (batch_size, nvar)

    # Scalar RHS function (per-mode)
    def f_scalar(t, y, k):
        rhs_kw = dict(logrhonu_spline=logrhonu_spline, nvar=nvar,
                      hier=hier, logpnu_spline=logpnu_spline)
        return _mode_equations(t, y, k, bg_vec, sp_a, sp_opacity, sp_cs2, **rhs_kw)

    term = diffrax.ODETerm(_batched_vector_field)
    saveat = diffrax.SaveAt(ts=tau_out)

    if _rodas_name(solver_name) != 'rodas5p':
        raise ValueError(f"_evolve_batch_k: solver_name must be 'rodas5p', got {solver_name!r}")
    solver = _rodas5p_solver(batched=True)
    controller = _rosenbrock_controller(rtol, atol, _batch_rms_norm)
    dt0_val = _rosenbrock_dt0(tau_start, tau_out[-1])

    if adjoint is None:
        adjoint = diffrax.DirectAdjoint()

    sol = _diffeqsolve(
        term, solver, t0=tau_start, t1=tau_out[-1],
        dt0=dt0_val, y0=y0_batch, saveat=saveat,
        stepsize_controller=controller,
        max_steps=max_steps,
        adjoint=adjoint,
        args=(f_scalar, k_batch),
        throw=False,
    )
    sol, status = _solve_lane(sol)

    # sol.ys has shape (ntau, batch_size, nvar)
    # Source pieces for every mode: vmap over the batch, then over the saved times
    ix_pol = hier['ix_pol']
    ix_r = hier['ix_r']
    ix_nu = hier['ix_nu']

    def _sources_one_mode(k, ys_mode):
        """Source pieces of one k-mode at every saved time."""
        def _source_at_tau(tau_y):
            tau_i, y_i = tau_y[0], tau_y[1:]
            return _compute_source_functions_jax(
                tau_i, y_i, k, bg_vec, sp_a, sp_opacity,
                sp_vis, sp_exptau, tau0,
                logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                nqmax=nqmax, ix_nu=ix_nu,
                ix_pol=ix_pol, ix_r=ix_r,
                de_dynamical=de_dynamical, ix_fld=ix_fld, de_model=de_model, curved=curved)
        tau_y_stacked = jnp.column_stack([tau_out[:, None], ys_mode])
        isw_vals, mono_vals, doppler_vals, vis_vals, polter_vals, src_E, weyl_vals = \
            jax.vmap(_source_at_tau)(tau_y_stacked)
        # channel_mask order: [ISW, SW, Doppler, pol]. None → all-on. Captured from enclosing scope.
        if channel_mask is None:
            _cm = jnp.array([True, True, True, True])
        else:
            _cm = channel_mask
        isw_on = jnp.where(_cm[0], isw_vals, 0.0)
        sw_on = jnp.where(_cm[1], vis_vals * mono_vals, 0.0)
        dop_on = jnp.where(_cm[2], vis_vals * doppler_vals, 0.0)
        pol_on = jnp.where(_cm[3], vis_vals * polter_vals, 0.0)
        src_j0 = isw_on + sw_on + 0.625 * pol_on
        src_j1 = dop_on
        src_j2 = 1.875 * pol_on
        return src_j0, src_j1, src_j2, src_E, weyl_vals

    # sol.ys: (ntau, batch_size, nvar) -> transpose to (batch_size, ntau, nvar)
    ys_transposed = jnp.transpose(sol.ys, (1, 0, 2))
    src_j0, src_j1, src_j2, src_E, weyl = jax.vmap(
        _sources_one_mode, in_axes=(0, 0)
    )(k_batch, ys_transposed)

    return _with_status((src_j0, src_j1, src_j2, src_E, weyl),
                        jnp.broadcast_to(status, k_batch.shape), return_status)


def _compute_source_functions_jax(tau, y, k, bg_vec, sp_a, sp_opacity,
                                   sp_vis, sp_exptau, tau0,
                                   logrhonu_spline=None, logpnu_spline=None,
                                   nqmax=NQMAX, ix_nu=IX_NU,
                                   ix_pol=IX_POL, ix_r=IX_R,
                                   de_dynamical=False, ix_fld=None, de_model='fluid',
                                   curved=False, nu_fluid=False, nr_fluid=False):
    """Pieces of the CMB source terms at one (k, tau) point, from the state y of a solved mode.

    Everything is traceable (the splines are pytrees); the callers vmap it over the saved time grid once the mode has
    been integrated. The result is (ISW, monopole, sigma + v_b, visibility, polter, E source, Weyl), in that order.

    The massive-neutrino perturbations enter only when nqmax > 0. Their background density and pressure are always
    included.
    ``nu_fluid``: the massive block is the fluid (delta, u, sigma) of
    ``make_hierarchy_config(nu_fluid=True)``; its shear derivative is the fluid's (needs logpnu_spline.derivative).
    ``nr_fluid``: the massless block is the UFA fluid (``make_hierarchy_config(nr_fluid=True)``): its shear derivative is the
    fluid's closure (``_ufa_pi_rate``), not the hierarchy's (y[ix_r + 3] is then the massive block).
    """
    mt = _metric_and_fluid_terms(
        tau, y, k, bg_vec, sp_a, logrhonu_spline, ix_r=ix_r, nqmax=nqmax, ix_nu=ix_nu,
        de_dynamical=de_dynamical, ix_fld=ix_fld, de_model=de_model, curved=curved,
        logpnu_spline=logpnu_spline, mg_ok=True, nu_fluid=nu_fluid)
    vb = mt.vb
    clxg, qg, pig = mt.clxg, mt.qg, mt.pig
    qr, pir = mt.qr, mt.pir
    etak, shearnu = mt.etak, mt.shearnu
    dgrho, dgq, z, sigma = mt.dgrho, mt.dgq, mt.z, mt.sigma
    a, adotoa = mt.a, mt.adotoa
    grhob_t, grhoc_t, grhog_t, grhor_t, grho_mnu_t = mt.grhob_t, mt.grhoc_t, mt.grhog_t, mt.grhor_t, mt.grho_mnu_t
    opacity = jnp.maximum(sp_opacity.evaluate(tau), 1e-30)
    k2 = k * k
    from gravitax import modified_gravity as _mg
    mg = _mg.mg_present(bg_vec)      # static (bg_vec length); False = the flat-LCDM graph

    pol2 = y[ix_pol]

    # With no massive hierarchy (nqmax == 0) the massless block carries every
    # neutrino species; the background splits N_eff into massless and massive
    # parts only to keep the batched path uniform.
    grhor_eff = grhor_t if nqmax > 0 else grhor_t + grho_mnu_t
    shear_g = grhog_t * pig
    shear_src = shear_g + grhor_eff * pir
    # anisotropic stress carried by the massive species
    if nqmax > 0:
        asq = a * a
        shear_src = shear_src + bg_vec[5] * shearnu / asq
    # Spatial curvature: the Poisson equation divides the comoving density by
    # Kf(1) = 1 - 3K/k^2, and the eta term of the monopole source gets the same
    # factor.  The branch is chosen by a static flag, so the flat graph is untouched.
    dens_term = dgrho + 3.0 * dgq * adotoa / k
    if curved:
        kfac = 1.0 - 3.0 * bg_vec[10] / k2
        phi_pot = -(dens_term / kfac + shear_src) / (2.0 * k2)
    else:
        phi_pot = -(dens_term + shear_src) / (2.0 * k2)
    # Modified gravity.  The potential computed above is the GR form of the Weyl
    # potential, (Phi + Psi)/2 = -(D + P)/(2 k^2); the modified Weyl potential is
    # Sigma times it.  Here sigma receives the modified shear and z the value it
    # takes at the GR eta' (the massive-neutrino shear source then equals
    # 2 k sigma_MG / 15, as in the right-hand side); the eta' correction enters
    # the time derivative of phi further down.
    if mg:
        if de_dynamical or curved:
            raise NotImplementedError("This configuration is not available in this release.")
        if logpnu_spline is None:
            gpres_nu_mg = grho_mnu_t / 3.0
        else:
            gpres_nu_mg = bg_vec[5] * jnp.exp(logpnu_spline.evaluate(jnp.log(jnp.maximum(a, 1e-30)))) / (a * a)
        gpp_mg = _mg.gpp_background(grhog_t, grhor_t, grhoc_t, grhob_t, grho_mnu_t, gpres_nu_mg)
        grho_de_mg = bg_vec[4] * a * a
        grho_tot_mg = grhog_t + grhor_t + grhoc_t + grhob_t + grho_de_mg + grho_mnu_t
        mgc = _mg.closure(a, adotoa, k, bg_vec, grho_tot_mg, gpp_mg, grho_de_mg, dgrho, dgq, shear_src)
        sigma = sigma + mgc['dsig']
        z = z + mgc['dsig']

    pol_quad = pig / 10.0
    pol_e = 9.0 / 15.0 * pol2
    pol_src = pol_quad + pol_e
    th3 = y[IX_G + 3]
    if not nr_fluid:
        nr3 = y[ix_r + 3]
    pig_gain = 2*k/5*qg
    pig_loss = 3*k/5*th3
    pig_rate = pig_gain - pig_loss - opacity*(pig - pol_src) + 8*k*sigma/15
    if nr_fluid:
        from gravitax.perturbations import _ufa_pi_rate
        pir_rate = _ufa_pi_rate(k, z, qr, pir, tau=jnp.maximum(tau, 1e-30))     # fluid closure of the massless block
    else:
        pir_rate = (2*k/5*qr - 3*k/5*nr3) + 8*k*sigma/15
    photon_rate = grhog_t * pig_rate
    pi_rate_tot = photon_rate + grhor_eff * pir_rate
    # time derivative of the massive-neutrino stress, which feeds the Weyl potential
    if nqmax > 0 and nu_fluid:
        from gravitax.perturbations import _nu_fluid_background, _nu_fluid_rhs, _nu_fluid_sheardot
        R_nu, P_nu, dlnP_nu = _nu_fluid_background(a, logrhonu_spline, logpnu_spline)
        sig_nu = y[2 + ix_nu]
        # the fluid alters only delta' and u'; its shear equation follows Lesgourgues & Tram (2011), so no extra input is passed
        _d_delta, _d_u, dsig_nu = _nu_fluid_rhs(y[ix_nu], y[ix_nu + 1], sig_nu, k, z, adotoa,
                                                1.0 / jnp.maximum(tau, 1e-30), R_nu, P_nu, dlnP_nu)
        nu_shear_rate = _nu_fluid_sheardot(sig_nu, dsig_nu, adotoa, R_nu, P_nu, dlnP_nu)
        pi_rate_tot = pi_rate_tot + bg_vec[5] * nu_shear_rate / (a * a)
    elif nqmax > 0:
        from gravitax.perturbations import _nu_perturb, LMAXNU
        from gravitax.background import get_neutrino_momentum_bins
        grho_nu_bg = bg_vec[5]
        a_nu = bg_vec[6]
        asq = a * a
        q_bins, w_nu = get_neutrino_momentum_bins(nqmax)
        aq = a * a_nu / q_bins
        v = 1.0 / jnp.sqrt(1 + aq ** 2)

        def _moment(n):
            lo = ix_nu + n * nqmax
            return y[lo:lo + nqmax]

        # derivative of the quadrupole moment along the momentum bins
        psi1, psi2, psi3 = _moment(1), _moment(2), _moment(3)
        dlfdlq = -q_bins / (1.0 + jnp.exp(-q_bins))
        hdot = 2.0 * k * z
        etadot = 0.5 * dgq / k
        dpsi2 = (k * v / 5.0 * (2.0 * psi1 - 3.0 * psi3)
                 - (hdot / 15.0 + 2.0 * etadot / 5.0) * dlfdlq)
        dv = -v ** 3 * aq ** 2 * adotoa                                   # dv/dtau, see perturbations
        nu_shear_rate = jnp.dot(w_nu, dpsi2 * v + psi2 * dv)
        pi_rate_tot = pi_rate_tot + grho_nu_bg * nu_shear_rate / asq
    hubble_drag = 4.0 * adotoa * shear_src
    pi_src_rate = pi_rate_tot - hubble_drag
    # Background rho + p for the phi' equation.  Radiation contributes (4/3) rho,
    # matter contributes rho only.  The massive-neutrino pressure comes from the
    # pressure spline; when no massive block exists, or no spline is supplied, the
    # massive density is zero and the spline call is skipped.
    grho_nu_bg = bg_vec[5]
    asq = a * a
    if logpnu_spline is not None:
        pnu_a = jnp.exp(logpnu_spline.evaluate(jnp.log(jnp.maximum(a, 1e-30))))
        gpres_nu_bg = grho_nu_bg * pnu_a / asq
    else:
        gpres_nu_bg = jnp.zeros_like(grho_nu_bg)
    rad_part = (4.0 / 3.0) * (grhog_t + grhor_t)
    grho_plus_p = rad_part + grhoc_t + grhob_t + grho_mnu_t + gpres_nu_bg
    # Dark energy adds (1 + w) 8 pi G a^2 rho_de to rho + p (zero for a cosmological
    # constant).  It sits behind the static flag, so the LCDM graph is unchanged;
    # leaving it out changes the late-time phi' at the tens-of-percent level.
    if de_dynamical:
        from gravitax.background import de_density_factor
        w_de = bg_vec[7] + bg_vec[8] * (1.0 - a)
        grho_plus_p = grho_plus_p + (1.0 + w_de) * bg_vec[4] * de_density_factor(a, bg_vec[7], bg_vec[8]) / asq
    phi_bracket = (adotoa * (-shear_src - 2.0 * k2 * phi_pot) + dgq * k
                   - pi_src_rate + k * sigma * grho_plus_p)
    phi_rate = 0.5 * phi_bracket / k2
    if mg:
        # The expression above assumes eta' = dgq/(2k).  With modified gravity eta'
        # carries an extra Delta, so the true derivative of the GR-form potential is
        # phi_rate - 3 gpp Delta/(2 k^2), and (Sigma phi)' follows from the product rule.
        # The stress derivative is pi_rate_tot - 2 adotoa shear_src, written below as
        # pi_src_rate + 2 adotoa shear_src (no z dependence here: cP = 0).
        eta_corr = _mg.eta_correction(mgc, k, adotoa, gpp_mg, dgq, shear_src, sigma, pi_src_rate + 2.0 * adotoa * shear_src, 0.0)
        phi_rate = phi_rate + (mgc['dSigma'] * phi_rate + mgc['dSigma_p'] * phi_pot
                               - (1.0 + mgc['dSigma']) * 1.5 * gpp_mg * eta_corr / k2)

    # Visibility and damping factor from the spline pytrees (traceable by JAX)
    vis = sp_vis.evaluate(tau)
    exptau_val = sp_exptau.evaluate(tau)

    isw_term = 2.0 * phi_rate * exptau_val
    if curved:
        mono = -etak / (k * kfac) + 2.0 * phi_pot + clxg / 4.0
    else:
        eta_term = -etak / k
        mono = eta_term + 2.0 * phi_pot + clxg / 4.0
    if mg:
        mono = mono + 2.0 * mgc['dSigma'] * phi_pot      # alpha' = Phi + Psi - eta gives 2 Sigma phi
    # Polarization source; the 1/(k chi)^2 factor is absorbed into the line-of-sight integral
    src_e = 15.0 / 8.0 * vis * pol_src

    # Weyl potential (Phi + Psi), used for lensing
    psi_pot = phi_pot - shear_src / (2.0 * k2)
    weyl_pot = phi_pot + psi_pot
    if mg:
        weyl_pot = weyl_pot + 2.0 * mgc['dSigma'] * phi_pot      # Sigma times the GR-form Phi + Psi

    return isw_term, mono, sigma + vb, vis, pol_src, src_e, weyl_pot



def _lane_controller(rtol, atol, norm):
    """The kvaerno5 C_l controller: the standard PID step-size controller."""
    return diffrax.PIDController(rtol=rtol, atol=atol, norm=norm, pcoeff=0.25, icoeff=0.8, dcoeff=0.0)


def _evolve_single_k(k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                     sp_vis, sp_exptau,
                     tau0, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                     use_rodas5=False, logrhonu_spline=None,
                     logpnu_spline=None,
                     has_massive_nu_pert=False,
                     rtol=1e-4, atol=1e-8, max_steps=16384,
                     adjoint=None, lmax=None, use_sparse=True,
                     rsa_threshold=160.0, ufa_threshold=240.0,
                     channel_mask=None,
                     y_init_override=None, tau_start_override=None,
                     solver_name=None, rhs_concat=False,
                     n_ap_steps=None,
                     time_variable='tau',
                     de_dynamical=False, de_model='fluid', curved=False,
                     return_status=False):
    """Evolve perturbations for a single wavenumber k using an adaptive ODE solver.

    Fully JAX-traceable: vmapped over k in compute_cls.
    Spline arguments are CubicSpline PyTrees -- differentiable through
    the spline fitting itself.
    The four source arrays src_j0, src_j1, src_j2 and src_E come back, each of shape (ntau,).

    Parameters
    ----------
    use_rodas5 : bool
        True selects the Rosenbrock solver (Rodas5P), False (the default of this argument) Kvaerno5. Ignored when
        ``solver_name`` is given.
    logrhonu_spline : CubicSpline
        Log neutrino density spline (always built, even when mnu=0).
    logpnu_spline : CubicSpline
        Log neutrino pressure spline (always built, even when mnu=0).
    has_massive_nu_pert : bool
        If True, include massive neutrino perturbation slots in the state
        vector (NVAR=160). If False, use reduced NVAR=80. Python-level
        check → JIT caches two compiled versions. For jax.vmap over
        cosmologies with mixed mnu, set True.
    rtol, atol : float
        Relative and absolute tolerances for ODE solver.
    max_steps : int
        Maximum number of ODE solver steps.
    lmax : int or None
        Hierarchy truncation for photon/polarization/massless neutrino multipoles.
        If None, uses module-level defaults (LMAXG=LMAXPOL=LMAXNR=25).
    use_sparse : bool
        With _RODAS5P_SPARSE_HOOKS, Rodas5P takes the coloured sparse Jacobian (jac=) and the block solver
        (solve_w=); otherwise (and on the batched GPU lanes) a dense Jacobian from automatic differentiation and LU.
    solver_name : str or None
        'rodas5p', 'kvaerno5' or 'ap_imex' ('rodas5' is accepted as 'rodas5p'). None (default): ``use_rodas5`` decides.
    return_status : bool
        False (default): the four sources and the Weyl source, NaN where the solve stopped early. True: the status of
        the solve follows as a sixth element (int32 scalar: 0 complete, 1 max_steps reached, 2 step size too small,
        3 other failure); the arrays are NaN where it is not 0.
    """
    # Dynamic NVAR: eliminate massive-nu slots when not needed (NVAR 160→80).
    # Python-level check → JIT caches separate compiled versions.
    lmax_kwargs = _lmax_kwargs(lmax)
    rsa_ufa_kwargs = {'rsa_threshold': rsa_threshold, 'ufa_threshold': ufa_threshold}
    if has_massive_nu_pert:
        hier = make_hierarchy_config(de_dynamical=de_dynamical, de_model=de_model,
                                     curved=curved, **lmax_kwargs, **rsa_ufa_kwargs)
    else:
        hier = make_hierarchy_config(lmaxnu=0, nqmax=0, de_dynamical=de_dynamical,
                                     de_model=de_model, curved=curved, **lmax_kwargs, **rsa_ufa_kwargs)
    nvar = hier['nvar']
    nqmax = hier['nqmax']
    ix_fld = hier['ix_fld']

    if time_variable != 'tau':
        raise NotImplementedError(
            f"time_variable={time_variable!r} is not included in this release (the log-a integration is not shipped); "
            "use time_variable='tau'.")

    # Starting time and initial conditions.
    # Default (y_init_override=None): integrate from standard tau_start
    # with initial_state_adiabatic. With y_init_override supplied (e.g. from a
    # snapshot emulator), inject that state vector at tau_start_override
    # and skip the early-universe integration. The override branch is a
    # Python-level None check so JIT specialises cleanly.
    if y_init_override is None:
        tau_start = jnp.minimum(0.001 / k, 0.1)
        tau_start = jnp.maximum(tau_start, 1e-5)
        amnu = bg_vec[6]
        grho_mnu = bg_vec[5]
        y0 = initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                            amnu=amnu, grho_mnu=grho_mnu, nvar=nvar, nqmax=nqmax,
                            ix_r=hier['ix_r'], ix_nu=hier['ix_nu'],
                            de_dynamical=de_dynamical, ix_fld=ix_fld,
                            w0_de=bg_vec[7], wa_de=bg_vec[8], de_model=de_model, K_curv=(bg_vec[10] if curved else None))
    else:
        y0 = y_init_override
        tau_start = tau_start_override

    # ODE right-hand side for the ODE solver (signature: f(t, y, args) -> dy)
    # rhs_concat: concatenate-built BARE hierarchy (no TCA/RSA/UFA;
    # block-dense implicit Jacobian) instead of the scatter RHS.
    # Used only with kvaerno5 and mnu=0; the Rosenbrock solvers and massive neutrinos
    # use the scatter RHS, so rhs_concat=True (e.g. from the 'fast' preset) is always safe to request.
    _use_concat = (rhs_concat and not has_massive_nu_pert
                   and (solver_name in ('kvaerno5', 'rodas5p') if solver_name is not None else not use_rodas5))
    _rhs_fn = _boltzmann_rhs_concat if _use_concat else _mode_equations

    _pnu_kw = {} if _use_concat else {'logpnu_spline': logpnu_spline}   # scatter RHS only

    def rhs(t, y, args):
        rhs_kw = dict(logrhonu_spline=logrhonu_spline, nvar=nvar, hier=hier)
        rhs_kw.update(_pnu_kw)
        return _rhs_fn(t, y, k, bg_vec, sp_a, sp_opacity, sp_cs2, **rhs_kw)

    term = diffrax.ODETerm(rhs)
    # When injecting at tau_start_override, tau_out may have entries < t0
    # (the solver forbids that). Clamp those to tau_start. The saved state at
    # clamped indices is not used: the LOS source there is suppressed by
    # visibility e^{-kappa} ~ 0, so it does not propagate to C_l.
    save_ts = tau_out if y_init_override is None else jnp.maximum(tau_out, tau_start)
    saveat = diffrax.SaveAt(ts=save_ts)

    # Resolve effective solver: solver_name takes precedence; otherwise the
    # use_rodas5 boolean decides.
    if solver_name is None:
        solver_name = 'rodas5p' if use_rodas5 else 'kvaerno5'
    solver_name = _rodas_name(solver_name)

    # Step-size error norm: RMS over the fluid variables.
    _step_norm = _rms_norm(_FLUID_IDX)

    if solver_name == 'rodas5p':
        # gradsolve's adaptive Rodas5P (one mode), with the hooks of _rodas5p_hooks.
        solver = None
    elif solver_name == 'kvaerno5':
        # Explicit, fully concrete root_finder.
        # An explicit root finder with fixed tolerances is used. It captures no JAX array:
        #   - norm: the controller's norm (the RMS over the fluid variables 0-5) as an
        #     explicit static slice x[:6], which captures nothing.
        #   - linear_solver: the explicit LU solver is closure-free and uses the same
        #     factorization as the automatic choice for this square Jacobian.
        # kappa stays at the default 0.01. Applied unconditionally.
        # C_ell path only (this _evolve_single_k).
        def _rf_norm(x):
            return jnp.sqrt(jnp.mean(x[:6] ** 2))
        solver = diffrax.Kvaerno5(
            root_finder=diffrax.VeryChord(
                rtol=rtol, atol=atol, norm=_rf_norm,
                linear_solver=lineax.LU(),
            )
        )
        # PI controller (pcoeff=0.25, icoeff=0.8): takes larger stable steps than the default controller
        # (pcoeff=0, icoeff=1).
        # _evolve_single_k (the C_ell per-mode path) only; the P(k) transfer path is separate.
        controller = _lane_controller(rtol, atol, _step_norm)
        dt0_val = 0.1
    elif solver_name == 'ap_imex':
        # AP-IMEX: fixed-step ARS222 IMEX-RK on the BARE
        # RHS (TCA/RSA/UFA blends disabled). The adaptive step-size controller
        # does not apply; we run a fixed-step scan and linearly
        # interpolate to tau_out.
        #
        # n_ap_steps, the internal AP substep count (default 50000), is the only accuracy knob of this fixed-step scheme.
        from gravitax.ap_imex import _evolve_to_tau_out_ars222
        ap_hier = dict(hier)
        ap_hier['bare_rhs'] = True
        n_ap_steps = 50000 if n_ap_steps is None else n_ap_steps      # e.g. the 'fast' preset passes its own
        tau_grid_internal = None                                      # the uniform (linspace) internal grid
        return _with_status(_evolve_to_tau_out_ars222(
            k, tau_start, tau_out, y0,
            bg_vec, sp_a, sp_opacity, sp_cs2,
            sp_vis, sp_exptau,
            tau0, logrhonu_spline, logpnu_spline,
            ap_hier, channel_mask=channel_mask,
            n_ap_steps=n_ap_steps, tau_grid_internal=tau_grid_internal,
        ), jnp.int32(0), return_status)       # fixed step: no early stop
    else:
        raise ValueError(
            f"Unknown solver_name={solver_name!r}; "
            f"expected one of: 'rodas5p', 'kvaerno5', 'ap_imex' ('rodas5' is accepted as 'rodas5p')")

    if solver_name == 'rodas5p':
        ys, status = _rodas5p_ys(rhs, tau_start, save_ts, y0, rtol, atol, max_steps, hier=hier,
                                 use_sparse=use_sparse,
                                 norm_idx=_rodas5p_norm_idx(hier),
                                 dt0=_rosenbrock_dt0(tau_start, tau_out[-1]))
    else:
        if adjoint is None:
            adjoint = diffrax.DirectAdjoint()
        sol, status = _solve_lane(_diffeqsolve(
            term, solver, t0=tau_start, t1=tau_out[-1],
            dt0=dt0_val, y0=y0, saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
            adjoint=adjoint,
            throw=False,
        ))
        ys = sol.ys

    # Evaluate the source pieces at every saved time; ys has shape (ntau, NVAR)
    def _source_at_tau(tau_y):
        tau_i, y_i = tau_y[0], tau_y[1:]
        return _compute_source_functions_jax(
            tau_i, y_i, k, bg_vec, sp_a, sp_opacity,
            sp_vis, sp_exptau, tau0,
            logrhonu_spline=logrhonu_spline,
            logpnu_spline=logpnu_spline,
            nqmax=nqmax, ix_nu=hier['ix_nu'],
            ix_pol=hier['ix_pol'], ix_r=hier['ix_r'],
            de_dynamical=de_dynamical, ix_fld=ix_fld, de_model=de_model, curved=curved)

    # Stack tau and y for vmap: shape (ntau, 1+NVAR)
    tau_y_stacked = jnp.column_stack([tau_out[:, None], ys])
    isw_vals, mono_vals, doppler_vals, vis_vals, polter_vals, src_E, weyl_vals = \
        jax.vmap(_source_at_tau)(tau_y_stacked)

    # Combine the channels into the three temperature sources: integrating by parts moves the derivatives of the
    # visibility onto the Bessel function. channel_mask switches ISW, SW, Doppler and polarisation on or off, in
    # that order; None keeps all four.
    if channel_mask is None:
        channel_mask = jnp.array([True, True, True, True])
    isw_on = jnp.where(channel_mask[0], isw_vals, 0.0)
    sw_on = jnp.where(channel_mask[1], vis_vals * mono_vals, 0.0)
    dop_on = jnp.where(channel_mask[2], vis_vals * doppler_vals, 0.0)
    pol_on = jnp.where(channel_mask[3], vis_vals * polter_vals, 0.0)
    src_j0 = isw_on + sw_on + 0.625 * pol_on
    src_j1 = dop_on
    src_j2 = 1.875 * pol_on
    return _with_status((src_j0, src_j1, src_j2, src_E, weyl_vals), status, return_status)


def _delta_nu_from_ys(ys, a_arr, bg_vec, logrhonu_spline, hier):
    """Massive-neutrino DENSITY CONTRAST delta_nu at each saved time.

    Used for P_cb / P_m. Builds the q-integrated neutrino density
    perturbation `drhonu` (units of one massless species, the same quantity
    `_nu_perturb` feeds the metric source) from the saved state `ys` and
    converts it to a physical contrast `delta_nu = drhonu / rhonu_bg(a)` so it
    is directly rho-weightable against delta_c / delta_b.

    When the cosmology has no massive-neutrino perturbation block (nqmax == 0),
    returns zeros — neutrinos are then carried as a relativistic species and the
    cb spectrum IS the total-matter spectrum (P_cb == P_m),

    Parameters
    ----------
    ys : (ntau, nvar) saved state array.
    a_arr : (ntau,) scale factor at each saved time.
    bg_vec : background scalar vector (bg_vec[5]=grho_mnu, bg_vec[6]=amnu).
    logrhonu_spline : CubicSpline of log(rho_nu / one-massless-species) vs log a.
    hier : hierarchy config dict (ix_nu, nqmax).

    Returns
    -------
    delta_nu : (ntau,) physical neutrino density contrast.
    """
    nqmax = hier['nqmax']
    if nqmax == 0 or logrhonu_spline is None:
        return jnp.zeros(ys.shape[0], dtype=ys.dtype)
    if hier.get('nu_fluid', False):          # the fluid's delta is drhonu / rho_nu itself
        return ys[:, hier['ix_nu']]
    from gravitax.perturbations import _nu_perturb
    amnu = bg_vec[6]
    ix_nu = hier['ix_nu']

    def _one(a, y):
        drhonu, _fnu, _shearnu = _nu_perturb(a, amnu, y, ix_nu=ix_nu, nqmax=nqmax)
        rhonu_bg = jnp.exp(logrhonu_spline.evaluate(
            jnp.log(jnp.maximum(a, 1e-30))))
        return drhonu / rhonu_bg

    return jax.vmap(_one)(a_arr, ys)


# Opt-in per-species hierarchy truncation for the C_ell solves: a dict
# overriding any of lmaxg / lmaxpol / lmaxnr when a solve passes ``lmax`` (e.g. {'lmaxnr': 50} raises only the
# massless-neutrino tower). Read at trace time. Default None: the single lmax for all three, bitwise unchanged.
_LMAX_SPLIT = None


def _lmax_kwargs(lmax):
    if lmax is None:
        return {}
    kw = {'lmaxg': lmax, 'lmaxpol': lmax, 'lmaxnr': lmax}
    if _LMAX_SPLIT:
        kw.update({k: int(v) for k, v in _LMAX_SPLIT.items()})
    return kw


def _spline_tau_min(sp):
    """First tau knot of a background / thermodynamics spline, or None if the type is unknown."""
    u = getattr(sp, '_u', None)
    if u is not None and hasattr(u, '_x'):          # LogTauUniformSpline: knots in ln tau
        return jnp.exp(u._x[0])
    x = getattr(sp, '_x', None)
    return None if x is None else x[0]


def _floor_at_table(tau_start, sp):
    """max(tau_start, first knot of sp): the start of a P(k) mode never lies before the tables."""
    t_min = _spline_tau_min(sp)
    return tau_start if t_min is None else jnp.maximum(tau_start, t_min)


def _evolve_single_k_transfer(k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                                bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                                logrhonu_spline=None,
                                has_massive_nu_pert=False,
                                lmax_pk=None, use_rodas5=False,
                                rtol=1e-4, atol=1e-8,
                                max_steps=131072, adjoint=None,
                                rsa_threshold=160.0, ufa_threshold=240.0,
                                tca_apply_slip=True, tca_sigmoid_coef=2000.0,
                                solver_name=None, drop_polarization=False,
                                n_ap_steps=None, de_dynamical=False, de_model='fluid',
                                return_status=False):
    """Evolve perturbations for a single k and return raw matter perturbations.

    Like _evolve_single_k but returns (delta_c, delta_b) at the output times
    instead of source functions. Used for matter power spectrum P(k,z).

    Parameters
    ----------
    has_massive_nu_pert : bool
        If True, include massive neutrino perturbation slots (NVAR=160).
    lmax_pk : int or None
        If set, use reduced LMAX for all species (photon, polarization,
        massless neutrinos). Reduces NVAR and speeds up P(k) computation.
        Default None uses full LMAX=25.
    rtol, atol : float
        Relative and absolute tolerances for ODE solver.
    max_steps : int
        Maximum number of ODE solver steps.

    Returns
    -------
    delta_c : array (ntau,) -- CDM overdensity at output times
    delta_b : array (ntau,) -- baryon overdensity at output times
    delta_nu : array (ntau,) -- massive-neutrino density contrast
    With return_status=True the status of the solve follows (int32 scalar: 0 complete, 1 max_steps reached, 2 step size
    too small, 3 other failure); the arrays are NaN where it is not 0.
    """
    # Build hierarchy config: reduced LMAX for P(k) or full for C_ℓ.
    # Defaults (rsa=160, ufa=240, tca_apply_slip=True, tca_sigmoid_coef=2000)
    # match the C_ℓ path. They are exposed on the P(k) API as options.
    _hier_kw = dict(rsa_threshold=rsa_threshold,
                    ufa_threshold=ufa_threshold,
                    tca_apply_slip=tca_apply_slip,
                    tca_sigmoid_coef=tca_sigmoid_coef,
                    drop_polarization=drop_polarization,
                    de_dynamical=de_dynamical, de_model=de_model)
    if lmax_pk is not None:
        lmaxnu = LMAXNU if has_massive_nu_pert else 0
        nqmax = NQMAX if has_massive_nu_pert else 0
        hier = make_hierarchy_config(lmaxg=lmax_pk, lmaxpol=lmax_pk,
                                      lmaxnr=lmax_pk, lmaxnu=lmaxnu,
                                      nqmax=nqmax, **_hier_kw)
    elif has_massive_nu_pert:
        hier = make_hierarchy_config(**_hier_kw)
    else:
        hier = make_hierarchy_config(lmaxnu=0, nqmax=0, **_hier_kw)
    nvar = hier['nvar']
    nqmax_h = hier['nqmax']

    # The floor on tau_start must be very small
    # because P(k) goes to k_max = 10 Mpc^-1, and we need ktau_start << 0.01
    # for adiabatic ICs to be valid (a floor of 0.1 would give ktau_start = 1
    # at k=10, horizon crossing).
    #
    # Keep ktau_start = 0.01 (same criterion as _evolve_single_k for CMB), with a floor at 1e-5 Mpc.
    # Only affects P(k); the CMB path in _evolve_single_k keeps its 0.1 floor
    # (k_max = 0.5 Mpc^-1, where ktau = 0.05 at the floor).
    tau_start = jnp.minimum(0.01 / k, tau_out[0] * 0.5)
    tau_start = jnp.maximum(tau_start, 1e-5)
    # ...but never before the tables' first knot. The 1e-5 floor is not inside the tables: they start at
    # a = 1e-9, tau ~ 4.6e-4 Mpc (tabulate_perturbation_inputs), so the start time is limited to the tabulated range.
    # jnp.maximum is the identity wherever the rule already starts inside the tables.
    tau_start = _floor_at_table(tau_start, sp_a)

    amnu = bg_vec[6]
    grho_mnu = bg_vec[5]
    y0 = initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                        amnu=amnu, grho_mnu=grho_mnu, nvar=nvar, nqmax=nqmax_h,
                        ix_r=hier['ix_r'], ix_nu=hier['ix_nu'],
                        de_dynamical=de_dynamical, ix_fld=hier['ix_fld'],
                        w0_de=bg_vec[7], wa_de=bg_vec[8], de_model=de_model, K_curv=(bg_vec[10] if hier.get('curved', False) else None))

    # The spline-evaluation time is limited to the
    # integration endpoint tau_out[-1] (=τ₀ for the z=0 P(k) call).
    # jnp.minimum is the identity on the real solve (every legitimate stage is ≤ tau_out[-1]);
    # this P(k)-only transfer helper does not affect the C_ℓ path
    # (_evolve_single_k / assembly.py).
    t_max = tau_out[-1]

    def rhs(t, y, args):
        t_clip = jnp.minimum(t, t_max)
        return _mode_equations(t_clip, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                              logrhonu_spline=logrhonu_spline, nvar=nvar,
                              hier=hier)

    term = diffrax.ODETerm(rhs)
    saveat = diffrax.SaveAt(ts=tau_out)

    # Resolve effective solver: solver_name takes precedence; otherwise the
    # use_rodas5 boolean decides.
    if solver_name is None:
        solver_name = 'rodas5p' if use_rodas5 else 'kvaerno5'
    solver_name = _rodas_name(solver_name)

    if solver_name == 'rodas5p':
        # gradsolve's adaptive Rodas5P, same controller and first step as the C_l lane; with
        # _RODAS5P_SPARSE_HOOKS the coloured Jacobian and block solver.
        solver = None
    elif solver_name == 'kvaerno5':
        solver = diffrax.Kvaerno5()
        controller = diffrax.PIDController(
            rtol=rtol, atol=atol,
            norm=_filtered_norm,
        )
        dt0_val = 0.1
    elif solver_name == 'ap_imex':
        # AP-IMEX (ARS222 fixed-step IMEX-RK) for the compute_pk transfer
        # path. Mirrors _evolve_single_k's AP-IMEX branch
        # but returns matter perturbations directly via the
        # transfer helper. BARE_RHS disables TCA/RSA/UFA blends (consistent
        # with the compute_cls AP-IMEX wiring).
        from gravitax.ap_imex import _evolve_to_tau_out_ars222_transfer
        ap_hier = dict(hier)
        ap_hier['bare_rhs'] = True
        n_ap_steps = int(50000 if n_ap_steps is None else n_ap_steps)   # as the compute_cls ap_imex lane
        return _with_status(_evolve_to_tau_out_ars222_transfer(
            k, tau_start, tau_out, y0,
            bg_vec, sp_a, sp_opacity, sp_cs2,
            logrhonu_spline, ap_hier, n_ap_steps=n_ap_steps,
        ), jnp.int32(0), return_status)       # fixed step: no early stop
    else:
        raise ValueError(
            f"Unknown solver_name={solver_name!r}; "
            f"expected one of: 'rodas5p', 'kvaerno5', 'ap_imex' ('rodas5' is accepted as 'rodas5p')")

    if solver_name == 'rodas5p':
        ys, status = _rodas5p_ys(rhs, tau_start, tau_out, y0, rtol, atol, max_steps, hier=hier, use_sparse=True,
                                 dt0=_rosenbrock_dt0(tau_start, tau_out[-1]))
    else:
        if adjoint is None:
            adjoint = diffrax.DirectAdjoint()
        sol, status = _solve_lane(_diffeqsolve(
            term, solver, t0=tau_start, t1=tau_out[-1],
            dt0=dt0_val, y0=y0, saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
            adjoint=adjoint,
            throw=False,
        ))
        ys = sol.ys

    delta_c = ys[:, IX_CLXC]
    delta_b = ys[:, IX_CLXB]
    # Also return the massive-neutrino density contrast at each
    # saved time so compute_pk can build the true (nu-inclusive) P_m. Zeros
    # when there is no massive-nu block (then P_cb == P_m). a at each tau_out
    # via the same sp_a spline the RHS uses.
    a_out = jax.vmap(sp_a.evaluate)(tau_out)
    delta_nu = _delta_nu_from_ys(ys, a_out, bg_vec, logrhonu_spline, hier)
    return _with_status((delta_c, delta_b, delta_nu), status, return_status)


def _evolve_batch_k_transfer(k_batch, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                              bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                              logrhonu_spline=None, has_massive_nu_pert=False,
                              lmax_pk=None, rtol=1e-4, atol=1e-8,
                              max_steps=131072, adjoint=None,
                              rsa_threshold=160.0, ufa_threshold=240.0,
                              tca_apply_slip=True, tca_sigmoid_coef=2000.0,
                              drop_polarization=False,
                              de_dynamical=False, de_model='fluid',
                              err_norm='matter', _return_stats=False, return_status=False):
    """Evolve a batch of k-modes for the matter transfer with one shared
    adaptive dt instead of vmap-of-independent adaptive solves.

    Batched analogue of ``_evolve_single_k_transfer`` (Rosenbrock only): one
    ``Rodas5PBatched`` + one PID step-size controller (its norm reduces over the whole (k, state)
    batch) drive every mode through a single stepping loop; the Rodas5P step,
    with its dense per-mode Jacobian and LU, is vmapped over the modes. Uses the same
    ``_mode_equations`` (TCA/RSA/UFA, drop_polarization-safe) and the same
    hierarchy build as the single-k transfer; only the k-parallelism differs.

    err_norm : str
        PID controller error norm, see ``_make_batch_err_norm``. Default:
        'matter', the norm over the matter variables (fewer sequential steps).
        'fluid' selects the RMS over the fluid variables.
    _return_stats : bool
        Diagnostic switch (default False). When True,
        returns ``(num_steps, num_accepted_steps, num_rejected_steps)`` from
        ``sol.stats`` instead of the (delta_c, delta_b, delta_nu) deltas — these
        are ordinary JIT outputs (no host callback). The compute_pk caller
        (``power_spectrum._compute_pk_batched``) does not pass it.

    Returns (delta_c, delta_b, delta_nu), each shape (batch_size, ntau) — matching the
    per-k vmap output so ``_compute_pk_batched`` can drop it in behind ``parallel_mode``.
    With return_status=True the status of every row follows, shape (batch_size,): the batch shares one solve, so the
    rows share one status (0 complete, 1 max_steps reached, 2 step size too small, 3 other failure); where it is not 0
    the arrays are NaN.
    """
    # Build the hierarchy config identically to _evolve_single_k_transfer so the
    # RHS (and thus the physics) is the same as the vmap path.
    _hier_kw = dict(rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                    tca_apply_slip=tca_apply_slip, tca_sigmoid_coef=tca_sigmoid_coef,
                    drop_polarization=drop_polarization,
                    de_dynamical=de_dynamical, de_model=de_model)
    if lmax_pk is not None:
        lmaxnu = LMAXNU if has_massive_nu_pert else 0
        nqmax = NQMAX if has_massive_nu_pert else 0
        hier = make_hierarchy_config(lmaxg=lmax_pk, lmaxpol=lmax_pk, lmaxnr=lmax_pk,
                                      lmaxnu=lmaxnu, nqmax=nqmax, **_hier_kw)
    elif has_massive_nu_pert:
        hier = make_hierarchy_config(**_hier_kw)
    else:
        hier = make_hierarchy_config(lmaxnu=0, nqmax=0, **_hier_kw)
    nvar = hier['nvar']
    nqmax_h = hier['nqmax']

    # Common start time: shared-dt requires one t0, so take the earliest valid start
    # across the batch (same per-k criterion as the single-k transfer: ktau_start=0.01,
    # floored 1e-5 for high-k adiabatic-IC validity). Low-k modes take a few extra early
    # steps, the cost of sharing dt.
    tau_starts = jnp.minimum(0.01 / k_batch, tau_out[0] * 0.5)
    tau_start = jnp.maximum(jnp.min(tau_starts), 1e-5)
    tau_start = _floor_at_table(tau_start, sp_a)     # never before the tables' first knot (see _evolve_single_k_transfer)

    amnu = bg_vec[6]
    grho_mnu = bg_vec[5]
    y0_batch = jax.vmap(
        lambda k: initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob, bg_grhoc,
                                 grho_rad, amnu=amnu, grho_mnu=grho_mnu,
                                 nvar=nvar, nqmax=nqmax_h,
                                 ix_r=hier['ix_r'], ix_nu=hier['ix_nu'],
                                 de_dynamical=de_dynamical, ix_fld=hier['ix_fld'],
                                 w0_de=bg_vec[7], wa_de=bg_vec[8], de_model=de_model, K_curv=(bg_vec[10] if hier.get('curved', False) else None))
    )(k_batch)  # (batch_size, nvar)

    # The spline-evaluation time is limited to tau_out[-1] (batched form).
    # Identity on the real solve.
    t_max = tau_out[-1]

    def f_scalar(t, y, k):
        t_clip = jnp.minimum(t, t_max)
        return _mode_equations(t_clip, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                              logrhonu_spline=logrhonu_spline, nvar=nvar, hier=hier)

    term = diffrax.ODETerm(_batched_vector_field)
    saveat = diffrax.SaveAt(ts=tau_out)
    # lu_precision='fp32' (compute_pk sets the module flag before tracing): float32 factor / solve via solve_w=.
    solver = _rodas5p_solver(batched=True)
    controller = _rosenbrock_controller(rtol, atol, _make_batch_err_norm(err_norm, k_batch))
    dt0_val = _rosenbrock_dt0(tau_start, tau_out[-1])
    if adjoint is None:
        adjoint = diffrax.DirectAdjoint()

    sol = _diffeqsolve(
        term, solver, t0=tau_start, t1=tau_out[-1],
        dt0=dt0_val, y0=y0_batch, saveat=saveat,
        stepsize_controller=controller, max_steps=max_steps,
        adjoint=adjoint, args=(f_scalar, k_batch), throw=False,
    )
    sol, status = _solve_lane(sol)

    if _return_stats:
        return (sol.stats['num_steps'], sol.stats['num_accepted_steps'],
                sol.stats['num_rejected_steps'])

    # sol.ys: (ntau, batch_size, nvar) -> (batch_size, ntau, nvar)
    ys = jnp.transpose(sol.ys, (1, 0, 2))
    delta_c = ys[:, :, IX_CLXC]  # (batch_size, ntau)
    delta_b = ys[:, :, IX_CLXB]
    a_out = jax.vmap(sp_a.evaluate)(tau_out)
    delta_nu = jax.vmap(
        lambda ys_mode: _delta_nu_from_ys(ys_mode, a_out, bg_vec, logrhonu_spline, hier)
    )(ys)  # (batch_size, ntau)
    return _with_status((delta_c, delta_b, delta_nu), jnp.broadcast_to(status, k_batch.shape), return_status)


def _evolve_single_k_joint(k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                            sp_vis, sp_exptau,
                            tau0, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                            use_rodas5=False, logrhonu_spline=None,
                            logpnu_spline=None,
                            has_massive_nu_pert=False,
                            rtol=1e-4, atol=1e-8, max_steps=262144,
                            adjoint=None, lmax=None, use_sparse=True,
                            rsa_threshold=160.0, ufa_threshold=240.0,
                            channel_mask=None,
                            solver_name=None, return_status=False):
    """Joint solver: one solve returns both C_ℓ source functions
    and P(k) matter perturbations from the same trajectory.

    Drop-in joint analogue of (_evolve_single_k, _evolve_single_k_transfer).

    ODE tolerance is supplied PER-K by the caller: ``compute_cls_and_pk`` builds
    a per-k ``rtol``/``atol`` schedule (via ``_make_per_k_tols``) so the high-k
    P(k) modes run at ``rtol~1e-4`` while low-k / C_ℓ modes stay tight.

    Returns
    -------
    (src_j0, src_j1, src_j2, src_E, weyl, delta_c, delta_b, delta_nu) — each of shape (ntau,). With
    return_status=True the status of the solve follows (int32 scalar: 0 complete, 1 max_steps reached, 2 step size too
    small, 3 other failure); the arrays are NaN where it is not 0.
    """
    # Hierarchy config — mirror _evolve_single_k (CMB side is the constraint;
    # P(k) side reads delta_c, delta_b from the same state).
    lmax_kwargs = _lmax_kwargs(lmax)
    rsa_ufa_kwargs = {'rsa_threshold': rsa_threshold, 'ufa_threshold': ufa_threshold}
    if has_massive_nu_pert:
        hier = make_hierarchy_config(**lmax_kwargs, **rsa_ufa_kwargs)
    else:
        hier = make_hierarchy_config(lmaxnu=0, nqmax=0, **lmax_kwargs, **rsa_ufa_kwargs)
    nvar = hier['nvar']
    nqmax = hier['nqmax']

    # CMB-style tau_start (safe at k_max=10), the rule of _evolve_single_k, so that the C_l sources of the two lanes
    # agree; compute_pk's lane starts at k tau = 0.01 instead. Floored at the tables' first knot (tau ~ 4.6e-4 Mpc):
    # above k ~ 2 Mpc^-1, 0.001 / k falls before it, where the background and thermodynamics would be extrapolated.
    # jnp.maximum is the identity wherever the rule already starts inside the tables.
    tau_start = _floor_at_table(jnp.maximum(jnp.minimum(0.001 / k, 0.1), 1e-5), sp_a)
    amnu = bg_vec[6]
    grho_mnu = bg_vec[5]
    y0 = initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                        amnu=amnu, grho_mnu=grho_mnu, nvar=nvar, nqmax=nqmax,
                        ix_r=hier['ix_r'], ix_nu=hier['ix_nu'])

    # Limit the spline-evaluation time to tau_out[-1] (as in _evolve_single_k_transfer). Identity on the real solve.
    t_max = tau_out[-1]

    def rhs(t, y, args):
        t_clip = jnp.minimum(t, t_max)
        return _mode_equations(t_clip, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                              logrhonu_spline=logrhonu_spline, nvar=nvar,
                              hier=hier, logpnu_spline=logpnu_spline)

    term = diffrax.ODETerm(rhs)
    saveat = diffrax.SaveAt(ts=tau_out)

    # Resolve solver.
    if solver_name is None:
        solver_name = 'rodas5p' if use_rodas5 else 'kvaerno5'
    solver_name = _rodas_name(solver_name)

    if solver_name == 'rodas5p':
        # gradsolve's adaptive Rodas5P; hooks per _rodas5p_hooks.
        solver = None
    elif solver_name == 'kvaerno5':
        solver = diffrax.Kvaerno5()
        controller = diffrax.PIDController(rtol=rtol, atol=atol, norm=_filtered_norm)
        dt0_val = 0.1
    else:
        raise ValueError(
            f"Unknown solver_name={solver_name!r}; joint solver supports "
            f"'rodas5p' and 'kvaerno5' ('rodas5' is accepted as 'rodas5p'; ap_imex is not available "
            f"in the joint solver in this release).")

    if solver_name == 'rodas5p':
        ys, status = _rodas5p_ys(rhs, tau_start, tau_out, y0, rtol, atol, max_steps, hier=hier, use_sparse=use_sparse,
                                 norm_idx=_rodas5p_norm_idx(hier), dt0=_rosenbrock_dt0(tau_start, tau_out[-1]))
    else:
        if adjoint is None:
            adjoint = diffrax.DirectAdjoint()
        sol, status = _solve_lane(_diffeqsolve(
            term, solver, t0=tau_start, t1=tau_out[-1],
            dt0=dt0_val, y0=y0, saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
            adjoint=adjoint,
            throw=False,
        ))
        ys = sol.ys

    # --- C_ℓ extraction (same as in _evolve_single_k) ---
    def _source_at_tau(tau_y):
        tau_i, y_i = tau_y[0], tau_y[1:]
        return _compute_source_functions_jax(
            tau_i, y_i, k, bg_vec, sp_a, sp_opacity,
            sp_vis, sp_exptau, tau0,
            logrhonu_spline=logrhonu_spline,
            logpnu_spline=logpnu_spline,
            nqmax=nqmax, ix_nu=hier['ix_nu'],
            ix_pol=hier['ix_pol'], ix_r=hier['ix_r'])
    tau_y_stacked = jnp.column_stack([tau_out[:, None], ys])
    isw_vals, mono_vals, doppler_vals, vis_vals, polter_vals, src_E, weyl_vals = \
        jax.vmap(_source_at_tau)(tau_y_stacked)

    if channel_mask is None:
        channel_mask = jnp.array([True, True, True, True])
    isw_on = jnp.where(channel_mask[0], isw_vals, 0.0)
    sw_on = jnp.where(channel_mask[1], vis_vals * mono_vals, 0.0)
    dop_on = jnp.where(channel_mask[2], vis_vals * doppler_vals, 0.0)
    pol_on = jnp.where(channel_mask[3], vis_vals * polter_vals, 0.0)
    src_j0 = isw_on + sw_on + 0.625 * pol_on
    src_j1 = dop_on
    src_j2 = 1.875 * pol_on

    # --- P(k) extraction (same as in _evolve_single_k_transfer) ---
    delta_c = ys[:, IX_CLXC]
    delta_b = ys[:, IX_CLXB]
    # Massive-neutrino density contrast for the nu-inclusive P_m.
    a_out = jax.vmap(sp_a.evaluate)(tau_out)
    delta_nu = _delta_nu_from_ys(ys, a_out, bg_vec, logrhonu_spline, hier)

    return _with_status((src_j0, src_j1, src_j2, src_E, weyl_vals, delta_c, delta_b, delta_nu), status, return_status)


# --- Massive neutrinos on the bare core, with the fluid switch ---
# Opt-in path; compute_cls(massive_neutrinos=True) keeps the scatter RHS with its blends.
# A node switches at tau_sw = trigger / k if k >= k_fluid and tau_sw < the last save; it then runs the hierarchy to
# tau_sw, is projected onto the fluid (perturbations.nu_fluid_project), and runs the fluid to the last save. tau_sw
# depends on k only, so the derivative needs no jump term. The other nodes run the hierarchy to the end.
# Defaults of the massive-neutrino options: the fluid is off.

MNU_FAST_DEFAULTS = {'fluid': 'off', 'trigger_ktau': 31.0, 'k_fluid': 0.15, 'n_q': 4, 'l_max_nu': 20}
# Optional keys, absent unless given (absent = the lane's value): 'lmax_nu_massless' = the massless-neutrino multipole cut of the 'cl' lane's
# layouts (MNU_FAST_LANES['cl']['l_max_massless_nu'], 25 by default). It applies to both launches (hierarchy and fluid layout) and does not touch the 'pk' lane.
MNU_FAST_OPTIONAL = ('lmax_nu_massless',)
# Truncation of photons (and polarisation) and massless neutrinos per lane: the preset (C_l make_flat_cl(25, 15);
# P(k) rhs_flat_pk, photons 12, massless neutrinos 50).
MNU_FAST_LANES = {'cl': {'l_max_photon': 15, 'l_max_massless_nu': 25},
                  'pk': {'l_max_photon': 12, 'l_max_massless_nu': 50}}


def mnu_lane_lmax_photon(lane):
    """The photon (and polarisation) truncation of a massive lane's layouts: MNU_FAST_LANES[lane]['l_max_photon'], or, opt-in
    (the massive 'accurate' setting; unset or empty = the lane's value, the layouts unchanged), the
    environment's MNU_LMAX_PHOTON_CL / MNU_LMAX_PHOTON_PK (an integer >= 4), read at each call."""
    import os as _os
    v = (_os.environ.get("MNU_LMAX_PHOTON_" + lane.upper()) or "").strip()
    if not v:
        return MNU_FAST_LANES[lane]['l_max_photon']
    if not v.isdigit() or int(v) < 4:
        raise ValueError(f"MNU_LMAX_PHOTON_{lane.upper()} must be an integer >= 4, got {v!r}")
    return int(v)


def resolve_mnu_options(opts=None, **overrides):
    """MNU_FAST_DEFAULTS updated by opts and overrides, checked. Values:
    fluid 'off' (no fluid, full hierarchy to the end), 'ncdmfa' (the standard fluid) or 'dfa' (the dispersive fluid of
    Nasiri, Saravanan & Nascimento 2026);
    trigger_ktau a float > 0, or a k-dependent list of (k_min, ktau) pairs with ascending k_min (the pair with the
    largest k_min <= k applies); k_fluid >= 0 [1/Mpc]; n_q a node count the momentum quadrature takes; l_max_nu >= 3."""
    o = dict(MNU_FAST_DEFAULTS)
    o.update(opts or {})
    o.update(overrides)
    unknown = sorted(set(o) - set(MNU_FAST_DEFAULTS) - set(MNU_FAST_OPTIONAL) - {'nu_ur', 'late_switch_tau'})     # nu_ur, late_switch_tau: opt-in keys, absent from the defaults (see below)
    if unknown:
        raise ValueError(f"unknown massive-neutrino options {unknown}; known {sorted(MNU_FAST_DEFAULTS) + list(MNU_FAST_OPTIONAL)}")
    if 'lmax_nu_massless' in o:
        v = o['lmax_nu_massless']
        if v is None:                                    # None = not given
            del o['lmax_nu_massless']
        else:
            if int(v) != v or v < 3:
                raise ValueError(f"lmax_nu_massless must be an integer >= 3, got {v!r}")
            o['lmax_nu_massless'] = int(v)
    if o['fluid'] not in ('off', 'ncdmfa', 'dfa'):
        raise ValueError(f"fluid must be 'off', 'ncdmfa' or 'dfa', got {o['fluid']!r}")
    if 'nu_ur' in o:
        # Opt-in (key absent = the default layouts, resolved options unchanged): 'ufa' makes the massless neutrinos the standard
        # ultra-relativistic fluid in launch 2 (3 variables instead of the l <= l_max_massless_nu hierarchy); 'off' drops the key.
        if o['nu_ur'] not in ('off', 'ufa'):
            raise ValueError(f"nu_ur must be 'off' or 'ufa', got {o['nu_ur']!r}")
        if o['nu_ur'] == 'off':
            del o['nu_ur']
        elif o['fluid'] == 'off':
            raise ValueError("nu_ur='ufa' acts on launch 2, which exists only with fluid 'ncdmfa' or 'dfa'")
    if 'late_switch_tau' in o:
        # Opt-in (key absent or None = the default switch times, resolved options unchanged): every node with k < k_fluid, which
        # otherwise runs the hierarchy to the last save, switches to the fluid layout at the fixed conformal time
        # late_switch_tau [Mpc] when that is before the last save (mnu_switch_times); nodes with k >= k_fluid keep trigger / k.
        # The time does not depend on the cosmology, so the derivative needs no jump term (as for trigger / k).
        v = o['late_switch_tau']
        if v is None:
            del o['late_switch_tau']
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 < float(v) < np.inf):
                raise ValueError(f"late_switch_tau must be a finite time > 0 [Mpc], got {v!r}")
            if o['fluid'] == 'off':
                raise ValueError("late_switch_tau switches to the fluid layout, which exists only with fluid 'ncdmfa' or 'dfa'")
            o['late_switch_tau'] = float(v)
    trig = o['trigger_ktau']
    if isinstance(trig, (int, float)):
        if not trig > 0:
            raise ValueError(f"trigger_ktau must be > 0, got {trig}")
        o['trigger_ktau'] = float(trig)
    else:
        pairs = [(float(km), float(t)) for km, t in trig]
        if not pairs or any(t <= 0 for _, t in pairs) or any(b[0] <= a[0] for a, b in zip(pairs, pairs[1:])):
            raise ValueError(f"trigger_ktau pairs must be (k_min, ktau > 0) with ascending k_min, got {trig}")
        o['trigger_ktau'] = pairs
    if not float(o['k_fluid']) >= 0:
        raise ValueError(f"k_fluid must be >= 0, got {o['k_fluid']}")
    o['k_fluid'] = float(o['k_fluid'])
    from gravitax.background import get_neutrino_momentum_bins
    get_neutrino_momentum_bins(o['n_q'])                     # raises on a node count the quadrature does not take
    if int(o['l_max_nu']) != o['l_max_nu'] or o['l_max_nu'] < 3:
        raise ValueError(f"l_max_nu must be an integer >= 3, got {o['l_max_nu']}")
    o['n_q'], o['l_max_nu'] = int(o['n_q']), int(o['l_max_nu'])
    return o


def mnu_hiers(opts, lane='cl'):
    """(hierarchy layout, fluid layout or None) for resolved options and a lane ('cl' or 'pk')."""
    L = MNU_FAST_LANES[lane]
    lg = mnu_lane_lmax_photon(lane)
    kw = dict(nqmax=opts['n_q'], lmaxnu=opts['l_max_nu'], lmaxg=lg, lmaxpol=lg,
              lmaxnr=(opts.get('lmax_nu_massless') if lane == 'cl' and opts.get('lmax_nu_massless') else L['l_max_massless_nu']))
    full = make_hierarchy_config(**kw)
    if opts['fluid'] == 'off':
        return full, None
    return full, make_hierarchy_config(nu_fluid=True, nu_fluid_kind=opts['fluid'], nr_fluid=opts.get('nu_ur') == 'ufa', **kw)


def mnu_switch_times(k_nodes, t_end, opts):
    """Per-node switch time [Mpc], numpy (N_K,): trigger(k) / k where the node switches, inf where it does not
    (fluid off, k < k_fluid, or trigger(k) / k >= t_end). With the opt-in late_switch_tau (resolve_mnu_options), the
    nodes with k < k_fluid switch at late_switch_tau instead, where late_switch_tau < t_end; without it, unchanged."""
    k = np.asarray(k_nodes, dtype=np.float64)
    trig = opts['trigger_ktau']
    if isinstance(trig, float):
        ktau = np.full_like(k, trig)
    else:
        kmin = np.array([p[0] for p in trig]); vals = np.array([p[1] for p in trig])
        j = np.searchsorted(kmin, k, side='right') - 1
        ktau = np.where(j >= 0, vals[np.maximum(j, 0)], np.inf)
    tau_sw = ktau / k
    on = (opts['fluid'] != 'off') & (k >= opts['k_fluid']) & (tau_sw < float(t_end))
    out = np.where(on, tau_sw, np.inf)
    late = opts.get('late_switch_tau')
    if late is not None and opts['fluid'] != 'off':          # opt-in: the low-k nodes switch at a fixed late time
        out = np.where((k < opts['k_fluid']) & (float(late) < float(t_end)), float(late), out)
    return out


def _kvaerno5_lane_solve(rhs, t0, t1, y0, ts, rtol, atol, max_steps, dt0=0.1, return_status=False):
    """One Kvaerno5 solve configured as _evolve_single_k's kvaerno5 branch (closure-free chord root finder on y[0:6], LU,
    the lane PI controller over the fluid variables). Returns the diffrax solution, its ys NaN where the solve stopped
    early; with return_status=True (solution, status), status an int32 scalar (0 complete, 1 max_steps reached,
    2 step size too small, 3 other failure)."""
    _step_norm = _rms_norm(_FLUID_IDX)

    def _rf_norm(x):
        return jnp.sqrt(jnp.mean(x[:6] ** 2))
    solver = diffrax.Kvaerno5(root_finder=diffrax.VeryChord(rtol=rtol, atol=atol, norm=_rf_norm,
                                                            linear_solver=lineax.LU()))
    controller = _lane_controller(rtol, atol, _step_norm)
    sol, status = _solve_lane(_diffeqsolve(
        diffrax.ODETerm(rhs), solver, t0=t0, t1=t1, dt0=dt0, y0=y0,
        saveat=diffrax.SaveAt(ts=ts), stepsize_controller=controller, max_steps=max_steps,
        adjoint=diffrax.DirectAdjoint(), throw=False))
    return (sol, status) if return_status else sol


def _mnu_observables(ts, ys, k, hier, bg_vec, sp_a, sp_opacity, sp_vis, sp_exptau, logrhonu_spline,
                     logpnu_spline):
    """(8, n) at the saves: the five line-of-sight sources (j0, j1, j2, E, weyl, as _evolve_single_k assembles them)
    and delta_c, delta_b, delta_nu."""
    def one(t, y):
        return _compute_source_functions_jax(
            t, y, k, bg_vec, sp_a, sp_opacity, sp_vis, sp_exptau, None, logrhonu_spline=logrhonu_spline,
            logpnu_spline=logpnu_spline, nqmax=hier['nqmax'], ix_nu=hier['ix_nu'], ix_pol=hier['ix_pol'],
            ix_r=hier['ix_r'], nu_fluid=hier['nu_fluid'], nr_fluid=hier.get('nr_fluid', False))
    ISW, mono, svb, vis, polter, src_E, weyl = jax.vmap(one)(ts, ys)
    a_out = jax.vmap(sp_a.evaluate)(ts)
    delta_nu = _delta_nu_from_ys(ys, a_out, bg_vec, logrhonu_spline, hier)
    return jnp.stack([ISW + vis * mono + 0.625 * (vis * polter), vis * svb, 1.875 * (vis * polter), src_E, weyl,
                      ys[:, IX_CLXC], ys[:, IX_CLXB], delta_nu])


def _evolve_single_k_mnu(k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                         bg_grhornomass, bg_grhob, bg_grhoc, grho_rad, logrhonu_spline, logpnu_spline,
                         hier_full, hier_2=None, tau_switch=None, rtol=1e-4, atol=1e-6, max_steps=32768,
                         return_status=False):
    """One mode on the bare core with a massive hierarchy (``hier_full``, from mnu_hiers), Kvaerno5.

    tau_switch None: one solve to tau_out[-1]. Otherwise two: the hierarchy to t_sw = min(tau_switch, tau_out[-1])
    with the saves at t <= t_sw (later ones clamped to t_sw), then from t_sw to the end with the saves at t > t_sw;
    a save at exactly t_sw belongs to the first solve. hier_2 = the fluid layout: the state is projected at t_sw
    (nu_fluid_project). hier_2 None: the hierarchy simply continues.
    Returns (obs (8, N_TAU) = j0, j1, j2, E, weyl, delta_c, delta_b, delta_nu; accepted steps (2,), 0 for an absent
    second solve). With return_status=True the worst status of the solves follows (int32 scalar: 0 complete, 1 max_steps
    reached, 2 step size too small, 3 other failure); obs is NaN where it is not 0. The start time is _evolve_single_k's,
    floored at the first knot of sp_a."""
    from gravitax.perturbations import nu_fluid_project
    if hier_full['de_dynamical'] or hier_full['curved'] or hier_full['nu_fluid'] or hier_full['nqmax'] == 0:
        raise NotImplementedError("This configuration is not available in this release.")
    tau_start = _floor_at_table(jnp.maximum(jnp.minimum(0.001 / k, 0.1), 1e-5), sp_a)
    y0 = initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad, amnu=bg_vec[6],
                       grho_mnu=bg_vec[5], nvar=hier_full['nvar'], nqmax=hier_full['nqmax'],
                       ix_r=hier_full['ix_r'], ix_nu=hier_full['ix_nu'])
    splines = (bg_vec, sp_a, sp_opacity, sp_cs2)

    def rhs_of(h):
        return lambda t, y, args: _boltzmann_rhs_concat(t, y, k, *splines, logrhonu_spline=logrhonu_spline,
                                                        nvar=h['nvar'], hier=h, logpnu_spline=logpnu_spline)
    obs_args = (bg_vec, sp_a, sp_opacity, sp_vis, sp_exptau, logrhonu_spline, logpnu_spline)
    t_end = tau_out[-1]
    if tau_switch is None:
        sol, status = _kvaerno5_lane_solve(rhs_of(hier_full), tau_start, t_end, y0, tau_out, rtol, atol, max_steps,
                                           return_status=True)
        obs = _mnu_observables(tau_out, sol.ys, k, hier_full, *obs_args)
        return _with_status((obs, jnp.stack([sol.stats['num_accepted_steps'],
                                             jnp.zeros_like(sol.stats['num_accepted_steps'])])), status, return_status)
    t_sw = jnp.minimum(tau_switch, t_end)
    ts1 = jnp.minimum(tau_out, t_sw)
    sol1, status1 = _kvaerno5_lane_solve(rhs_of(hier_full), tau_start, t_sw, y0, ts1, rtol, atol, max_steps,
                                         return_status=True)
    y_sw = sol1.ys[-1]                                                  # ts1[-1] = t_sw
    if hier_2 is None:
        hier_2, y2 = hier_full, y_sw
    else:
        if hier_2.get('nr_fluid'):          # massless neutrinos as the UFA fluid too: project through the layout that keeps their hierarchy
            from gravitax.perturbations import nu_fluid_project_ur
            hier_mid = make_hierarchy_config(nqmax=hier_full['nqmax'], lmaxnu=hier_full['lmaxnu'], lmaxg=hier_full['lmaxg'],
                                             lmaxpol=hier_full['lmaxpol'], lmaxnr=hier_full['lmaxnr'], nu_fluid=True,
                                             nu_fluid_kind=hier_2['nu_fluid_kind'])
            y2 = nu_fluid_project_ur(sp_a.evaluate(t_sw), bg_vec[6], y_sw, hier_full, hier_mid, hier_2, logrhonu_spline,
                                     logpnu_spline)
        else:
            y2 = nu_fluid_project(sp_a.evaluate(t_sw), bg_vec[6], y_sw, hier_full, hier_2, logrhonu_spline,
                                  logpnu_spline)
    ts2 = jnp.maximum(tau_out, t_sw)
    sol2, status2 = _kvaerno5_lane_solve(rhs_of(hier_2), t_sw, t_end, y2, ts2, rtol, atol, max_steps, return_status=True)
    obs = jnp.where(tau_out <= t_sw, _mnu_observables(ts1, sol1.ys, k, hier_full, *obs_args),
                    _mnu_observables(ts2, sol2.ys, k, hier_2, *obs_args))
    return _with_status((obs, jnp.stack([sol1.stats['num_accepted_steps'], sol2.stats['num_accepted_steps']])),
                        jnp.maximum(status1, status2), return_status)


def mnu_sources_grid(k_nodes, tau_out, pgrid, bg, opts=None, *, lane='cl', rtol=1e-4, atol=1e-6,
                     max_steps=32768, split_without_fluid=False):
    """Every node of a k grid on the massive bare core: the nodes that switch run the
    hierarchy then the fluid (one compiled function), the others the hierarchy to the end (another); a Python loop
    over nodes. rtol / atol: scalars or per-node arrays. split_without_fluid: the switching nodes
    split at tau_sw but keep the hierarchy (the check of the save split; needs a fluid option to name the nodes).
    Returns dict(obs (N_K, 8, N_TAU) as _evolve_single_k_mnu, tau_switch (N_K,) with inf for no switch,
    steps (N_K, 2), status (N_K,) as _evolve_single_k_mnu, options)."""
    opts = resolve_mnu_options(opts)
    if lane != 'cl' and opts.get('late_switch_tau') is not None:
        raise ValueError("This configuration is not available in this release.")
    hier_full, hier_fluid = mnu_hiers(opts, lane)
    k = np.asarray(k_nodes, dtype=np.float64)
    tau_out = jnp.asarray(tau_out)
    tsw = mnu_switch_times(k, float(tau_out[-1]), opts)
    rt = np.broadcast_to(np.asarray(rtol, dtype=np.float64), k.shape)
    at = np.broadcast_to(np.asarray(atol, dtype=np.float64), k.shape)
    g = pgrid
    common = (g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_cs2'], g['sp_vis'], g['sp_exptau'], bg['grhornomass'],
              bg['grhob'], bg['grhoc'], g['grho_rad'], g['logrhonu_spline'], g['logpnu_spline'])

    @jax.jit
    def run_plain(kk, r, a):
        return _evolve_single_k_mnu(kk, tau_out, *common, hier_full=hier_full, rtol=r, atol=a, max_steps=max_steps,
                                    return_status=True)

    @jax.jit
    def run_switch(kk, ts, r, a):
        return _evolve_single_k_mnu(kk, tau_out, *common, hier_full=hier_full,
                                    hier_2=None if split_without_fluid else hier_fluid, tau_switch=ts, rtol=r,
                                    atol=a, max_steps=max_steps, return_status=True)
    obs, steps, status = [], [], []
    for i in range(k.size):
        if np.isfinite(tsw[i]):
            o, s, st = run_switch(k[i], tsw[i], rt[i], at[i])
        else:
            o, s, st = run_plain(k[i], rt[i], at[i])
        obs.append(np.asarray(o)); steps.append(np.asarray(s)); status.append(int(st))
    return dict(obs=np.stack(obs), tau_switch=tsw, steps=np.stack(steps), status=np.array(status, dtype=np.int32),
                options=opts)
