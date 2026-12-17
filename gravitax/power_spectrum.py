"""Linear matter power spectrum P(k,z), transfer functions T(k), and sigma_8.

Evolves the Boltzmann hierarchy for each k-mode and extracts matter
perturbations (delta_c, delta_b) at specified redshifts. Combines with
the primordial spectrum to produce P(k,z) in Mpc^3.
"""

import numpy as np
import time as _time

import jax
import jax.numpy as jnp

from gravitax.perturbations import tabulate_perturbation_inputs
from gravitax.solvers import _evolve_single_k_transfer, _evolve_batch_k_transfer
from gravitax.solver_status import _raise_if_failed, _worst_status
from gravitax.background import conformal_time
from gravitax.primordial import primordial_pk


# `compute_pk` performance preset, selected with `precision='performance'`:
# solver='rodas5p', parallel_mode='batched', err_norm='matter', rtol=atol=1e-4.
# An explicit keyword always overrides the preset value. `drop_polarization=True`
# is listed for completeness; it is also the `compute_pk` default.
PK_PRECISION_PRESETS = {
    'performance': dict(solver='rodas5p', parallel_mode='batched', err_norm='matter',
                        rtol=1e-4, atol=1e-4, drop_polarization=True),
}

# Thermodynamics setting that goes with the performance preset. The thermo is built by
# the caller, so this is exported as a constant: build it with
# `compute_thermodynamics(bg, params, recomb_split=PK_PERFORMANCE_RECOMB_SPLIT)`.
PK_PERFORMANCE_RECOMB_SPLIT = {'z_split': 2000.0, 'controller_preset': {'rtol': 3e-4, 'atol': 3e-7}}



# Fixed-step segmented-scan recombination configuration: 200 fixed steps over
# [z_saha_end, 0] with z_saha_end=1800 replace the adaptive recombination solve below
# z_saha_end. Build the thermo with
# `compute_thermodynamics(bg, params, recomb_segscan=PK_PERFORMANCE_RECOMB_SEGSCAN)`.
# This thermo configuration is intended for compute_pk; use recomb_split for a thermo
# shared by compute_cls and compute_pk.
PK_PERFORMANCE_RECOMB_SEGSCAN = {'n_segments': 200, 'z_saha_end': 1800.0}

# Fixed-step full-scan recombination configuration: with z_saha_end=2800 the whole
# [2800, 0] recombination solve is one scan of n_segments fixed steps, with a second
# node-density bump over the helium front (he_amp/he_zc/he_w).
# Default schedule: he_zc=2400, he_w=300, he_amp=3; n_segments=400.
# Intended for compute_pk, like PK_PERFORMANCE_RECOMB_SEGSCAN.
PK_PERFORMANCE_RECOMB_SEGSCAN_FULL = {
    'n_segments': 400, 'z_saha_end': 2800.0,
    'he_amp': 3.0, 'he_zc': 2400.0, 'he_w': 300.0,
}


# The AP-IMEX step count of each k bucket is sized for k*Dtau = 0.08 (lmax_pk=25). The integration runs to
# tau_out[-1] = tau0, so Dtau = tau0/n_total; n is sized with a static upper bound on
# tau0 (_TAU_END_CFL_MPC = 18000 Mpc, above tau0 over the prior range), because the
# traced tau_out[-1] cannot be converted to a float. The per-bucket step
# count is a Python int.
_TAU_END_CFL_MPC = 18000.0
_CFL_SAFETY = 0.08


from gravitax._verbose import vprint as _vprint  # noqa: E402


def _cfl_buckets(k_arr, n_buckets=8, cfl_safety=_CFL_SAFETY,
                 tau_end=_TAU_END_CFL_MPC, n_min=2000):
    """Partition a monotone-increasing k_arr into <= n_buckets CONTIGUOUS index
    ranges; size each bucket's AP-IMEX step count n_b for its MAX k via the
    transport CFL (k*Dtau < cfl_safety). Returns [(lo, hi, n_b), ...] of static
    Python ints. Contiguous ascending => concatenating the bucket outputs in
    order reproduces the original k-order (no permutation needed)."""
    nk = len(k_arr)
    edges = np.unique(np.linspace(0, nk, n_buckets + 1).astype(int))
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        k_hi = float(k_arr[hi - 1])
        n_b = max(int(np.ceil(k_hi * tau_end / cfl_safety)), int(n_min))
        buckets.append((int(lo), int(hi), n_b))
    return buckets


def _compute_pk_batched(k_arr_jax, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                        bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                        logrhonu_spline=None, has_massive_nu_pert=False,
                        lmax_pk=25, rtol=1e-4, atol=1e-8, max_steps=131072,
                        rsa_threshold=160.0, ufa_threshold=240.0,
                        tca_apply_slip=True, tca_sigmoid_coef=2000.0,
                        drop_polarization=True, de_dynamical=False,
                        de_model='fluid', chunk_size=16, err_norm='matter', return_status=False):
    """Batched shared-step solve: group the k-grid into chunks of `chunk_size` and run
    each chunk through one shared-step `_evolve_batch_k_transfer` loop (via jax.lax.map),
    then flatten and trim the padding. With return_status=True the status of every k-mode (int32, shape (nk,); the
    modes of a chunk share one status) follows the three arrays."""
    n = k_arr_jax.shape[0]
    remainder = n % chunk_size
    if remainder > 0:
        pad = chunk_size - remainder
        k_padded = jnp.concatenate([k_arr_jax, jnp.broadcast_to(k_arr_jax[-1:], (pad,))])
    else:
        k_padded = k_arr_jax
    n_batches = k_padded.shape[0] // chunk_size
    k_batches = k_padded.reshape((n_batches, chunk_size))

    def _solve_batch(k_batch):
        return _evolve_batch_k_transfer(
            k_batch, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
            bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            logrhonu_spline=logrhonu_spline,
            has_massive_nu_pert=has_massive_nu_pert, lmax_pk=lmax_pk,
            rtol=rtol, atol=atol, max_steps=max_steps,
            rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
            tca_apply_slip=tca_apply_slip, tca_sigmoid_coef=tca_sigmoid_coef,
            drop_polarization=drop_polarization,
            de_dynamical=de_dynamical, de_model=de_model, err_norm=err_norm, return_status=True)

    results = jax.lax.map(_solve_batch, k_batches)  # tuple of (n_batches, chunk_size, ntau)
    out = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:])[:n], results)
    return out if return_status else out[:-1]


def _compute_pk_inner(k_arr_jax, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
                      bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                      logrhonu_spline=None, has_massive_nu_pert=False,
                      lmax_pk=25, solver_name='kvaerno5',
                      rtol=1e-4, atol=1e-8, max_steps=131072,
                      rsa_threshold=160.0, ufa_threshold=240.0,
                      tca_apply_slip=True, tca_sigmoid_coef=2000.0,
                      drop_polarization=True, n_ap_steps=None, de_dynamical=False,
                      de_model='fluid', parallel_mode='vmap', chunk_size=16,
                      err_norm=None, per_k_rtol=None, per_k_atol=None, return_status=False):
    """JIT-compiled inner loop: integrate every k mode and return the raw perturbations.

    Returns (delta_c, delta_b, delta_nu) arrays of shape (nk, n_z). delta_nu
    is the massive-neutrino density contrast (zeros when mnu=0); compute_pk
    uses it to build the nu-inclusive P_m. With return_status=True the status of every k-mode follows (int32, shape
    (nk,): 0 complete, 1 max_steps reached, 2 step size too small, 3 other failure); the arrays of a mode that did not
    complete are NaN.

    parallel_mode: 'map' (independent per-k adaptive solves one after the other; the default for Rodas5P on the CPU),
    'vmap' (independent per-k adaptive solves, vectorised; the default otherwise) or
    'batched'/'shared_dt' (one shared adaptive step per chunk of `chunk_size`
    k-modes; Rosenbrock (rodas5p) only).

    err_norm: error norm of the batched solve (see ``solvers._make_batch_err_norm``);
    applies to parallel_mode in ('batched', 'shared_dt'). Default None resolves to
    'matter' when batched and to 'fluid' when vmap; an explicit non-'fluid' value with
    any other parallel_mode raises ValueError.
    """
    if err_norm is None:
        err_norm = 'matter' if parallel_mode in ('batched', 'shared_dt') else 'fluid'
    if parallel_mode in ('batched', 'shared_dt'):
        if solver_name not in ('rodas5p', 'rodas5'):
            raise ValueError(
                f"parallel_mode={parallel_mode!r} requires "
                f"solver='rodas5p' (batched Rosenbrock); got solver={solver_name!r}.")
        return _compute_pk_batched(
            k_arr_jax, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
            bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            logrhonu_spline=logrhonu_spline,
            has_massive_nu_pert=has_massive_nu_pert, lmax_pk=lmax_pk,
            rtol=rtol, atol=atol, max_steps=max_steps,
            rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
            tca_apply_slip=tca_apply_slip, tca_sigmoid_coef=tca_sigmoid_coef,
            drop_polarization=drop_polarization,
            de_dynamical=de_dynamical, de_model=de_model, chunk_size=chunk_size,
            err_norm=err_norm, return_status=return_status)

    if err_norm != 'fluid':
        raise ValueError(
            f"err_norm={err_norm!r} applies only to the batched P(k) solve "
            f"(parallel_mode='batched'/'shared_dt'); got parallel_mode="
            f"{parallel_mode!r}.")

    def _solve_one_k(k, rt, at):
        return _evolve_single_k_transfer(
            k, tau_out, bg_vec, sp_a, sp_opacity, sp_cs2,
            bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            logrhonu_spline=logrhonu_spline,
            has_massive_nu_pert=has_massive_nu_pert,
            lmax_pk=lmax_pk,
            solver_name=solver_name,
            rtol=rt, atol=at, max_steps=max_steps,
            rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
            tca_apply_slip=tca_apply_slip,
            tca_sigmoid_coef=tca_sigmoid_coef,
            drop_polarization=drop_polarization,
            n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, return_status=True)

    # per_k_rtol/per_k_atol (optional per-k ODE tolerance, built by compute_pk from a
    # per_k_tol scheme): each mode is solved at its own tolerance. When None, the scalar rtol/atol apply to every mode.
    if parallel_mode == 'map':
        # The modes one after the other (the default for Rodas5P on the CPU).
        rt = jnp.full(k_arr_jax.shape, rtol) if per_k_rtol is None else per_k_rtol
        at = jnp.full(k_arr_jax.shape, atol) if per_k_atol is None else per_k_atol
        out = jax.lax.map(lambda a: _solve_one_k(*a), (k_arr_jax, rt, at))
        return out if return_status else out[:-1]
    if per_k_rtol is not None:
        delta_c_all, delta_b_all, delta_nu_all, status = jax.vmap(_solve_one_k)(
            k_arr_jax, per_k_rtol, per_k_atol)
    else:
        delta_c_all, delta_b_all, delta_nu_all, status = jax.vmap(
            lambda k: _solve_one_k(k, rtol, atol))(k_arr_jax)
    return (delta_c_all, delta_b_all, delta_nu_all) + ((status,) if return_status else ())


_compute_pk_inner_jit = jax.jit(
    _compute_pk_inner,
    static_argnames=(
        'has_massive_nu_pert', 'lmax_pk', 'solver_name', 'max_steps',
        'tca_apply_slip', 'drop_polarization', 'n_ap_steps', 'de_dynamical',
        'de_model', 'parallel_mode', 'chunk_size', 'err_norm', 'return_status',
    ),
)


def _compute_pk_inner_fp32lu(*args, **kwargs):
    """Sets the fp32-LU dispatch flag while tracing ``_compute_pk_inner``.

    On the batched Rosenbrock P(k) path this builds the solver with float32 LU
    factorisation and back-substitution; the state stays float64. Used two ways:

      * jitted as ``_compute_pk_inner_jit_fp32lu`` for concrete calls: a separate jit
        object keeps the fp32 and fp64 programs cached independently.
      * called un-jitted on the traced path.
    """
    from gravitax import solvers as _solvers
    _prev = _solvers._RODAS5_USE_FP32_LU
    _solvers._RODAS5_USE_FP32_LU = True
    try:
        return _compute_pk_inner(*args, **kwargs)
    finally:
        _solvers._RODAS5_USE_FP32_LU = _prev


_compute_pk_inner_jit_fp32lu = jax.jit(
    _compute_pk_inner_fp32lu,
    static_argnames=(
        'has_massive_nu_pert', 'lmax_pk', 'solver_name', 'max_steps',
        'tca_apply_slip', 'drop_polarization', 'n_ap_steps', 'de_dynamical',
        'de_model', 'parallel_mode', 'chunk_size', 'err_norm', 'return_status',
    ),
)


def _pk_k_grid(kmax, nk):
    """The P(k) k-grid: log-spaced, 1e-4 .. kmax, nk points.

    The grid does not depend on the cosmology.
    """
    log_lo = np.log10(1e-4)
    log_hi = np.log10(kmax)
    return np.logspace(log_lo, log_hi, nk)


#: Smallest wavenumber of the log grid built by `_pk_k_grid`.
#: Smaller values need `k_arr=` (see `validate_explicit_k`).
PK_KMIN_HARDCODED = 1e-4


def validate_explicit_k(k_arr):
    """Validate a caller-supplied k grid and return it as a float64 copy.

    Raises ``ValueError`` with the reason. The grid must be 1-D with at least 2 modes,
    finite, strictly positive and strictly increasing. Each k is an independent ODE
    system, so no rule about spacing is imposed.

    ``sigma_8`` is a quadrature over the k grid and depends on it.
    """
    a = np.asarray(k_arr, dtype=np.float64).ravel() if np.ndim(k_arr) else np.asarray([])
    if np.asarray(k_arr).ndim != 1:
        raise ValueError(f"explicit k grid must be 1-D, got shape {np.asarray(k_arr).shape}")
    if a.size < 2:
        raise ValueError(f"explicit k grid has {a.size} mode(s); P(k) needs at least 2")
    if not np.all(np.isfinite(a)):
        raise ValueError("explicit k grid contains an invalid value")
    if not np.all(a > 0.0):
        raise ValueError("explicit k grid must be strictly positive (k in 1/Mpc)")
    if not np.all(np.diff(a) > 0.0):
        bad = int(np.argmin(np.diff(a)))
        raise ValueError(
            f"explicit k grid must be STRICTLY INCREASING; it is not at position {bad}: "
            f"{a[bad]!r} then {a[bad + 1]!r}")
    return a


#: Default Chebyshev ODE-node count for compute_pk(k_interp='cheb') when n_k_ode is
#: not given.
DEFAULT_N_K_ODE_PK = 200


def compute_pk(bg, thermo, params, z_arr=None, kmax=10.0, nk=500, k_arr=None,
               lmax_pk=50, solver=None, rtol=None, atol=None,
               max_steps=131072, rsa_threshold=1.0e9, ufa_threshold=1.0e9,
               tca_apply_slip=True, tca_sigmoid_coef=2000.0,
               drop_polarization=False, n_ap_steps=None, nonlinear=False,
               dark_energy_model=None, parallel_mode=None, chunk_size=16,
               err_norm=None, precision=None, per_k_tol=None,
               k_interp='cubic', n_k_ode=None, *, lu_precision='fp64'):
    """Compute linear matter power spectrum P(k,z).

    Parameters
    ----------
    bg : dict
        Background quantities from compute_background.
    thermo : dict
        Thermodynamic quantities from compute_thermodynamics.
    params : dict
        Cosmological parameters.
    z_arr : array-like, optional
        Redshifts at which to evaluate P(k). Default: [0.0].
    kmax : float
        Maximum k in Mpc^-1.
    nk : int
        Number of k points (log-spaced).
    lmax_pk : int or None
        Photon / polarization / massless-neutrino multipole truncation for
        the P(k) ODE hierarchy. Default 50 (a truncation at 25 leaves a deficit growing to a few 0.1 per cent at
        k ~ 10 Mpc^-1). Used for P(k) only; compute_cls has its own truncation. None means the default, 50.
    solver : str or None
        ODE solver name: 'rodas5p' (default; gradsolve's adaptive Rodas5P), 'kvaerno5' or 'ap_imex'. Default None
        resolves to 'rodas5p', also under `precision='performance'`.
    rtol, atol : float or None
        Relative and absolute tolerances for the ODE solver. Default None resolves
        to 1e-6 / 1e-10 for Rodas5P with `parallel_mode` 'map' or 'vmap' (the default), to 1e-4 / 1e-8
        otherwise, and to 1e-4 for both under `precision='performance'`.
    max_steps : int
        Maximum number of ODE solver steps.
    rsa_threshold, ufa_threshold : float
        k*tau thresholds above which the radiation streaming approximation and the
        ultra-relativistic fluid approximation engage. Default 1e9 for both: off, the photon and massless-neutrino
        hierarchies are integrated to the last output time (the approximations do not change P(k) at the default
        accuracy and slow the Rodas5P solve). 160 / 240 engage them.
    tca_apply_slip : bool
        If True (default), apply the first-order baryon-photon slip term
        to `vbdot_tc`.
    tca_sigmoid_coef : float
        Sharpness of the tight-coupling to full-hierarchy sigmoid blend
        weight `w_tc = sigmoid(-coef * (k/opacity - 0.005))`. Default 2000.0.
    drop_polarization : bool
        Default False: the photon polarisation multipoles E_l are part of the ODE state. True omits them; they
        enter P(k) through the photon quadrupole near recombination, so dropping them shifts the baryon acoustic
        oscillations by a few 0.1 per cent.
        Used by every solver path (rodas5p (default) including the batched
        'performance' path, kvaerno5 and ap_imex): the keyword is passed to the hierarchy build of each.
    n_ap_steps : int, str, or None
        Number of fixed AP-IMEX steps (used only when solver='ap_imex'). Default None
        gives 'cfl' for ap_imex: the step count of each k bucket follows its own CFL
        limit (k*Dtau <~ 0.08 at lmax_pk=25). An int sets one global step count for
        all k; it must satisfy the CFL limit at the largest k.
    parallel_mode : str or None
        'map' (independent per-k adaptive solves one after the other), 'vmap' (the same, vectorised) or
        'batched'/'shared_dt' (one shared adaptive step per chunk of `chunk_size` k-modes; rodas5p only).
        Default None resolves to 'map' for Rodas5P on the CPU and to 'vmap' otherwise, unless
        `precision='performance'` is set (which resolves it to 'batched').
    err_norm : str or None
        Error norm of the batched solve (`parallel_mode='batched'`/`'shared_dt'` only;
        see `solvers._make_batch_err_norm`). Default None resolves to 'matter' when
        `parallel_mode` is 'batched'/'shared_dt' and to 'fluid' when it is 'vmap'.
        'matter' drops Theta0/Theta1 from the norm; 'fluid' is the rms norm over
        etak/clxc/clxb/vb/Theta0/Theta1. A non-'fluid' value with
        `parallel_mode='vmap'` raises ValueError.
    precision : str or None
        Performance preset, applied to any of `solver`/`rtol`/`atol`/
        `parallel_mode`/`err_norm` left at None. An explicit value overrides the
        preset. Default None: each of those keywords resolves to its own default.
        `'performance'` sets solver='rodas5p', parallel_mode='batched',
        err_norm='matter', rtol=atol=1e-4. (drop_polarization keeps its own
        default, False.) For the full
        performance configuration also build the thermo with
        `compute_thermodynamics(bg, params,
        recomb_split=gravitax.power_spectrum.PK_PERFORMANCE_RECOMB_SPLIT)`
        (the thermo is built by the caller). Derivatives at this preset are
        taken with jax (e.g. jax.jacfwd); a finite-difference check of them uses
        the default precision, because the preset chooses its time steps
        adaptively at the looser tolerance. An unknown precision string raises
        ValueError.
    per_k_tol : dict or None, optional
        Per-k ODE tolerance schedule: modes with `k > k_split` are solved at a looser
        tolerance than low-k modes. Keys (all required): `k_split`, `rtol_lo`/`atol_lo`
        (k <= k_split), `rtol_hi`/`atol_hi` (k > k_split);
        `gravitax.presets.DEFAULT_PER_K_TOL` is a ready-made schedule. Default None:
        flat scalar `rtol`/`atol`. per_k_tol applies to solver='kvaerno5' with
        parallel_mode='vmap'.
    lu_precision : {'fp64', 'fp32'}, keyword-only, optional
        Mixed-precision LU for the batched Rosenbrock P(k) path. Default 'fp64'.
        'fp32' runs the per-step LU factorisation and back-solve in float32 (the ODE
        state stays float64). Requires solver='rodas5p' with parallel_mode 'batched' or
        'shared_dt'; otherwise ValueError.

    nonlinear : False, 'hmcode2020', 'hmcode2016' or 'halofit'
        Nonlinear model applied after the linear solve; its result is returned under 'P_nl' (nz, nk) [Mpc^3].
        'hmcode2020' takes the cold spectrum as halo-model input and supports massive neutrinos;
        'hmcode2016': HMcode-2016; 'halofit' (alias 'takahashi'): HALOFIT of Takahashi et al. (2012) with the
        massive-neutrino correction of Bird et al. (2012), from the total matter spectrum.
        Default False: no nonlinear spectrum.

    Returns
    -------
    dict with keys:
        'k'         : (nk,) array of k values in Mpc^-1
        'z'         : (nz,) array of redshifts
        'P_k'       : (nz, nk) array of P(k,z) in Mpc^3. This is the CDM+baryon
                      (cb) spectrum; it does not include the massive-neutrino
                      density perturbation. Equals 'P_cb'.
        'P_cb'      : (nz, nk) rho-weighted CDM+baryon power spectrum, excluding
                      massive-neutrino free-streaming. delta_cb = f_c*delta_c + f_b*delta_b
                      with f_c = omega_c_h2/(omega_c_h2+omega_b_h2). Same as 'P_k'.
        'P_m'       : (nz, nk) TOTAL-matter power spectrum INCLUDING the massive
                      neutrino density perturbation:
                      delta_m = (omega_c_h2*delta_c + omega_b_h2*delta_b
                                 + omega_mnu_h2*delta_nu)
                                / (omega_c_h2 + omega_b_h2 + omega_mnu_h2).
                      When mnu=0, P_m == P_cb. When mnu>0,
                      P_m < P_cb at k>0.1 (neutrino free-streaming suppression).
        'T_cdm'     : (nz, nk) CDM transfer functions (normalized to 1 at k_min)
        'T_b'       : (nz, nk) baryon transfer functions
        'T_total'   : (nz, nk) cb (CDM+baryon) transfer functions
        'sigma_8'   : (nz,) array of sigma_8 (from P_k, i.e. cb) at each redshift
        'sigma_8_cb': (nz,) array of sigma_8 from P_cb (== 'sigma_8')
        'solver_status': float64 scalar. 0.0 when every ODE solve completed, 1.0 when one reached max_steps, 2.0 when the
                      step size of one became too small, 3.0 for any other solver failure (the worst over the k-modes
                      and the recombination solve). The perturbations of a mode that did not complete are NaN. Called
                      directly, the function raises RuntimeError in that case, naming the first failing mode. Under
                      jax.jit, jax.vmap or a derivative transform it does not raise: the NaN stands and this value
                      says why.
    """
    _nonlinear_variant(nonlinear, params, k_arr, kmax)   # an unknown model or a short k range is rejected here
    # Precision preset resolution: an explicit non-None keyword wins over the preset value.
    if precision is not None:
        if precision not in PK_PRECISION_PRESETS:
            raise ValueError(
                f"compute_pk precision must be one of "
                f"{sorted(PK_PRECISION_PRESETS)} or None, got {precision!r}")
        _preset = PK_PRECISION_PRESETS[precision]
    else:
        _preset = {}
    from gravitax.solvers import resolve_solver_alias
    solver = solver if solver is not None else _preset.get('solver', 'rodas5p')
    _is_rodas5p = resolve_solver_alias(solver, stacklevel=4) == 'rodas5p'
    parallel_mode = (parallel_mode if parallel_mode is not None
                     else _preset.get('parallel_mode',
                                      'map' if (_is_rodas5p and jax.default_backend() == 'cpu') else 'vmap'))
    err_norm = (err_norm if err_norm is not None
               else _preset.get('err_norm', 'matter' if parallel_mode in ('batched', 'shared_dt') else 'fluid'))
    # Rodas5P, one adaptive solve per k ('map' / 'vmap'): the derivative holds the accepted step sizes fixed, so the
    # tolerance also sets the accuracy of jax.jacfwd of P(k); 1e-6 / 1e-10 keeps it within about 1e-4 of the converged
    # derivative at every k.
    _per_mode_rodas5p = _is_rodas5p and parallel_mode in ('map', 'vmap')
    rtol = rtol if rtol is not None else _preset.get('rtol', 1e-6 if _per_mode_rodas5p else 1e-4)
    atol = atol if atol is not None else _preset.get('atol', 1e-10 if _per_mode_rodas5p else 1e-8)
    # drop_polarization is not resolved through the preset (see PK_PRECISION_PRESETS).

    # Normalise the solver name.
    from gravitax.solvers import resolve_solver_alias, _make_batch_err_norm
    solver = resolve_solver_alias(solver)
    if err_norm == 'kweighted':
        _make_batch_err_norm(err_norm, None)      # validates the error-norm name

    if lmax_pk is None:     # None means the default (the hierarchy below would otherwise take its module size, 25)
        lmax_pk = 50

    # fp32 mixed-precision LU (opt-in, batched Rosenbrock P(k) path): the linear solves
    # run in float32 and the state in float64.
    if lu_precision not in ('fp64', 'fp32'):
        raise ValueError(f"lu_precision must be 'fp64' or 'fp32', got {lu_precision!r}")
    if lu_precision == 'fp32' and not (solver == 'rodas5p' and parallel_mode in ('batched', 'shared_dt')):
        raise ValueError("This configuration is not available in this release.")

    # Check that the parameters are supported (omk, neutrino_hierarchy).
    from gravitax.params import _check_supported_params
    _check_supported_params(params)
    # Flat cosmologies only.
    _omk = params.get('omk', 0.0)
    if not isinstance(_omk, jax.core.Tracer) and float(_omk) != 0.0:
        raise NotImplementedError("This configuration is not available in this release.")

    if z_arr is None:
        z_arr = np.array([0.0])
    z_arr = np.atleast_1d(np.asarray(z_arr, dtype=np.float64))

    # Log-spaced k grid (see _pk_k_grid). `k_arr=` overrides it with a caller-supplied
    # grid, including a kmin below the 1e-4 that `_pk_k_grid` uses. Each k is an
    # independent ODE system, so a non-log-spaced grid is solved as given.
    # sigma_8 is a quadrature over the grid and depends on it.
    if k_arr is None:
        k_arr = _pk_k_grid(kmax, nk)
    else:
        k_arr = validate_explicit_k(k_arr)
        # `nk` and `kmax` are rebound from the array that is solved, because
        # everything downstream (output allocation, printed mode count) reads them as facts about the grid.
        nk = int(k_arr.size)
        kmax = float(k_arr[-1])

    # z_arr is user-supplied, concrete. Sort descending-in-z (= ascending in a
    # = ascending in tau, which is what the ODE solver needs). sort_idx maps original
    # z-positions to positions in the sorted array for reverse-lookup at the
    # end of the function.
    # np.argsort of -z_arr gives descending-z-order.
    sort_idx = np.argsort(-np.asarray(z_arr))
    z_sorted = z_arr[sort_idx]
    a_sorted = 1.0 / (1.0 + z_sorted)

    # Build tau_sorted as a JAX-traceable array: conformal_time(a, bg) is
    # traced, so it cannot be converted with float(). Stack
    # traced scalars into a jnp array instead.
    tau_list = [conformal_time(float(a), bg) for a in a_sorted]
    tau_sorted = (jnp.stack(tau_list) if len(tau_list) > 1
                  else jnp.reshape(tau_list[0], (1,)))

    # Build perturbation grid (splines for ODE integration)
    _vprint("Setting up perturbation grid for P(k)...")
    pert_grid = tabulate_perturbation_inputs(bg, thermo)

    bg_pack = pert_grid['bg_vec']
    sp_a = pert_grid['sp_a']
    sp_opacity = pert_grid['sp_opacity']
    sp_cs2 = pert_grid['sp_cs2']
    logrhonu_spline = pert_grid['logrhonu_spline']
    has_massive_nu_pert = params.get('mnu', 0.0) > 0

    tau_out = jnp.array(tau_sorted)
    k_arr_jax = jnp.array(k_arr)

    # Opt-in Chebyshev ODE k-grid: solve the transfer on n_k_ode Chebyshev-in-lnk nodes
    # spanning the output k-range, then barycentric-interpolate the deltas onto the output
    # grid k_arr after the solve. The default k_interp='cubic' solves on the output grid.
    if k_interp not in ('cubic', 'cheb'):
        raise ValueError(f"k_interp must be 'cubic' or 'cheb', got {k_interp!r}")
    k_solve = k_arr
    k_solve_jax = k_arr_jax
    if k_interp == 'cheb':
        if solver == 'ap_imex':
            raise NotImplementedError(
                f"k_interp='cheb' is not available in this release for solver={solver!r}; use "
                f"solver='kvaerno5' or 'rodas5p', or k_interp='cubic'.")
        n_ode = int(n_k_ode) if n_k_ode is not None else DEFAULT_N_K_ODE_PK
        if n_ode < 2:
            raise ValueError(f"n_k_ode must be >= 2 for k_interp='cheb', got {n_ode}")
        from gravitax.assembly import _cheb_k_nodes   # lazy: avoid import cycle
        k_solve = _cheb_k_nodes(n_ode, k_min=float(k_arr[0]), k_max=float(k_arr[-1]))
        k_solve_jax = jnp.array(k_solve)

    # Opt-in per-k ODE tolerance: modes with k > k_split are solved at a looser tolerance
    # than low-k modes, on the vmap path (Rodas5P or Kvaerno5) where each mode is an independent
    # adaptive solve. Default None: flat scalar rtol/atol.
    per_k_rtol = per_k_atol = None
    if per_k_tol is not None:
        if solver not in ('rodas5p', 'kvaerno5') or parallel_mode not in (None, 'vmap', 'map'):
            raise ValueError(
                f"per_k_tol applies to solver='rodas5p' or 'kvaerno5' with parallel_mode='vmap' or 'map' "
                f"(got solver={solver!r}, parallel_mode={parallel_mode!r}).")
        _missing = {'k_split', 'rtol_lo', 'atol_lo', 'rtol_hi', 'atol_hi'} - set(per_k_tol)
        if _missing:
            raise ValueError(f"per_k_tol missing keys: {sorted(_missing)}")
        from gravitax.assembly import _make_per_k_tols   # lazy: avoid import-order cycle
        per_k_rtol, per_k_atol = _make_per_k_tols(k_solve_jax, per_k_tol)

    bg_grhornomass = jnp.float64(bg['grhornomass'])
    bg_grhob = jnp.float64(bg['grhob'])
    bg_grhoc = jnp.float64(bg['grhoc'])
    grho_rad = jnp.float64(pert_grid['grho_rad'])

    # Solver dispatch: forward solver_name to the transfer solver.
    lmax_label = f", lmax_pk={lmax_pk}" if lmax_pk is not None else ""
    solver_labels = {
        'kvaerno5': 'Kvaerno5',
        'rodas5p': 'Rodas5P',
        'ap_imex': 'AP-IMEX',
    }
    solver_label = solver_labels.get(solver, solver)
    _vprint(f"Evolving {len(k_solve)} k-modes for P(k) ({solver_label}, k_max={kmax:.1f} Mpc^-1{lmax_label})...")
    t0 = _time.time()

    # Detect an outer JAX trace (vmap / jit / derivative transforms). Concrete callers use the jitted inner
    # function; traced callers use _compute_pk_inner directly.
    _is_tracing = (
        any(isinstance(v, jax.core.Tracer) for v in bg.values())
        or any(isinstance(v, jax.core.Tracer) for v in params.values())
        or isinstance(k_arr_jax, jax.core.Tracer)
        or isinstance(bg_pack, jax.core.Tracer)
        or isinstance(tau_out, jax.core.Tracer)
    )
    # fp32-LU (batched Rodas5 path only) uses the flag-setting wrapper: jitted and cached
    # separately for concrete calls, un-jitted for the traced path.
    if _is_tracing:
        _inner_fn = _compute_pk_inner_fp32lu if lu_precision == 'fp32' else _compute_pk_inner
    elif lu_precision == 'fp32':
        _inner_fn = _compute_pk_inner_jit_fp32lu
    else:
        _inner_fn = _compute_pk_inner_jit

    # Dynamical dark energy: static dispatch on concrete w0/wa; traced w0/wa select the
    # dynamical branch.
    _w0_val = params.get('w0', -1.0)
    _wa_val = params.get('wa', 0.0)
    _w_concrete = not (isinstance(_w0_val, jax.core.Tracer)
                       or isinstance(_wa_val, jax.core.Tracer))
    de_dynamical = (not _w_concrete) or (float(_w0_val) != -1.0 or float(_wa_val) != 0.0)
    # de_model: 'fluid' (non-crossing).
    de_model = (dark_energy_model if dark_energy_model is not None
                else params.get('dark_energy_model', 'fluid'))
    if de_model == 'ppf':
        raise NotImplementedError("This configuration is not available in this release.")
    if de_model != 'fluid':
        raise ValueError(f"dark_energy_model={de_model!r}; expected 'fluid'.")
    if de_dynamical and _w_concrete and de_model == 'fluid':
        _opw_late = 1.0 + float(_w0_val)
        _opw_early = 1.0 + float(_w0_val) + float(_wa_val)
        if min(abs(_opw_late), abs(_opw_early)) < 1e-3 or _opw_late * _opw_early < 0.0:
            raise NotImplementedError("This configuration is not available in this release.")
    # Modified-gravity parameter check; absent key: nothing happens here.
    from gravitax import modified_gravity as _mg
    _mg.check_supported(params, bg, solver=solver, de_dynamical=de_dynamical, where='compute_pk')

    def _run_inner(k_sub_jax, n_steps, pkr=None, pka=None):
        return _inner_fn(
            k_sub_jax, tau_out, bg_pack, sp_a, sp_opacity, sp_cs2,
            bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            per_k_rtol=pkr, per_k_atol=pka,
            logrhonu_spline=logrhonu_spline,
            has_massive_nu_pert=has_massive_nu_pert,
            lmax_pk=lmax_pk,
            solver_name=solver,
            rtol=rtol, atol=atol, max_steps=max_steps,
            rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
            tca_apply_slip=tca_apply_slip,
            tca_sigmoid_coef=tca_sigmoid_coef,
            drop_polarization=drop_polarization,
            n_ap_steps=n_steps, de_dynamical=de_dynamical, de_model=de_model,
            parallel_mode=parallel_mode, chunk_size=chunk_size, err_norm=err_norm, return_status=True)

    # AP-IMEX is fixed-step and CFL-bound (k*Dtau < ~0.08 at lmax_pk=25). 'cfl' sizes the
    # step count of each k bucket from its largest k. The default for ap_imex is 'cfl';
    # an explicit int sets one global step count.
    _nsteps = n_ap_steps
    if solver == 'ap_imex' and _nsteps is None:
        _nsteps = 'cfl'
    if _nsteps == 'cfl':
        if solver != 'ap_imex':
            raise ValueError("n_ap_steps='cfl' (auto k-bucketing) requires solver='ap_imex'")
        buckets = _cfl_buckets(k_arr)
        if not buckets:
            raise ValueError(f"empty k grid (nk={len(k_arr)}); cannot bucket")
        _vprint(f"  AP-IMEX CFL bucketing: {len(buckets)} bucket(s), "
              f"n_ap_steps {buckets[0][2]}..{buckets[-1][2]}")
        _dc_parts, _db_parts, _dn_parts, _st_parts = [], [], [], []
        for lo, hi, n_b in buckets:
            dc, db, dn, st = _run_inner(jnp.asarray(k_arr[lo:hi]), n_b)
            _dc_parts.append(dc)
            _db_parts.append(db)
            _dn_parts.append(dn)
            _st_parts.append(st)
        # buckets are contiguous ascending index ranges => concat reproduces k-order
        delta_c_all = jnp.concatenate(_dc_parts, axis=0)
        delta_b_all = jnp.concatenate(_db_parts, axis=0)
        delta_nu_all = jnp.concatenate(_dn_parts, axis=0)
        _ode_status = jnp.concatenate(_st_parts, axis=0)
    else:
        delta_c_all, delta_b_all, delta_nu_all, _ode_status = _run_inner(
            k_solve_jax, _nsteps, per_k_rtol, per_k_atol)
    if not _is_tracing:
        delta_c_all.block_until_ready()
    t1 = _time.time()
    _vprint(f"  Done in {t1 - t0:.1f}s")
    # Status of the ODE solves, one code per k-mode (0 complete, 1 max_steps reached, 2 step size too small, 3 other
    # failure); the perturbations of a mode that did not complete are NaN. Called directly (concrete status) this
    # raises; under jax.jit, jax.vmap or a derivative transform the NaN stands and 'solver_status' says why.
    _raise_if_failed(_ode_status, k=k_solve_jax if _ode_status.shape == k_solve_jax.shape else None,
                     tracing=_is_tracing)
    _solver_status = jnp.maximum(_worst_status(_ode_status), _worst_status(thermo.get('solver_status', 0.0)))

    # cheb: interpolate the transfer from the Chebyshev solve grid onto the output grid
    # k_arr (barycentric, linear in the deltas, so differentiable; the endpoints are node
    # hits, so the k_min transfer normalisation below is unchanged). For
    # k_interp='cubic' this is skipped.
    if k_interp == 'cheb':
        from gravitax.assembly import _barycentric_interp1d   # lazy: avoid cycle
        _lnk_solve = jnp.log(k_solve_jax)
        _lnk_out = jnp.log(k_arr_jax)
        # Interpolate delta/k^2, which is smooth in ln k, instead of the raw delta, then
        # multiply k^2 back on the output grid. Linear in the ODE outputs.
        _k2s = k_solve_jax[:, None] ** 2
        _k2o = k_arr_jax[:, None] ** 2
        delta_c_all = _barycentric_interp1d(_lnk_out, _lnk_solve, delta_c_all / _k2s) * _k2o
        delta_b_all = _barycentric_interp1d(_lnk_out, _lnk_solve, delta_b_all / _k2s) * _k2o
        delta_nu_all = _barycentric_interp1d(_lnk_out, _lnk_solve, delta_nu_all / _k2s) * _k2o

    # Baryon/CDM fractions (cb normalization: denominator omega_b+omega_c, NOT
    # omega_m -- the standard convention).
    h = params['h']
    omega_b = params['omega_b_h2'] / h**2
    omega_c = params['omega_c_h2'] / h**2
    frac_cb_b = omega_b / (omega_b + omega_c)
    frac_cb_c = omega_c / (omega_b + omega_c)

    # Massive-neutrino comoving-density weight (in the same h^2-density units as
    # omega_*_h2) for the rho-weighted total-matter overdensity:
    # om_nu_h2 = grho_mnu * rhonu(a=1) / grhocrit_h2 = omega_mnu * h^2. Zero without
    # massive neutrinos. Kept in JAX (no float()).
    from gravitax.constants import c_km_s as _c_km_s
    _grhocrit_h2 = 3.0 * (100.0 / _c_km_s) ** 2
    if has_massive_nu_pert and logrhonu_spline is not None:
        _rhonu_today = jnp.exp(logrhonu_spline.evaluate(jnp.float64(0.0)))
        _nu_rho_num = bg['grho_mnu'] * _rhonu_today
        om_nu_h2 = _nu_rho_num / _grhocrit_h2
    else:
        om_nu_h2 = jnp.float64(0.0)
    # Total-matter rho-weights (h^2-densities; ratios are what matter):
    _w_c_h2 = params['omega_c_h2']
    _w_b_h2 = params['omega_b_h2']
    _wtot_m = _w_c_h2 + _w_b_h2 + om_nu_h2
    wfrac_nu = om_nu_h2 / _wtot_m
    wfrac_b = _w_b_h2 / _wtot_m
    wfrac_c = _w_c_h2 / _wtot_m

    # Primordial power spectrum
    amp_s = params['A_s']
    tilt_s = params['n_s']
    k_piv = params['k_pivot']
    n_run = params.get('n_run', 0.0)

    if _is_tracing:
        # --- Traced path: jnp-native. ---
        # delta_c_all, delta_b_all have shape (nk, nz_sorted).
        # sort_idx is concrete numpy; inv_sort permutes the sorted axis back to user-z order.
        inv_sort_np = np.argsort(sort_idx)
        inv_sort_j = jnp.asarray(inv_sort_np)
        delta_c_o = delta_c_all[:, inv_sort_j]       # (nk, nz), user-z order
        delta_b_o = delta_b_all[:, inv_sort_j]
        delta_nu_o = delta_nu_all[:, inv_sort_j]
        # cb overdensity:
        _cb_c_o = frac_cb_c * delta_c_o
        _cb_b_o = frac_cb_b * delta_b_o
        delta_m_o = _cb_c_o + _cb_b_o
        # nu-inclusive total-matter overdensity (P_m):
        _mt_c_o = wfrac_c * delta_c_o
        _mt_b_o = wfrac_b * delta_b_o
        _mt_nu_o = wfrac_nu * delta_nu_o
        delta_mtot_o = _mt_c_o + _mt_b_o + _mt_nu_o

        k_jax = k_arr_jax
        k2 = k_jax ** 2                              # (nk,)
        norm_c = delta_c_o[0, :] / k2[0]             # (nz,)
        norm_b = delta_b_o[0, :] / k2[0]
        norm_m = delta_m_o[0, :] / k2[0]
        T_cdm_j = (delta_c_o / k2[:, None]) / norm_c
        T_b_j = (delta_b_o / k2[:, None]) / norm_b
        T_total_j = (delta_m_o / k2[:, None]) / norm_m

        P_primordial = (2.0 * jnp.pi**2 / k_jax**3
                        * primordial_pk(amp_s, tilt_s, k_piv, n_run, k_jax))    # (nk,)
        P_k_j = P_primordial[:, None] * delta_m_o ** 2              # (nk, nz)
        P_cb_j = P_k_j                                              # cb
        P_m_j = P_primordial[:, None] * delta_mtot_o ** 2          # nu-inclusive

        P_k_arr = P_k_j.T                 # (nz, nk)
        P_cb_arr = P_cb_j.T
        P_m_arr = P_m_j.T
        T_cdm_arr = T_cdm_j.T
        T_b_arr = T_b_j.T
        T_total_arr = T_total_j.T

        # sigma_8 in jnp (inlined; mirrors the numpy sigma8() helper).
        def _sigma8_jax(P_row):
            R = 8.0 / h
            x = k_jax * R
            W = jnp.where(
                x < 1e-3,
                1.0 - x**2 / 10.0,
                3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x**3,
            )
            integrand = k_jax ** 2 * P_row * W ** 2 / (2.0 * jnp.pi ** 2)
            return jnp.sqrt(jnp.trapezoid(integrand, k_jax))

        sigma8_arr = jax.vmap(_sigma8_jax)(P_k_arr)
        sigma8_cb_arr = jax.vmap(_sigma8_jax)(P_cb_arr)

        out = {
            'k': k_arr,
            'z': z_arr,
            'P_k': P_k_arr,
            'P_cb': P_cb_arr,
            'P_m': P_m_arr,
            'T_cdm': T_cdm_arr,
            'T_b': T_b_arr,
            'T_total': T_total_arr,
            'sigma_8': sigma8_arr,
            'sigma_8_cb': sigma8_cb_arr,
            'solver_status': _solver_status,
        }
        _variant = _nonlinear_variant(nonlinear, params)
        if _variant is not None:
            out['P_nl'] = _nonlinear_arr(_variant, k_jax, P_m_arr, z_arr, params, P_cb_arr)
        return out

    # --- Concrete path: numpy post-processing. ---
    delta_c_np = np.asarray(delta_c_all)
    delta_b_np = np.asarray(delta_b_all)
    delta_nu_np = np.asarray(delta_nu_all)
    # cb overdensity:
    _cb_c_np = frac_cb_c * delta_c_np
    _cb_b_np = frac_cb_b * delta_b_np
    delta_m_all = _cb_c_np + _cb_b_np
    # nu-inclusive total-matter overdensity (P_m):
    _mt_c_np = wfrac_c * delta_c_np
    _mt_b_np = wfrac_b * delta_b_np
    _mt_nu_np = wfrac_nu * delta_nu_np
    delta_mtot_all = _mt_c_np + _mt_b_np + _mt_nu_np

    P_k_arr = np.zeros((len(z_arr), nk))
    P_cb_arr = np.zeros((len(z_arr), nk))
    P_m_arr = np.zeros((len(z_arr), nk))
    T_cdm_arr = np.zeros((len(z_arr), nk))
    T_b_arr = np.zeros((len(z_arr), nk))
    T_total_arr = np.zeros((len(z_arr), nk))
    sigma8_arr = np.zeros(len(z_arr))
    sigma8_cb_arr = np.zeros(len(z_arr))

    for iz in range(len(z_arr)):
        # Map back from sorted order to original z order
        sorted_pos = sort_idx[iz]

        delta_c = delta_c_np[:, sorted_pos]
        delta_b = delta_b_np[:, sorted_pos]
        delta_m = delta_m_all[:, sorted_pos]
        delta_mtot = delta_mtot_all[:, sorted_pos]

        # Transfer functions: T(k) = delta(k)/(k^2) normalized to 1 at k_min.
        # Adiabatic ICs set delta ~ k^2 at early times, so delta/(k^2) -> const
        # as k -> 0. The code evolves per unit primordial curvature perturbation.
        norm_c = delta_c[0] / k_arr[0]**2
        norm_b = delta_b[0] / k_arr[0]**2
        norm_m = delta_m[0] / k_arr[0]**2

        T_cdm = (delta_c / k_arr**2) / norm_c
        T_b = (delta_b / k_arr**2) / norm_b
        T_total = (delta_m / k_arr**2) / norm_m

        T_cdm_arr[iz] = T_cdm
        T_b_arr[iz] = T_b
        T_total_arr[iz] = T_total

        # P(k) = (2*pi^2/k^3) * amp_s * (k/k_piv)^(tilt_s-1) * delta_code(k)^2
        # delta_code(k) is the raw matter perturbation from the ODE per unit
        # primordial curvature perturbation -- no extra normalization needed.
        P_primordial = 2.0 * np.pi**2 / k_arr**3 * amp_s * (k_arr / k_piv)**((tilt_s - 1) + 0.5*n_run*np.log(k_arr / k_piv))
        P_k_arr[iz] = P_primordial * delta_m**2
        P_cb_arr[iz] = P_k_arr[iz]                       # cb
        P_m_arr[iz] = P_primordial * delta_mtot**2       # nu-inclusive

        # sigma_8 (P_k is the cb spectrum)
        sigma8_arr[iz] = sigma8(k_arr, P_k_arr[iz], h)
        sigma8_cb_arr[iz] = sigma8(k_arr, P_cb_arr[iz], h)

    _vprint(f"  sigma_8 = {sigma8_arr[0]:.4f}")

    out = {
        'k': k_arr,
        'z': z_arr,
        'P_k': P_k_arr,
        'P_cb': P_cb_arr,
        'P_m': P_m_arr,
        'T_cdm': T_cdm_arr,
        'T_b': T_b_arr,
        'T_total': T_total_arr,
        'sigma_8': sigma8_arr,
        'sigma_8_cb': sigma8_cb_arr,
        'solver_status': np.asarray(_solver_status, dtype=np.float64),
    }
    _variant = _nonlinear_variant(nonlinear, params)
    if _variant is not None:
        import numpy as _np
        out['P_nl'] = _np.asarray(_nonlinear_arr(_variant, k_arr, P_m_arr, z_arr, params, P_cb_arr))
    return out


# --------------------------------------------------------------------------- #
# Batched-over-cosmologies P(k)
#
# `compute_pk_batched` solves a batch of B cosmologies in one launch: `jax.vmap` over the
# cosmology axis of `compute_pk`. Under vmap the leaves of `bg` are tracers, so
# `compute_pk` takes its traced branch (un-jitted `_compute_pk_inner` plus the jnp
# post-processing).
#
# Held fixed across the batch (not vmapped):
#   * the k grid: `_pk_k_grid(kmax, nk)` depends only on two static numbers.
#   * the z grid: caller-supplied and shared.
#   * every cosmology parameter that does not differ across the batch (mnu, N_eff,
#     T_cmb, k_pivot, omk, dark_energy_model, ...), kept as concrete Python values.
#     `compute_pk` uses `params['mnu'] > 0` to select the ODE state size,
#     `float(params['omk'])` for the flatness check and concrete w0/wa for the
#     dark-energy branch.
#
# Background and thermodynamics are computed inside the batch, once per cosmology.
# --------------------------------------------------------------------------- #

# Parameters that cannot vary across a batch, because each is consumed as a concrete
# Python value that changes the shape of the problem or selects a Python-level branch:
#   mnu             -> massive-neutrino state size and q-grid
#   num_massive_nu  -> massive-neutrino q-integration structure
#   omk             -> flatness check
#   ell_max         -> static metadata, not read by compute_pk
_PK_BATCH_STATIC_ONLY_KEYS = ('mnu', 'num_massive_nu', 'omk', 'ell_max')


def _is_stackable_number(v):
    """True for a plain real number that can become one entry of a vmap axis.

    `bool` is excluded deliberately: it is a subclass of `int` in Python, and
    `params['nonlinear']` is a bool that selects a code path, not a value.
    """
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def split_batch_params(params_list, batch_keys=None):
    """Split a list of cosmology dicts into (stacked-varying, shared-concrete).

    Returns ``(varying, shared)`` where ``varying`` maps key -> (B,) jnp array
    (the vmap axis) and ``shared`` maps key -> the single concrete value common to
    the whole batch.

    A key is stacked when it is a plain number AND its value differs somewhere in
    the batch; everything else is shared. Pass ``batch_keys`` to force a specific
    set (e.g. to keep a parameter on the axis even when the sampled batch happens
    to be degenerate in it).

    Raises ValueError when:
      * a key differs across the batch but is not stackable (a string, a bool, None);
      * a key differs but sits in ``_PK_BATCH_STATIC_ONLY_KEYS``;
      * a key excluded via ``batch_keys`` differs across the batch.
    """
    if not params_list:
        raise ValueError("compute_pk_batched needs at least one cosmology")
    keys0 = set(params_list[0])
    for i, p in enumerate(params_list[1:], 1):
        if set(p) != keys0:
            missing = sorted(keys0 - set(p))
            extra = sorted(set(p) - keys0)
            raise ValueError(
                f"cosmology {i} has a different key set from cosmology 0 "
                f"(missing={missing}, extra={extra}); every member of a batch must "
                f"carry the same parameter dict shape")
    varying, shared = {}, {}
    for k in sorted(keys0):
        vals = [p[k] for p in params_list]
        stackable = all(_is_stackable_number(v) for v in vals)
        identical = all(v == vals[0] for v in vals)
        if batch_keys is None:
            want_axis = stackable and not identical
        else:
            want_axis = k in batch_keys
        if want_axis:
            if not stackable:
                raise ValueError(
                    f"parameter {k!r} differs across the batch but is not a plain "
                    f"number ({[type(v).__name__ for v in vals[:3]]}...); it cannot "
                    f"be a vmap axis. Hold it fixed across the batch instead.")
            if k in _PK_BATCH_STATIC_ONLY_KEYS:
                raise ValueError(
                    f"parameter {k!r} cannot vary across a batched P(k) call: it is "
                    f"consumed as a concrete Python value that changes the problem "
                    f"shape or selects a branch (see _PK_BATCH_STATIC_ONLY_KEYS). "
                    f"Run one batch per distinct value of {k!r}.")
            varying[k] = jnp.asarray([float(v) for v in vals], dtype=jnp.float64)
        else:
            if not identical:
                raise ValueError(
                    f"parameter {k!r} differs across the batch but was excluded from "
                    f"the vmap axis (batch_keys={sorted(batch_keys) if batch_keys else None}). "
                    f"A parameter excluded from the axis must have the same value in every cosmology.")
            shared[k] = vals[0]
    if not varying:
        raise ValueError(
            "no parameter varies across this batch, so it is a batch of B identical "
            "cosmologies. Pass distinct cosmologies, or "
            "name the axis explicitly via batch_keys= if a degenerate batch is "
            "genuinely what you want.")
    return varying, shared


def compute_pk_batched(params_list, z_arr=None, kmax=10.0, nk=500, k_arr=None, *,
                       jit=True, batch_keys=None, thermo_kwargs=None,
                       **compute_pk_kwargs):
    """P(k, z) for a batch of cosmologies in one launch: vmap over the cosmology axis.

    Parameters
    ----------
    params_list : sequence of dict
        One cosmology parameter dict per batch member (the same dicts
        `compute_pk` takes). Background and thermodynamics are computed per
        cosmology inside the batch.
    z_arr, kmax, nk, k_arr :
        As `compute_pk`. Shared across the batch; the k grid does not depend on
        the cosmology, so it is built once, outside the vmap.
    jit : bool, default True
        Wrap as `jax.jit(jax.vmap(...))`: one compiled program for the whole
        batch. Pass False to trace eagerly.
    batch_keys : iterable of str, optional
        The parameters that form the vmap axis. Default None: every plain-number
        parameter that differs across the batch; see `split_batch_params`.
    thermo_kwargs : dict, optional
        Forwarded to `compute_thermodynamics`, e.g.
        ``thermo_kwargs={'recomb_split': PK_PERFORMANCE_RECOMB_SPLIT}``.
    **compute_pk_kwargs :
        Forwarded to `compute_pk` (solver, rtol/atol, precision,
        parallel_mode, lmax_pk, ...).

    Returns
    -------
    dict with the same keys `compute_pk` returns, with a leading batch axis on
    every per-cosmology array: 'P_k'/'P_cb'/'P_m' (B, nz, nk),
    'T_cdm'/'T_b'/'T_total' (B, nz, nk), 'sigma_8'/'sigma_8_cb' (B, nz), 'solver_status' (B,)
    (0.0 complete, 1.0 max_steps reached, 2.0 step size too small, 3.0 other solver failure, per cosmology), plus the
    shared 'k' (nk,) and 'z' (nz,) as numpy arrays (not batched). This function never raises on a failed solve: the
    arrays of a cosmology with a status other than 0.0 are NaN.

    Notes
    -----
    * The batched result agrees with `compute_pk` to within the solver tolerance.
      Traced calls (vmap, jit, derivatives) take `_compute_pk_inner` plus the
      jnp post-processing, while a concrete call takes `_compute_pk_inner_jit` plus the
      numpy post-processing.
    """
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics

    params_list = list(params_list)
    varying, shared = split_batch_params(params_list, batch_keys=batch_keys)

    # --- shared, cosmology-independent structure ---------------------------
    # The shared k and z grids are built here, outside the vmap; `compute_pk` derives
    # the same k grid inside the batch. `k_arr=` overrides the log grid and is validated
    # once here.
    k_shared = _pk_k_grid(kmax, nk) if k_arr is None else validate_explicit_k(k_arr)
    z_shared = (np.array([0.0]) if z_arr is None
                else np.atleast_1d(np.asarray(z_arr, dtype=np.float64)))

    _thermo_kwargs = dict(thermo_kwargs or {})

    def _one(theta):
        p = dict(shared)
        p.update(theta)
        bg_p = compute_background(p)
        thermo_p = compute_thermodynamics(bg_p, p, **_thermo_kwargs)
        out = compute_pk(bg_p, thermo_p, p, z_arr=z_shared, kmax=kmax, nk=nk,
                         k_arr=(None if k_arr is None else k_shared),
                         **compute_pk_kwargs)
        # 'k' and 'z' are shared numpy arrays, not batched; they are removed from the
        # vmapped return.
        return {key: val for key, val in out.items() if key not in ('k', 'z')}

    fn = jax.vmap(_one)
    if jit:
        fn = jax.jit(fn)
    batched = fn(varying)

    out = dict(batched)
    out['k'] = k_shared
    out['z'] = z_shared
    return out


def _selfcheck_batched(nk=8, kmax=0.3, lmax_pk=11, verbose=True):
    """Check that the batched result equals the sequential result to solver tolerance
    (3 cosmologies).

    """
    from gravitax.params import CosmologicalParams
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics

    base = CosmologicalParams().to_dict()
    scales = [(1.00, 1.00, 1.000, 1.00), (1.03, 0.97, 1.010, 1.02),
              (0.96, 1.04, 0.992, 0.98)]
    cosmos = []
    for sb, sc, sh, sa in scales:
        c = dict(base)
        c.update({'omega_b_h2': base['omega_b_h2'] * sb,
                  'omega_c_h2': base['omega_c_h2'] * sc,
                  'h': base['h'] * sh,
                  'A_s': base['A_s'] * sa})
        cosmos.append(c)

    seq = []
    for c in cosmos:
        bg = compute_background(c)
        th = compute_thermodynamics(bg, c)
        seq.append(compute_pk(bg, th, c, kmax=kmax, nk=nk, lmax_pk=lmax_pk))

    bat = compute_pk_batched(cosmos, kmax=kmax, nk=nk, lmax_pk=lmax_pk)

    # The shared grid must be the grid the solve used.
    if not (np.array_equal(bat['k'], seq[0]['k'])):
        raise AssertionError('shared k grid differs from the compute_pk k grid')
    if not (np.array_equal(bat['z'], seq[0]['z'])):
        raise AssertionError('shared z grid differs from the compute_pk z grid')
    if not (np.asarray(bat['P_k']).shape == (len(cosmos),) + np.asarray(seq[0]['P_k']).shape):
        raise AssertionError

    # Tolerance on the relative difference of P(k).
    tol = 1e-3
    worst = 0.0
    for i in range(len(cosmos)):
        a = np.asarray(bat['P_k'][i])
        b = np.asarray(seq[i]['P_k'])
        rel = float(np.max(np.abs(a - b) / np.abs(b)))
        worst = max(worst, rel)
        s_b = float(np.asarray(bat['sigma_8'][i])[0])
        s_s = float(np.asarray(seq[i]['sigma_8'])[0])
        if verbose:
            print(f'  cosmology {i}: max |dP/P| batched-vs-sequential = {rel:.3e}   '
                  f'sigma_8 {s_b:.6f} vs {s_s:.6f}')
        if not (rel < tol):
            raise AssertionError(f'cosmology {i}: batched vs sequential {rel:.3e} >= {tol}')
        if not (abs(s_b - s_s) / s_s < tol):
            raise AssertionError
        if not (np.all(np.isfinite(a))):
            raise AssertionError(f'cosmology {i}: batched P(k) check failed')

    # Row alignment: batch row i must match cosmology i and not cosmology j.
    cross = float(np.max(np.abs(np.asarray(bat['P_k'][0]) - np.asarray(seq[1]['P_k']))
                         / np.abs(np.asarray(seq[1]['P_k']))))
    if not (cross > 100 * worst):
        raise AssertionError(f'batch rows are not distinguishable: row0-vs-cosmo1 {cross:.3e} is not '
        f'clearly larger than row0-vs-cosmo0 {worst:.3e}')
    if verbose:
        print(f'  row-alignment cross-check: row0 vs cosmology 1 = {cross:.3e} '
              f'(>> {worst:.3e}) -- rows are distinct and correctly ordered')
        print(f'OK: batched P(k) agrees with the sequential path for '
              f'{len(cosmos)} distinct cosmologies (worst {worst:.3e} < {tol})')
    return worst


def sigma8(k, P_k, h):
    """Compute sigma_8 from P(k).

    sigma_8^2 = 1/(2*pi^2) int dk k^2 P(k) |W(kR)|^2
    where W is the top-hat window function and R = 8 Mpc/h.

    Parameters
    ----------
    k : array
        Wavenumbers in Mpc^-1.
    P_k : array
        Power spectrum in Mpc^3.
    h : float
        Dimensionless Hubble parameter.

    Returns
    -------
    float
        sigma_8 value.
    """
    R = 8.0 / h  # Mpc
    x = k * R
    # Top-hat window: W(x) = 3*(sin(x) - x*cos(x))/x^3
    # Taylor expansion near zero to avoid numerical issues
    W = np.where(x < 1e-3,
                 1.0 - x**2 / 10.0,
                 3.0 * (np.sin(x) - x * np.cos(x)) / x**3)
    integrand = k**2 * P_k * W**2 / (2.0 * np.pi**2)
    return float(np.sqrt(np.trapezoid(integrand, k)))


# --------------------------------------------------------------------------- #
# Nonlinear P(k). `nonlinear=` names a halo model applied to the linear spectra after the solve:
# False or None (default): off, no 'P_nl' key; 'hmcode2020': HMcode-2020 without baryonic feedback, with the
# cold (CDM + baryon) spectrum as the halo-model input; 'hmcode2016': HMcode-2016; 'halofit' (alias 'takahashi'): HALOFIT
# (gravitax.halofit.halofit_table) on the total matter spectrum. The nonlinear model is a post-process.
# --------------------------------------------------------------------------- #
_NL_ALIAS = {False: None, None: None}
_NL_MODELS = ('hmcode2020', 'hmcode2016', 'halofit')
_NL_NAMES = {'takahashi': 'halofit'}


def _nonlinear_variant(nonlinear, params, k_arr=None, kmax=None):
    """The halo model selected by compute_pk's `nonlinear=` (None when off); raises before any solve."""
    variant = _NL_ALIAS.get(nonlinear, nonlinear) if not isinstance(nonlinear, str) else _NL_NAMES.get(nonlinear, nonlinear)
    if variant is None:
        return None
    if variant not in _NL_MODELS:
        raise ValueError(f"compute_pk: nonlinear={nonlinear!r} is not available; use False, 'hmcode2020', "
                         f"'hmcode2016' or 'halofit'")
    if variant == 'hmcode2016' and not isinstance(params.get('mnu', 0.0), jax.core.Tracer) \
            and float(params.get('mnu', 0.0)) > 0.0:
        raise ValueError("This configuration is not available in this release.")
    h = params.get('h')
    if variant == 'hmcode2020' and h is not None and not isinstance(h, jax.core.Tracer):
        k_lo, k_hi = (1e-4, kmax) if k_arr is None else (float(np.min(k_arr)), float(np.max(k_arr)))
        if k_hi is not None and (k_lo / float(h) > 1e-3 or float(k_hi) / float(h) < 1e2):
            raise ValueError(f"compute_pk: nonlinear='hmcode2020' needs the linear spectrum on k/h from 1e-3 to "
                             f"100 h/Mpc; pass kmax >= {100.0 * float(h):.1f} (1/Mpc)")
    return variant


def _nonlinear_arr(variant, k, P_m_arr, z_arr, params, P_cb_arr=None):
    """Nonlinear P(k, z) of the selected halo model, (nz, nk) [Mpc^3], from the linear tables of compute_pk."""
    kj = jnp.asarray(k)
    zj = jnp.asarray(z_arr, dtype=jnp.float64)
    if variant == 'hmcode2020':
        from gravitax.hmcode2020 import hmcode2020_table
        cold = None if P_cb_arr is None else jnp.asarray(P_cb_arr)
        return hmcode2020_table(kj, zj, jnp.asarray(P_m_arr), params, P_cb=cold)
    if variant == 'halofit':
        from gravitax.halofit import halofit_table
        return halofit_table(kj, zj, jnp.asarray(P_m_arr), params)
    from gravitax.hmcode2016 import hmcode2016_table
    return hmcode2016_table(kj, zj, jnp.asarray(P_m_arr), params)


if __name__ == '__main__':
    _selfcheck_batched()
