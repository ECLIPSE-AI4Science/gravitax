"""Thermal history: recombination, reionization and the photon visibility function.

Recombination follows the RECFAST equations for the hydrogen and helium ionisation fractions and the matter
temperature. At early times each species sits in Saha balance; the rate equations take over once it falls out of
equilibrium. Reionization is a tanh step in the electron fraction, plus a second tanh step for helium. From the
resulting x_e(z) the module tabulates the opacity, the optical depth, the visibility function and the baryon sound
speed against conformal time.

Lengths and conformal time are measured in Mpc with c = 1, which gives H units of Mpc^-1. Temperatures are in K.
"""

import functools

import numpy as np
import jax
import jax.numpy as jnp
import diffrax
from gravitax.solver_status import diffeqsolve as _diffeqsolve
import equinox as eqx

from gravitax.constants import (
    c_km_s, c_SI, k_B, h_P, m_e, m_H, m_He4, not4,
    sigma_T, G, Mpc_in_m, sigma_SB,
    L_H_ion, L_H_alpha, L_He1_ion, L_He2_ion, L_He_2s, L_He_2p,
    Lambda_2s1s, Lambda_He, A2P_s, A2P_t,
    L_He_2Pt, L_He_2St, L_He2St_ion,
    sigma_He_2Ps, sigma_He_2Pt,
    RECFAST_fudge, AGauss1, AGauss2, zGauss1, zGauss2, wGauss1, wGauss2,
    CR, CB1, CB1_He1, CB1_He2, CDB, CDB_He, CK, CK_He, CL, CL_He,
    Bfact, CL_PSt, CB1_He2St, CL_He_2St, a_rad, CT, barssc0,
)
from gravitax.background import (tabulate_background, grhoa2, dtauda, hubble, conformal_time, sound_horizon,
                                  nu_background, conformal_time_cumulative)

# The root find itself (opt-in): 'bisect' (60 sequential steps, the default) or 'grid_newton' (vectorised bracket on
# _REION_ROOT_K points + _REION_ROOT_NEWTON Newton steps); the IFT Newton correction after it is unchanged.
_REION_ROOT = 'bisect'
_REION_ROOT_K = 64
_REION_ROOT_NEWTON = 4
# Loop-free reionization step (opt-in; used with _REION_ROOT = 'grid_newton').
# Every search of the reionization block without a while loop, each giving the SAME index as jnp.searchsorted, so the same
# values: the fixed window's interpolation by indices computed once in numpy (nodes and coarse grid are constants), the x_e
# lookup at the window start by a bucket table of the canonical 41261-point grid (compare_all on any other grid), and the
# ln rho_nu spline lookup in the optical-depth quadrature by its uniform ln a knots (spline 'near_uniform', scoped to the
# quadrature). Default False.
_REION_LOOPFREE = False
# Searches of the traced grid constants (opt-in; 'scan_unrolled'): the jnp.interp calls of
# the FWHM / kappa_dot / tau_reion block below take this searchsorted method ('scan' = jnp.interp itself; any other method
# gives the same index, so the same values, without a while loop when unrolled).
_INTERP_SEARCH = 'scan'


def _interp_search(x, xp, fp, method):
    """Piecewise-linear interpolation with the jnp.interp end-value convention (no period), where the bracketing index
    comes from searchsorted with a chosen method. The arithmetic after the index is that of jnp.interp, so the values
    are the same."""
    bracket = jnp.searchsorted(xp, x, side='right', method=method)
    return _interp_at(bracket, x, xp, fp)


def _interp_sw(x, xp, fp):
    """jnp.interp, or the same interpolation with the searchsorted method _INTERP_SEARCH (same index, same operations)."""
    return jnp.interp(x, xp, fp) if _INTERP_SEARCH == 'scan' else _interp_search(x, xp, fp, _INTERP_SEARCH)


def _bucket_table(xp):
    """Bucket table of a STATIC ascending grid for _bucket_searchsorted_right: (x0, width, lo, K) with lo[b] = the number of
    knots below the bucket edge x0 + b width and K the most knots in three consecutive buckets, plus 2."""
    xp = np.asarray(xp, np.float64)
    n = xp.shape[0]
    w = (xp[-1] - xp[0]) / n
    lo = np.searchsorted(xp, xp[0] + w * np.arange(n + 1), side='left')
    ext = np.concatenate([lo, [n, n, n]])
    return float(xp[0]), float(w), lo.astype(np.int32), int(np.max(ext[3:] - ext[:-3])) + 2


def _bucket_searchsorted_right(xp, x, table):
    """jnp.searchsorted(xp, x, side='right') without a loop: xp = the grid the table was built from (its traced copy); start
    one bucket below the bucket of x (all knots before it are below x), then K comparisons. Exact for any x."""
    x0, w, lo, K = table
    n, nb = xp.shape[0], lo.shape[0] - 1
    x = jnp.asarray(x)
    b = jnp.clip(jnp.clip(jnp.floor((x - x0) / w), -2.0, nb + 2.0).astype(jnp.int32) - 1, 0, nb)
    start = jnp.asarray(lo)[b]
    j = start[..., None] + jnp.arange(K, dtype=jnp.int32)
    return start + jnp.sum((j < n) & (xp[jnp.minimum(j, n - 1)] <= x[..., None]), axis=-1, dtype=jnp.int32)


def _interp_at(i, x, xp, fp):
    """jax's _interp after its searchsorted (i = searchsorted(xp, x, side='right'), any method): the same operations."""
    i = jnp.clip(i, 1, xp.shape[0] - 1)
    df = fp[i] - fp[i - 1]
    dx = xp[i] - xp[i - 1]
    delta = x - xp[i - 1]
    dx0 = jnp.abs(dx) <= np.spacing(np.finfo(xp.dtype).eps)
    f = jnp.where(dx0, fp[i - 1], fp[i - 1] + (delta / jnp.where(dx0, 1, dx)) * df)
    f = jnp.where(x < xp[0], fp[0], f)
    return jnp.where(x > xp[-1], fp[-1], f)


# Splines on the same knots from one tridiagonal solve (opt-in): compute_thermodynamics builds opacity,
# exp(-tau), visibility and c_s^2 on tau_arr together (CubicSpline.shared_knots) and adds 'cs2_b_interp'. Same system
# and arithmetic per column; False = one solve per spline.
_SHARED_KNOT_SPLINES = False
from gravitax.spline import CubicSpline
from gravitax import spline as _spline_mod
from gravitax.solver_status import _solve_lane, _worst_status, _raise_if_failed
from gravitax.utils import gauss_legendre_quad, GL_NODES_128_NP, GL_WEIGHTS_128_NP


# --- Helium-rate correction that goes with the refitted RECFAST constants (opt-in `recombination='recfast_he_fit'`) ---
from gravitax.constants import (
    AGAUSS1_HEFIT, AGAUSS2_HEFIT, ZGAUSS1_HEFIT, ZGAUSS2_HEFIT,
    WGAUSS1_HEFIT, WGAUSS2_HEFIT, RECFAST_FUDGE_HE_HEFIT,
    HE_RATE_A0_HEFIT, HE_RATE_A1_HEFIT, HE_RATE_A2_HEFIT,
    HE_RATE_D2_HEFIT, HE_RATE_D4_HEFIT, HE_RATE_Z0_HEFIT,
    HE_RATE_WIDTH_HEFIT, HE_RATE_ZMIN_HEFIT, HE_RATE_ZMAX_HEFIT,
)


def _he_fit_correction(z_scale):
    """Factor applied to the summed helium ionisation rate dx_He/dz when the refitted RECFAST constants are selected
    (opt-in: recombination='recfast_he_fit'; the fit and its coefficients are tabulated in Lewis et al. 2026,
    JCAP 10, 013, Sec. 5).

    With u = (z_scale - z0) / w the factor is the rational function 1 + P(u) / Q(u), where P(u) = a0 + a1 u +
    a2 u^2 is a quadratic and Q(u) = 1 + d2 u^2 + d4 u^4 has only even powers.
    The rational function applies strictly inside the tabulated window z_min < z_scale < z_max (z_scale as defined
    in `recfast_rhs_point`); the factor is exactly 1 outside it.

    The denominator is at least 1 for real u (d2, d4 > 0), so both branches of the final select are finite.
    """
    offset = z_scale - HE_RATE_Z0_HEFIT
    u = offset / HE_RATE_WIDTH_HEFIT
    u2 = u * u
    numerator = HE_RATE_A0_HEFIT + u * (HE_RATE_A1_HEFIT + HE_RATE_A2_HEFIT * u)
    denominator = 1.0 + u2 * (HE_RATE_D2_HEFIT + HE_RATE_D4_HEFIT * u2)
    inside = (z_scale > HE_RATE_ZMIN_HEFIT) & (z_scale < HE_RATE_ZMAX_HEFIT)
    return jnp.where(inside, 1.0 + numerator / denominator, 1.0)

# --- Recombination controller preset ---
#
# `controller_preset` is an opt-in retune of the adaptive step-size controller coefficients / dt0 / tolerances; default
# None uses rtol=rec_rtol, atol=rec_atol, all other adaptive step-size controller
# args at their solver-library defaults, dt0=-1.0.
_CONTROLLER_OVERRIDE_KEYS = frozenset({
    'dt0', 'pcoeff', 'icoeff', 'dcoeff', 'rtol', 'atol', 'factormax', 'factormin',
})

# No named presets are defined: an unknown preset name raises ValueError.
_CONTROLLER_PRESETS = {}


def _resolve_controller_preset(controller_preset):
    """Resolve `controller_preset` to a dict of adaptive step-size controller/dt0 overrides, or
    None (default controller).

    Accepts:
      * None -- no override (default).
      * str -- a name in `_CONTROLLER_PRESETS`; unknown names raise ValueError.
      * dict -- explicit overrides; keys must be a subset of
        `_CONTROLLER_OVERRIDE_KEYS` ({dt0, pcoeff, icoeff, dcoeff, rtol, atol,
        factormax, factormin}); unknown keys raise ValueError.
    """
    if controller_preset is None:
        return None
    if isinstance(controller_preset, str):
        if controller_preset not in _CONTROLLER_PRESETS:
            raise ValueError(
                f"unknown controller_preset {controller_preset!r}; "
                f"known presets: {sorted(_CONTROLLER_PRESETS)}")
        return _CONTROLLER_PRESETS[controller_preset]
    if isinstance(controller_preset, dict):
        _unknown = set(controller_preset) - _CONTROLLER_OVERRIDE_KEYS
        if _unknown:
            raise ValueError(
                f"unknown controller_preset keys {sorted(_unknown)}; "
                f"allowed keys: {sorted(_CONTROLLER_OVERRIDE_KEYS)}")
        return controller_preset
    raise ValueError(
        f"controller_preset must be None, a preset name (str), or a dict of "
        f"overrides; got {type(controller_preset)!r}")


# --- Domain-split recombination solve ---
#
# `recomb_split` restarts the solve -- and the PID controller's internal
# state -- at a tunable z_split: segment 1 keeps the ORIGINAL solver/
# tolerance/controller over the genuinely stiff range [z_ode_start, z_split];
# segment 2 is warm-started from segment 1's endpoint and may use its own
# (optionally looser) controller via the SAME `_resolve_controller_preset`
# machinery, since the tail is smooth and can tolerate more error per step.
# One PID state would otherwise size steps across BOTH the stiff recombination front (roughly
# z in [800, 1400]) and the long smooth post-recombination tail down to z=0.
_RECOMB_SPLIT_KEYS = frozenset({'z_split', 'controller_preset', 'dt0_seg2'})


def _resolve_recomb_split(recomb_split):
    """Validate `recomb_split` (None | dict) for the two-segment solve.

    None (default) -> no split. A dict must have a
    'z_split' redshift (a multiple of the fixed z-grid spacing, 0.25, so it
    lands exactly on a z_arr grid point -- same precision discipline as the
    existing z_ode_start=2800 Saha->ODE switch-over); optional 'controller_preset' (None | str | dict, resolved
    via `_resolve_controller_preset`) overrides segment 2's adaptive step-size controller/tol
    (default None = segment 2 reuses segment 1's rtol/atol; the PID state restarts
    past the stiff front); optional
    'dt0_seg2' (float, default -1.0) seeds segment 2's initial step guess.
    """
    if recomb_split is None:
        return None
    if not isinstance(recomb_split, dict):
        raise ValueError(f"recomb_split must be None or a dict; got {type(recomb_split)!r}")
    _unknown = set(recomb_split) - _RECOMB_SPLIT_KEYS
    if _unknown:
        raise ValueError(
            f"unknown recomb_split keys {sorted(_unknown)}; "
            f"allowed keys: {sorted(_RECOMB_SPLIT_KEYS)}")
    if 'z_split' not in recomb_split:
        raise ValueError("recomb_split requires a 'z_split' key")
    return recomb_split


# --- Segmented-scan (fixed-step Rosenbrock) recombination solve ---
#
# `recomb_split` (above) uses an adaptive step-size controller over the
# post-front tail. `recomb_segscan`: above z_ode_start (2800) the history is analytic (rec_stitch); from
# z_ode_start down to `z_saha_end` the adaptive solve runs unchanged (the prefix; empty when
# z_saha_end == z_ode_start); from `z_saha_end` down to z_end it uses a PRE-SCHEDULED fixed
# step count via `jax.lax.scan` instead of adaptive stepping. No Saha solution is used below z_ode_start.
# The stepper is `_segscan_rodas5p_step` below: the Rodas5P step.
_RECOMB_SEGSCAN_KEYS = frozenset({'n_segments', 'z_saha_end',
                                  'he_amp', 'he_zc', 'he_w', 'lowz_amp', 'resample'})


def _resolve_recomb_segscan(recomb_segscan):
    """Validate `recomb_segscan` (None | dict) for the fixed-step segmented-scan
    recombination solve. None -> no segscan (this function's own default; compute_thermodynamics
    substitutes CL_SAFE_RECOMB_SEGSCAN_FULL below when recomb_precision='default' and none of
    recomb_segscan, recomb_split, recomb_data, controller_preset is given). A dict may set
    'n_segments' (int; default 200 when the key is omitted, 880 in
    CL_SAFE_RECOMB_SEGSCAN_FULL -- total fixed Rodas5P steps from z_saha_end to z = 0) and
    'z_saha_end' (float; default 1800.0 when the key is omitted, 2800.0 in
    CL_SAFE_RECOMB_SEGSCAN_FULL). The ODE region [z_ode_start = 2800, 0] is split at z_saha_end:
    from 2800 down to z_saha_end the ADAPTIVE solve runs (the prefix, same solver and
    tolerance as the undivided solve, started from the Saha-matched y0_rec); from z_saha_end
    down to 0 the FIXED-step scan runs. Saha enters only through the initial condition at
    z = 2800 and the analytic history above 2800 (rec_stitch); there is no Saha region
    below 2800 and no ODE-free stretch.

    FULL-scan mode: 'z_saha_end' equal to z_ode_start (2800.0) means NO adaptive prefix at all -- the fixed
    Rosenbrock scan integrates the whole ODE region [2800, 0] from the Saha-matched
    y0_rec IC (the He front is INTEGRATED, only its IC is Saha, taken where Saha is valid). Three optional
    He-front clustering keys support that mode: 'he_amp' (float; default 0.0 when the key is omitted --
    INERT: 0.0 gives the single-bump node schedule), 'he_zc' (default 2400.0), 'he_w' (default 300.0).
    CL_SAFE_RECOMB_SEGSCAN_FULL sets he_amp=3.0 with he_zc=2400 and he_w=300: that is the default
    schedule of the package."""
    if recomb_segscan is None:
        return None
    if not isinstance(recomb_segscan, dict):
        raise ValueError(f"recomb_segscan must be None or a dict; got {type(recomb_segscan)!r}")
    unknown = set(recomb_segscan) - _RECOMB_SEGSCAN_KEYS
    if unknown:
        raise ValueError(f"unknown recomb_segscan keys {sorted(unknown)}; "
                         f"allowed: {sorted(_RECOMB_SEGSCAN_KEYS)}")
    _resample = recomb_segscan.get('resample', 'linear')
    if _resample not in ('linear', 'cubic'):
        raise ValueError(f"recomb_segscan['resample'] must be 'linear' or "
                         f"'cubic'; got {_resample!r}")
    _he_amp = float(recomb_segscan.get('he_amp', 0.0))
    _he_w = float(recomb_segscan.get('he_w', 300.0))
    if _he_amp < 0.0 or _he_w <= 0.0:
        # he_w > 0 and he_amp >= 0.
        raise ValueError(f"recomb_segscan requires he_amp >= 0 and he_w > 0; "
                         f"got he_amp={_he_amp}, he_w={_he_w}")
    return {'n_segments': recomb_segscan.get('n_segments', 200),
            'z_saha_end': recomb_segscan.get('z_saha_end', 1800.0),
            'he_amp': _he_amp,
            'he_zc': float(recomb_segscan.get('he_zc', 2400.0)),
            'he_w': _he_w,
            'lowz_amp': float(recomb_segscan.get('lowz_amp', 0.0)),
            'resample': _resample}


# Full-scan segscan config (the default; recomb_precision='reference' selects the adaptive solve). 880 fixed
# Newton-free Rosenbrock steps with lowz_amp = 107 (steps uniform in ln(1+z) at low z, dz <= ~0.1 (1+z)), which
# resolves T_mat ~ (1+z)^2 at low z. Hard tight/loose T_mat switch: timeTh = 1e-3 timeH.
CL_SAFE_RECOMB_SEGSCAN_FULL = {
    'n_segments': 880, 'z_saha_end': 2800.0,
    'he_amp': 3.0, 'he_zc': 2400.0, 'he_w': 300.0,
    'lowz_amp': 107.0,
    'resample': 'cubic',
}


def _solve3(W, method):
    """Solver for W x = r, W (3, 3). 'lu': pivoted LU. 'cramer': the
    cofactor inverse, elementwise arithmetic only, so it vectorises across steps."""
    if method == 'lu':
        LU, piv = jax.scipy.linalg.lu_factor(W)
        return lambda r: jax.scipy.linalg.lu_solve((LU, piv), r)
    a, b, c = W[0, 0], W[0, 1], W[0, 2]
    d, e, f = W[1, 0], W[1, 1], W[1, 2]
    g, h, i = W[2, 0], W[2, 1], W[2, 2]
    C00, C01, C02 = e * i - f * h, f * g - d * i, d * h - e * g
    C10, C11, C12 = c * h - b * i, a * i - c * g, b * g - a * h
    C20, C21, C22 = b * f - c * e, c * d - a * f, a * e - b * d
    first_two = a * C00 + b * C01
    det = first_two + c * C02
    adj_rows = [jnp.stack([C00, C10, C20]), jnp.stack([C01, C11, C21]), jnp.stack([C02, C12, C22])]
    adj = jnp.stack(adj_rows)
    return lambda r: (adj @ r) / det


# Linear solver of W = I - dz gamma J inside the fixed-step recombination step: 'lu' (gradsolve's default: one LU
# per step) or 'cramer' (_solve3's cofactor inverse, elementwise arithmetic only).
_SEGSCAN_SOLVE = 'lu'


def _segscan_rodas5p_step(rhs_fn, z0, dz, y0, solve=None):
    """ONE fixed step of Rodas5P on the 3-variable recombination state y = (x_H, x_He, T_mat), from z0 to z0 + dz
    (dz < 0: the scan runs downward in z). The step is the Rodas5P step: Jacobian and df/dz by automatic differentiation inside the step (3x3), 8 stages sharing one
    W = I - dz gamma J, no error control (the step sizes are the pre-scheduled nodes of _segscan_nodes).
    ``solve`` ('lu' | 'cramer', default _SEGSCAN_SOLVE) picks the 3x3 solver: 'lu' is the default
    (one LU factorisation per step); 'cramer' passes _solve3's cofactor solve through the ``solve_w=`` hook (same
    method)."""
    from gradsolve.solvers.rodas5p_step import lu_solve_w, rodas5p_stages_and_error
    method = _SEGSCAN_SOLVE if solve is None else solve
    f = lambda z, y, _p: rhs_fn(z, y)  # noqa: E731
    if method == 'lu':
        return rodas5p_stages_and_error(f, z0, y0, dz, None, solve_w=lu_solve_w)[0]
    if method == 'cramer':
        return rodas5p_stages_and_error(f, z0, y0, dz, None, solve_w=lambda W: _solve3(W, 'cramer'))[0]
    raise ValueError(f"segscan solve must be 'lu' or 'cramer', got {method!r}")


# Recombination-clustered fixed-step schedule. The fixed steps are clustered around z_c (dense where the physics
# is sharp, coarse in the flat tails), which resolves the stiff hydrogen-recombination transition and spends steps
# efficiently.
# With an adaptive prefix (z_saha_end < 2800) the He front lies above z_saha_end and is handled by the prefix, so
# the fixed-step region only needs to resolve the H-recombination band. In the default full-scan configuration
# (z_saha_end = 2800, no prefix) the fixed scan also covers the He front, which the he_amp bump (he_zc, he_w) resolves.
_SEGSCAN_ZC = 1080.0        # recombination clustering centre (z_star ~1060-1100 across cosmologies)
_SEGSCAN_W = 350.0          # clustering width (wide enough to cover the H-recomb band for all cosmologies)
_SEGSCAN_CLUSTER_A = 4.0    # peak/baseline step-density ratio at z_c. Balances
                            # recombination resolution against low-z tail resolution (T_mat through Compton decoupling).


def _segscan_nodes(z_start, z_end, n_segments, he_amp=0.0, he_zc=2400.0,
                   he_w=300.0, lowz_amp=0.0):
    """Non-uniform z-node schedule (length n_segments+1, descending z_start->z_end)
    with step density clustered around recombination (~_SEGSCAN_ZC). Built with
    `jnp` (not numpy) so it is JIT/vmap-traceable -- z_start/z_end may be tracers
    (the recomb grid endpoint depends on the traced cosmology). `n_segments` is a
    static Python int, so all shapes are static. _segscan_solve (stepping) and the
    downstream stitch (resampling) call this with the SAME args -> one source of
    truth for the node positions.

    he_amp/he_zc/he_w (full-scan extension): optional SECOND density
    bump over the He-recombination front, needed when the schedule must cover
    [2800, 0] (z_saha_end == 2800, no adaptive prefix). he_amp is a STATIC
    Python float and the guard below is trace-time, so he_amp=0.0 (the default)
    builds the identical graph."""
    zz = jnp.linspace(z_start, z_end, 20001)
    rho = 1.0 + _SEGSCAN_CLUSTER_A * jnp.exp(-0.5 * ((zz - _SEGSCAN_ZC) / _SEGSCAN_W) ** 2)
    if he_amp:
        rho = rho + he_amp * jnp.exp(-0.5 * ((zz - he_zc) / he_w) ** 2)
    # lowz_amp: optional low-z density lowz_amp / (1 + z), i.e. steps
    # uniform in ln(1 + z) where it dominates, which resolves T_mat ~ (1 + z)^2 at low z.
    # Static float, trace-time guard: 0.0 builds the identical graph.
    if lowz_amp:
        rho = rho + lowz_amp / (1.0 + zz)
    cdf = jnp.cumsum(rho)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])          # 0 -> 1, ascending
    return jnp.interp(jnp.linspace(0.0, 1.0, n_segments + 1), cdf, zz)




def _segscan_solve(rhs_fn, z_start, z_end, y0, n_segments, he_amp=0.0,
                   he_zc=2400.0, he_w=300.0, lowz_amp=0.0):
    """Fixed-STEP-COUNT (variable dz) lax.scan of n_segments Rodas5P steps from
    z_start down to z_end, with steps clustered around recombination (see
    _segscan_nodes). Returns (y_final, ys_all), ys_all shape (n_segments, 3) --
    the trajectory at z_nodes[1:], for the downstream stitch (which must resample
    against the SAME _segscan_nodes). he_* forwarded to _segscan_nodes (inert at
    the 0.0 default)."""
    z_nodes = _segscan_nodes(z_start, z_end, n_segments, he_amp, he_zc, he_w, lowz_amp)
    z0s = z_nodes[:-1]
    dzs = jnp.diff(z_nodes)  # negative; small near z_c, large in the tails
    if _SEGSCAN_TANGENT == 'assoc':
        f, consts = jax.closure_convert(rhs_fn, z0s[0], y0)
        ys_all = _segscan_assoc(f, z0s, dzs, y0, *consts)
        return ys_all[-1], ys_all
    return _segscan_scan(rhs_fn, z0s, dzs, y0)


def _segscan_scan(rhs_fn, z0s, dzs, y0):
    """The sequential loop: y_{n+1} = Phi_n(y_n), one Rodas5P step per node interval. Returns (y_final, ys_all)."""
    def scan_body(y, zd):
        y1 = _segscan_rodas5p_step(rhs_fn, zd[0], zd[1], y)
        return y1, y1

    return jax.lax.scan(scan_body, y0, jnp.stack([z0s, dzs], axis=1))


# Derivative route of the fixed-step recombination scan.
#   'scan'  : JAX differentiates through the lax.scan; every step carries the derivatives.
#   'assoc' : jax.custom_jvp (_segscan_assoc). The primal is the same lax.scan. The result is the exact derivative
#             of the SAME discrete scheme, without a sequential derivative loop: with the primal states y_n saved, each
#             step y_{n+1} = Phi_n(y_n, q) gives A_n = dPhi_n/dy (3x3, all n at once by vmap) and
#             c_n = dPhi_n/dq . q_dot (one derivative per direction, all n at once); the linear recurrence
#             dy_{n+1} = A_n dy_n + c_n is then solved by jax.lax.associative_scan (log2 n levels of 3x3 products).
#             q = the step nodes plus every value the right-hand side closes over (jax.closure_convert hoists
#             them). Same derivative as 'scan' up to rounding (the order of the products changes).
_SEGSCAN_TANGENT = 'scan'
# Linear solver of the per-step Jacobians in the 'assoc' tangent ('lu' | 'cramer', see _solve3); the primal scan keeps
# _SEGSCAN_SOLVE.
_SEGSCAN_ASSOC_SOLVE = 'lu'


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _segscan_assoc(f, z0s, dzs, y0, *consts):
    return _segscan_scan(lambda z, y: f(z, y, *consts), z0s, dzs, y0)[1]


@_segscan_assoc.defjvp
def _segscan_assoc_jvp(f, primals, tangents):
    z0s, dzs, y0, *consts = primals
    z0s_d, dzs_d, y0_d, *consts_d = tangents
    ys = _segscan_scan(lambda z, y: f(z, y, *consts), z0s, dzs, y0)[1]
    y_prev = jnp.concatenate([y0[None, :], ys[:-1]], axis=0)

    def one_step(z0, dz, y, *c):
        rhs = lambda z, yy: f(z, yy, *c)  # noqa: E731
        return _segscan_rodas5p_step(rhs, z0, dz, y, solve=_SEGSCAN_ASSOC_SOLVE)

    nc = len(consts)
    A = jax.vmap(jax.jacfwd(one_step, argnums=2), in_axes=(0, 0, 0) + (None,) * nc)(z0s, dzs, y_prev, *consts)

    def forcing(z0, dz, y, z0d, dzd):
        return jax.jvp(lambda a, b, *c: one_step(a, b, y, *c), (z0, dz, *consts), (z0d, dzd, *consts_d))[1]

    c = jax.vmap(forcing)(z0s, dzs, y_prev, z0s_d, dzs_d)
    c = c.at[0].add(A[0] @ y0_d)

    def compose(e1, e2):                     # e1 = the earlier block of steps, e2 = the later one
        A1, c1 = e1
        A2, c2 = e2
        return A2 @ A1, (A2 @ c1[..., None])[..., 0] + c2

    _, dys = jax.lax.associative_scan(compose, (A, c))
    return ys, dys




# Helium-branch guards (triplet threshold 1e-150, Boltzmann exponent clip 300).


def saha_He2_point(z, T_cmb, f_He, Nnow):
    """Saha balance He++ -> He+. Returns the total free electrons per hydrogen atom; module-level so the kernel
    spec can share it."""
    T_rad = T_cmb * (1 + z)
    thermal = (CR * T_cmb / (1 + z))**1.5
    boltzmann = jnp.exp(-CB1_He2 / T_rad)
    rhs = thermal * boltzmann / Nnow
    disc = jnp.sqrt((rhs - 1 - f_He)**2 + 4 * (1 + 2 * f_He) * rhs)
    return 0.5 * (disc - (rhs - 1 - f_He))


def saha_He1_point(z, T_cmb, f_He, Nnow):
    """Saha balance He+ -> He0. Returns x_He = n(He+) / n_He; module-level so the kernel spec can share it."""
    T_rad = T_cmb * (1 + z)
    thermal = 4.0 * (CR * T_cmb / (1 + z))**1.5
    rhs = thermal * jnp.exp(-CB1_He1 / T_rad) / Nnow
    disc = jnp.sqrt((rhs - 1)**2 + 4 * (1 + f_He) * rhs)
    x0 = 0.5 * (disc - (rhs - 1))
    return jnp.minimum((x0 - 1.0) / f_He, 1.0)


# ---------------------------------------------------------------------------------------------
# Recombination right-hand side. The equations are those of the RECFAST effective-atom model:
#   Peebles (1968), ApJ 153, 1                              hydrogen three-level atom (n = 1, 2, continuum)
#   Seager, Sasselov & Scott (1999), ApJ 523, L1;
#   Seager, Sasselov & Scott (2000), ApJS 128, 407          RECFAST: the hydrogen equation with a fudge factor,
#                                                           the helium singlet and triplet equations, T_mat
#   Wong, Moss & Scott (2008), MNRAS 386, 1023              fudge F = 1.125 and Gaussian corrections to K
#   Pequignot, Petitjean & Boisson (1991), A&A 251, 680     case-B recombination coefficient of hydrogen
#   Verner & Ferland (1996), ApJS 103, 467                  recombination coefficients of He I
#   Kholupenko, Ivanchik & Varshalovich (2007), MNRAS 378, L39;
#   Switzer & Hirata (2008), PRD 77, 083006                 absorption of He I line photons by neutral hydrogen
#   Lewis et al. (2026), JCAP 10, 013                       refitted K corrections and helium rates (opt-in constants)
# The numerical constants are the published ones (constants.py).
# Where two terms of a net rate nearly cancel (recombinations minus photoionisations) the products are formed in
# the same order as in the equation as written, so the result does not depend on how the code is split.
# ---------------------------------------------------------------------------------------------

# Case-B recombination coefficient of hydrogen [m^3 s^-1] (Pequignot et al. 1991, as used by Seager et al. 1999):
#     alpha_B(T) = 1e-19 * 4.309 * t^-0.6166 / (1 + 0.6703 t^0.5300),    t = T / 1e4 K
_PPB_NORM = 1e-19 * 4.309
_PPB_EXP_B, _PPB_COEF_C, _PPB_EXP_D = -0.6166, 0.6703, 0.5300

# Case-B recombination of He I to the singlet and triplet levels [m^3 s^-1] (Verner & Ferland 1996), of the form
#     alpha(T) = 10^log10_a / (sqrt(T/T0) (1 + sqrt(T/T0))^(1-p) (1 + sqrt(T/T1))^(1+p)),   T0 = 10^0.477121 K,  T1 = 10^5.114 K
# with p = 0.711 (singlet) and p = 0.761 (triplet).
_VF_T0 = 10.0**0.477121
_VF_T1 = 10.0**5.114
_VF_SINGLET_NORM = 10.0 ** -16.744
_VF_SINGLET_EXPONENTS = (0.289, 1.711)                        # (1 - p, 1 + p) for p = 0.711
_VF_TRIPLET_NORM = 10.0 ** -16.306
_VF_TRIPLET_EXPONENTS = (1.0 - 0.761, 1.0 + 0.761)            # (1 - p, 1 + p) for p = 0.761

# Gaussian corrections to the Sobolev factor K of Lyman-alpha, 1 + sum_i A_i exp(-((ln(1 + z_scale) - c_i) / w_i)^2),
# as (A, c, w) for the two bumps; the key is the static `he_fit` flag of recfast_rhs_point.
_K_BUMPS = {
    False: ((AGauss1, zGauss1, wGauss1), (AGauss2, zGauss2, wGauss2)),
    True: ((AGAUSS1_HEFIT, ZGAUSS1_HEFIT, WGAUSS1_HEFIT),
           (AGAUSS2_HEFIT, ZGAUSS2_HEFIT, WGAUSS2_HEFIT)),
}

# Absorption of He I line photons by neutral hydrogen: the escape rate of the line gets the extra channel
# A / (1 + a gamma^b), gamma = the ratio of the line-centre opacity to the hydrogen-continuum opacity (Kholupenko et al.
# 2007; Switzer & Hirata 2008, in the fit form used by RECFAST). (a, b) for the singlet 2^1P - 1^1S line and for the
# triplet 2^3P - 1^1S line.
_HCONT_SINGLET_COEF = 0.36
_HCONT_SINGLET_EXP = {False: 0.86, True: RECFAST_FUDGE_HE_HEFIT}
_HCONT_TRIPLET_COEF = 0.66
_HCONT_TRIPLET_EXP = 0.9

# Switches: the hydrogen-absorption channel is dropped when hydrogen is ionised beyond these fractions (singlet,
# triplet), and the He equations are switched off below this x_He.
_X_H_SWITCH_SINGLET = 0.9999999
_X_H_SWITCH_TRIPLET = 0.99999
_X_HE_FLOOR = 1e-15

# Compton-coupling switch for T_mat: tight-coupling form when t_Compton < _TIGHT_COUPLING * t_Hubble.
_TIGHT_COUPLING = 1e-3


def _escape_probability(tau):
    """Sobolev escape probability (1 - exp(-tau)) / tau of a line of optical depth tau; the series 1 - tau/2 below
    tau = 1e-7, where the closed form is replaced by the series."""
    return jnp.where(tau > 1e-7,
                     (1 - jnp.exp(-tau)) / jnp.maximum(tau, 1e-30),
                     1.0 - tau / 2.0)


def _line_doppler_width(T_m, wavenumber):
    """Doppler width [Hz] of a He line (wavenumber in m^-1) at temperature T_m: nu_0 sqrt(2 k T / (m_He c^2))."""
    return c_SI * wavenumber * jnp.sqrt(2 * k_B * T_m / (m_H * not4 * c_SI**2))


def _continuum_to_line_opacity(A_line, sigma_cont, wavenumber, doppler, f_He, x_He_safe, x_H_neutral):
    """gamma: line-centre (Doppler-core) opacity of the He line over the opacity of the hydrogen continuum at the
    line frequency; built from the Einstein A of the line, the H photoionisation cross-section sigma_cont there
    and the abundances of ground-state He and H. A large gamma means the line escape dominates over absorption
    by hydrogen."""
    return (3 * A_line * f_He * (1 - x_He_safe) * c_SI**2
            / (jnp.sqrt(jnp.pi) * sigma_cont * 8 * jnp.pi * doppler * x_H_neutral * (c_SI * wavenumber)**2))


def _hydrogen_rate(z, x_H, x_e, T_m, n_H, H, z_scale, he_fit):
    """dx_H/dz: the Peebles three-level equation with the RECFAST fudge factor F and the corrected Sobolev
    factor K of Lyman-alpha (Seager et al. 1999; Wong et al. 2008).

    Net rate = alpha_B n x_e x_H - beta_B (1 - x_H) exp(-E_Lya / kT), with the photoionisation coefficient
    beta_B = alpha_B (2 pi m_e k T / h^2)^(3/2) exp(-E_2 / kT) (detailed balance with n = 2), multiplied by the
    Peebles factor C. Scaling alpha_B and beta_B by F gives
        dx_H/dz = F net C(Lambda, F beta) / (H (1 + z)),   C = (1 + K Lambda n_1s) / (1 + K (Lambda + F beta) n_1s),
    which is written with 1/F in the denominator below. n_1s = n_H (1 - x_H); Lambda is the 2s -> 1s two-photon
    rate; K = lambda_Lya^3 / (8 pi H) times the Gaussian corrections.
    """
    t = T_m / 1e4
    alpha_B = _PPB_NORM * t**_PPB_EXP_B / (1 + _PPB_COEF_C * t**_PPB_EXP_D)
    thermal_ion = (CR * T_m)**1.5
    exp_ion = jnp.exp(-CDB / T_m)
    beta_B = alpha_B * thermal_ion * exp_ion

    ln_1pz = jnp.log(1 + z_scale)
    (A_1, c_1, w_1), (A_2, c_2, w_2) = _K_BUMPS[he_fit]
    K_lya = CK / H * (1.0 + A_1 * jnp.exp(-((ln_1pz - c_1) / w_1)**2)
                      + A_2 * jnp.exp(-((ln_1pz - c_2) / w_2)**2))

    n_1s = n_H * jnp.maximum(1 - x_H, 1e-30)
    two_photon = K_lya * Lambda_2s1s * n_1s
    recombinations = x_e * x_H * n_H * alpha_B
    photoionisations = beta_B * (1 - x_H) * jnp.exp(-CL / T_m)
    return ((recombinations - photoionisations) * (1 + two_photon)
            / (H * (1 + z) * (1.0 / RECFAST_fudge + two_photon / RECFAST_fudge + K_lya * beta_B * n_1s)))


def _he_singlet_rate(z, x_H, x_He, x_e, T_m, n_H, n_He_neutral, H, f_He, alpha_s, x_He_safe, x_H_neutral, he_fit):
    """Contribution of the 2^1P - 1^1S channel (with the 2^1S two-photon channel) to dx_He/dz, from the helium
    equation of Seager et al. (2000):

        (alpha_s n x_e x_He - beta_s (1 - x_He) exp(-E_2s / kT)) C_s / (H (1 + z)),
        C_s = (1 + K_s Lambda_He n_He0 B) / (1 + K_s (Lambda_He + beta_s) n_He0 B),

    n_He0 the neutral He density, B = exp(E_2p-E_2s / kT) the 2s/2p Boltzmann factor, K_s the Sobolev factor of the
    2^1P line: K_s = 1 / ((A p_esc + A_cont) 3 n_He0), with p_esc the escape probability and A_cont the rate of the
    channel through absorption by neutral hydrogen (omitted for x_H >= 1 - 1e-7).
    """
    thermal_ion = (CR * T_m)**1.5
    beta_s = 4.0 * alpha_s * thermal_ion * jnp.exp(-CDB_He / T_m)
    # Exponent clipped at 300. Where the clip binds (T_m < Bfact / 300 = 23 K) beta_s has underflowed to exactly 0
    # (exp(-CDB_He / T_m), CDB_He = 4.6e4 K), so C_s is 1 for any B: the value is unchanged (to <= 3 ulp).
    boltz_2p_2s = jnp.exp(jnp.minimum(Bfact / T_m, 300.0))

    p_esc = _escape_probability(A2P_s * CK_He * 3 * n_He_neutral / H)
    gamma = _continuum_to_line_opacity(A2P_s, sigma_He_2Ps, L_He_2p, _line_doppler_width(T_m, L_He_2p),
                                       f_He, x_He_safe, x_H_neutral)
    A_cont = A2P_s / (1 + _HCONT_SINGLET_COEF * gamma**_HCONT_SINGLET_EXP[he_fit])
    K_with_H = 1.0 / jnp.maximum((A2P_s * p_esc + A_cont) * 3 * n_He_neutral, 1e-300)
    K_without_H = 1.0 / jnp.maximum(A2P_s * p_esc * 3 * n_He_neutral, 1e-300)
    K_s = jnp.where(x_H < _X_H_SWITCH_SINGLET, K_with_H, K_without_H)

    net_rate = x_e * x_He * n_H * alpha_s - beta_s * (1 - x_He) * jnp.exp(-CL_He / T_m)
    coupling_num = 1 + K_s * Lambda_He * n_He_neutral * boltz_2p_2s
    coupling_den = 1 + K_s * (Lambda_He + beta_s) * n_He_neutral * boltz_2p_2s
    return net_rate * coupling_num / (H * (1 + z) * coupling_den)


def _he_triplet_rate(z, x_H, x_He, x_e, T_m, n_H, n_He_neutral, H, f_He, alpha_t, x_He_safe, x_H_neutral):
    """Contribution of the triplet channel (recombination to 2^3S, intercombination decay 2^3P - 1^1S) to
    dx_He/dz (Seager et al. 2000):

        (alpha_t n x_e x_He - 3 beta_t (1 - x_He) exp(-E_2^3S / kT)) C_t / (H (1 + z)),
        C_t = A_eff exp(-E_32 / kT) / (beta_t + A_eff exp(-E_32 / kT)),

    with beta_t the photoionisation coefficient from 2^3S (detailed balance, statistical weight ratio 4/3 in
    place of 4) and A_eff = A p_esc + A_cont, A_cont the absorption channel through neutral hydrogen (omitted for
    x_H >= 1 - 1e-5; Kholupenko et al. 2007, Switzer & Hirata 2008).
    """
    thermal_ion = (CR * T_m)**1.5
    beta_t = (4.0 / 3.0) * alpha_t * thermal_ion * jnp.exp(-CB1_He2St / T_m)

    p_esc = _escape_probability(A2P_t * n_He_neutral * 3 / (8 * jnp.pi * H * L_He_2Pt**3))
    gamma = _continuum_to_line_opacity(A2P_t, sigma_He_2Pt, L_He_2Pt, _line_doppler_width(T_m, L_He_2Pt),
                                       f_He, x_He_safe, x_H_neutral)
    A_cont = A2P_t / (1 + _HCONT_TRIPLET_COEF * gamma**_HCONT_TRIPLET_EXP) / 3.0
    boltz_psi = jnp.exp(-CL_PSt / T_m)
    decay_with_H = (A2P_t * p_esc + A_cont) * boltz_psi
    decay_without_H = A2P_t * p_esc * boltz_psi
    h_absorbs = x_H < _X_H_SWITCH_TRIPLET
    decay = jnp.where(h_absorbs, decay_with_H, decay_without_H)

    total = beta_t + decay
    # Guard on the denominator before the divide. For x_He >= 1e-15 below T_mat ~ 37 K (z < ~42)
    # beta_t (exp(-CB1_He2St / T_mat), CB1_He2St = 5.5e4 K) has underflowed to exactly 0, so the ratio is exactly 1:
    # that limit is used there. Below 1e-300 the value 0 is kept.
    safe_total = jnp.where(total > 1e-150, total, 1.0)
    branching = jnp.where(total > 1e-150, decay / safe_total, jnp.where(total > 1e-300, 1.0, 0.0))

    net_rate = x_e * x_He * n_H * alpha_t - (1 - x_He) * 3 * beta_t * jnp.exp(-CL_He_2St / T_m)
    return net_rate * branching / (H * (1 + z))


def _matter_temperature_rate(z, x_e, T_m_lin, T_r, T_cmb, H, f_He, H0_SI, omega_m, z_eq, dxH, dxHe):
    """dT_m/dz (Seager et al. 1999, 2000): Compton coupling to the radiation plus adiabatic cooling,

        dT_m/dz = CT T_r^4 x_e / (1 + f_He + x_e) * (T_m - T_r) / (H (1 + z)) + 2 T_m / (1 + z),
        CT = 8 sigma_T a_R / (3 m_e c),

    in the loosely coupled regime. When the Compton time (1 / (CT T_r^4)) (1 + x_e + f_He) / x_e falls below
    1e-3 of the Hubble time 2 / (3 H0 (1 + z)^1.5) that equation is stiff, and T_m is taken from its
    quasi-static solution T_m = T_r - eps, eps = H (1 + f_He + x_e) / (CT T_r^3 x_e), so that
    dT_m/dz = T_cmb - d eps/dz, with d eps/dz from the derivatives of H (matter-radiation expansion, dH/dz
    below), of x_e (from the H and He rates dxH, dxHe) and of T_r.
    """
    x_safe = jnp.maximum(x_e, 1e-30)
    compton_unit = 1.0 / (CT * T_r**4)
    t_compton = compton_unit * (1 + x_e + f_He) / x_safe
    hubble_pow = (1 + z)**1.5
    t_hubble = 2.0 / (3.0 * H0_SI * hubble_pow)

    # tightly coupled form; dH/dz of the matter-radiation expansion rate
    dH_dz = (H0_SI**2 / (2 * H)) * omega_m * (4 * (1 + z)**3 / (1 + z_eq) + 3 * (1 + z)**2)
    eps_num = H * (1 + x_e + f_He)
    eps = eps_num / (CT * T_r**3 * x_safe)
    d_eps_xe = eps * (1 + f_He) / (1 + f_He + x_e) * (dxH + f_He * dxHe) / x_safe
    d_eps_H = eps * dH_dz / H
    d_eps_T = 3 * eps / (1 + z)
    tight = T_cmb + d_eps_xe - d_eps_H + d_eps_T

    # loosely coupled form
    coupling = CT * T_r**4 * x_safe / (1 + x_e + f_He)
    compton_term = coupling * (T_m_lin - T_r) / (H * (1 + z))
    loose = compton_term + 2 * T_m_lin / (1 + z)

    return jnp.where(t_compton < _TIGHT_COUPLING * t_hubble, tight, loose)


def recfast_rhs_point(z, y, T_cmb, f_He, Nnow, H0_SI, omega_m, z_eq, grhoa2_of_a, z_lo, z_hi,
                      he_fit=False, tmat_floor_rates_only=None):
    """Derivative of the RECFAST state y = (x_H, x_He, T_mat) with respect to z at a single redshift: the
    right-hand side, one copy of the physics shared by `_compute_recombination_impl` and the GPU route. Fully
    JAX-traceable.

    The three equations are the effective-atom model of Seager, Sasselov & Scott (1999, 2000) with the
    fudge factor and the Gaussian corrections of Wong, Moss & Scott (2008); see the module notes above
    `_hydrogen_rate` for the full list of references. x_H = n_HII / n_H, x_He = n_HeII / n_He, T_mat in K.

    Scalars: T_cmb [K], f_He, Nnow [m^-3], H0_SI [s^-1], omega_m, z_eq; `grhoa2_of_a(a)` = 8 pi G rho a^4
    [Mpc^-2]; z is clipped to [z_lo, z_hi]. `he_fit` is a static bool selecting the refitted constants (Lewis et al.
    2026) and the helium correction `_he_fit_correction`. `tmat_floor_rates_only` (None = True): the right-hand side
    floors T_mat at 0.5 K; True keeps the linear temperature terms (adiabatic 2T/(1+z) and Compton (T - T_rad)) on the raw
    y[2] (T stays positive by construction), the floor acting inside the rate coefficients (T^-0.6, exp(-E/kT)) only;
    False puts the floor in the linear terms too.
    """
    if tmat_floor_rates_only is None:
        tmat_floor_rates_only = True

    # Clamp z to the solve domain [z_end, z_ode_start] (0..2800; both closed over by the caller).
    # Identity on every step of the undivided solve and of both `recomb_split` segments.
    z = jnp.clip(z, z_lo, z_hi)

    # State, floored: ionised fractions >= 0 and T_mat >= 0.5 K inside the rate coefficients.
    x_H = jnp.maximum(y[0], 0.0)
    x_He = jnp.maximum(y[1], 0.0)
    T_m = jnp.maximum(y[2], 0.5)
    T_m_lin = y[2] if tmat_floor_rates_only else T_m      # see tmat_floor_rates_only (bounded below, after T_r)
    x_e = x_H + f_He * x_He
    T_r = T_cmb * (1 + z)
    if tmat_floor_rates_only:
        # Bound the linear-equation T_m to [0, 10 T_r]; it never binds on a physical trajectory (0 < T_m <= T_r).
        T_m_lin = jnp.clip(T_m_lin, 0.0, 10.0 * T_r)

    # Densities and expansion rate [s^-1].
    n_H = Nnow * (1 + z)**3
    n_He = f_He * n_H
    a = 1.0 / (1 + z)
    rho_third = grhoa2_of_a(a) / 3.0
    H = jnp.sqrt(rho_third) / a**2 * c_SI / Mpc_in_m

    # Redshift variable of the K corrections and of the refit's helium correction: the redshift at which a
    # 2.7255 K background has the radiation temperature T_r, so that they depend on T_r only.
    z_scale = (T_cmb / 2.7255) * (1 + z) - 1.0

    # Hydrogen.
    dxH = _hydrogen_rate(z, x_H, x_e, T_m, n_H, H, z_scale, he_fit)

    # Helium: both branches of each hard select are computed and the select picks one.
    x_He_safe = jnp.maximum(x_He, 1e-30)
    x_H_neutral = jnp.maximum(1 - x_H, 1e-30)
    n_He_neutral = n_He * jnp.maximum(1 - x_He, 1e-30)
    sq_0 = jnp.sqrt(T_m / _VF_T0)
    sq_1 = jnp.sqrt(T_m / _VF_T1)
    alpha_s = _VF_SINGLET_NORM / (sq_0 * (1 + sq_0)**_VF_SINGLET_EXPONENTS[0]
                                  * (1 + sq_1)**_VF_SINGLET_EXPONENTS[1])
    alpha_t = _VF_TRIPLET_NORM / (sq_0 * (1 + sq_0)**_VF_TRIPLET_EXPONENTS[0]
                                  * (1 + sq_1)**_VF_TRIPLET_EXPONENTS[1])
    dxHe_singlet = _he_singlet_rate(z, x_H, x_He, x_e, T_m, n_H, n_He_neutral, H, f_He, alpha_s,
                                    x_He_safe, x_H_neutral, he_fit)
    dxHe_triplet = _he_triplet_rate(z, x_H, x_He, x_e, T_m, n_H, n_He_neutral, H, f_He, alpha_t,
                                    x_He_safe, x_H_neutral)
    dxHe = dxHe_singlet + dxHe_triplet
    if he_fit:
        dxHe = _he_fit_correction(z_scale) * dxHe      # on the SUMMED helium derivative
    # Zero the helium terms when x_He is negligible.
    dxHe = jnp.where(x_He < _X_HE_FLOOR, 0.0, dxHe)

    dT_m = _matter_temperature_rate(z, x_e, T_m_lin, T_r, T_cmb, H, f_He, H0_SI, omega_m, z_eq, dxH, dxHe)

    return jnp.array([dxH, dxHe, dT_m])



# Helium Saha override, applied below z = 2800 (z <= 2800), where the ODE output is available. Mode 'saha_0.9' takes the
# analytic Saha-He1 value wherever saha_He1_point(z) > 0.9 and the ODE value elsewhere (T_mat = T_rad
# where Saha is used). Modes: 'saha_0.9', 'none' (ODE everywhere
# below 2800), 'fixed_z' (Saha for z > _HE_OVERRIDE_Z, a fixed redshift), 'blend' (smooth weight
# sigmoid((saha_He1_point - 0.9) / _HE_OVERRIDE_W)).
# Default 'none' (rec_stitch's he_override=None).
_HE_OVERRIDE_Z = 2630.0
_HE_OVERRIDE_W = 0.01
_REC_Z_ARR_NP = np.linspace(10000.0, 0.0, 40001)
_REC_Z_ODE_START_IDX = 28800                     # _REC_Z_ARR_NP[28800] == 2800.0


def rec_stitch(ys, T_cmb, f_He, Nnow, he_override=None, xe_pre=None):
    """Assemble the full 40001-point (z_arr, x_e, T_mat) from the ODE output ys (11201, 3) on z_arr[28800:]
    (z = 2800 -> 0 in steps of 0.25): the analytic history above 2800 (fully ionised helium above z = 8000,
    the He++/He+ Saha value for 5000 < z <= 8000, x_e = 1 + f_He for 2800 < z <= 5000), the ODE output at
    z <= 2800, optionally replaced by the Saha-He1 value there according to the helium override mode
    (module default 'none': the ODE output is used everywhere at z <= 2800). Shared by
    the CPU and GPU routes. he_override None means 'none'.
    xe_pre: None (the analytic Saha stages above 2800, the default) or a ready-made x_e on z_arr[:28800] that
    replaces them."""
    mode = 'none' if he_override is None else he_override
    z_arr = jnp.asarray(_REC_Z_ARR_NP)
    z_ode_start_idx = _REC_Z_ODE_START_IDX
    z_ode_start = z_arr[z_ode_start_idx]
    if xe_pre is None:
        xe_he2_all = jax.vmap(lambda z: saha_He2_point(z, T_cmb, f_He, Nnow))(z_arr)
        xe_pre_ode = jnp.where(
            z_arr > 8000.0, 1.0 + 2.0 * f_He,
            jnp.where(
                z_arr > 5000.0, xe_he2_all,
                jnp.asarray(1.0 + f_He),
            ),
        )
    else:
        xe_pre_ode = jnp.concatenate([xe_pre, jnp.ones(z_arr.shape[0] - z_ode_start_idx, dtype=z_arr.dtype)])
    x_h_ode, x_he_ode, t_mat_ode = ys[:, 0], ys[:, 1], ys[:, 2]

    # Stitch onto the full z-grid. For z > 2800 use the analytic pre-ODE history; for
    # z <= 2800 use the ODE output. Only in the modes other than 'none' is it overridden with analytical Saha-He1:
    # 'saha_0.9' does so wherever saha_He1_point(z) > 0.9 (then the ODE is used only
    # when Saha-He1 falls below 0.9, z ≈ 2650 at fiducial); the module default is 'none' (no override).
    T_rad = T_cmb * (1.0 + z_arr)
    xH_full = jnp.concatenate(
        [jnp.ones(z_ode_start_idx, dtype=z_arr.dtype), x_h_ode],
    )
    xHe_full = jnp.concatenate(
        [jnp.ones(z_ode_start_idx, dtype=z_arr.dtype), x_he_ode],
    )
    xe_ode = xH_full + f_He * xHe_full

    xe_he1_all = jax.vmap(lambda z: saha_He1_point(z, T_cmb, f_He, Nnow))(z_arr)
    xe_saha_he1 = 1.0 + f_He * xe_he1_all
    if mode == 'saha_0.9':
        use_saha_he1 = (z_arr <= z_ode_start) & (xe_he1_all > 0.9)
        xe_ode_corrected = jnp.where(use_saha_he1, xe_saha_he1, xe_ode)
    elif mode == 'none':
        use_saha_he1 = jnp.zeros(z_arr.shape, dtype=bool)
        xe_ode_corrected = xe_ode
    elif mode == 'fixed_z':
        use_saha_he1 = (z_arr <= z_ode_start) & (z_arr > _HE_OVERRIDE_Z)
        xe_ode_corrected = jnp.where(use_saha_he1, xe_saha_he1, xe_ode)
    elif mode == 'blend':
        w = jnp.where(z_arr <= z_ode_start, jax.nn.sigmoid((xe_he1_all - 0.9) / _HE_OVERRIDE_W), 0.0)
        use_saha_he1 = jnp.zeros(z_arr.shape, dtype=bool)
        xe_ode_corrected = w * xe_saha_he1 + (1.0 - w) * xe_ode
    else:
        raise ValueError(f"he_override={mode!r} not in saha_0.9 / none / fixed_z / blend")

    xe_total = jnp.where(z_arr > z_ode_start, xe_pre_ode, xe_ode_corrected)

    Tmat_full = jnp.concatenate([T_rad[:z_ode_start_idx], t_mat_ode])
    T_mat_out = jnp.where(z_arr > z_ode_start, T_rad,
                          jnp.where(use_saha_he1, T_rad, Tmat_full))
    return z_arr, xe_total, T_mat_out


def _compute_recombination_impl(bg, params, rec_rtol=1e-5, rec_atol=1e-8,
                                rec_max_steps=1_000_000, rec_solver='kvaerno5',
                                recombination='recfast', controller_preset=None,
                                _return_stats=False, recomb_split=None,
                                _return_rhs=False, recomb_segscan=None, return_status=False):
    """Integrate the ionisation history x_e(z) with the RECFAST equations.

    With return_status=True the status of the adaptive solve(s) is appended to the returned tuple (z, x_e, T_mat, status;
    an int32 scalar: 0 complete, 1 max_steps reached, 2 step size too small, 3 other failure). Where it is not 0 the
    arrays are NaN. A fixed-step segmented scan has no adaptive solve: its status is 0.

    recombination='recfast' (default) uses the standard RECFAST right-hand side.

    recombination='recfast_he_fit' (opt-in) selects the refitted constants of Lewis et al. 2026 (JCAP 10, 013, Sec. 5):
    it replaces the two Gaussian corrections to the Lyman-alpha Sobolev factor K and the exponent of the He singlet
    continuum-opacity fit by the refitted values, and multiplies the SUMMED helium derivative (singlet + triplet) by
    the tabulated correction `_he_fit_correction(z_scale)`, a rational function that is 1 outside the open window
    HE_RATE_ZMIN_HEFIT < z_scale < HE_RATE_ZMAX_HEFIT (the factor is 1 outside that
    window). The default
    `recombination='recfast'` is unaffected: `he_fit` is a static flag resolved by plain Python branching in
    `state_derivative_z`, so the untaken branch leaves no trace in the default's jaxpr. The constants are in
    gravitax/constants.py; the equations are those of `recfast_rhs_point`.

    rec_rtol, rec_atol, rec_max_steps set the tolerances and step cap of the recombination solve.

    controller_preset : None | str | dict, optional
        Opt-in adaptive step-size controller/dt0 retune, resolved via `_resolve_controller_preset`.
        Default None uses adaptive step-size controller(rtol=rec_rtol, atol=rec_atol), dt0=-1.0.
    recomb_split : None | dict, optional        Opt-in two-segment recombination solve, resolved via `_resolve_recomb_split`.
        Default None is a single continuous [z_ode_start, 0] solve. A dict `{'z_split': <float>, 'controller_preset':
        <optional>, 'dt0_seg2': <optional float>}` splits the solve at z_split into
        segment 1 [z_ode_start, z_split] (unchanged solver/tolerance/controller --
        the genuinely stiff range) and segment 2 [z_split, 0] (warm-started from
        segment 1's endpoint, own adaptive step-size controller state, optionally looser tolerance
        via 'controller_preset'). When `_return_stats=True` with a split active,
        the returned stats dict additionally carries 'seg1'/'seg2' sub-dicts.
    recomb_segscan : None | dict, optional. Validated via `_resolve_recomb_segscan`
        ({'n_segments', 'z_saha_end'}). Default None is a single continuous [z_ode_start, 0] solve.
        Mutually exclusive with `recomb_split` (both non-None raises). A
        dict `{'n_segments': <int>, 'z_saha_end': <float>}` (further optional keys: see
        `_resolve_recomb_segscan`) keeps the adaptive solve (same solver and controller as the undivided
        solve, started from the Saha-matched `y0_rec` at z_ode_start=2800) only over the prefix
        [z_ode_start, `z_saha_end`], which is empty when z_saha_end == z_ode_start, and replaces it below
        `z_saha_end` by a FIXED-STEP `lax.scan` of Rodas5P steps
        (`_segscan_solve`/`_segscan_rodas5p_step`)
        over `n_segments` steps from `z_saha_end` to `z_end=0` --
        no adaptive controller at all below `z_saha_end`. The coarse
        (n_segments+1)-point trajectory is linearly resampled (`jnp.interp`)
        onto the SAME fine `z_arr[z_ode_start_idx:]` sub-grid the undivided/
        `recomb_split` branches produce, so the shared post-processing below
        (the Saha-He1 override / grid stitching) is UNCHANGED across all
        three branches.

    The state is (x_H, x_He, T_mat): hydrogen ionisation fraction, helium ionisation fraction and matter
    temperature. Each species follows its Saha balance at high redshift, and the ODEs take over once it falls out of
    equilibrium.

    How the history is organised in redshift: above z = 8000 everything is ionised and helium is doubly
    ionised. Between 5000 and 8000 the He++ to He+ transition sits in Saha balance. Between 2800 and 5000 helium is
    singly ionised and hydrogen is still fully ionised (x_e = 1 + f_He). From z = 2800 down to z = 0 the three rate
    equations govern the state, started from x_H = 1, the Saha value of x_He (He+ / He0) at z = 2800 and
    T_mat = T_rad; the default helium override mode 'none' uses no Saha value below 2800.
    """
    # Number density of hydrogen nuclei today [m^-3], from the critical density at H = 100 km/s/Mpc
    hubble_100_si = 100 * 1e3 / Mpc_in_m
    grav_denom = 8 * jnp.pi * G
    rho_crit_h1 = 3 * hubble_100_si**2 / grav_denom
    hydrogen_fraction = 1 - bg['Y_He']
    rho_baryon_h1 = params['omega_b_h2'] * rho_crit_h1
    n_h_today = hydrogen_fraction * rho_baryon_h1 / m_H
    helium_per_h = bg['f_He']
    t_photon_today = bg['T_cmb']

    # Hubble-rate inputs for the T_mat equation: H0, matter fraction and the radiation / matter ratio
    h0_times_c = bg['H0'] * c_SI
    hub0_si = h0_times_c / Mpc_in_m
    omega_cb_h2 = params['omega_b_h2'] + params['omega_c_h2']
    omega_mat = omega_cb_h2 / params['h']**2
    rho_rel = bg['grhog'] + bg['grhornomass']
    rho_nonrel = bg['grhoc'] + bg['grhob']
    a_eq = rho_rel / rho_nonrel
    z_equal = 1.0 / a_eq - 1.0

    # --- Option check (a static flag; the default RECFAST path never reads the refit constants) ---
    if recombination not in ('recfast', 'recfast_he_fit'):
        raise ValueError(
            f"recombination={recombination!r} not in "
            f"{{'recfast', 'recfast_he_fit'}}")
    _he_fit = (recombination == 'recfast_he_fit')

    # The two Saha closures bind this cosmology's scalars to the module-level point functions, which the
    # GPU kernel spec shares.
    def xe_saha_doubly_ionised(z):
        """Electrons per hydrogen nucleus when the He++ / He+ transition is in Saha balance at redshift z."""
        return saha_He2_point(z, t_photon_today, helium_per_h, n_h_today)

    def xhe_saha_singly_ionised(z):
        """Fraction of helium nuclei carrying one electron when He+ / He0 is in Saha balance at redshift z."""
        return saha_He1_point(z, t_photon_today, helium_per_h, n_h_today)

    # Closure over the same scalars for the ODE solver; the physics lives in recfast_rhs_point.
    def state_derivative_z(z, y, args):
        """d(x_H, x_He, T_mat)/dz at redshift z, traceable by JAX. z is clipped to the solve domain
        [z_end, z_ode_start] (see recfast_rhs_point); z_end and z_ode_start are defined further down."""
        return recfast_rhs_point(z, y, t_photon_today, helium_per_h, n_h_today, hub0_si, omega_mat, z_equal,
                                 lambda a: grhoa2(a, bg), z_end, z_ode_start,
                                 he_fit=_he_fit)

    # --- Fully JAX-traceable recombination (RECFAST equations). ---
    # Approach: analytic (Saha / fully ionised) history at z>2800 via jnp.where; a single ODE (Kvaerno5 by default)
    # over [2800, 0] with Saha-matched IC; regimes stitched via jnp.where on the
    # fixed z-grid. No Python control flow, no data-dependent break, no
    # numpy arrays.
    #
    # Shape invariants:
    #   z_arr    : (40001,) descending from z=10000 to z=0
    #   xe_total : (40001,)
    #   Tmat_arr : (40001,)
    # z_arr[28800] = 10000 - 28800 * 0.25 = 2800 — the ODE start. At fiducial saha_He1_point(2800)
    # is ~0.97. With the optional 'saha_0.9' override, Saha-He1 covers [2800, 2650] (analytical) and
    # the ODE is used on [2650, 0]; with the module default 'none', the ODE covers all of [2800, 0].
    z_start = 10000.0
    z_end = 0.0
    nz = 40000
    # z_arr is built with np.linspace so that the start time is a compile-time constant.
    z_arr = jnp.asarray(np.linspace(z_start, z_end, nz + 1))
    z_ode_start_idx = 28800                   # z_arr[28800] == 2800.0
    z_ode_start = z_arr[z_ode_start_idx]

    # Saha-based x_e on the full grid (used only where z > 2800): built in rec_stitch.

    # Single ODE over [2800, 0] with Saha-matched IC, solved by the implicit Kvaerno5 method.
    y0_rec = jnp.array([1.0, xhe_saha_singly_ionised(z_ode_start),
                         t_photon_today * (1.0 + z_ode_start)])

    if _return_rhs:
        return state_derivative_z, y0_rec, z_ode_start, z_end

    term = diffrax.ODETerm(state_derivative_z)
    _rec_solvers = {'kvaerno5': diffrax.Kvaerno5, 'dopri5': diffrax.Dopri5,
                    'tsit5': diffrax.Tsit5}
    solver = _rec_solvers[rec_solver]()

    def _ctrl_kwargs_and_dt0(preset, base_dt0):
        """Resolve a controller_preset dict into (adaptive step-size controller kwargs, dt0).
        Shared by the undivided solve and both `recomb_split` segments so the
        override semantics can never drift between the two code paths."""
        overrides = _resolve_controller_preset(preset)
        dt0 = base_dt0
        kwargs = dict(rtol=rec_rtol, atol=rec_atol)
        if overrides:
            if 'dt0' in overrides:
                dt0 = overrides['dt0']
            for _k in ('rtol', 'atol', 'pcoeff', 'icoeff', 'dcoeff', 'factormax', 'factormin'):
                if _k in overrides:
                    kwargs[_k] = overrides[_k]
        return kwargs, dt0

    _split_cfg = _resolve_recomb_split(recomb_split)
    _segscan_cfg = _resolve_recomb_segscan(recomb_segscan)
    if _split_cfg is not None and _segscan_cfg is not None:
        raise ValueError("recomb_split and recomb_segscan are mutually exclusive "
                         "(both were passed as non-None dicts)")

    if _split_cfg is None and _segscan_cfg is None:
        # controller_preset None: ctrl_kwargs == {rtol, atol}, dt0 == -1.0.
        saveat = diffrax.SaveAt(ts=z_arr[z_ode_start_idx:])
        _ctrl_kwargs, _dt0 = _ctrl_kwargs_and_dt0(controller_preset, -1.0)
        controller = diffrax.PIDController(**_ctrl_kwargs)
        sol, _rec_status = _solve_lane(_diffeqsolve(
            term, solver, t0=z_ode_start, t1=z_end,
            dt0=_dt0, y0=y0_rec, saveat=saveat,
            stepsize_controller=controller, args=None,
            max_steps=rec_max_steps,
            adjoint=diffrax.DirectAdjoint(),
            throw=False,
        ))
        ys = sol.ys  # shape (40001 - 28800, 3) = (11201, 3)
        _final_stats = sol.stats
    elif _segscan_cfg is not None:
        # Segmented-scan recombination.
        #
        # The adaptive solve (same solver and controller as the undivided solve /
        # `recomb_split`'s segment 1) runs over the stiff He-recombination front
        # [z_ode_start, z_saha_end] to give a warm-start IC (skipped when z_saha_end == z_ode_start); the fixed-step Rosenbrock
        # `lax.scan` (`_segscan_solve`/`_segscan_rodas5p_step`; Rodas5P) then runs ONLY over
        # [z_saha_end, z_end] -- the smooth H-recombination front and post-recombination tail.
        # This is structurally `recomb_split` with segment 2 made fully non-adaptive.
        _dz_grid = (z_start - z_end) / nz  # 0.25
        _z_ode_start_static = z_start - z_ode_start_idx * _dz_grid
        _z_saha_end_idx = z_ode_start_idx + int(round(
            (_z_ode_start_static - _segscan_cfg['z_saha_end']) / _dz_grid))
        if not (z_ode_start_idx <= _z_saha_end_idx < nz):
            raise ValueError(
                f"recomb_segscan['z_saha_end']={_segscan_cfg['z_saha_end']} out of range "
                f"(must lie between z_ode_start=2800 [inclusive: full-scan mode, "
                f"no adaptive prefix] and z_end=0 [exclusive])")
        z_saha_end_val = z_arr[_z_saha_end_idx]
        n_segments = _segscan_cfg['n_segments']
        _he_kw = (_segscan_cfg['he_amp'], _segscan_cfg['he_zc'],
                  _segscan_cfg['he_w'], _segscan_cfg['lowz_amp'])

        if _z_saha_end_idx == z_ode_start_idx:
            # FULL-scan mode: z_saha_end ==
            # z_ode_start (2800) -- NO adaptive prefix at all. The fixed scan
            # integrates the whole [2800, 0] region, He front included, from
            # the Saha-matched y0_rec (Saha IS valid at 2800 -- this is where
            # the undivided solve starts too). The He front needs its
            # own node-density bump: pass he_amp>0 (default schedule
            # he_zc=2400/he_w=300/he_amp=3). This branch removes
            # every adaptive component from the thermo solve: no adaptive step-size controller,
            # no Newton iteration, no step rejection, no while loop
            # -- one lax.scan of n_segments Rosenbrock steps.
            y0_segscan = y0_rec
            _prefix_ys = None
            _prefix_stats = {'num_steps': 0, 'num_accepted_steps': 0,
                             'num_rejected_steps': 0}
            _rec_status = jnp.int32(0)
        else:
            # Prefix [z_ode_start, z_saha_end]: SAME adaptive solver/tolerance/
            # controller as the undivided solve (the genuinely stiff He front) --
            # controller_preset (top-level kwarg) governs this segment, same
            # convention as recomb_split's segment 1.
            _ctrl_kwargs_pre, _dt0_pre = _ctrl_kwargs_and_dt0(controller_preset, -1.0)
            saveat_pre = diffrax.SaveAt(ts=z_arr[z_ode_start_idx:_z_saha_end_idx + 1])
            sol_pre, _rec_status = _solve_lane(_diffeqsolve(
                term, solver, t0=z_ode_start, t1=z_saha_end_val,
                dt0=_dt0_pre, y0=y0_rec, saveat=saveat_pre,
                stepsize_controller=diffrax.PIDController(**_ctrl_kwargs_pre), args=None,
                max_steps=rec_max_steps,
                adjoint=diffrax.DirectAdjoint(),
                throw=False,
            ))
            y0_segscan = sol_pre.ys[-1]
            _prefix_ys = sol_pre.ys[:-1]
            _prefix_stats = sol_pre.stats

        # Fixed-step Rodas5P segmented scan [z_saha_end, z_end], warm-started
        # from the prefix's accurate endpoint (full-scan mode: from y0_rec).
        # state_derivative_z takes (z, y, args) for the solver's term object;
        # _segscan_rodas5p_step wants a bare (z, y) callable (no solver
        # terms/args wrapper).
        _segscan_rhs = lambda z, y: state_derivative_z(z, y, None)  # noqa: E731
        _, ys_scan = _segscan_solve(_segscan_rhs, z_saha_end_val, z_end,
                                     y0_segscan, n_segments, *_he_kw)

        # Resample the coarse (n_segments+1)-point scan trajectory onto the
        # fine z_arr sub-grid covering [z_saha_end, z_end], via linear
        # interpolation (jnp.interp requires ascending xp, so build the node
        # arrays in ascending-z order).
        # SAME clustered nodes _segscan_solve stepped over (single source of truth).
        z_scan_nodes = jnp.asarray(_segscan_nodes(z_saha_end_val, z_end,
                                                  n_segments, *_he_kw))
        y_scan_nodes = jnp.concatenate([y0_segscan[None, :], ys_scan], axis=0)
        _z_scan_nodes_asc = jnp.flip(z_scan_nodes)
        _y_scan_nodes_asc = jnp.flip(y_scan_nodes, axis=0)
        z_tail = z_arr[_z_saha_end_idx:]  # descending, z_saha_end -> z_end
        if _segscan_cfg['resample'] == 'cubic':
            # Cubic resample with the package's CubicSpline; the linear jnp.interp
            # below is O(h^2) in the node spacing.
            # Static Python branch on a validated config string.
            from gravitax.spline import CubicSpline
            xH_tail = CubicSpline(_z_scan_nodes_asc,
                                  _y_scan_nodes_asc[:, 0]).evaluate(z_tail)
            xHe_tail = CubicSpline(_z_scan_nodes_asc,
                                   _y_scan_nodes_asc[:, 1]).evaluate(z_tail)
            Tmat_tail = CubicSpline(_z_scan_nodes_asc,
                                    _y_scan_nodes_asc[:, 2]).evaluate(z_tail)
        else:
            xH_tail = jnp.interp(z_tail, _z_scan_nodes_asc, _y_scan_nodes_asc[:, 0])
            xHe_tail = jnp.interp(z_tail, _z_scan_nodes_asc, _y_scan_nodes_asc[:, 1])
            Tmat_tail = jnp.interp(z_tail, _z_scan_nodes_asc, _y_scan_nodes_asc[:, 2])

        # Drop the prefix's last point (== the tail's first point, z_saha_end
        # itself) to avoid double-counting; matches the undivided solve's
        # (40001 - 28800) = 11201-point grid exactly. Full-scan mode has no
        # prefix: the tail IS the whole 11201-point region.
        _tail_ys = jnp.stack([xH_tail, xHe_tail, Tmat_tail], axis=1)
        if _prefix_ys is None:
            ys = _tail_ys
        else:
            ys = jnp.concatenate([_prefix_ys, _tail_ys], axis=0)
        _final_stats = {
            'num_steps': _prefix_stats['num_steps'] + n_segments,
            'num_accepted_steps': _prefix_stats['num_accepted_steps'] + n_segments,
            'num_rejected_steps': _prefix_stats['num_rejected_steps'],
            'prefix': _prefix_stats,
        }
    else:
        # Domain split: two
        # segments, PID controller state restarts fresh at z_split. z_split
        # must land exactly on a z_arr grid point (spacing 0.25) -- same
        # discipline as z_ode_start above (np.linspace-derived, indexed
        # consistently).
        _dz_grid = (z_start - z_end) / nz  # 0.25
        # z_ode_start is computed from static quantities (exactly 2800.0) so that it is concrete under jit.
        _z_ode_start_static = z_start - z_ode_start_idx * _dz_grid
        _z_split_idx = z_ode_start_idx + int(round(
            (_z_ode_start_static - _split_cfg['z_split']) / _dz_grid))
        if not (z_ode_start_idx < _z_split_idx < nz):
            raise ValueError(
                f"recomb_split['z_split']={_split_cfg['z_split']} out of range "
                f"(must lie strictly between z_ode_start=2800 and z_end=0)")
        z_split_val = z_arr[_z_split_idx]

        # Segment 1: [z_ode_start, z_split], SAME solver/tolerance/controller
        # as the undivided solve (the genuinely stiff range) -- controller_preset
        # (the top-level kwarg) still governs this segment.
        _ctrl_kwargs_1, _dt0_1 = _ctrl_kwargs_and_dt0(controller_preset, -1.0)
        saveat_1 = diffrax.SaveAt(ts=z_arr[z_ode_start_idx:_z_split_idx + 1])
        sol1, _status1 = _solve_lane(_diffeqsolve(
            term, solver, t0=z_ode_start, t1=z_split_val,
            dt0=_dt0_1, y0=y0_rec, saveat=saveat_1,
            stepsize_controller=diffrax.PIDController(**_ctrl_kwargs_1), args=None,
            max_steps=rec_max_steps,
            adjoint=diffrax.DirectAdjoint(),
            throw=False,
        ))

        # Segment 2: [z_split, 0], warm-started from segment 1's endpoint, own
        # (optionally looser) controller via `recomb_split['controller_preset']`.
        # Default (key absent) reuses rec_rtol/rec_atol (the PID state restarts
        # past the stiff front).
        _ctrl_kwargs_2, _dt0_2 = _ctrl_kwargs_and_dt0(
            _split_cfg.get('controller_preset', None),
            _split_cfg.get('dt0_seg2', -1.0))
        saveat_2 = diffrax.SaveAt(ts=z_arr[_z_split_idx:])
        sol2, _status2 = _solve_lane(_diffeqsolve(
            term, solver, t0=z_split_val, t1=z_end,
            dt0=_dt0_2, y0=sol1.ys[-1], saveat=saveat_2,
            stepsize_controller=diffrax.PIDController(**_ctrl_kwargs_2), args=None,
            max_steps=rec_max_steps,
            adjoint=diffrax.DirectAdjoint(),
            throw=False,
        ))
        _rec_status = jnp.maximum(_status1, _status2)

        # Drop segment 1's last point (== segment 2's first point, z_split
        # itself) to avoid double-counting; matches the undivided solve's
        # (40001 - 28800) = 11201-point grid exactly.
        ys = jnp.concatenate([sol1.ys[:-1], sol2.ys], axis=0)
        _final_stats = {
            'num_steps': sol1.stats['num_steps'] + sol2.stats['num_steps'],
            'num_accepted_steps': (sol1.stats['num_accepted_steps']
                                    + sol2.stats['num_accepted_steps']),
            'num_rejected_steps': (sol1.stats['num_rejected_steps']
                                    + sol2.stats['num_rejected_steps']),
            'seg1': sol1.stats,
            'seg2': sol2.stats,
        }

    z_out, xe_out, T_mat_out = rec_stitch(ys, t_photon_today, helium_per_h, n_h_today)

    _out = (z_out, xe_out, T_mat_out, _rec_status) if return_status else (z_out, xe_out, T_mat_out)
    if _return_stats:
        return _out, _final_stats
    return _out


def solve_recombination_history(bg, params, rec_rtol=1e-5, rec_atol=1e-8,
                          rec_max_steps=1_000_000, rec_solver='kvaerno5',
                          recombination='recfast',
                          controller_preset=None, recomb_split=None,
                          recomb_segscan=None, return_status=False):
    """Solve the ionisation history x_e(z) with RECFAST (default) or with the refitted RECFAST constants
    (recombination='recfast_he_fit', Lewis et al. 2026).

    recombination='recfast' (default); 'recfast_he_fit' swaps in the refit's
    Gaussian K corrections and He singlet exponent plus its helium-derivative rate correction (see
    _compute_recombination_impl).

    controller_preset : None | str | dict, optional
        Opt-in adaptive step-size controller/dt0 retune for the recombination solve. Default None.
        See `_resolve_controller_preset`.

    recomb_split : None | dict, optional
        Opt-in two-segment recombination solve. Default None.
        See `_resolve_recomb_split`.

    recomb_segscan : None | dict, optional. Opt-in fixed-step segmented-scan recombination solve.
        Default None. See `_resolve_recomb_segscan`.

    return_status : bool
        True appends the status of the adaptive solve(s) to the returned tuple (int32 scalar: 0 complete, 1 max_steps
        reached, 2 step size too small, 3 other failure); the arrays are NaN where it is not 0."""
    return _compute_recombination_impl(bg, params, rec_rtol, rec_atol,
                                       rec_max_steps, rec_solver, recombination,
                                       controller_preset, recomb_split=recomb_split,
                                       recomb_segscan=recomb_segscan, return_status=return_status)


_VIS_PEAK_HALF = 16      # least-squares parabola over 2*16+1 samples (dz = 0.25: z_star +- 4)


def _visibility_peak(visibility, z_arr, tau_arr, m=_VIS_PEAK_HALF):
    """(z_star, tau_star) at the visibility maximum: the vertex of a least-squares parabola over the 2m+1 samples
    around the grid argmax, in index units. It varies continuously with the parameters, unlike the bare grid argmax
    (piecewise constant, jumps of one grid step, ~0.06 Mpc). tau_star enters the shared-chi lensing weight
    W = 1/chi - 1/chi_star (C_L^pp derivatives). The 33-point fit has ~m^2 more curvature than a three-point parabola
    against the same sample noise (~1e-7). The vertex is clipped to half a grid step around the argmax, so it stays
    continuous when the argmax index changes."""
    n = visibility.shape[0]
    i = jnp.clip(jnp.argmax(visibility), m, n - 1 - m)
    x = jnp.arange(-m, m + 1, dtype=visibility.dtype)
    y = jax.lax.dynamic_slice(visibility, (i - m,), (2 * m + 1,))
    sx2 = jnp.sum(x**2); sx4 = jnp.sum(x**4); npt = 2 * m + 1
    b = jnp.sum(x * y) / sx2
    c = (jnp.sum(x**2 * y) - sx2 / npt * jnp.sum(y)) / (sx4 - sx2**2 / npt)
    safe = jnp.where(c < 0.0, c, -1.0)
    d = jnp.clip(jnp.where(c < 0.0, -b / (2.0 * safe), 0.0), -0.5, 0.5)
    up = d >= 0.0
    z_star = z_arr[i] + d * jnp.where(up, z_arr[i + 1] - z_arr[i], z_arr[i] - z_arr[i - 1])
    tau_star = tau_arr[i] + d * jnp.where(up, tau_arr[i + 1] - tau_arr[i], tau_arr[i] - tau_arr[i - 1])
    return z_star, tau_star


def _fwhm_left_right_traceable(visibility, tau_arr, peak_idx):
    """Conformal times at which the visibility falls to half its peak value, on the left and on the right of the peak.

    Cutting the arrays at `peak_idx` would give them a data-dependent length, which cannot be traced because
    `peak_idx` is itself a traced value. Each flank is therefore kept at full length, with every entry on the
    far side of the peak overwritten by a sentinel equal to twice the peak value. The half level is below the sentinel,
    so it never crosses it, and what is left of each flank is monotone and can be interpolated directly.

    Returns (tau_left, tau_right). delta_tau_rec is then (tau_right - tau_left) / fwhm_over_sigma,
    with fwhm_over_sigma = 2 sqrt(2 ln 2).
    """
    n_pts = visibility.shape[0]
    peak_val = visibility[peak_idx]
    half_level = peak_val / 2.0
    sentinel = peak_val * 2.0      # above the peak value, so half_level can never cross it
    i_arr = jnp.arange(n_pts)

    # Left flank: visibility rises from 0 to the peak over indices 0..peak_idx. Entries after the peak are
    # set to the sentinel so that the abscissa stays monotone non-decreasing.
    left_xp = jnp.where(i_arr <= peak_idx, visibility, sentinel)
    tau_left = _interp_sw(half_level, left_xp, tau_arr)

    # Right flank: visibility falls from the peak to ~0 over indices peak_idx..n_pts-1. Entries before the peak
    # become the sentinel; flipping both arrays gives a non-decreasing abscissa with tau in lockstep.
    right_xp = jnp.flip(jnp.where(i_arr >= peak_idx, visibility, sentinel))
    tau_right = _interp_sw(half_level, right_xp, jnp.flip(tau_arr))

    return tau_left, tau_right


# ---------------------------------------------------------------------------------------------
# Reionization: a single tanh model of x_e(z)
# ---------------------------------------------------------------------------------------------
#
# The concrete numpy path and the traced jnp path of the thermodynamics both read this one definition, so they
# cannot drift apart. The four tanh shape knobs (delta_zrei, helium_redshift, helium_delta_redshift,
# reion_exponent) come from `params` through _reion_knobs, and the formula lives in _xe_reion alone.

def _reion_knobs(params):
    """Extract the four reion shape knobs from `params` (neutral defaults).

    Returns (exp_re, delta_z, he_z, he_dz, he_zstart). The window-start rule
    he_zstart = he_z + 5*he_dz. Defaults are
    the neutral values (1.5 / 0.5 / 3.5 / 0.4).
    """
    exp_re = params.get('reion_exponent', 1.5)
    delta_z = params.get('delta_zrei', 0.5)
    he_z = params.get('helium_redshift', 3.5)
    he_dz = params.get('helium_delta_redshift', 0.4)
    if exp_re is None:
        exp_re = 1.5
    if delta_z is None:
        delta_z = 0.5
    if he_z is None:
        he_z = 3.5
    if he_dz is None:
        he_dz = 0.4
    he_zstart = he_z + 5 * he_dz
    return exp_re, delta_z, he_z, he_dz, he_zstart


def _xe_reion(xp, z_eval, z_re, x_e_freeze, f_re, f_He, knobs):
    """Tanh reionization history x_e(z): a hydrogen step, the first helium step and the HeII step.

    The same formula serves the numpy (xp=np) and the jnp (xp=jnp) paths, so the two cannot disagree.

    Parameters
    ----------
    xp : module
        numpy (concrete path) or jax.numpy (traced path).
    z_eval : array_like
        Redshift(s) at which to evaluate x_e.
    z_re : scalar
        Hydrogen reionization midpoint redshift.
    x_e_freeze : scalar
        Residual (post-recombination) x_e at the window start, the tanh floor.
    f_re : scalar
        Full-ionization plateau (1 + f_He) for H + first He.
    f_He : scalar
        Helium number fraction (for the HeII tanh amplitude).
    knobs : tuple
        (exp_re, delta_z, he_z, he_dz, he_zstart) from _reion_knobs.

    The width is specified in z-space (delta_z) but applied in the
    y=(1+z)^exp window: window_var_delta = exp*(1+z_re)^(exp-1)*delta_z.
    At exp=1.5 this is 1.5*(1+z_re)^0.5*delta_z.
    """
    exp_re, delta_z, he_z, he_dz, he_zstart = knobs
    window_var_mid = (1 + z_re) ** exp_re
    window_var_delta = exp_re * (1 + z_re) ** (exp_re - 1) * delta_z
    xod = xp.clip((window_var_mid - (1 + z_eval) ** exp_re) / window_var_delta, -100, 100)
    plateau_gap = f_re - x_e_freeze
    h_rise = plateau_gap * (xp.tanh(xod) + 1) / 2
    x_H_reion = h_rise + x_e_freeze
    he_offset = he_z - z_eval
    he_arg = xp.clip(he_offset / he_dz, -100, 100)
    he_rise = f_He * (xp.tanh(he_arg) + 1) / 2
    he_part = xp.where(z_eval < he_zstart, he_rise, 0.0)
    return x_H_reion + he_part


# Fixed reionization window, shared by the eager and the traced path of compute_thermodynamics.
_REION_WIN_Z_HI = 35.0     # covers the z_re bisection range [2, 30] plus 8 dz, and helium reionization (z ~ 3.5)
_REION_WIN_DZ = 0.025      # 20 nodes per tanh width (dz = 0.5); the coarse recombination grid has 2
_REION_WIN_NODES = np.linspace(_REION_WIN_Z_HI, 0.0, int(round(_REION_WIN_Z_HI / _REION_WIN_DZ)) + 1)
_COARSE_Z = np.linspace(10000.0, 0.0, 40001)      # solve_recombination_history's grid (z_start, z_end, nz = 40000)
_COARSE_TAIL = int(round(_REION_WIN_Z_HI / (_COARSE_Z[0] - _COARSE_Z[1]))) + 1   # coarse points with z <= 35
if not (_COARSE_Z[-_COARSE_TAIL] == _REION_WIN_Z_HI and _COARSE_Z[-_COARSE_TAIL - 1] > _REION_WIN_Z_HI):
    raise AssertionError
_WIN_IDX = np.searchsorted(_COARSE_Z[::-1], _REION_WIN_NODES, side='right').astype(np.int32)   # _REION_LOOPFREE
_Z_CANON_UP = np.concatenate([_COARSE_Z[:-_COARSE_TAIL], _REION_WIN_NODES])[::-1].copy()       # the windowed grid, ascending
_Z_CANON_TABLE = _bucket_table(_Z_CANON_UP)


def _reion_fixed_window(z_arr, xe_arr, Tmat_rec):
    """Replace the coarse points with z <= _REION_WIN_Z_HI by the fixed dense nodes _REION_WIN_NODES, at fixed
    indices (static shape, no sort, no parameter-dependent node). x_e (recombination, before the reionization model
    is applied) and T_mat are interpolated linearly in z. A grid
    other than the canonical 40001-point one (recomb_data supplied, other solvers) is returned unchanged."""
    if z_arr.shape[0] != _COARSE_Z.shape[0]:
        return z_arr, xe_arr, Tmat_rec
    if not isinstance(z_arr, jax.core.Tracer):
        if not (np.array_equal(np.asarray(z_arr), _COARSE_Z)):
            raise AssertionError("unexpected recombination z grid")
    zc_up = jnp.asarray(_COARSE_Z[::-1])
    zw = jnp.asarray(_REION_WIN_NODES)
    xe = jnp.asarray(xe_arr); T = jnp.asarray(Tmat_rec)
    if _REION_LOOPFREE:     # nodes and grid are constants: the index of jnp.interp's searchsorted, computed once (numpy)
        xe_w = _interp_at(jnp.asarray(_WIN_IDX), zw, zc_up, xe[::-1])
        T_w = _interp_at(jnp.asarray(_WIN_IDX), zw, zc_up, T[::-1])
    else:
        xe_w = jnp.interp(zw, zc_up, xe[::-1])
        T_w = jnp.interp(zw, zc_up, T[::-1])
    n = _COARSE_TAIL
    return (jnp.concatenate([jnp.asarray(_COARSE_Z[:-n]), zw]), jnp.concatenate([xe[:-n], xe_w]),
            jnp.concatenate([T[:-n], T_w]))


def _reion_window_start(z_re, delta_z):
    """Window start z for the freeze-out interpolation / dense-grid edge.

    Window start: z_re + 8*delta_z. Threaded through delta_z so the
    refined grid auto-tracks a non-default reion width.
    """
    return z_re + 8 * delta_z


# Reionization is switched off below the threshold: when the input optical depth is < 0.001, or the input
# redshift is < 0.001, x_e is the recombination history alone. Above the threshold every output is unchanged (jnp.where
# selects exactly).
_REION_OFF_BELOW = 1e-3
_REION_STANDIN_TAU = 0.0544   # target of the root find on the switched-off branch


MASSIVE_SEGSCAN_TANGENT_MESSAGE = "This configuration is not available in this release."


@jax.custom_jvp
def _massive_segscan_guard(z_arr, xe_arr, tmat_arr):
    return z_arr, xe_arr, tmat_arr


@_massive_segscan_guard.defjvp
def _massive_segscan_guard_jvp(primals, tangents):
    raise ValueError(MASSIVE_SEGSCAN_TANGENT_MESSAGE)


def _massive_neutrinos_for_guard(params):
    """True when the neutrinos may be massive: num_massive_nu > 0 and mnu is not a concrete 0 (a traced mnu counts as
    massive, since its value cannot be read)."""
    if int(params.get('num_massive_nu', 1)) <= 0:
        return False
    mnu = params.get('mnu', 0.0)
    if isinstance(mnu, jax.core.Tracer):
        return True
    return bool(float(mnu) > 0.0)


def _reion_tau_integral(xe_of_z, z_re, z_top, bg):
    """Optical depth accumulated by the reionised gas below z_top: the 128-point Gauss-Legendre integral over
    0 < z < z_top of x_e(z) akthom dtau/da, with a = 1 / (1 + z) and x_e from `xe_of_z(z, z_re)`."""
    def kdot_integrand(zz):
        return xe_of_z(zz, z_re) * bg['akthom'] * dtauda(1.0 / (1 + zz), bg)
    return gauss_legendre_quad(kdot_integrand, 0.0, z_top)


def _ascending_in_z(z_arr, xe_arr):
    """Return (z, x_e) with both tables turned around so that z ascends, as the interpolation routines expect."""
    return z_arr[::-1], xe_arr[::-1]


def _baryon_sound_speed_sq(bg, Tmat_rec, a_arr, xe_arr):
    """Baryon sound speed squared on the thermodynamics grid,

        c_s,b^2 = k_B T_m / (mu m_H c^2) * (1 - s / 3),   s = d ln T_m / d ln a,

    where the mean molecular weight mu depends on the helium fraction and on x_e. The slope s comes from central
    differences on the non-uniform grid (one-sided at the two end points); jnp.gradient cannot take a non-uniform
    spacing."""
    ln_T = jnp.log(jnp.maximum(Tmat_rec, 1e-30))
    ln_a = jnp.log(a_arr)
    slope = jnp.zeros_like(ln_T)
    slope = slope.at[1:-1].set((ln_T[2:] - ln_T[:-2]) / (ln_a[2:] - ln_a[:-2]))
    slope = slope.at[0].set((ln_T[1] - ln_T[0]) / (ln_a[1] - ln_a[0]))
    slope = slope.at[-1].set((ln_T[-1] - ln_T[-2]) / (ln_a[-1] - ln_a[-2]))
    mu_factor = 1.0 - 0.75 * bg['Y_He'] + (1.0 - bg['Y_He']) * xe_arr
    barssc = barssc0 * mu_factor
    damping = 1.0 - slope / 3.0
    return jnp.maximum(barssc * Tmat_rec * damping, 0.0)


def compute_thermodynamics(bg, params, recomb_data=None, z_re_fixed=None,
                           return_xe_on=None,
                           input_tau_reion=True, controller_preset=None,
                           recomb_split=None, recomb_segscan=None,
                           recomb_precision='default', *,
                           tag_provenance=False, raise_on_failure=True):
    """Assemble the thermal-history tables: opacity, optical depth and visibility function.

    The visibility function is g(eta) = kappa_dot * e^{-tau}. It is the probability density, in conformal time, for
    a photon seen today to have scattered for the last time at eta. The position of its maximum marks the last
    scattering surface. The width of the peak is the thickness of that surface, and the finite thickness is what
    damps the small-scale anisotropies by photon diffusion.

    Parameters
    ----------
    recomb_data : tuple (z_arr, xe_arr, Tmat_arr), optional
        Precomputed recombination history. If None, solve_recombination_history is
        called (inputs must be concrete). To use traced inputs, pass recomb_data.
    z_re_fixed : float, optional
        Fixed reionization redshift.
    return_xe_on : array_like, optional
        If provided, interpolate the final X_e(z) array onto this z-grid and
        add ``"Xe_on_z": ndarray`` to the returned dict. Default None (no-op).
        Read-only addition; no behaviour changes when absent.
    input_tau_reion : bool, optional
        Reionization input switch (optical depth as the input).
        Default True:
          * True  — input is ``params['tau_reion']``; ``z_re`` is inferred by the
            bisection + implicit-function-theorem Newton shoot. ``z_reion`` ignored.
          * False — input is ``params['z_reion']``; ``z_re = z_reion`` is used
            directly and no root find is made; the
            output ``tau_reion`` is the forward optical-depth integral at ``z_re``.
            If ``z_reion`` is None it is derived from ``tau_reion`` (so the z-input
            branch at the default reproduces the tau-input branch at the default).
        This is a static (build-time) Python branch, not a traced lax.cond; it enters the
        source-cache key (a model choice).
    controller_preset : None | str | dict, optional
        Opt-in retune of the recombination Kvaerno5 solve (passing a
        controller_preset keeps the adaptive path — see recomb_precision).
        Forwarded to solve_recombination_history when
        recomb_data is None; ignored when recomb_data is supplied (there is no live solve to retune). Default None uses the default controller.
        See `gravitax.thermodynamics._resolve_controller_preset` for the accepted
        preset names / override-dict schema.
    recomb_split : None | dict, optional        Opt-in two-segment recombination solve (see `_resolve_recomb_split`). Forwarded to
        solve_recombination_history when recomb_data is None; ignored when recomb_data is supplied
        (there is no live solve to split). Default None.
    recomb_segscan : None | dict, optional. Validated via `_resolve_recomb_segscan` ({'n_segments',
        'z_saha_end'}). Default None. Opt-in fixed-step
        segmented-scan recombination solve (see `_resolve_recomb_segscan` /
        `_compute_recombination_impl`'s docstring for the full mechanism). Forwarded to
        solve_recombination_history when recomb_data is None; ignored when recomb_data is
        supplied (there is no live solve to segscan). Mutually exclusive with
        `recomb_split` (both non-None raises ValueError).
    recomb_precision : str, optional
        Selects the DEFAULT recombination solve when none of `recomb_segscan`,
        `recomb_split`, `recomb_data` is given:
        **'default'** -> the full-scan segscan (`CL_SAFE_RECOMB_SEGSCAN_FULL`).
        **'reference'** / **'high'** -> the adaptive Kvaerno5 solve. An explicit
        recomb_segscan / recomb_split / recomb_data keeps the adaptive behaviour.
        Mirrors the compute_cls precision='reference' setting.
    tag_provenance : bool, keyword-only, optional        Default **False**: the returned dict has the standard keys and PyTree type. When True, adds
        exactly one extra key, ``'_provenance'``, a plain dict recording the CALLER's
        construction OVERRIDES (``recomb_split``, ``recomb_segscan``,
        ``controller_preset``, ``z_re_fixed``, ``input_tau_reion``) --
        i.e. what the caller passed, not the value the default injects internally:
        ``recomb_segscan`` is recorded as ``None`` for a bare default (the caller did not
        override) even though the solve runs segscan. Purely additive/read-only.
    raise_on_failure : bool, keyword-only, optional
        Default True: an adaptive recombination solve that stops before the end of the integration raises RuntimeError
        when its status is a concrete array (not under jax.jit, jax.vmap or a derivative transform). False never raises;
        the tables are NaN and ``'solver_status'`` says why.

    The returned dict has the key ``'solver_status'``: a float64 scalar, 0.0 when the recombination solve completed,
    1.0 when it reached max_steps, 2.0 when its step size became too small, 3.0 for any other failure (always 0.0 for the
    fixed-step default and for a precomputed ``recomb_data``).
    """
    # The DEFAULT recombination is the full-scan segscan (CL_SAFE_RECOMB_SEGSCAN_FULL).
    # recomb_precision='reference'/'high' selects the adaptive solve. An explicit recomb_segscan / recomb_split,
    # precomputed recomb_data, or an explicit controller_preset (which retunes the ADAPTIVE
    # adaptive step-size controller -- meaningless for the fixed-step segscan, so setting it keeps the adaptive
    # solve, and its validation still fires) all keep the adaptive behaviour.
    lean = bool(params.get('_pk_lean', False))   # P(k)-route lean setup; absent = the full setup
    if recomb_precision not in ('default', 'reference', 'high'):
        raise ValueError(
            f"recomb_precision must be 'default', 'reference' or 'high'; got {recomb_precision!r}")
    # Snapshot what the CALLER passed before the default injects a value below. The
    # _provenance tag records caller overrides; the solve below uses the injected value.
    _prov_recomb_segscan = recomb_segscan
    if (recomb_precision == 'default' and recomb_segscan is None and recomb_split is None
            and recomb_data is None and controller_preset is None):
        recomb_segscan = dict(CL_SAFE_RECOMB_SEGSCAN_FULL)

    # Recombination history: precomputed and passed in, OR computed here.
    # solve_recombination_history is JAX-traceable (RECFAST equations),
    # so the else branch is differentiable too.
    if recomb_data is not None:
        z_arr, xe_arr, Tmat_rec = recomb_data
        _rec_status = jnp.int32(0)
    else:
        z_arr, xe_arr, Tmat_rec, _rec_status = solve_recombination_history(
            bg, params, recombination=params.get('recombination', 'recfast'),
            controller_preset=controller_preset,
            recomb_split=recomb_split, recomb_segscan=recomb_segscan, return_status=True)
        # Only traced histories can carry a derivative: the concrete path is left untouched.
        if (recomb_segscan is not None and _massive_neutrinos_for_guard(params)
                and any(isinstance(x, jax.core.Tracer) for x in (z_arr, xe_arr, Tmat_rec))):
            z_arr, xe_arr, Tmat_rec = _massive_segscan_guard(z_arr, xe_arr, Tmat_rec)

    # Detect whether we're under a JAX trace (differentiation/jit). Concrete callers take the numpy
    # bisection + grid-refinement path below. Traced callers take the JAX-native path: skip the
    # data-dependent numpy bisection/refinement and use the existing traced bisection+Newton
    # block further down.
    _is_tracing = (
        any(isinstance(v, jax.core.Tracer) for v in bg.values())
        or any(isinstance(v, jax.core.Tracer) for v in params.values())
    )

    # Add reionisation: tanh model. The four shape knobs flow from params
    # via the shared _reion_knobs / _xe_reion helpers so the concrete
    # and traced paths cannot drift. Neutral defaults are the unmodified model.
    f_He = bg['f_He']
    _knobs = _reion_knobs(params)
    exp_re, delta_z, he_reion_z, he_reion_dz, he_reion_zstart = _knobs
    f_re = 1.0 + f_He   # plateau value: fully ionised hydrogen plus singly ionised helium

    # Reionization window: ONE construction for the eager and the traced path, smooth in the
    # parameters. Both paths replace the coarse points with z <= _REION_WIN_Z_HI by FIXED dense nodes at fixed indices (see
    # _reion_fixed_window): no node depends on the parameters and none reorders.
    _canon_grid = z_arr.shape[0] == _COARSE_Z.shape[0]      # the window below then makes z_arr = _Z_CANON_UP[::-1] exactly
    z_arr, xe_arr, Tmat_rec = _reion_fixed_window(z_arr, xe_arr, Tmat_rec)

    # Reionisation model applied to the grid (JAX-traceable for gradient through
    # tau_reion / the four shape knobs). Uses the SHARED _xe_reion helper so the
    # traced jnp path can never drift from the concrete numpy path.
    z_up, xe_up = _ascending_in_z(z_arr, xe_arr)    # the interpolations below need ascending z

    def xe_reionised(z_eval, z_re):
        """x_e(z) once reionization is on: the hydrogen tanh plus the helium tanh. JAX-traceable."""
        z_win_top = _reion_window_start(z_re, delta_z)
        if _REION_LOOPFREE:     # same bracketing index as the searchsorted inside jnp.interp, without a while loop
            i_fr = (_bucket_searchsorted_right(z_up, z_win_top, _Z_CANON_TABLE) if _canon_grid
                    else jnp.searchsorted(z_up, z_win_top, side='right', method='compare_all'))
            x_e_freeze = _interp_at(i_fr, z_win_top, z_up, xe_up)
        else:
            x_e_freeze = jnp.interp(z_win_top, z_up, xe_up)
        return _xe_reion(jnp, z_eval, z_re, x_e_freeze, f_re, f_He, _knobs)

    # Reionization optical depth for a given z_re (forward evaluation, fully differentiable).
    def reion_tau_at(z_re):
        z_win_top = _reion_window_start(z_re, delta_z)
        if _REION_LOOPFREE:     # the ln rho_nu spline inside dtauda is read on its uniform ln a knots (see tabulate_background): no search loop
            with _spline_mod.search_method('near_uniform'):
                return _reion_tau_integral(xe_reionised, z_re, z_win_top, bg)
        return _reion_tau_integral(xe_reionised, z_re, z_win_top, bg)

    if not input_tau_reion:
        # z-input branch: z_re = z_reion directly (differentiable pass-through, NO
        # root find), and the output tau_reion is the forward integral. If z_reion
        # is None, derive it from tau_reion (default-agreement).
        z_given = params.get('z_reion', None)
        if z_given is None:
            # derive once via the traced bisection on tau (rare path: z-input with
            # an unset z_reion). Falls through to the tau-arm machinery below.
            input_tau_for_derive = True
        else:
            input_tau_for_derive = False
            z_re = jnp.asarray(z_given, dtype=jnp.float64)
            reion_on = z_re >= _REION_OFF_BELOW
    else:
        input_tau_for_derive = True

    if input_tau_for_derive:
        # tau-input branch: JAX-traced bisection for z_re (gradient through tau_reion).
        reion_on = params['tau_reion'] >= _REION_OFF_BELOW
        tau_goal = jnp.where(reion_on, params['tau_reion'], _REION_STANDIN_TAU)

        def tau_gap_at(z_re):
            return reion_tau_at(z_re) - tau_goal

        def _bisect_step(state):
            a_bis, b_bis, fa, _ = state
            mid = 0.5 * (a_bis + b_bis)
            fm = tau_gap_at(mid)
            a_new = jnp.where(fa * fm < 0, a_bis, mid)
            b_new = jnp.where(fa * fm < 0, mid, b_bis)
            fa_new = jnp.where(fa * fm < 0, fa, fm)
            fb_new = jnp.where(fa * fm < 0, fm, b_bis)
            return (a_new, b_new, fa_new, fb_new)

        f_low = tau_gap_at(jnp.float64(2.0))
        f_high = tau_gap_at(jnp.float64(30.0))
        init_state = (jnp.float64(2.0), jnp.float64(30.0), f_low, f_high)
        if _REION_ROOT == 'grid_newton':
            # Vectorised bracket + Newton (opt-in): tau(z_re) on _REION_ROOT_K points of [2, 30] at once,
            # the first sign change brackets the root, linear interpolation inside it, then _REION_ROOT_NEWTON Newton
            # steps with the exact derivative (clipped to the bracket). 1 + 2 x _REION_ROOT_NEWTON sequential
            # quadratures instead of 60; the root agrees with the bisection's to round-off (both reach the floating-
            # point root).
            zg = jnp.linspace(2.0, 30.0, _REION_ROOT_K)
            fg = jax.vmap(tau_gap_at)(zg)
            kb = jnp.argmax(fg[:-1] * fg[1:] <= 0)
            za, zb, fa, fb = zg[kb], zg[kb + 1], fg[kb], fg[kb + 1]
            z_n = jnp.clip(za - fa * (zb - za) / jnp.where(fb != fa, fb - fa, 1.0), za, zb)
            for _ in range(_REION_ROOT_NEWTON):
                f_n, df_n = jax.jvp(tau_gap_at, (z_n,), (jnp.ones_like(z_n),))
                z_n = jnp.clip(z_n - f_n / jnp.where(df_n != 0, df_n, 1.0), za, zb)
            z_re_bisect = z_n
        else:
            final_state = jax.lax.fori_loop(0, 60, lambda i, s: _bisect_step(s), init_state)
            z_re_bisect = 0.5 * (final_state[0] + final_state[1])

        # Newton correction for correct gradients via the implicit function theorem.
        # The Newton step uses the implicit function theorem:
        # dz_re/d(param) = -(df/dparam) / (df/dz_re).
        z_re_sg = jax.lax.stop_gradient(z_re_bisect)
        f_at_root = tau_gap_at(z_re_sg)
        # df/dz is computed exactly.
        df_dz = jax.lax.stop_gradient(jax.jvp(tau_gap_at, (z_re_sg,), (jnp.ones_like(z_re_sg),))[1])
        z_re = z_re_sg - f_at_root / df_dz

    # params['reionization'] = False (opt-in, a static Python bool): x_e stays the recombination history.
    # Default True: unchanged.
    if params.get('reionization', True) is False:
        xe_final = xe_arr
    else:
        xe_final = jnp.where(reion_on, jnp.maximum(xe_reionised(z_arr, z_re), xe_arr), xe_arr)

    # From the redshift grid to scale factor and conformal time, then the thermal-history quantities.
    a_arr = 1.0 / (1 + z_arr)
    # Conformal time eta(a), increasing along the array. One cumulative piecewise Gauss-Legendre integral takes the
    # place of a 128-point quadrature at every grid point.
    tau_arr = conformal_time_cumulative(a_arr, bg)                   # conformal time by one cumulative integral

    # Opacity in c = 1 units: kappa_dot = d tau_optical / d eta = x_e n_H sigma_T / a^2 = x_e akthom / a^2
    akthom_xe = xe_final * bg['akthom']
    opacity = akthom_xe / a_arr**2

    if lean:
        # Lean setup (params['_pk_lean']; absent = the else branch below): the P(k) route needs only opacity, c_s^2 and tau_arr, so no optical depth, exp(-kappa), visibility, drag.
        thermo = {
            'tau_arr': tau_arr,
            'opacity': opacity,
            'xe': xe_final,
            'Tmat': Tmat_rec,
            'a_arr': a_arr,
            'z_arr': z_arr,
            'z_reion': jnp.where(reion_on, z_re, 0.0),
            'reion_optical_depth': jnp.where(reion_on, reion_tau_at(z_re), 0.0),
        }
    else:
        # Optical depth: tau(eta) = int_eta^eta0 kappa_dot d_eta' (integrated from eta to today)
        # Cumulative trapezoid (JAX-traceable)
        op_rev = jnp.flip(opacity)
        tau_rev = jnp.flip(tau_arr)
        dx = jnp.diff(tau_rev)
        mid_vals = 0.5 * (op_rev[:-1] + op_rev[1:])
        tau_optical = -jnp.flip(jnp.concatenate([jnp.zeros(1), jnp.cumsum(mid_vals * dx)]))

        # Compton-drag optical depth: dtau_drag/deta = kappa_dot / R, where R = 3*rho_b/(4*rho_gamma).
        # bg['grhob'] / bg['grhog'] are 8piG*rho at z=0; rho_b ~ a^-3, rho_gamma ~ a^-4, so
        # R(a) = (3/4) * (rho_b(0) / rho_gamma(0)) * a. Drag epoch is the BAO-imprint
        # epoch and is the right reference for the matter-power BAO scale.
        R_arr_drag = 0.75 * (bg['grhob'] / bg['grhog']) * a_arr
        drag_ratio = opacity / R_arr_drag
        op_drag_rev = jnp.flip(drag_ratio)
        drag_pair_sum = op_drag_rev[:-1] + op_drag_rev[1:]
        drag_cum = jnp.cumsum(0.5 * drag_pair_sum * dx)
        tau_drag_optical = -jnp.flip(jnp.concatenate([jnp.zeros(1), drag_cum]))

        # Visibility function: g(eta) = kappa_dot * exp(-tau)
        neg_tau = -tau_optical
        trans_arr = jnp.exp(neg_tau)
        visibility = opacity * trans_arr

        # Drag epoch: z where τ_drag crosses 1 (going from low z to high z).
        drag_idx = jnp.argmin(jnp.abs(tau_drag_optical - 1.0))
        z_drag = z_arr[drag_idx]
        tau_drag = tau_arr[drag_idx]

        # The dict starts with the tabulated arrays; the spline interpolators and the derived scalars are
        # added to it further down. The grid runs along tau_arr, which increases.
        thermo = {
            # redshift, scale factor and conformal time on the common grid
            'tau_arr': tau_arr,
            'a_arr': a_arr,
            'z_arr': z_arr,
            # ionisation fraction and matter temperature
            'xe': xe_final,
            'Tmat': Tmat_rec,           # matter temperature
            # scattering tables
            'opacity': opacity,                    # kappa_dot(eta)
            'tau_optical': tau_optical,            # optical depth tau(eta)
            'exptau': trans_arr,                   # e^{-tau}
            'visibility': visibility,              # g(eta) = kappa_dot * e^{-tau}
            'tau_drag_optical': tau_drag_optical,  # drag optical depth tau_drag(eta)
            # epochs: baryon drag and reionization
            'z_drag': z_drag,            # baryon drag epoch (BAO-imprint epoch)
            'tau_drag': tau_drag,        # conformal time at z_drag
            'z_reion': jnp.where(reion_on, z_re, 0.0),   # 0 when reionization is switched off
            # Reionization OPTICAL DEPTH at z_re. In the tau-input branch this
            # equals params['tau_reion'] by construction; in the z-input branch it is the
            # forward integral at the supplied z_reion. This is the clean tau<->z
            # round-trip handle (NB the separate 'tau_reion' key below is CONFORMAL TIME
            # at z_re). 0 when switched off.
            'reion_optical_depth': jnp.where(reion_on, reion_tau_at(z_re), 0.0),
        }

    # Baryon sound speed on the grid (definition in _baryon_sound_speed_sq).
    def _cs2_b_of():
        return _baryon_sound_speed_sq(bg, Tmat_rec, a_arr, xe_arr)

    if lean:
        if not (not _SHARED_KNOT_SPLINES):
            raise AssertionError
        thermo['opacity_interp'] = CubicSpline(tau_arr, opacity)
    else:
        # JAX-native cubic spline interpolators for key quantities
        if _SHARED_KNOT_SPLINES:
            # One tridiagonal solve for the four splines on tau_arr (opacity, exp(-tau), visibility, and c_s^2, which
            # tabulate_perturbation_inputs would otherwise build itself): 'cs2_b_interp' is the extra key it reads.
            (thermo['opacity_interp'], thermo['exptau_interp'], thermo['visibility_interp'],
             thermo['cs2_b_interp']) = CubicSpline.shared_knots(tau_arr, [opacity, trans_arr, visibility, _cs2_b_of()])
        else:
            thermo['opacity_interp'] = CubicSpline(tau_arr, opacity)
            thermo['exptau_interp'] = CubicSpline(tau_arr, trans_arr)
            thermo['visibility_interp'] = CubicSpline(tau_arr, visibility)

        # Visibility function derivatives g'(τ), g''(τ) for the source functions.
        # Computed via successive spline differentiation (stable, no cancellation issues).
        # Uses jax.vmap for JIT compatibility (no Python list comp / float() casts).
        tau_arr_jax = jnp.asarray(tau_arr)
        vis_spline = thermo['visibility_interp']
        vis_prime = jax.vmap(vis_spline.derivative)(tau_arr_jax)
        thermo['visibility_prime'] = vis_prime
        thermo['visibility_prime_interp'] = CubicSpline(tau_arr_jax, vis_prime)

        vis_pprime = jax.vmap(thermo['visibility_prime_interp'].derivative)(tau_arr_jax)
        thermo['visibility_pprime'] = vis_pprime
        thermo['visibility_pprime_interp'] = CubicSpline(tau_arr_jax, vis_pprime)

        # Opacity derivative κ'(τ) for polarization source terms
        opacity_spline = thermo['opacity_interp']
        opacity_prime = jax.vmap(opacity_spline.derivative)(tau_arr_jax)
        thermo['opacity_prime'] = opacity_prime
        thermo['opacity_prime_interp'] = CubicSpline(tau_arr_jax, opacity_prime)

    cs2_b = _cs2_b_of()
    thermo['cs2_b'] = cs2_b

    # --- Derived quantities that the optimal grid construction reads (z_star, tau_star, r_s, k_D, delta_tau_*) ---
    # The block avoids float() casts, dynamic slicing and data-dependent shapes, so it runs under jit, vmap and
    # differentiation. It is evaluated for every caller, whether or not recomb_data was supplied (a hoisted solve passes
    # recomb_data), so the returned dict always carries r_s, k_D and delta_tau_rec. 
    if lean:
        pass                              # no z_star / tau_star / r_s / k_D / delta_tau_*: the P(k) route does not read them
    elif True:
        peak_idx = jnp.argmax(visibility)
        thermo['z_star'], thermo['tau_star'] = _visibility_peak(visibility, z_arr, tau_arr)

        z_pk = thermo['z_star']
        a_peak = 1.0 / (1.0 + z_pk)
        thermo['r_s'] = sound_horizon(a_peak, bg)
        two_ln2 = 2.0 * jnp.log(2.0)
        fwhm_over_sigma = 2.0 * jnp.sqrt(two_ln2)

        # Damping scale k_D: trapezoid rule on 5000 scale-factor points up to the visibility peak. No float() casts:
        # jnp.linspace takes jnp scalars as well as Python floats.
        a_first = a_arr[0]
        a_grid = jnp.linspace(a_first, a_peak, 5000)
        r_numer = 0.75 * bg['grhob'] * a_grid
        baryon_ratio = r_numer / bg['grhog']
        xe_on_a = _interp_sw(a_grid, a_arr, xe_final)
        kappa_dot = jnp.maximum(xe_on_a * bg['akthom'] / a_grid**2, 1e-30)
        damp_num = baryon_ratio**2 + 16.0 * (1.0 + baryon_ratio) / 15.0
        damp_den = 6.0 * (1.0 + baryon_ratio)**2 * kappa_dot
        damp_integrand = damp_num / damp_den * dtauda(a_grid, bg)
        damp_area = jnp.trapezoid(damp_integrand, a_grid)
        thermo['k_D'] = 1.0 / jnp.sqrt(damp_area)

        # Half-maximum crossings through a traceable helper (no data-dependent slicing), so the chain rule works under
        # differentiation; on the concrete path the values are the same as with slicing.
        tau_left, tau_right = _fwhm_left_right_traceable(visibility, tau_arr, peak_idx)
        fwhm_tau = tau_right - tau_left
        thermo['delta_tau_rec'] = fwhm_tau / fwhm_over_sigma

        z_up_t = z_arr[::-1]
        tau_up_t = tau_arr[::-1]
        tau_at_reion = _interp_sw(z_re, z_up_t, tau_up_t)
        thermo['tau_reion'] = tau_at_reion
        thermo['delta_tau_reion'] = jnp.abs(
            _interp_sw(z_re + 6*delta_z, z_up_t, tau_up_t)
            - _interp_sw(jnp.maximum(0.01, z_re - 6*delta_z), z_up_t, tau_up_t)) / fwhm_over_sigma
    elif 'tau_star' not in thermo:
        # Traced path (no precomputed grid_constants): provide a minimal
        # tau_star/z_star via argmax(visibility) as the grid anchor (refined by _visibility_peak; the shared-chi
        # lensing weight differentiates through tau_star.)
        peak_idx = jnp.argmax(visibility)
        thermo['z_star'], thermo['tau_star'] = _visibility_peak(visibility, z_arr, tau_arr)

    # Optional: interpolate X_e onto a user-supplied z-grid.
    # Read-only addition — no behaviour change when return_xe_on is None.
    if return_xe_on is not None:
        z_query = np.asarray(return_xe_on)
        # z_arr is DECREASING (10000 → 0); np.interp requires increasing xp,
        # so reverse both arrays before interpolating.
        z_arr_np = np.asarray(z_arr)[::-1]
        xe_np = np.asarray(xe_final)[::-1]
        thermo['Xe_on_z'] = np.interp(z_query, z_arr_np, xe_np)

    # Provenance tag: opt-in, additive-only, exactly one extra key. Default False leaves the returned
    # PyTree shape untouched.
    if tag_provenance:
        thermo['_provenance'] = dict(
            recomb_split=recomb_split,
            # the CALLER's value, snapshotted before the default injection above -- see
            # _prov_recomb_segscan. A bare default records None here; an explicit recomb_segscan= records the caller's dict.
            recomb_segscan=_prov_recomb_segscan,
            controller_preset=controller_preset,
            z_re_fixed=z_re_fixed,
            input_tau_reion=input_tau_reion,
        )

    # Status of the recombination solve (0.0 complete, 1.0 max_steps reached, 2.0 step size too small, 3.0 other
    # failure), a float so that jax.jacfwd of the whole dict works. A concrete status other than 0 raises; under a jax
    # transformation the NaN tables stand and this says why.
    if raise_on_failure:
        _raise_if_failed(_rec_status, tracing=_is_tracing)
    thermo['solver_status'] = _worst_status(_rec_status)

    return thermo


# ---------------------------------------------------------------------------------------------
# Fast thermodynamics in two phases: A (concrete numpy) and B (jit-compiled)
# ---------------------------------------------------------------------------------------------

def _bisect_zre_concrete(bg, params, z_arr, xe_arr, knobs=None):
    """Concrete bisection for reionization redshift (tau-input branch).

    Uses the SHARED _xe_reion helper (single source of truth) so the
    fast-path numpy bisection cannot drift from compute_thermodynamics' numpy and
    jnp paths. `knobs` is the (exp_re, delta_z, he_z, he_dz, he_zstart) tuple from
    _reion_knobs; if None it is read from `params`.
    """
    f_He = bg['f_He']
    if knobs is None:
        knobs = _reion_knobs(params)
    exp_re, delta_z, he_reion_z, he_reion_dz, he_reion_zstart = knobs

    z_rev_c = np.asarray(z_arr)[::-1]
    xe_rev_c = np.asarray(xe_arr)[::-1]
    f_He_c = float(np.asarray(f_He))
    akthom_c = float(np.asarray(bg['akthom']))

    def build_reion_xe_c(z_eval, z_re):
        z_win_top = _reion_window_start(z_re, delta_z)
        x_e_freeze = np.interp(z_win_top, z_rev_c, xe_rev_c)
        return _xe_reion(np, z_eval, z_re, x_e_freeze,
                         1.0 + f_He_c, f_He_c, knobs)

    def compute_reion_tau_c(z_re):
        z_win_top = _reion_window_start(z_re, delta_z)
        bg_c_local = {k: float(np.asarray(v)) if hasattr(v, 'shape') and np.asarray(v).ndim == 0 else v
                      for k, v in bg.items()}
        def kdot_integrand(zz):
            rho_a2 = grhoa2(1.0 / (1 + zz), bg_c_local)
            return build_reion_xe_c(zz, z_re) * akthom_c * np.sqrt(3.0 / rho_a2)
        mid = 0.5 * z_win_top; half = 0.5 * z_win_top
        t = mid + half * GL_NODES_128_NP
        return half * np.dot(GL_WEIGHTS_128_NP, kdot_integrand(t))

    target_tau = float(np.asarray(params['tau_reion']))
    a_bis, b_bis = 2.0, 30.0
    fa = compute_reion_tau_c(a_bis) - target_tau
    for _ in range(100):
        mid_val = 0.5 * (a_bis + b_bis)
        fm = compute_reion_tau_c(mid_val) - target_tau
        if abs(fm) < 1e-12 or (b_bis - a_bis) < 1e-10:
            break
        if fa * fm < 0:
            b_bis = mid_val
        else:
            a_bis, fa = mid_val, fm
    return 0.5 * (a_bis + b_bis)


def _interp_on_descending(z_query, z_grid, values):
    """np.interp for descending grids: z_query and z_grid run from high z to low z, and so does the result."""
    return np.interp(z_query[::-1], z_grid[::-1], values[::-1])[::-1]


def _build_refined_grid(z_arr, xe_arr, Tmat_rec, z_re, n_subsample=0, delta_z=0.5):
    """Build a refined z grid with dense sampling around reionization.

    Parameters
    ----------
    n_subsample : int
        If > 0, subsample the recombination grid to this many points
        (adaptive sampling) before adding reionization refinement.
        Use ~500 for fast_compile mode. 0 = no subsampling (default).
    delta_z : float
        Reionization width. The dense window is z_re +- 8*delta_z, so
        a non-default delta_z auto-widens/narrows the refined grid window.
    """
    half_win = 8 * delta_z
    z_reion_lo = max(0.01, z_re - half_win)
    z_reion_hi = z_re + half_win

    z_arr_np = np.asarray(z_arr)
    xe_arr_np = np.asarray(xe_arr)
    Tmat_arr_np = np.asarray(Tmat_rec)

    if n_subsample > 0 and len(z_arr_np) > n_subsample:
        # Adaptive subsampling: concentrate points at recombination
        # 10% early (z > 3000), 20% pre-recomb (1400-3000), 40% recomb (600-1400), 30% post
        n1 = max(int(n_subsample * 0.10), 5)
        n2 = max(int(n_subsample * 0.20), 10)
        n3 = max(int(n_subsample * 0.40), 20)
        n4 = n_subsample - n1 - n2 - n3
        z_sub = np.concatenate([
            np.geomspace(max(z_arr_np.max(), 1e4), 3000, n1, endpoint=False),
            np.geomspace(3000, 1400, n2, endpoint=False),
            np.geomspace(1400, 600, n3, endpoint=False),
            np.geomspace(600, max(z_arr_np.min(), 0.01), n4),
        ])
        z_sub = np.sort(z_sub)[::-1]
        # Carry x_e and T_mat over to the subsampled redshifts (both interpolations read the old grid)
        z_arr_np, xe_arr_np, Tmat_arr_np = (z_sub,
                                            _interp_on_descending(z_sub, z_arr_np, xe_arr_np),
                                            _interp_on_descending(z_sub, z_arr_np, Tmat_arr_np))

    n_fine = 200
    z_fine = np.linspace(z_reion_hi, z_reion_lo, n_fine)
    above = z_arr_np > z_reion_hi
    below = z_arr_np < z_reion_lo
    outside = above | below
    merged = np.concatenate([z_arr_np[outside], z_fine])
    z_out = np.sort(merged)[::-1]
    xe_out = _interp_on_descending(z_out, z_arr_np, xe_arr_np)
    T_out = _interp_on_descending(z_out, z_arr_np, Tmat_arr_np)
    return z_out, xe_out, T_out


def _compute_thermo_phase_b(bg, params, z_arr, xe_arr, Tmat_rec, z_re_fixed):
    """JIT-compilable Phase B: reionization + optical depth + visibility + splines.

    All inputs have fixed shapes. bg and params contain traced scalars.
    """
    f_He = bg['f_He']
    knobs = _reion_knobs(params)
    exp_re, delta_z, he_reion_z, he_reion_dz, he_reion_zstart = knobs
    f_re = 1.0 + f_He

    # Reionisation model (JAX-traceable), built on the shared _xe_reion helper.
    z_up, xe_up = _ascending_in_z(z_arr, xe_arr)

    def xe_reionised(z_eval, z_re):
        z_win_top = _reion_window_start(z_re, delta_z)
        x_e_freeze = jnp.interp(z_win_top, z_up, xe_up)
        return _xe_reion(jnp, z_eval, z_re, x_e_freeze, f_re, f_He, knobs)

    # z_re by traced bisection (gradients flow through tau_reion); reionization is switched off below the same
    # threshold as in compute_thermodynamics
    reion_on = params['tau_reion'] >= _REION_OFF_BELOW
    tau_goal = jnp.where(reion_on, params['tau_reion'], _REION_STANDIN_TAU)

    def reion_tau_at(z_re):
        z_win_top = _reion_window_start(z_re, delta_z)
        return _reion_tau_integral(xe_reionised, z_re, z_win_top, bg)

    def tau_gap_at(z_re):
        return reion_tau_at(z_re) - tau_goal

    def _bisect_step(state):
        a_bis, b_bis, fa, _ = state
        mid = 0.5 * (a_bis + b_bis)
        fm = tau_gap_at(mid)
        a_new = jnp.where(fa * fm < 0, a_bis, mid)
        b_new = jnp.where(fa * fm < 0, mid, b_bis)
        fa_new = jnp.where(fa * fm < 0, fa, fm)
        fb_new = jnp.where(fa * fm < 0, fm, b_bis)
        return (a_new, b_new, fa_new, fb_new)

    f_low = tau_gap_at(jnp.float64(2.0))
    f_high = tau_gap_at(jnp.float64(30.0))
    init_state = (jnp.float64(2.0), jnp.float64(30.0), f_low, f_high)
    final_state = jax.lax.fori_loop(0, 60, lambda i, s: _bisect_step(s), init_state)
    z_re_bisect = 0.5 * (final_state[0] + final_state[1])

    # Newton correction for gradients
    z_re_sg = jax.lax.stop_gradient(z_re_bisect)
    f_at_root = tau_gap_at(z_re_sg)
    dz = 0.01
    df_dz = jax.lax.stop_gradient(
        (tau_gap_at(z_re_sg + dz) - tau_gap_at(z_re_sg - dz)) / (2 * dz))
    z_re = z_re_sg - f_at_root / df_dz

    # params['reionization'] = False (opt-in, a static Python bool): x_e stays the recombination history.
    # Default True: unchanged.
    if params.get('reionization', True) is False:
        xe_final = xe_arr
    else:
        xe_final = jnp.where(reion_on, jnp.maximum(xe_reionised(z_arr, z_re), xe_arr), xe_arr)

    # Scale factor and conformal time on the grid
    a_arr = 1.0 / (1 + z_arr)
    eta_arr = conformal_time(a_arr, bg)

    # Opacity, optical depth, visibility
    akthom_xe = xe_final * bg['akthom']
    opacity = akthom_xe / a_arr**2
    op_rev = jnp.flip(opacity)
    tau_rev_arr = jnp.flip(eta_arr)
    dx = jnp.diff(tau_rev_arr)
    mid_vals = 0.5 * (op_rev[:-1] + op_rev[1:])
    tau_optical = -jnp.flip(jnp.concatenate([jnp.zeros(1), jnp.cumsum(mid_vals * dx)]))
    neg_tau = -tau_optical
    trans_arr = jnp.exp(neg_tau)
    visibility = opacity * trans_arr

    # Compton-drag optical depth (dτ_drag/dη = κ̇ / R) for drag-epoch finder.
    R_arr_drag = 0.75 * (bg['grhob'] / bg['grhog']) * a_arr
    drag_ratio = opacity / R_arr_drag
    op_drag_rev = jnp.flip(drag_ratio)
    drag_pair_sum = op_drag_rev[:-1] + op_drag_rev[1:]
    drag_cum = jnp.cumsum(0.5 * drag_pair_sum * dx)
    tau_drag_optical = -jnp.flip(jnp.concatenate([jnp.zeros(1), drag_cum]))
    drag_idx = jnp.argmin(jnp.abs(tau_drag_optical - 1.0))
    z_drag = z_arr[drag_idx]
    tau_drag = eta_arr[drag_idx]

    # Spline interpolators
    opacity_interp = CubicSpline(eta_arr, opacity)
    exptau_interp = CubicSpline(eta_arr, trans_arr)
    visibility_interp = CubicSpline(eta_arr, visibility)

    # Visibility derivatives via vmap (JIT-safe)
    vis_prime = jax.vmap(visibility_interp.derivative)(eta_arr)
    visibility_prime_interp = CubicSpline(eta_arr, vis_prime)
    vis_pprime = jax.vmap(visibility_prime_interp.derivative)(eta_arr)
    visibility_pprime_interp = CubicSpline(eta_arr, vis_pprime)
    opacity_prime_arr = jax.vmap(opacity_interp.derivative)(eta_arr)
    opacity_prime_interp = CubicSpline(eta_arr, opacity_prime_arr)

    # Baryon sound speed
    cs2_b = _baryon_sound_speed_sq(bg, Tmat_rec, a_arr, xe_arr)

    # Peak of the visibility function and the sound horizon there (jit-safe: no float() casts)
    z_star, tau_star = _visibility_peak(visibility, z_arr, eta_arr)
    a_peak = 1.0 / (1.0 + z_star)
    rs_peak = sound_horizon(a_peak, bg)

    return {
        # epochs and the sound horizon at the visibility peak
        'z_star': z_star, 'tau_star': tau_star, 'r_s': rs_peak,
        'z_drag': z_drag, 'tau_drag': tau_drag,
        'z_reion': jnp.where(reion_on, z_re, 0.0),
        # tables on the conformal-time grid
        'tau_arr': eta_arr, 'a_arr': a_arr, 'z_arr': z_arr,
        'xe': xe_final, 'Tmat': Tmat_rec, 'cs2_b': cs2_b,
        'opacity': opacity, 'opacity_prime': opacity_prime_arr,
        'tau_optical': tau_optical, 'tau_drag_optical': tau_drag_optical,
        'exptau': trans_arr,
        'visibility': visibility,
        'visibility_prime': vis_prime,
        'visibility_pprime': vis_pprime,
        # splines through those tables
        'opacity_interp': opacity_interp,
        'opacity_prime_interp': opacity_prime_interp,
        'exptau_interp': exptau_interp,
        'visibility_interp': visibility_interp,
        'visibility_prime_interp': visibility_prime_interp,
        'visibility_pprime_interp': visibility_pprime_interp,
    }


_compute_thermo_phase_b_jit = jax.jit(_compute_thermo_phase_b)

# Cache for Phase A results (RECFAST + grid construction)
_phase_a_cache = {}


def _phase_a_cache_key(bg, params):
    """Hash key from cosmological parameters that affect recombination."""
    import hashlib
    # Only parameters that affect RECFAST: omega_b_h2, omega_c_h2, h, T_cmb, Y_He, N_eff, mnu
    # Plus the reion knobs: they shift z_re (bisection) AND the refined
    # grid window (delta_z), so two cosmologies differing only in a reion knob must
    # not share a cached Phase-A grid.
    key_params = (
        params.get('omega_b_h2', params.get('omega_b', 0) * params.get('h', 0.67)**2),
        params.get('omega_c_h2', params.get('omega_c', 0) * params.get('h', 0.67)**2),
        params.get('h', params.get('H0', 67.36) / 100),
        params.get('T_cmb', 2.7255),
        params.get('Y_He', 0.245),
        params.get('N_eff', 3.044),
        params.get('mnu', 0.0),
        params.get('tau_reion', 0.054),  # affects z_re bisection
        params.get('delta_zrei', 0.5),
        params.get('helium_redshift', 3.5),
        params.get('helium_delta_redshift', 0.4),
        params.get('reion_exponent', 1.5),
        params.get('recombination', 'recfast'),       # backend selector
        params.get('recombination_fudge', 1.0),        # mod_recomb knob
    )
    return hashlib.sha256(str(key_params).encode()).hexdigest()[:16]

