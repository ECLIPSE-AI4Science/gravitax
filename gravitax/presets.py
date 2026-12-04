"""Precision presets for `compute_cls`.

Each preset is a dict of `compute_cls` keyword arguments. Splat it into the call:
``compute_cls(bg, thermo, params, **resolve_precision('reference'))``. `compute_cls` has no
``precision`` keyword of its own; an explicit keyword after the splat, or the ``overrides`` of
`resolve_precision`, changes one setting of a preset.

- ``'kvaerno5_per_k'`` — the Kvaerno5 solver with per-k ODE tolerances (tight below
  k = 0.01 Mpc^-1, looser above; `DEFAULT_PER_K_TOL`) on the Chebyshev k nodes. It is what
  ``compute_cls()`` runs with no arguments.

- ``'reference'`` (alias ``'high'``) — the accuracy reference: the Rosenbrock solver Rodas5P
  on dense grids.

- ``'floor_fast'`` — Rodas5P on a coarser grid than ``'reference'``, chosen to keep the
  accuracy of ``'reference'`` on the unlensed spectra. An accuracy setting, not a speed one.

- ``'kvaerno5'`` — the Kvaerno5 solver at one uniform tolerance on the grid of ``'floor_fast'``,
  with the 414 multipole knots of ``'mid'``.

- The last entry of `PRECISION_PRESETS`: ``'kvaerno5_per_k'`` with 6000 fine wavenumbers and the 187 multipole
  knots ``seg_6_12_20_h30s3``.

The named settings of the GPU route are the files of ``gravitax/data/gpu_settings/settings``
(see ``gravitax.gpu_api``).
"""
from __future__ import annotations

# The performant default's per-k ODE tolerance schedule:
# low-k tight / high-k loose. This is the ONE source of
# truth — both the compute_cls signature default and `_DEFAULT` reference this object
# (identity is used as the sentinel in the per_k_tol guard, so a bare rodas5p call ignores
# it; an explicit per_k_tol with another solver raises).
DEFAULT_PER_K_TOL = dict(k_split=0.01, rtol_lo=1e-5, atol_lo=1e-10, rtol_hi=1e-4, atol_hi=1e-6)

# '_HIGH' = the accuracy settings of the 'reference' preset, reachable via
# resolve_precision('reference') (or 'high'); compute_cls has no precision keyword.
_HIGH = dict(
    lmax=None,
    ode_on_fine_grid=True,
    N_k_ode=400,
    N_k_fine=6000,
    N_tau=2000,
    rtol=1e-5,
    atol=1e-8,
    rsa_threshold=160.0,
    ufa_threshold=240.0,
    limber_l_switch=40,     # the GPU route's Limber switch (every preset uses 40)
    bessel_method='table',
    rhs_concat=False,       # rodas5 floor uses scatter RHS (the default is concat=True)
    ell_sampling='ours',    # 799-knot set
)

# 'floor_fast' — OPT-IN: Rodas5P (adaptive) on a coarser grid that keeps the accuracy of
# 'reference' on the unlensed spectra: N_k_fine 4000,
# lmax 12, N_tau 1400, ell_sampling 'mid' (414 knots). It uses adaptive time-stepping and is an accuracy setting,
# not a speed one.
_FLOOR_FAST = dict(
    # The key is set explicitly so that the declared and the executed configuration of the preset agree.
    solver='rodas5p',
    lmax=12,
    ode_on_fine_grid=False,
    N_k_ode=400,
    k_interp='cubic',        # explicit: keep cubic-400 despite the cheb signature default
    N_k_fine=4000,
    N_tau=1400,
    rtol=1e-5,
    atol=1e-8,
    rsa_threshold=1.0e9,
    ufa_threshold=1.0e9,
    limber_l_switch=40,     # the GPU route's Limber switch (every preset uses 40)
    bessel_method='table',
    rhs_concat=False,        # the Rosenbrock solver uses the scatter RHS
    ell_sampling='mid',      # 414 knots
)

# 'kvaerno5' — OPT-IN preset on the Kvaerno5 solver at one uniform tolerance, on the grid of 'floor_fast' (4000 / 1400 / lmax 12,
# rtol 1e-5, limber 40, 'mid' knots), with three changes for the batched-GPU path:
#   - solver rodas5 -> kvaerno5 (ESDIRK + explicit closure-free root_finder);
#   - rhs_concat=True: the concatenate-built bare RHS, active only for kvaerno5 with massless neutrinos;
#   - ell_loop='vmap_scan' + parallel_mode='chunked': parallel_mode='chunked' selects the Kvaerno5 solver on the
#     batched GPU path.
# Intended for the batched-GPU path.
# Opt-in. compute_cls() with no arguments runs 'kvaerno5_per_k' (this solver with per-k tolerances, other grids).
_KVAERNO5 = dict(
    lmax=12,
    ode_on_fine_grid=False,
    N_k_ode=400,
    k_interp='cubic',     # explicit: keep cubic-400 despite the cheb signature default
    N_k_fine=4000,
    N_tau=1400,
    rtol=1e-5,
    atol=1e-8,
    rsa_threshold=1.0e9,
    ufa_threshold=1.0e9,
    limber_l_switch=40,     # the GPU route's Limber switch (every preset uses 40)
    bessel_method='table',
    rhs_concat=True,         # kvaerno5 BARE concat RHS (accuracy-neutral; needs blends off, set above)
    ell_sampling='mid',      # 414 knots
    solver='kvaerno5',
    ell_loop='vmap_scan',
    parallel_mode='chunked', # selects kvaerno5 on the batched GPU path
)

# 'reference' — the accuracy settings of the reference solve on the Rosenbrock solver: the settings
# plus the keys that the compute_cls signature defaults would otherwise change, pinned explicitly.
# 'high' is an alias of 'reference'.
_REFERENCE = dict(_HIGH, solver='rodas5p', ell_loop='auto',
                  parallel_mode='auto', per_k_tol=None)

# '_DEFAULT' — the GRAVITAX default: kvaerno5 + per-k tolerance on the grid of the 'kvaerno5' preset (lmax 12, 4000 / 1400, 'mid'
# knots, rhs_concat, vmap_scan, chunked) plus the per_k_tol lever. It equals the compute_cls signature defaults.
# resolve_precision('reference') (or solver='rodas5p') selects the reference settings on the
# Rosenbrock solver.
_DEFAULT = dict(
    lmax=12,
    ode_on_fine_grid=False,
    N_k_ode=160,          # Chebyshev k-node default: 160 nodes
    k_interp='cheb',      # barycentric Chebyshev; resolve_precision('reference') / k_interp='cubic' selects cubic-400
    N_k_fine=4000,
    N_tau=1400,
    rtol=1e-5,
    atol=1e-8,
    rsa_threshold=1.0e9,
    ufa_threshold=1.0e9,
    limber_l_switch=40,     # the GPU route's Limber switch; every preset uses 40.
    bessel_method='table',
    rhs_concat=True,
    ell_sampling='mid',     # dense knot set (414 knots)
    solver='kvaerno5',
    ell_loop='vmap_scan',
    parallel_mode='chunked',
    per_k_tol=DEFAULT_PER_K_TOL,
)

# 'kvaerno5_per_k' with 6000 fine k and the 187-knot set seg_6_12_20_h30s3 (every l below 30).
_FORECAST = dict(_DEFAULT, N_k_fine=6000, ell_sampling="seg_6_12_20_h30s3")

PRECISION_PRESETS = {"kvaerno5_per_k": _DEFAULT, "reference": _REFERENCE, "high": _REFERENCE,
                     "floor_fast": _FLOOR_FAST, "kvaerno5": _KVAERNO5, "forecast": _FORECAST}

# The compute_cls kwargs the default controls.
PRESET_KEYS = tuple(_DEFAULT.keys())


def resolve_precision(precision, overrides=None):
    """Return a dict of compute_cls kwargs: preset values, then non-None overrides.

    Splat the result into compute_cls: ``compute_cls(..., **resolve_precision('reference'))``.
    """
    if precision not in PRECISION_PRESETS:
        raise ValueError(
            f"precision must be one of {sorted(PRECISION_PRESETS)}, got {precision!r}")
    knobs = dict(PRECISION_PRESETS[precision])
    if overrides:
        knobs.update({k: v for k, v in overrides.items() if v is not None})
    return knobs
