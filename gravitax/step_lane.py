"""Step-count options for the kernel's massless C_ell problem.

Options:
  psi1000: the psi-guard limit at tau = 1000 Mpc is the default on
           every option set that carries the psi guard.
           With no options a build takes the route's default (default_options); 'base' (psi_tmax=None) uses the
           guard at all times.
  RSA      opt-in only, off by default: the radiation-streaming approximation is on only when an option set names it.

THE OPTIONS (StepOptions; named option sets in STEP_LANES; 'base' = no options):
  psi_tmax   the psi guard (0.001 |err(Theta_2) + err(N_2)| / (2 k^2 rtol), an extra term of the RMS error norm) is dropped
             from the norm after tau = psi_tmax [Mpc] (1000 by default). Same equations; only the step control changes.
             psi_switch = 'norm' (default; the kernel option psi_until): no truncation at psi_tmax; the guard is in the norm of an attempt iff the attempt STARTS
             before psi_tmax (t_n < T, strict); after it the RMS runs over NORM_IDX alone (divisor 7 to 6).
             'phase': the step is truncated to land on psi_tmax, the step
             size carries over and the controller's error history restarts (prev_inv = 1).
  rsa        the RSA after the per-mode switch time rsa.rsa_switch_times(k) (k tau >= 100, tau >= 340 Mpc, k >= 0.02):
             the step is truncated to land on the switch, the step size carries over, the controller's error history
             restarts; after it only etak, delta_c, delta_b, v_b are integrated (the RSA-phase right-hand side of
             gravitax/rsa.py), the error norm runs over those four states (no psi guard: the quadrupoles are zero), and the
             saves go through the fill. rsa_reio_sign: see gravitax/rsa.py (default -1 = the equations as derived).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np
import jax
import jax.numpy as jnp

from gravitax import kernel_spec as K
from gravitax import psi_route as _PR
from gravitax import rsa as R

NORM_IDX = (0, 1, 2, 3, 4, 5)            # etak, delta_c, delta_b, v_b, Theta_0, Theta_1
PSI_GUARD_COEF = 0.001
PSI_GUARD_TMAX = _PR.PSI_GUARD_TMAX      # the psi-guard time limit [Mpc] (the default: psi_route)
ATOL_WEIGHT_KERNEL = {4: 1000.0, 5: 1000.0}   # the default kernel setting
DT0 = 0.1
MAX_STEPS = 16384
IX_THETA2 = 6                            # photon quadrupole (Theta_0 at 4)


def psi_guard(hier):
    """(coefficient, photon-quadrupole index, nu-quadrupole index) of the kernel problem with this hierarchy."""
    return (PSI_GUARD_COEF, IX_THETA2, int(hier['ix_r']) + 2)


@dataclass(frozen=True)
class StepOptions:
    psi_tmax: float | None = None        # None = the guard at all times (lane 'base'); the default LANE is default_options()
    psi_switch: str = "norm"             # 'norm' | 'phase'
    rsa: bool = False
    rsa_x: float = R.RSA_X
    rsa_tmin: float = R.RSA_TMIN
    rsa_kmin: float = R.RSA_KMIN
    rsa_reio_sign: float = R.RSA_REIO_SIGN

    def __post_init__(self):
        if not (self.psi_switch in ("phase", "norm")):
            raise AssertionError(self.psi_switch)
        if not (self.rsa_reio_sign in (-1.0, 1.0)):
            raise AssertionError(self.rsa_reio_sign)

    @property
    def is_base(self):
        return self.psi_tmax is None and not self.rsa

    def switch_times(self, k):
        """Per-mode RSA switch times (+inf where no RSA, and everywhere when rsa is off)."""
        k = np.asarray(k, dtype=np.float64)
        if not self.rsa:
            return np.full(k.shape, np.inf)
        return R.rsa_switch_times(k, self.rsa_x, self.rsa_tmin, self.rsa_kmin)

    def describe(self):
        return asdict(self)


#: Named option sets. 'base' has no options (the psi guard at all times). 'psi1000' is the rule
#: psi_switch 'norm' and the default (default_options; psi_route). The RSA sets are opt-in only.
STEP_LANES = {
    "base": StepOptions(),
    "psi1000": StepOptions(psi_tmax=PSI_GUARD_TMAX),
    "psi1000_trunc": StepOptions(psi_tmax=PSI_GUARD_TMAX, psi_switch="phase"),
    "rsa": StepOptions(rsa=True),
    "psi1000_rsa": StepOptions(psi_tmax=PSI_GUARD_TMAX, rsa=True),
    "psi1000_trunc_rsa": StepOptions(psi_tmax=PSI_GUARD_TMAX, psi_switch="phase", rsa=True),
    "rsa_reio_plus": StepOptions(rsa=True, rsa_reio_sign=1.0),
    "psi1000_rsa_reio_plus": StepOptions(psi_tmax=PSI_GUARD_TMAX, rsa=True, rsa_reio_sign=1.0),
}


def default_options(route=None):
    """The option set used when none is named: the route's psi-guard limit (psi_route), RSA off."""
    return StepOptions(psi_tmax=_PR.default_psi_tmax(route))


def get_lane(name):
    if name not in STEP_LANES:
        raise KeyError(f"unknown step lane {name!r}; known: {sorted(STEP_LANES)}")
    return STEP_LANES[name]


def lane_from_env(var):
    """(name, StepOptions) from environment variable `var`; unset or empty = (None, None): the caller's default path."""
    name = os.environ.get(var) or None
    return (None, None) if name is None else (name, get_lane(name))


def phases_for(k, t_end, opts):
    """The phase list of one mode: [(t_stop, kind)], kind 'psi' (bare system, guard in the norm), 'nopsi' (bare system, no
    guard) or 'rsa'. The last t_stop is t_end; phases that would end before they start are dropped."""
    ts = float(opts.switch_times(np.asarray([k]))[0])
    T = opts.psi_tmax if (opts.psi_tmax is not None and opts.psi_switch == "phase") else np.inf
    if T < ts:
        ph = [(T, "psi"), (ts, "nopsi")]
    else:
        ph = [(ts, "psi")]
    if np.isfinite(ts):
        ph.append((np.inf, "rsa"))
    else:
        ph[-1] = (np.inf, ph[-1][1])
    out, t_prev = [], -np.inf
    for t_stop, kind in ph:
        t_stop = min(float(t_stop), float(t_end))
        if t_stop > t_prev:
            out.append((t_stop, kind))
            t_prev = t_stop
        if t_stop >= t_end:
            break
    return out


def kernel_options(opts, hier):
    """The step-count options as the kernel build and prepare_device read them: (build kwargs, per-mode kwargs).
    build: psi_until = opts.psi_tmax (the 'norm' rule only), rsa = the RSA functions
    and norm (with the RSA on the save table is 6 columns wide: rsa['src_row'] = 6, rsa['sources'] the
    6-column source function rsa.make_rsa(...).sources6; the bare-phase sources read the first 4 columns). Per mode (as
    t0): t_switch = opts.switch_times(k), only with the RSA. A base lane gives ({}, {}): the standard build."""
    build, per_mode = {}, {}
    if opts.psi_tmax is not None:
        if opts.psi_switch != "norm":
            raise ValueError("psi_switch must be 'norm'")
        build["psi_until"] = float(opts.psi_tmax)
    if opts.rsa:
        ns = R.make_rsa(hier['lmaxnr'], hier['lmaxg'], opts.rsa_reio_sign)
        build["rsa"] = dict(rhs=ns.rhs, fill=ns.fill, sources=ns.sources6, fill6=ns.fill6, src_row=ns.src_row6,
                            norm_idx=ns.norm_idx, live=ns.live, x=opts.rsa_x, t_min=opts.rsa_tmin, k_min=opts.rsa_kmin,
                            reio_sign=opts.rsa_reio_sign)
        per_mode["t_switch"] = True          # the caller tiles opts.switch_times(k) like t0
    return build, per_mode


# ------------------------------------------------------------------------------------------------------------------------
# The lane
# ------------------------------------------------------------------------------------------------------------------------
