"""Radiation-streaming approximation (RSA) after decoupling, for the kernel's massless C_ell problem.

Opt-in and off by default. No default path imports this module: compute_cls, compute_pk and kernel_spec are
unchanged. The toggles live in gravitax/step_lane.py (named option sets).

Division of work: GRAVITAX owns the fill, the RSA-phase right-hand side and the source function on the filled state (this
module); the kernel provides the two-phase integration, the RSA phase's norm, the truncated step at the switch and the saves
through the fill.

EQUATIONS. Blas, Lesgourgues & Tram 2011 (arXiv:1104.2933, section 4), synchronous gauge, with the reionization
terms. In GRAVITAX's variables: clxg = delta_g, qg = 4 theta_g / (3k), clxr = delta_nu,
qr = 4 theta_nu / (3k), vb = theta_b / k, etak = k eta, z = h' / (2k), adotoa = a'/a, opac = 1/tau_c = a n_e sigma_T,
dlnop = d ln(opac) / d tau = -tau_c' / tau_c, cs2 = c_b^2:
    delta_nu = 4/k^2 (a'/a h' - k^2 eta)                         clxr = (8 adotoa z - 4 etak) / k
    theta_nu = -h'/2                                             qr   = -4 z / 3
    delta_g  = delta_nu + s 4/(k^2 tau_c) (theta_b + h'/2)       clxg = clxr + s 4 opac (vb + z) / k
    theta_g  = -h'/2 + 3/(k^2 tau_c) [ -tau_c'/tau_c (theta_b + h'/2)
                                       + (-a'/a theta_b + c_b^2 k^2 delta_b - a'/a h' + k^2 eta) ]
    every other photon, polarisation and massless-neutrino multipole (shears included) = 0.
THE SIGN s OF THE REIONIZATION TERM IN delta_g. s = -1 follows from the tight-coupling relation
k^2/3 delta_g = -2/3 h'' - 4/(3 tau_c) (theta_b + h'/2), and from the
photon equations themselves (theta_g' = k^2 delta_g / 4 + opac (theta_b - theta_g) evaluated on theta_g = -h'/2,
theta_g' = -h''/2, h'' = -2 a'/a h' + 2 k^2 eta). This module uses RSA_REIO_SIGN = -1.
h' (that is z): the radiation densities above depend on z, and z depends on them through the first Einstein equation
(perturbations._common_terms_from_a: z = (dgrho / (2k) + etak) / adotoa). The map is affine in z, so its fixed point
follows from two evaluations.
Live (integrated) states in the RSA phase: etak, clxc, clxb, vb (indices 0..3). The rest are algebraic.

SOURCES on the filled state: the kernel's five channels (kernel_spec.make_flat_cl's sources) evaluated on fill(...). The
photon quadrupole and all E-modes are zero there, so the polarisation source of a mode in its RSA phase is zero; the anisotropic-stress derivative in the Weyl source is the bare formula on the filled state.

SWITCH. Per mode, at tau_s(k) = max(X / k, T) for k >= k_min, with X = 100, T = 340 Mpc, k_min = 0.02 Mpc^-1.
No switch below k_min (rsa_switch_times returns +inf). tau_s is a function of k alone
(cosmology independent); the step before it is truncated to land on it, so the solution stays a smooth function of the
cosmology. The constant T must sit at a safe opacity for every cosmology of the prior (at the fiducial cosmology
tau_c/tau = 1 at 327.5 Mpc and about 2 at 340 Mpc).

INTERFACE (the flat layout of kernel_spec.make_flat_cl; one namespace per (lmaxnr, lmaxg), see make_rsa):
    fill(t, y, p, tab)        y (NVAR,) -> y with the radiation states replaced (NVAR,)
    rhs(t, y, p, tab)         dy/dtau (NVAR,): the live derivatives from the filled state, exactly 0 on every other state
    fill4(t, y4, p, tab)      y4 = y[0:4] -> the filled (NVAR,) state
    rhs4(t, y4, p, tab)       dy4/dtau (4,)
    sources(t, y, p, tab, s4) the five source channels on fill(t, y, p, tab); s4 = (a, opacity, visibility, exp(-kappa))
    fill6(t, y, p, s6), sources6(t, y, p, s6)   the same from a 6-column save-table row s6 = (a, opacity, visibility,
                              exp(-kappa), c_s^2, d ln opacity / d tau), no table (used for the kernel's
                              saves in the RSA phase; srctab6_extra builds the two extra columns). Used ONLY with
                              the RSA on: the default 4-column srctab and every default build are unchanged.
    live, norm_idx            (0, 1, 2, 3)
No scatter (.at[].set) and no AD inside the functions: the filled state is assembled by concatenation, and d ln(opac)/d tau
is the analytic derivative of the same ln-tau cubic (kernel_spec._lookup_flat_with_dlog), so a scalar tracer can read them.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp

from gravitax import kernel_spec as K
from gravitax import perturbations as P

RSA_X = 100.0            # k tau at the switch
RSA_TMIN = 340.0         # earliest switch [Mpc]
RSA_KMIN = 0.02          # no RSA below this k [1/Mpc] (the reionization E-mode source)
RSA_REIO_SIGN = -1.0     # sign s of the reionization term in delta_g (see the module docstring)
RSA_LIVE = (0, 1, 2, 3)  # etak, clxc, clxb, vb
IX_G = 4


def rsa_switch_times(k, x=RSA_X, t_min=RSA_TMIN, k_min=RSA_KMIN):
    """Per-mode switch time max(x / k, t_min) for k >= k_min, +inf below (no RSA). float64 array, shape of k."""
    k = np.asarray(k, dtype=np.float64)
    return np.where(k >= k_min, np.maximum(x / k, t_min), np.inf)


def _thermo(t, tab):
    """a, opacity, c_s^2 and d ln(opacity) / d tau at t from the flat table (the kernel's own lookups)."""
    u = jnp.log(t)
    a = K._lookup_flat(tab, 0, u)
    opac, dv_du = K._lookup_flat_with_dlog(tab, 1, u)
    cs2 = K._lookup_flat(tab, 2, u)
    return a, opac, cs2, dv_du / t


#: Width of the save-table row with the RSA on (used ONLY then): (a, opacity, visibility, exp(-kappa), c_s^2,
#: d ln opacity / d tau). The default 4-column row and every default build are unchanged.
SRC_ROW6 = 6


def srctab6_extra(tab, t):
    """Columns 4 and 5 of the 6-column row at save times t (any shape): c_s^2 and d ln(opacity)/d tau from the flat table
    with the kernel's own lookups (the values the RSA right-hand side uses at the same t). Append them to the 4-column
    srctab: jnp.concatenate([src4, srctab6_extra(tab, t_save)], -1)."""
    a, opac, cs2, dlnop = _thermo(jnp.asarray(t), tab)
    return jnp.stack([cs2, dlnop], -1)


def _bgv(p):
    return jnp.concatenate([p[1:7], jnp.asarray(K._BG_TAIL, dtype=p.dtype)])


_RSA_CACHE = {}


def make_rsa(lmaxnr=K.LMAX, lmaxg=K.LMAX, reio_sign=RSA_REIO_SIGN):
    """The RSA functions for kernel_spec.make_flat_cl(lmaxnr, lmaxg). See the module docstring for the interface."""
    key = (int(lmaxnr), int(lmaxg), float(reio_sign))
    if key in _RSA_CACHE:
        return _RSA_CACHE[key]
    hier, nvar, rhs_bare, src_bare, _ = K.make_flat_cl(lmaxnr, lmaxg)
    ix_pol, ix_r, ix_nu = int(hier['ix_pol']), int(hier['ix_r']), int(hier['ix_nu'])
    n_g, n_pol, n_r = ix_pol - IX_G, ix_r - ix_pol, nvar - ix_r      # Theta_0..lmaxg, E_2..lmaxpol, N_0..lmaxnr
    if not (4 + n_g + n_pol + n_r == nvar and n_g >= 3 and n_r >= 3):
        raise AssertionError((n_g, n_pol, n_r, nvar))
    s = float(reio_sign)

    def _assemble(y4, clxg, qg, clxr, qr):
        dt = y4.dtype
        return jnp.concatenate([y4, jnp.stack([clxg, qg]), jnp.zeros(n_g - 2 + n_pol, dt),
                                jnp.stack([clxr, qr]), jnp.zeros(n_r - 2, dt)])

    def _z(a, y, k, bgv):
        return P._common_terms_from_a(a, y, k, bgv, K._ZERO, ix_r=ix_r, ix_nu=ix_nu, nqmax=0)

    def _fill_core(y4, p, a, opac, cs2, dlnop):
        k = p[0]
        bgv = _bgv(p)
        etak, clxb, vb = y4[0], y4[2], y4[3]

        def build(zz, adotoa):
            clxr = (8.0 * adotoa * zz - 4.0 * etak) / k
            clxg = clxr + s * (4.0 * opac * (vb + zz) / k)
            thg = -k * zz + 3.0 * opac / (k * k) * (dlnop * k * (vb + zz) - adotoa * k * vb + cs2 * k * k * clxb
                                                  - 2.0 * adotoa * k * zz + k * etak)
            return _assemble(y4, clxg, 4.0 * thg / (3.0 * k), clxr, -4.0 * zz / 3.0)

        zero = jnp.zeros((), y4.dtype)
        adotoa = _z(a, _assemble(y4, zero, zero, zero, zero), k, bgv).adotoa     # depends on a only
        z0 = _z(a, build(0.0, adotoa), k, bgv).z
        z1 = _z(a, build(1.0, adotoa), k, bgv).z
        return build(z0 / (1.0 - (z1 - z0)), adotoa)

    def fill4(t, y4, p, tab):
        return _fill_core(y4, p, *_thermo(t, tab))

    def fill(t, y, p, tab):
        return fill4(t, y[:4], p, tab)

    def fill6(t, y, p, s6):
        """The fill from a 6-column save-table row s6 = (a, opacity, visibility, exp(-kappa), c_s^2, d ln opacity / d tau)
        instead of the flat table (the kernel's saves in the RSA phase; srctab6_extra builds columns 4 and 5)."""
        return _fill_core(y[:4], p, s6[0], s6[1], s6[4], s6[5])

    def rhs4(t, y4, p, tab):
        return rhs_bare(t, fill4(t, y4, p, tab), p, tab)[:4]

    def rhs(t, y, p, tab):
        d4 = rhs4(t, y[:4], p, tab)
        return jnp.concatenate([d4, jnp.zeros(nvar - 4, d4.dtype)])

    def sources(t, y, p, tab, s4):
        return src_bare(t, fill(t, y, p, tab), p, s4)

    def sources6(t, y, p, s6):
        """The kernel's five source channels on fill6(t, y, p, s6); reads s6[0:4] as the usual 4-column row."""
        return src_bare(t, fill6(t, y, p, s6), p, s6[:4])

    ns = SimpleNamespace(fill=fill, fill4=fill4, fill6=fill6, rhs=rhs, rhs4=rhs4, sources=sources, sources6=sources6,
                         src_row6=SRC_ROW6, live=RSA_LIVE,
                         norm_idx=RSA_LIVE, nvar=nvar, hier=hier, lmaxnr=int(lmaxnr), lmaxg=int(lmaxg),
                         reio_sign=s, rad_states=tuple(range(IX_G, nvar)))
    _RSA_CACHE[key] = ns
    return ns
