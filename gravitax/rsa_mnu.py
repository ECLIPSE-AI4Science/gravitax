"""Radiation-streaming approximation (RSA) for the massive-neutrino C_l variant, as a THIRD launch (opt-in).

OPT-IN, OFF BY DEFAULT: nothing imports this module unless mnu_two_launch.TwoLaunch(rsa=True) asks for it.
WHAT IT IS. gravitax/rsa.py's approximation (Blas, Lesgourgues & Tram 2011, section 4, with the reionization terms;
see rsa.py for the equations) carried over to the fluid layout of launch 2
(kernel_spec.make_flat_mnu(lane, n_q, l_max_nu, fluid)): after the per-mode switch time rsa.rsa_switch_times(k), the photon,
polarisation and massless-neutrino states are algebraic (delta_g, theta_g, delta_nu, theta_nu from the metric; every other
multipole zero) and only SEVEN states are integrated: etak, delta_c, delta_b, v_b and the massive-neutrino fluid
(delta, u, sigma). The massive fluid keeps its own equations (launch 2's right-hand side, evaluated on the filled state);
it enters the metric through dgrho, dgq and the shear as in launch 2.

h' (z) has the fixed point of rsa.py: the radiation densities depend on z and z on them through the first Einstein equation,
affinely, so two evaluations give it; here dgrho also carries the massive fluid's density (from the live states).

WHY A THIRD LAUNCH. The RSA phase runs as a separate launch. Launch 2 (fluid layout) ends at
t2 = max(t1, min(tau_rsa, t_end)); launch 3 integrates the 7-state system from t2 to t_end, from launch 2's end state
(project: the live states), with its own norm (the first four states; the massive fluid stays out of the norm as in every
massive build) and no psi guard (the quadrupoles are zero). Its saves read a 9-column row: the 7 columns of launch 2 (a, opacity,
visibility, exp(-kappa), ln rho_nu, ln p_nu, d ln p_nu / d ln a) then c_s^2 and d ln(opacity)/d tau (src_extra, from the same
table lookups the right-hand side uses).

INTERFACE (one namespace per (variant, n_q, l_max_nu, fluid, reio_sign), make_rsa_mnu):
    nvar = 7, live (indices of the live states in launch 2's layout), norm_idx = (0, 1, 2, 3), src_row = 9
    fill(t, y7, p, tab) -> launch 2's full state (nvar2,);  rhs(t, y7, p, tab) -> (7,);  sources(t, y7, p, s9) -> (5,)
    fill9(t, y7, p, s9) the fill from a save row;  project(y2) -> y7 (any leading shape);  src_extra(tab, t) -> (..., 2)
    switch_times(k) (rsa.rsa_switch_times with the module's constants)
No scatter and no gather inside the functions (concatenation of static slices), for the kernel translator."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import jax.numpy as jnp

from gravitax import kernel_spec as KS
from gravitax import perturbations as P
from gravitax import rsa as R

SRC_ROW_RSA = KS.SRC_ROW_MNU_FAST + 2          # 9: the 7 columns of launch 2 + c_s^2 + d ln opacity / d tau
NORM_IDX_RSA = (0, 1, 2, 3)                    # etak, delta_c, delta_b, v_b
_CACHE = {}


def src_extra(tab, t):
    """(..., 2): c_s^2 and d ln(opacity)/d tau at the save times t from the flat table (the massive table starts with the
    massless one, so rsa.srctab6_extra reads it as is)."""
    return R.srctab6_extra(tab, t)


def make_rsa_mnu(lane="cl", nqmax=4, lmaxnu=20, fluid="ncdmfa", reio_sign=R.RSA_REIO_SIGN, lmaxnr=None, nr_fluid=False):
    """lmaxnr: launch 2's massless-neutrino cut (opts['lmax_nu_massless']; None = the default); nr_fluid: launch 2's massless
    neutrinos are the UFA fluid (opts['nu_ur'] == 'ufa'; block (delta_r, q_r, pi_r) at ix_r, ix_nu = ix_r + 3). Both as
    make_flat_mnu, passed on only when set (so the call fits a tree without either option)."""
    key = (lane, int(nqmax), int(lmaxnu), str(fluid), float(reio_sign), None if lmaxnr is None else int(lmaxnr), bool(nr_fluid))
    if key in _CACHE:
        return _CACHE[key]
    if not (lane == "cl"):
        raise AssertionError("make_rsa_mnu applies to the C_l variant")
    lkw = {**({"lmaxnr": int(lmaxnr)} if lmaxnr is not None else {}), **({"nr_fluid": True} if nr_fluid else {})}
    f2 = KS.make_flat_mnu(lane, nqmax, lmaxnu, fluid, **lkw)
    hier, nvar2, rhs2, src2 = f2["hier"], int(f2["nvar"]), f2["rhs"], f2["sources"]
    if not (hier["nu_fluid"] and not hier.get("de_dynamical") and not hier.get("curved")):
        raise NotImplementedError("This configuration is not available in this release.")
    ix_g, ix_pol, ix_r, ix_nu = R.IX_G, int(hier["ix_pol"]), int(hier["ix_r"]), int(hier["ix_nu"])
    n_g, n_pol, n_r, n_nu = ix_pol - ix_g, ix_r - ix_pol, ix_nu - ix_r, nvar2 - ix_nu
    if not (n_g >= 3 and n_r >= 3 and n_nu == 3):
        raise AssertionError((n_g, n_pol, n_r, n_nu))
    if not (bool(hier.get("nr_fluid", False)) == bool(nr_fluid) and (not nr_fluid or n_r == 3)):
        raise AssertionError((hier.get("nr_fluid"), n_r))
    live = (0, 1, 2, 3, ix_nu, ix_nu + 1, ix_nu + 2)
    nqmax_h = int(hier["nqmax"])
    s = float(reio_sign)

    def _bgv(p):                                    # make_flat_mnu's background vector
        return jnp.concatenate([p[1:8], jnp.asarray(KS._BG_TAIL[1:], dtype=p.dtype)])

    def _assemble(y7, clxg, qg, clxr, qr):
        dt = y7.dtype
        return jnp.concatenate([y7[:4], jnp.stack([clxg, qg]), jnp.zeros(n_g - 2 + n_pol, dt),
                                jnp.stack([clxr, qr]), jnp.zeros(n_r - 2, dt), y7[4:7]])

    def _terms(a, y, k, bgv, lrho, lp):
        return P._common_terms_from_a(a, y, k, bgv, lrho, ix_r=ix_r, ix_nu=ix_nu, nqmax=nqmax_h, mg_ok=True,
                                      nu_scalar=nqmax_h > 0, logpnu_spline=lp, nu_fluid=True)

    def _fill_core(y7, p, a, opac, cs2, dlnop, lrho, lp):
        k = p[0]
        bgv = _bgv(p)
        etak, clxb, vb = y7[0], y7[2], y7[3]

        def build(zz, adotoa):
            clxr = (8.0 * adotoa * zz - 4.0 * etak) / k
            clxg = clxr + s * (4.0 * opac * (vb + zz) / k)
            thg = -k * zz + 3.0 * opac / (k * k) * (dlnop * k * (vb + zz) - adotoa * k * vb + cs2 * k * k * clxb
                                                  - 2.0 * adotoa * k * zz + k * etak)
            return _assemble(y7, clxg, 4.0 * thg / (3.0 * k), clxr, -4.0 * zz / 3.0)

        zero = jnp.zeros((), y7.dtype)
        adotoa = _terms(a, _assemble(y7, zero, zero, zero, zero), k, bgv, lrho, lp).adotoa     # depends on a only
        z0 = _terms(a, build(0.0, adotoa), k, bgv, lrho, lp).z
        z1 = _terms(a, build(1.0, adotoa), k, bgv, lrho, lp).z
        return build(z0 / (1.0 - (z1 - z0)), adotoa)

    def fill(t, y7, p, tab):
        a, opac, cs2, dlnop = R._thermo(t, tab)
        return _fill_core(y7, p, a, opac, cs2, dlnop, KS._LnAUniform(tab, KS.OFF_LNRHONU), KS._LnAUniform(tab, KS.OFF_LNPNU))

    def fill9(t, y7, p, s9):
        return _fill_core(y7, p, s9[0], s9[1], s9[7], s9[8], KS._Val(s9[4]), KS._ValD(s9[5], s9[6]))

    def rhs(t, y7, p, tab):
        d = rhs2(t, fill(t, y7, p, tab), p, tab)
        return jnp.concatenate([d[0:4], d[ix_nu:ix_nu + 3]])

    def sources(t, y7, p, s9):
        return src2(t, fill9(t, y7, p, s9), p, s9[:KS.SRC_ROW_MNU_FAST])

    def project(y2):
        y2 = jnp.asarray(y2)
        return jnp.concatenate([y2[..., 0:4], y2[..., ix_nu:ix_nu + 3]], axis=-1)

    def switch_times(k, x=R.RSA_X, t_min=R.RSA_TMIN, k_min=R.RSA_KMIN):
        return R.rsa_switch_times(k, x, t_min, k_min)

    ns = SimpleNamespace(nvar=7, nvar2=nvar2, live=live, norm_idx=NORM_IDX_RSA, src_row=SRC_ROW_RSA, hier=hier,
                         fill=fill, fill9=fill9, rhs=rhs, sources=sources, project=project, src_extra=src_extra,
                         switch_times=switch_times, reio_sign=s, lane=lane, fluid=str(fluid))
    _CACHE[key] = ns
    return ns
