"""Kernel specification: GRAVITAX's reference massless C_ell perturbation problem as arrays plus
pure point functions, for a per-thread GPU Rodas5P solver (gradsolve).

The reference configuration is kvaerno5 with the
per-k tolerance scheme ``DEFAULT_PER_K_TOL``, the BARE concatenated hierarchy
(``_boltzmann_rhs_concat``; no tight-coupling, radiation-streaming or ultra-relativistic-fluid
switches), hierarchy truncation ``lmax=12`` (NVAR = 41), 160 Chebyshev k-nodes, 2000 save times,
search-free uniform ln-tau background/thermo tables (``uniform_interp=True``, 16000 knots), mnu = 0.

Everything a kernel needs per cosmology is an array (``build_kernel_inputs``); the two functions
it evaluates are ``rhs_point`` (dy/dtau) and ``sources_point`` (the five line-of-sight source
channels at a save time). Both call the reference formulas unchanged
(``_boltzmann_rhs_concat_core``, ``_compute_source_functions_jax``) through stand-in "splines"
that return the looked-up value, so the physics cannot drift from ``compute_cls``.

Per-mode problem (k = one of the 160 nodes, c = one cosmology):
    y(t0) = y0[c, k]                     t0 = max(min(0.001/k, 0.1), 1e-5)
    dy/dt = rhs_point(y, t, k, U[c], Y[c], S[c], bgv[c]),   t = conformal time [Mpc]  (U[c]: own knots)
    save at tau_out[j], j < N_TAU:  sources_point(y, tau_out[j], k, *src_tab[c, j], bgv[c])
Step control in reference: error norm = RMS over y[0:6] only;
scale = atol + rtol * max(|y_n|, |y_n+1|); PID pcoeff 0.25, icoeff 0.8; dt0 = 0.1;
rtol/atol per k from DEFAULT_PER_K_TOL (k <= 0.01 -> 1e-5 / 1e-10, else 1e-4 / 1e-6).
"""
from __future__ import annotations

import os as _os

import numpy as np
import jax
import jax.numpy as jnp

from gravitax import perturbations as P
from gravitax.assembly import _cheb_k_nodes
from gravitax.background import compute_background
from gravitax.grids import place_tau_nodes
from gravitax.presets import DEFAULT_PER_K_TOL
from gravitax.solvers import _compute_source_functions_jax, _evolve_single_k
from gravitax.thermodynamics import compute_thermodynamics

LMAX = 12
HIER = P.make_hierarchy_config(lmaxnu=0, nqmax=0, lmaxg=LMAX, lmaxpol=LMAX, lmaxnr=LMAX)
NVAR = HIER['nvar']                      # 41
N_K = 160
N_TAU = 2000
N_UNIFORM = 16000
NORM_IDX = (0, 1, 2, 3, 4, 5)            # etak, delta_c, delta_b, v_b, Theta_0, Theta_1
MAX_STEPS = 32768
INDEX_MAP = dict(etak=0, clxc=1, clxb=2, vb=3, theta=(4, 4 + LMAX), pol_E2=(HIER['ix_pol'], HIER['ix_r'] - 1),
                 nu=(HIER['ix_r'], NVAR - 1))


class _Val:
    """Stand-in for a spline: ``evaluate`` returns the value already looked up."""

    def __init__(self, v):
        self.v = v

    def evaluate(self, x):
        return self.v


# ln rho_nu(a) of the separate "massive" species at mnu = 0: exactly 0 (relativistic, rho_nu = 1).
# NB grho_mnu (bg_vec[5]) is NOT zero at mnu = 0 (background.py splits N_eff into massless + one
# m = 0 species), so it must be passed.
_ZERO = _Val(0.0)
# ln p_nu(a) of the same species: exactly ln(1/3) (radiation pressure). Enters phidot (ISW) via gpres_plus_grho.
_LN_THIRD = _Val(float(np.log(1.0 / 3.0)))


def lookup(U, Y, S, t):
    """Reference ``LogTauUniformSpline.evaluate``: exp of a natural cubic in u = ln t on knots U.

    Six gathers (U, Y, S at i and i+1), floor and clip; identical arithmetic to
    ``UniformCubicSpline.evaluate``.
    """
    u = jnp.log(t)
    n = U.shape[0]
    du = (U[-1] - U[0]) / (n - 1)
    i = jnp.clip(jnp.floor((u - U[0]) / du).astype(jnp.int32), 0, n - 2)
    x_lo, x_hi = U[i], U[i + 1]
    width = x_hi - x_lo
    offset = u - x_lo
    frac = offset / width
    A, B = 1.0 - frac, frac
    v = A * Y[i] + B * Y[i + 1] + ((A**3 - A) * S[i] + (B**3 - B) * S[i + 1]) * width**2 / 6.0
    return jnp.exp(v)


def rhs_point(y, t, k, U, Y, S, bgv):
    """dy/dtau for one mode. Y, S: (3, N_UNIFORM) for (ln a, ln opacity, ln cs2); bgv: (11,)."""
    a = lookup(U, Y[0], S[0], t)
    opac = lookup(U, Y[1], S[1], t)
    cs2 = lookup(U, Y[2], S[2], t)
    dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, k, bgv,
                                         logrhonu_spline=_ZERO, nvar=NVAR, hier=HIER)
    return dy


def sources_point(y, t, k, a, opac, vis, exptau, bgv):
    """The five source channels (j0, j1, j2, E, weyl) at one save time, as ``_compute_source_functions_jax`` returns them."""
    ISW, mono, sig_vb, vis_o, polter, src_E, weyl = _compute_source_functions_jax(
        t, y, k, bgv, _Val(a), _Val(opac), _Val(vis), _Val(exptau), None,
        logrhonu_spline=_ZERO, logpnu_spline=_LN_THIRD, nqmax=0, ix_nu=HIER['ix_nu'],
        ix_pol=HIER['ix_pol'], ix_r=HIER['ix_r'])
    j0 = ISW + vis_o * mono + 0.625 * vis_o * polter
    j1 = vis_o * sig_vb
    j2 = 1.875 * vis_o * polter
    return jnp.stack([j0, j1, j2, src_E, weyl])


# The reference parameter dict and thermodynamics: CosmologicalParams defaults + the cell, N_eff 3.044,
# num_massive_nu 1, ell_max = 2500 + lensing headroom.
from gravitax.thermodynamics import CL_SAFE_RECOMB_SEGSCAN_FULL as _SEGSCAN
THERMO_KW = {'recomb_segscan': dict(_SEGSCAN)}
ELL_MAX = 2500 + 300   # LMAX + LENSING_HEADROOM (=300)


def _params(theta):
    from gravitax.params import CosmologicalParams
    p = CosmologicalParams().to_dict()
    p.update({"N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "mnu": 0.0, "num_massive_nu": 1,
              "ell_max": ELL_MAX})
    p.update(theta)
    return p


def _ics_one(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu, grho_mnu, w0, wa):
    return P.initial_state_adiabatic(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu=amnu, grho_mnu=grho_mnu,
                           nvar=NVAR, nqmax=0, ix_r=HIER['ix_r'], ix_nu=HIER['ix_nu'], w0_de=w0, wa_de=wa)


# Compiled once and reused for every cosmology.
_ics_batch = jax.jit(jax.vmap(_ics_one, in_axes=(0, 0) + (None,) * 8))


def build_kernel_inputs(theta_list, *, thermo_kwargs=THERMO_KW, tau_out=None, k_nodes=None):
    """All arrays the kernel needs for a batch, plus the reference objects for the reference.

    Returns (arrays, objs). arrays: k (N_K,), t0 (N_K,), rtol/atol (N_K,), tau_out (N_TAU,),
    U (B, N_UNIFORM) -- EACH cosmology's own ln-tau knots (they end at its own tau0) --,
    Y/S (B, 3, N_UNIFORM), bgv (B, 11),
    y0 (B, N_K, NVAR), src_tab (B, N_TAU, 4)
    = (a, opacity, visibility, exp(-kappa)) at tau_out, tau0 (B,). tau_out is cosmology 0's grid,
    shared by the batch.
    """
    # k_nodes: an arbitrary ascending k grid [1/Mpc]; None = the 160 Chebyshev nodes.
    k = np.asarray(_cheb_k_nodes(N_K)) if k_nodes is None else np.asarray(k_nodes, dtype=np.float64)
    t0 = np.maximum(np.minimum(0.001 / k, 0.1), 1e-5)
    is_loose = k > DEFAULT_PER_K_TOL['k_split']
    rtol = np.where(is_loose, DEFAULT_PER_K_TOL['rtol_hi'], DEFAULT_PER_K_TOL['rtol_lo'])
    atol = np.where(is_loose, DEFAULT_PER_K_TOL['atol_hi'], DEFAULT_PER_K_TOL['atol_lo'])
    Us, Ys, Ss, bgvs, y0s, srcs, tau0s, objs = [], [], [], [], [], [], [], []
    for theta in theta_list:
        p = _params(theta)
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p, **(thermo_kwargs or {}))
        g = P.tabulate_perturbation_inputs(bg, th, uniform_interp=True, n_uniform=N_UNIFORM)
        sp = [g['sp_a']._u, g['sp_opacity']._u, g['sp_cs2']._u]
        Uc = np.asarray(sp[0]._x)
        for s in sp[1:]:
            if not (np.array_equal(np.asarray(s._x), Uc)):
                raise AssertionError
        Us.append(Uc)
        if tau_out is None:
            tau_out = np.asarray(place_tau_nodes(n_nodes=N_TAU, k_top=float(k[-1]), bg=bg, thermo=th,
                                                 tau_range=(1.0, float(bg['tau0']) - 1.0)))
        Ys.append(np.stack([np.asarray(s._y) for s in sp]))
        Ss.append(np.stack([np.asarray(s._S) for s in sp]))
        bgv = np.asarray(g['bg_vec']); bgvs.append(bgv)
        y0 = _ics_batch(jnp.asarray(k), jnp.asarray(t0), bg['grhornomass'], bg['grhob'], bg['grhoc'],
                        g['grho_rad'], bgv[6], bgv[5], bgv[7], bgv[8])
        y0s.append(np.asarray(y0))
        to = jnp.asarray(tau_out)
        srcs.append(np.stack([np.asarray(g['sp_a'].evaluate(to)), np.asarray(g['sp_opacity'].evaluate(to)),
                              np.asarray(g['sp_vis'].evaluate(to)), np.asarray(g['sp_exptau'].evaluate(to))], -1))
        tau0s.append(float(bg['tau0']))
        objs.append(dict(params=p, bg=bg, thermo=th, pgrid=g))
    arrays = dict(k=k, t0=t0, rtol=rtol, atol=atol, tau_out=tau_out, U=np.stack(Us), Y=np.stack(Ys), S=np.stack(Ss),
                  bgv=np.stack(bgvs), y0=np.stack(y0s), src_tab=np.stack(srcs), tau0=np.asarray(tau0s))
    return arrays, objs


def reference_sources(arrays, obj, *, max_steps=MAX_STEPS):
    """Reference per-k kvaerno5 sources for one cosmology: (N_K, N_TAU, 5), via _evolve_single_k."""
    g, bg = obj['pgrid'], obj['bg']
    to = jnp.asarray(arrays['tau_out'])

    def one(k, rt, at):
        out = _evolve_single_k(
            k, to, g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_cs2'], g['sp_vis'], g['sp_exptau'],
            g['tau0'], bg['grhornomass'], bg['grhob'], bg['grhoc'], g['grho_rad'],
            logrhonu_spline=g['logrhonu_spline'], logpnu_spline=g['logpnu_spline'],
            has_massive_nu_pert=False, rtol=rt, atol=at, max_steps=max_steps, lmax=LMAX,
            solver_name='kvaerno5', rhs_concat=True)
        return jnp.stack(out, -1)
    f = jax.jit(one)
    return np.stack([np.asarray(f(jnp.asarray(kk), rt, at))
                     for kk, rt, at in zip(arrays['k'], arrays['rtol'], arrays['atol'])])


# ----------------------------------------------------------------------------------------------
# Flat layout for the gradsolve translator: rhs_flat(t, y, p, tab)
#   y   : (NVAR,) = (41,)
#   p   : (7,) = (k, grhog, grhornomass, grhoc, grhob, grhov, grho_mnu)   -- per trajectory
#   tab : (TAB_LEN,) per cosmology = [u0, du, Y_lna(n), S_lna(n), Y_lnopac(n), S_lnopac(n),
#                                     Y_lncs2(n), S_lncs2(n)],  n = N_UNIFORM, u = ln(tau)
# Lookup: i = clip(floor((u - u0)/du), 0, n-2); knots u_i = u0 + i du (reference stores the
# linspace knots; the two agree to round-off). No searchsorted, no cond.
# ----------------------------------------------------------------------------------------------
P_NAMES = ("k", "grhog", "grhornomass", "grhoc", "grhob", "grhov", "grho_mnu")
TAB_LEN = 2 + 6 * N_UNIFORM
# bg_vec[6:11] for flat LCDM at mnu = 0: amnu, w0, wa, cs2_fld, K (read only by inactive branches).
_BG_TAIL = (0.0, -1.0, 0.0, 1.0, 0.0)


def pack_tab(arrays, c):
    """Cosmology c's flat table, on ITS OWN knots arrays['U'][c]. A 1-D U is accepted only for a
    one-cosmology batch (a multi-cosmology batch needs one knot array per cosmology)."""
    U = np.asarray(arrays['U'])
    if U.ndim == 2:
        U = U[c]
    elif np.shape(arrays['Y'])[0] > 1:
        raise ValueError("arrays['U'] is one knot array for a multi-cosmology batch: each cosmology's Y/S sit "
                         "on its own knots (ending at its own tau0); rebuild with build_kernel_inputs")
    n = U.shape[0]
    u0, du = float(U[0]), float((U[-1] - U[0]) / (n - 1))
    parts = [np.array([u0, du])]
    for j in range(3):
        parts += [arrays['Y'][c, j], arrays['S'][c, j]]
    out = np.concatenate(parts)
    if not (out.shape == (TAB_LEN,)):
        raise AssertionError
    return out


def check_packed_tables(arrays, tol=1e-10):
    """Input check: for every cosmology, the kernel's lookup (_lookup_flat on pack_tab) of a and
    opacity at tau_out against the JAX path's own splines at tau_out (src_tab columns 0, 1). Returns the worst
    |d ln| over cosmologies; raises above tol."""
    u = jnp.log(jnp.asarray(arrays['tau_out']))
    worst, per = 0.0, []
    for c in range(np.shape(arrays['Y'])[0]):
        tab = jnp.asarray(pack_tab(arrays, c))
        e = max(float(np.max(np.abs(np.log(np.asarray(_lookup_flat(tab, j, u)))
                                    - np.log(arrays['src_tab'][c, :, j])))) for j in (0, 1))
        per.append(e); worst = max(worst, e)
    if not worst < tol:
        raise AssertionError(f"packed tables off reference by up to {worst:.3e} in ln (per cosmology {per})")
    return worst


def pack_p(arrays, c):
    """(N_K, 7) per-trajectory parameter rows for cosmology c."""
    g = arrays['bgv'][c]
    return np.stack([np.concatenate([[kk], g[:6]]) for kk in arrays['k']])


def _lookup_flat(tab, j, u):
    n = N_UNIFORM
    u0, du = tab[0], tab[1]
    i = jnp.clip(jnp.floor((u - u0) / du).astype(jnp.int32), 0, n - 2)
    oY = 2 + 2 * j * n
    oS = oY + n
    s = (u - (u0 + i * du)) / du
    A, B = 1.0 - s, s
    v = (A * tab[oY + i] + B * tab[oY + i + 1]
         + ((A**3 - A) * tab[oS + i] + (B**3 - B) * tab[oS + i + 1]) * du * du / 6.0)
    return jnp.exp(v)


def rhs_flat(t, y, p, tab):
    u = jnp.log(t)
    a = _lookup_flat(tab, 0, u)
    opac = _lookup_flat(tab, 1, u)
    cs2 = _lookup_flat(tab, 2, u)
    bgv = jnp.concatenate([p[1:7], jnp.asarray(_BG_TAIL, dtype=p.dtype)])
    dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], bgv,
                                         logrhonu_spline=_ZERO, nvar=NVAR, hier=HIER)
    return dy


def spread_thetas(n, seed=0):
    """n cosmologies uniformly within about +-2 sigma (Planck 2018) of the fiducial."""
    gen = np.random.default_rng(seed)
    fid = np.array([0.02237, 0.1200, 0.6736, 0.9649, 2.1e-9, 0.0544])
    sig = np.array([0.00015, 0.0012, 0.0054, 0.0042, 0.03e-9, 0.0073])
    names = ("omega_b_h2", "omega_c_h2", "h", "n_s", "A_s", "tau_reion")
    out = [dict(zip(names, fid))]
    for _ in range(n - 1):
        out.append(dict(zip(names, fid + 2.0 * sig * gen.uniform(-1, 1, 6))))
    return out


def dump_kernel_inputs(path, theta_list, tau_out=None, k_nodes=None):
    """Write the flat kernel inputs for a batch: tab (B, TAB_LEN), p (B, N_K, 7), y0 (B, N_K, NVAR),
    t0 (N_K,), t_end (B,), rtol/atol (N_K,), k, tau_out, src_tab (B, N_TAU, 4), bgv (B, 11)."""
    arrays, _ = build_kernel_inputs(theta_list, tau_out=tau_out, k_nodes=k_nodes)
    check_packed_tables(arrays)
    B = len(theta_list)
    for c in range(B):
        if not (np.allclose(arrays['bgv'][c][6:], _BG_TAIL)):
            raise AssertionError(arrays['bgv'][c])
    np.savez(path, tab=np.stack([pack_tab(arrays, c) for c in range(B)]),
             p=np.stack([pack_p(arrays, c) for c in range(B)]), y0=arrays['y0'], t0=arrays['t0'],
             t_end=np.full(B, arrays['tau_out'][-1]), rtol=arrays['rtol'], atol=arrays['atol'],
             k=arrays['k'], tau_out=arrays['tau_out'], src_tab=arrays['src_tab'], bgv=arrays['bgv'],
             norm_idx=np.asarray(NORM_IDX), nvar=np.asarray(NVAR))
    return arrays


# ----------------------------------------------------------------------------------------------
# C_ell from kernel sources through the JAX path's line of sight (compute_cls's own source
# cache). The kernel sources enter the same line-of-sight assembly.
# ----------------------------------------------------------------------------------------------
CLS_KW = dict(N_k_ode=N_K, k_interp='cheb', N_k_fine=6000, N_tau=N_TAU, bessel_method='table',
              uniform_interp=True, lmax=LMAX,   # the reference knobs
              parallel_mode='sequential')       # the source cache lives on the bucketing path; 'chunked'
                                                # turns bucketing off and skips it


def _cls_call(theta, tau_out, cache_dir):
    from gravitax.assembly import compute_cls
    p = _params(theta)
    bg = compute_background(p)
    th = compute_thermodynamics(bg, p, **THERMO_KW)
    return compute_cls(bg, th, p, tau_out=jnp.asarray(tau_out), source_cache_dir=cache_dir, **CLS_KW)


def cls_from_sources(S, theta, tau_out, cache_dir):
    """D_ell (TT, EE, TE, pp) from sources S (N_K, N_TAU, 5) via reference compute_cls.

    Returns (kernel_out, reference_out, reference_sources (N_K, N_TAU, 5)).
    """
    import glob, os, shutil
    os.makedirs(cache_dir, mode=0o777, exist_ok=True)
    before = set(glob.glob(os.path.join(cache_dir, 'sources_*.npz')))
    prod = _cls_call(theta, tau_out, cache_dir)
    new = sorted(set(glob.glob(os.path.join(cache_dir, 'sources_*.npz'))) - before)
    if not (len(new) == 1):
        raise AssertionError(f"expected one new cache file, got {new}")
    path = new[0]
    with np.load(path, allow_pickle=False) as f:
        payload = {k: f[k] for k in f.files}
    fields = [k for k in payload if k not in ('k_arr', 'tau_out', 'meta')]
    fields = sorted(fields)   # the five source fields, whatever their names
    order = ['sources_j0', 'sources_j1', 'sources_j2', 'sources_E', 'sources_weyl']
    if set(order) <= set(payload):
        fields = order
    prod_S = np.stack([payload[f] for f in fields], -1)
    shutil.copy(path, path + '.production')
    for c, f in enumerate(fields):
        payload[f] = np.asarray(S[..., c], dtype=payload[f].dtype)
    np.savez(path, **payload)
    kern = _cls_call(theta, tau_out, cache_dir)
    shutil.move(path + '.production', path)
    return kern, prod, prod_S


# ----------------------------------------------------------------------------------------------
# MASSIVE NEUTRINOS, NVAR = 121 (lmax 12 + 5 q-bins x 16).
# The JAX path runs the SCATTER RHS `_mode_equations` here (the scatter right-hand side is used for massive neutrinos), with
# the tight-coupling sigmoid blend and the RSA/UFA sigmoid blends at the _evolve_single_k defaults
# (rsa 160, ufa 240). All blends are smooth sigmoids (no cond).
# Extra inputs vs massless: amnu, d(opacity)/dtau (TCA), ln rho_nu(ln a) and ln p_nu(ln a) on 512 uniform ln-a
# knots (ln p_nu enters through perturbations._gpres_mnu_t).
#   p_mnu  : (8,) = (k, grhog, grhornomass, grhoc, grhob, grhov, grho_mnu, amnu)
#   tab_mnu: [massless tab (2 + 6 n)] + [lna0, dlna, Y_lnrhonu(512), S_lnrhonu(512)]
#                                     + [lna0, dlna, Y_lnpnu(512), S_lnpnu(512)]
#   srctab row (sources_flat_mnu): (a, opacity, visibility, exp(-kappa), ln rho_nu, ln p_nu) at the save time
# d(opacity)/dtau = opacity * (d ln opacity / d ln tau) / tau from the same ln-tau cubic (the non-uniform
# CubicSpline has a derivative method).
# ----------------------------------------------------------------------------------------------
HIER_MNU = P.make_hierarchy_config(lmaxg=LMAX, lmaxpol=LMAX, lmaxnr=LMAX, rsa_threshold=160.0,
                                   ufa_threshold=240.0)
NVAR_MNU = HIER_MNU['nvar']              # 121
N_NU = 512
TAB_MNU_LEN = TAB_LEN + 2 * (2 + 2 * N_NU)
OFF_LNRHONU, OFF_LNPNU = TAB_LEN, TAB_LEN + 2 + 2 * N_NU
SRC_ROW_MNU = 6


class _ValD:
    def __init__(self, v, dv):
        self.v, self.dv = v, dv

    def evaluate(self, x):
        return self.v

    def derivative(self, x):
        return self.dv


class _LnAUniform:
    """ln rho_nu(ln a): natural cubic on uniform ln-a knots (the CubicSpline knots are uniform)."""

    def __init__(self, tab, off):
        self.tab, self.off = tab, off

    def evaluate(self, lna):
        t, o, n = self.tab, self.off, N_NU
        x0, dx = t[o], t[o + 1]
        i = jnp.clip(jnp.floor((lna - x0) / dx).astype(jnp.int32), 0, n - 2)
        s = (lna - (x0 + i * dx)) / dx
        A, B = 1.0 - s, s
        oY, oS = o + 2, o + 2 + n
        return (A * t[oY + i] + B * t[oY + i + 1]
                + ((A**3 - A) * t[oS + i] + (B**3 - B) * t[oS + i + 1]) * dx * dx / 6.0)

    def derivative(self, lna):
        """d/d ln a of the same cubic piece (the massive-neutrino fluid's d ln p_nu / d ln a); the
        formula of _lookup_flat_with_dlog."""
        t, o, n = self.tab, self.off, N_NU
        x0, dx = t[o], t[o + 1]
        i = jnp.clip(jnp.floor((lna - x0) / dx).astype(jnp.int32), 0, n - 2)
        d = lna - (x0 + i * dx)
        oY, oS = o + 2, o + 2 + n
        y0, y1, s0, s1 = t[oY + i], t[oY + i + 1], t[oS + i], t[oS + i + 1]
        return (y1 - y0) / dx - dx * (s1 + 2.0 * s0) / 6.0 + s0 * d + (s1 - s0) / (2.0 * dx) * d * d


def _lookup_flat_with_dlog(tab, j, u):
    """(value, d ln value / d u) of the ln-tau cubic j."""
    n = N_UNIFORM
    u0, du = tab[0], tab[1]
    i = jnp.clip(jnp.floor((u - u0) / du).astype(jnp.int32), 0, n - 2)
    oY = 2 + 2 * j * n
    oS = oY + n
    d = u - (u0 + i * du)
    y0, y1, s0, s1 = tab[oY + i], tab[oY + i + 1], tab[oS + i], tab[oS + i + 1]
    s = d / du
    A, B = 1.0 - s, s
    v = A * y0 + B * y1 + ((A**3 - A) * s0 + (B**3 - B) * s1) * du * du / 6.0
    dv = (y1 - y0) / du - du * (s1 + 2.0 * s0) / 6.0 + s0 * d + (s1 - s0) / (2.0 * du) * d * d
    return jnp.exp(v), dv


def rhs_flat_mnu(t, y, p, tab):
    u = jnp.log(t)
    a = _lookup_flat(tab, 0, u)
    opac, dlnop = _lookup_flat_with_dlog(tab, 1, u)
    cs2 = _lookup_flat(tab, 2, u)
    bgv = jnp.concatenate([p[1:8], jnp.asarray(_BG_TAIL[1:], dtype=p.dtype)])
    return P._mode_equations(t, y, p[0], bgv, _Val(a), _ValD(opac, opac * dlnop / t), _Val(cs2),
                            logrhonu_spline=_LnAUniform(tab, OFF_LNRHONU), nvar=NVAR_MNU, hier=HIER_MNU,
                            logpnu_spline=_LnAUniform(tab, OFF_LNPNU))


def sources_flat_mnu(t, y, p, s6):
    """Massive-neutrino sources at one save time: p (8,) as rhs_flat_mnu, s6 (6,) = (a, opacity, visibility,
    exp(-kappa), ln rho_nu, ln p_nu) at t. Returns (5,) = (j0, j1, j2, E, weyl), as sources_point."""
    bgv = jnp.concatenate([p[1:8], jnp.asarray(_BG_TAIL[1:], dtype=p.dtype)])
    ISW, mono, sig_vb, vis_o, polter, src_E, weyl = _compute_source_functions_jax(
        t, y, p[0], bgv, _Val(s6[0]), _Val(s6[1]), _Val(s6[2]), _Val(s6[3]), None,
        logrhonu_spline=_Val(s6[4]), logpnu_spline=_Val(s6[5]), nqmax=HIER_MNU['nqmax'],
        ix_nu=HIER_MNU['ix_nu'], ix_pol=HIER_MNU['ix_pol'], ix_r=HIER_MNU['ix_r'])
    j0 = ISW + vis_o * mono + 0.625 * vis_o * polter
    j1 = vis_o * sig_vb
    j2 = 1.875 * vis_o * polter
    return jnp.stack([j0, j1, j2, src_E, weyl])


def pack_tab_mnu(arrays, c, logrhonu_spline, logpnu_spline):
    parts = [pack_tab(arrays, c)]
    for spl in (logrhonu_spline, logpnu_spline):
        x = np.asarray(spl._x)
        if not (x.shape == (N_NU,) and np.allclose(np.diff(x), (x[-1] - x[0]) / (N_NU - 1), rtol=1e-9, atol=0)):
            raise AssertionError
        parts += [[x[0], (x[-1] - x[0]) / (N_NU - 1)], np.asarray(spl._y), np.asarray(spl._S)]
    out = np.concatenate(parts)
    if not (out.shape == (TAB_MNU_LEN,)):
        raise AssertionError
    return out


def sources_flat(t, y, p, s4):
    """Flat wrapper for the kernel's dense output:
    t scalar save time, y (NVAR,), p (7,) as rhs_flat, s4 (4,) = (a, opacity, visibility, exp(-kappa))
    at t. Returns (5,) = (j0, j1, j2, E, weyl)."""
    bgv = jnp.concatenate([p[1:7], jnp.asarray(_BG_TAIL, dtype=p.dtype)])
    return sources_point(y, t, p[0], s4[0], s4[1], s4[2], s4[3], bgv)


# ----------------------------------------------------------------------------------------------
# Massive-neutrino inputs for the 121-variable kernel (mnu = 0.06).
# Same construction as build_kernel_inputs / dump_kernel_inputs, on the massive path: the reference uniform
# ln-tau tables (uniform_interp=True, 16000 knots; d opacity / d tau from the same cubic, spline.LogTauUniformSpline
# .derivative), the reference massive ICs (121 variables, HIER_MNU), and the flat layout of rhs_flat_mnu /
# sources_flat_mnu. The physics is perturbations.py's.
# ----------------------------------------------------------------------------------------------
def _ics_one_mnu(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu, grho_mnu, w0, wa):
    return P.initial_state_adiabatic(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu=amnu, grho_mnu=grho_mnu,
                           nvar=NVAR_MNU, nqmax=HIER_MNU['nqmax'], ix_r=HIER_MNU['ix_r'], ix_nu=HIER_MNU['ix_nu'],
                           w0_de=w0, wa_de=wa)


_ics_batch_mnu = jax.jit(jax.vmap(_ics_one_mnu, in_axes=(0, 0) + (None,) * 8))


def build_kernel_inputs_mnu(theta_list, *, thermo_kwargs=THERMO_KW, tau_out=None, k_nodes=None):
    """build_kernel_inputs for the massive-neutrino route (every theta must carry mnu > 0). Adds, per cosmology:
    tab (TAB_MNU_LEN,) = pack_tab_mnu; src_tab (N_TAU, 6) = (a, opacity, visibility, exp(-kappa), ln rho_nu,
    ln p_nu) at tau_out, the last two taken at ln a(tau_out), where the reference right-hand side reads them; y0 (N_K, 121).
    tau_out = cosmology 0's reference tau grid unless given (shared by the batch, as the JAX path's batched)."""
    k = np.asarray(_cheb_k_nodes(N_K)) if k_nodes is None else np.asarray(k_nodes, dtype=np.float64)
    t0 = np.maximum(np.minimum(0.001 / k, 0.1), 1e-5)
    is_loose = k > DEFAULT_PER_K_TOL['k_split']
    rtol = np.where(is_loose, DEFAULT_PER_K_TOL['rtol_hi'], DEFAULT_PER_K_TOL['rtol_lo'])
    atol = np.where(is_loose, DEFAULT_PER_K_TOL['atol_hi'], DEFAULT_PER_K_TOL['atol_lo'])
    out = {n: [] for n in ("U", "Y", "S", "tab", "bgv", "y0", "src_tab", "tau0")}
    objs = []
    for theta in theta_list:
        p = _params(theta)
        if not (float(p['mnu']) > 0.0):
            raise AssertionError("build_kernel_inputs_mnu: theta without mnu > 0")
        bg = compute_background(p)
        th = compute_thermodynamics(bg, p, **(thermo_kwargs or {}))
        g = P.tabulate_perturbation_inputs(bg, th, uniform_interp=True, n_uniform=N_UNIFORM)
        sp = [g['sp_a']._u, g['sp_opacity']._u, g['sp_cs2']._u]
        Uc = np.asarray(sp[0]._x)
        for s in sp[1:]:
            if not (np.array_equal(np.asarray(s._x), Uc)):
                raise AssertionError
        if tau_out is None:
            tau_out = np.asarray(place_tau_nodes(n_nodes=N_TAU, k_top=float(k[-1]), bg=bg, thermo=th,
                                                 tau_range=(1.0, float(bg['tau0']) - 1.0)))
        one = dict(U=Uc[None], Y=np.stack([np.asarray(s._y) for s in sp])[None],
                   S=np.stack([np.asarray(s._S) for s in sp])[None])
        out["U"].append(Uc); out["Y"].append(one["Y"][0]); out["S"].append(one["S"][0])
        out["tab"].append(pack_tab_mnu(one, 0, g['logrhonu_spline'], g['logpnu_spline']))
        bgv = np.asarray(g['bg_vec']); out["bgv"].append(bgv)
        out["y0"].append(np.asarray(_ics_batch_mnu(jnp.asarray(k), jnp.asarray(t0), bg['grhornomass'], bg['grhob'],
                                                    bg['grhoc'], g['grho_rad'], bgv[6], bgv[5], bgv[7], bgv[8])))
        to = jnp.asarray(tau_out)
        a_o = g['sp_a'].evaluate(to)
        lna = jnp.log(jnp.maximum(a_o, 1e-30))
        out["src_tab"].append(np.stack([np.asarray(a_o), np.asarray(g['sp_opacity'].evaluate(to)),
                                        np.asarray(g['sp_vis'].evaluate(to)), np.asarray(g['sp_exptau'].evaluate(to)),
                                        np.asarray(g['logrhonu_spline'].evaluate(lna)),
                                        np.asarray(g['logpnu_spline'].evaluate(lna))], -1))
        out["tau0"].append(float(bg['tau0']))
        objs.append(dict(params=p, bg=bg, thermo=th, pgrid=g))
    arrays = dict(k=k, t0=t0, rtol=rtol, atol=atol, tau_out=np.asarray(tau_out),
                  **{n: np.stack(v) if n != "tau0" else np.asarray(v) for n, v in out.items()})
    return arrays, objs


def pack_p_mnu(arrays, c):
    """(N_K, 8) per-trajectory rows (k, grhog, grhornomass, grhoc, grhob, grhov, grho_mnu, amnu) for cosmology c."""
    g = arrays['bgv'][c]
    return np.stack([np.concatenate([[kk], g[:7]]) for kk in arrays['k']])


def check_mnu_flat(arrays, objs, c=0, n_points=200, seed=11):
    """Input check of the massive layout for cosmology c, against the JAX path's own objects:
    rhs_flat_mnu(tab) vs perturbations._mode_equations on the reference uniform tables, and sources_flat_mnu(src row)
    vs solvers._compute_source_functions_jax, at random (k, tau, y). Returns (rhs, sources) worst |diff| / max|ref|."""
    g = objs[c]['pgrid']
    tab, P8 = jnp.asarray(arrays['tab'][c]), pack_p_mnu(arrays, c)
    f_flat = jax.jit(rhs_flat_mnu)
    f_prod = jax.jit(lambda t, y, k: P._mode_equations(t, y, k, g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_cs2'],
                                                      logrhonu_spline=g['logrhonu_spline'], nvar=NVAR_MNU,
                                                      hier=HIER_MNU, logpnu_spline=g['logpnu_spline']))
    s_flat = jax.jit(sources_flat_mnu)

    def s_prod(t, y, k):
        r = _compute_source_functions_jax(t, y, k, g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_vis'],
                                          g['sp_exptau'], None, logrhonu_spline=g['logrhonu_spline'],
                                          logpnu_spline=g['logpnu_spline'], nqmax=HIER_MNU['nqmax'],
                                          ix_nu=HIER_MNU['ix_nu'], ix_pol=HIER_MNU['ix_pol'], ix_r=HIER_MNU['ix_r'])
        ISW, mono, sig_vb, vis_o, polter, src_E, weyl = r
        return jnp.stack([ISW + vis_o * mono + 0.625 * vis_o * polter, vis_o * sig_vb, 1.875 * vis_o * polter, src_E, weyl])
    s_prod = jax.jit(s_prod)
    gen = np.random.default_rng(seed)
    w_rhs = w_src = 0.0
    to = arrays['tau_out']
    for _ in range(n_points):
        ik = int(gen.integers(0, arrays['k'].size)); k = float(arrays['k'][ik])
        y = jnp.asarray(gen.standard_normal(NVAR_MNU))
        t = float(np.exp(gen.uniform(np.log(max(arrays['t0'][ik] * 2, 1e-3)), np.log(float(to[-1])))))
        a, b = np.asarray(f_flat(t, y, jnp.asarray(P8[ik]), tab)), np.asarray(f_prod(t, y, k))
        w_rhs = max(w_rhs, float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)))
        j = int(gen.integers(0, to.size))
        a = np.asarray(s_flat(float(to[j]), y, jnp.asarray(P8[ik]), jnp.asarray(arrays['src_tab'][c, j])))
        b = np.asarray(s_prod(float(to[j]), y, k))
        w_src = max(w_src, float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)))
    return w_rhs, w_src


def reference_sources_mnu(arrays, obj, *, max_steps=MAX_STEPS):
    """Reference per-k kvaerno5 sources on the massive path for one cosmology: (N_K, N_TAU, 5). The call
    compute_cls's chunked path makes (assembly._solve_one_k_tol): scatter RHS, has_massive_nu_pert=True, lmax 12,
    RSA/UFA thresholds at the _evolve_single_k defaults; tolerances from arrays['rtol'/'atol'] (per node)."""
    g, bg = obj['pgrid'], obj['bg']
    to = jnp.asarray(arrays['tau_out'])

    def one(k, rt, at):
        out = _evolve_single_k(
            k, to, g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_cs2'], g['sp_vis'], g['sp_exptau'],
            g['tau0'], bg['grhornomass'], bg['grhob'], bg['grhoc'], g['grho_rad'],
            logrhonu_spline=g['logrhonu_spline'], logpnu_spline=g['logpnu_spline'],
            has_massive_nu_pert=True, rtol=rt, atol=at, max_steps=max_steps, lmax=LMAX,
            solver_name='kvaerno5', rhs_concat=True)          # the scatter right-hand side is used (massive)
        return jnp.stack(out, -1)
    f = jax.jit(one)
    return np.stack([np.asarray(f(jnp.asarray(kk), rt, at))
                     for kk, rt, at in zip(arrays['k'], arrays['rtol'], arrays['atol'])])


def dump_kernel_inputs_mnu(path, arrays, cells, rtol=None, atol=None):
    """Write the massive flat inputs: tab (B, TAB_MNU_LEN), p (B, N_K, 8), y0 (B, N_K, 121), t0 (N_K,), t_end (B,),
    rtol/atol (N_K,) (the kernel's, if given; the per-k tolerance always as rtol_lane/atol_lane), k, tau_out,
    src_tab (B, N_TAU, 6), bgv (B, 11), tau0 (B,), norm_idx, nvar = 121, cells."""
    B = arrays['tab'].shape[0]
    for c in range(B):
        if not (np.allclose(arrays['bgv'][c][7:], _BG_TAIL[1:])):
            raise AssertionError(arrays['bgv'][c])
        if not (arrays['bgv'][c][6] > 0):
            raise AssertionError("amnu = 0 in a massive dump")
    np.savez(path, tab=arrays['tab'], p=np.stack([pack_p_mnu(arrays, c) for c in range(B)]), y0=arrays['y0'],
             t0=arrays['t0'], t_end=np.full(B, arrays['tau_out'][-1]),
             rtol=arrays['rtol'] if rtol is None else rtol, atol=arrays['atol'] if atol is None else atol,
             rtol_lane=arrays['rtol'], atol_lane=arrays['atol'], k=arrays['k'], tau_out=arrays['tau_out'],
             src_tab=arrays['src_tab'], bgv=arrays['bgv'], tau0=arrays['tau0'], norm_idx=np.asarray(NORM_IDX),
             nvar=np.asarray(NVAR_MNU), tab_len=np.asarray(TAB_MNU_LEN), off_lnrhonu=np.asarray(OFF_LNRHONU),
             off_lnpnu=np.asarray(OFF_LNPNU), cells=np.asarray(cells))


# ----------------------------------------------------------------------------------------------
# P(k) VARIANT.
# Linear matter P(k, z) and sigma_8, massless neutrinos, over k = 1e-4 .. 100 Mpc^-1 and 73 redshifts linspace(0, 3.6).
# One extra kernel launch per batch, beside the C_ell one.
# Against the C_ell kernel (everything else identical: tables, p rows, ICs, controller):
#   rhs        rhs_flat_pk: the same bare concatenated hierarchy with the massless-neutrino tower at lmax PK_LMAXNR (50)
#              instead of 12 (photons and polarisation stay at 12, so y[0:41] keep the C_ell layout up to the neutrino
#              block, which grows: NVAR_PK = 79). P(k) depends on both truncations (fractional changes, the same at z = 0
#              and z = 1, mean over each k range in ln k):
#              raising photons and polarisation from lmax 12 to 50 lowers P(k) by 5e-5 of its value at k = 0.05-0.2 Mpc^-1;
#              raising the massless neutrinos from lmax 50 to 100 lowers it by 3.5e-5, 1.6e-4 and 4.8e-4 at k = 0.2-0.5,
#              0.5-2 and 2-10 Mpc^-1. P(k) is converged with photons and polarisation at lmax 30 and neutrinos at 100.
#   k nodes    pk_k_nodes(): PK_PANELS composite Chebyshev nodes in ln k (106), interpolation of delta / k^2 by
#              assembly._panel_barycentric_interp1d (as compute_cls's 'cheb_panels').
#   start      pk_start_times: the C_ell rule max(min(0.001/k, 0.1), 1e-5) floored at the tables' first knot
#              (tau ~ 4.6e-4 Mpc, a = 1e-9); start times are floored at the first table knot. At the floor, k tau_start = 0.046 at k = 100.
#   saves      tau(z_i) of the 73 redshifts, PER COSMOLOGY (ascending tau, so z descending); the last save is tau0 = t1.
#   sources    sources_flat_pk(t, y, p, s4) -> (delta_cb, delta_c, delta_b); delta_cb = (grhoc delta_c + grhob delta_b)
#              / (grhoc + grhob), compute_pk's P_k weighting. s4 = (a, opacity, visibility, exp(-kappa)) at the save,
#              the C_ell table layout, unused.
#   norm       RMS over y[0:4] (etak, delta_c, delta_b, v_b): matter only.
#   tolerances the C_ell per-k rule (DEFAULT_PER_K_TOL) with rtol / atol x a factor above k = 0.01 (pk_tolerances;
#              the factor is PK_TOL_HI_FACTOR).
#   psi guard  off (the P(k) problem has no psi term).
# P(k, z) = 2 pi^2 / k^3 * A_s (k / k_pivot)^(n_s - 1) * delta_cb(k, z)^2 [Mpc^3] (compute_pk's normalisation: the same
# ICs, unit initial curvature); sigma_8 = top hat R = 8 / h Mpc on the z = 0 column.
# ----------------------------------------------------------------------------------------------
# Opt-in (the 'accurate' setting, gravitax/data/gpu_settings/settings/accurate_pk_grad.env; described in
# gravitax/data/accurate_preset/README.md): GX_PK_LMAXG = photon and polarisation lmax and GX_PK_LMAXNR =
# massless-neutrino lmax of the P(k) problem. Unset = 12 (LMAX) and 50; accurate_pk_grad.env sets 30 and 100.
PK_LMAXNR = int(_os.environ.get("GX_PK_LMAXNR") or 50)
PK_LMAXG = int(_os.environ.get("GX_PK_LMAXG") or LMAX)
HIER_PK = P.make_hierarchy_config(lmaxnu=0, nqmax=0, lmaxg=PK_LMAXG, lmaxpol=PK_LMAXG, lmaxnr=PK_LMAXNR)
NVAR_PK = HIER_PK['nvar']                 # 79
PK_Z = np.linspace(0.0, 3.6, 73)
# Opt-in: GX_PK_NCOUNTS = Chebyshev nodes per P(k) panel, comma separated (accurate_pk_grad.env: 16,24,120,40,30,20,20 on
# the seven panels of its GX_PK_EDGES, 264 distinct nodes, the shared panel edges counted once). Unset = (8, 12, 60, 20, 10).
# Opt-in: GX_PK_EDGES = the panel edges in k [1/Mpc], comma separated, one more than the GX_PK_NCOUNTS entries. Unset =
# (1e-4, 3e-3, 0.02, 0.4, 5, 100). accurate_pk_grad.env splits [0.4, 5] at 0.8 and 1.6
# (panels of 40, 30 and 20 nodes), a refined set of panels for the baryon-oscillation range.
_PK_EDGES = (tuple(float(x) for x in _os.environ["GX_PK_EDGES"].split(",")) if _os.environ.get("GX_PK_EDGES")
             else (1e-4, 3e-3, 0.02, 0.4, 5.0, 100.0))
PK_PANELS = (_PK_EDGES,
             tuple(int(x) for x in (_os.environ.get("GX_PK_NCOUNTS") or "8,12,60,20,10").split(",")))
if not (len(PK_PANELS[1]) == len(PK_PANELS[0]) - 1 and min(PK_PANELS[1]) >= 2):
    raise AssertionError(PK_PANELS)
if not (all(b > a for a, b in zip(PK_PANELS[0], PK_PANELS[0][1:]))):
    raise AssertionError(PK_PANELS)
PK_NORM_IDX = (0, 1, 2, 3)
PK_NSRC = 3
PK_MAX_STEPS = 32768


def pk_k_nodes(spec=PK_PANELS):
    from gravitax.assembly import _cheb_panel_nodes
    return np.asarray(_cheb_panel_nodes(spec))


def pk_start_times(k, tab):
    """Per-mode start time: the C_ell rule floored at the first knot of this cosmology's tables (tab[0] = u0 = ln tau)."""
    k = np.asarray(k, dtype=np.float64)
    return np.maximum(np.maximum(np.minimum(0.001 / k, 0.1), 1e-5), float(np.exp(tab[0])) * (1.0 + 1e-6))


# Factor applied to rtol / atol above k = 0.01 in the P(k) problem; every caller can pass its own factor.
PK_TOL_HI_FACTOR = 1.0 / 3.0


def pk_tolerances(k, factor=None):
    """Per-mode (rtol, atol): the C_ell per-k rule (k <= 0.01: 1e-5 / 1e-10) with the k > 0.01 pair x factor
    (default PK_TOL_HI_FACTOR)."""
    f = PK_TOL_HI_FACTOR if factor is None else float(factor)
    k = np.asarray(k, dtype=np.float64)
    lo = k <= DEFAULT_PER_K_TOL['k_split']
    return (np.where(lo, DEFAULT_PER_K_TOL['rtol_lo'], DEFAULT_PER_K_TOL['rtol_hi'] * f),
            np.where(lo, DEFAULT_PER_K_TOL['atol_lo'], DEFAULT_PER_K_TOL['atol_hi'] * f))


def rhs_flat_pk(t, y, p, tab):
    """rhs_flat with the neutrino tower at PK_LMAXNR: y (NVAR_PK,), p (7,), tab (TAB_LEN,) as rhs_flat."""
    u = jnp.log(t)
    a = _lookup_flat(tab, 0, u)
    opac = _lookup_flat(tab, 1, u)
    cs2 = _lookup_flat(tab, 2, u)
    bgv = jnp.concatenate([p[1:7], jnp.asarray(_BG_TAIL, dtype=p.dtype)])
    dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], bgv, logrhonu_spline=_ZERO, nvar=NVAR_PK,
                                         hier=HIER_PK)
    return dy


def sources_flat_pk(t, y, p, s4):
    """(delta_cb, delta_c, delta_b) at one save time. p (7,) as rhs_flat (p[3] = grhoc, p[4] = grhob); s4 unused."""
    dc, db = y[1], y[2]
    return jnp.stack([(p[3] * dc + p[4] * db) / (p[3] + p[4]), dc, db])


def _ics_one_pk(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu, grho_mnu, w0, wa):
    return P.initial_state_adiabatic(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu=amnu, grho_mnu=grho_mnu,
                           nvar=NVAR_PK, nqmax=0, ix_r=HIER_PK['ix_r'], ix_nu=HIER_PK['ix_nu'], w0_de=w0, wa_de=wa)


_ics_batch_pk = jax.jit(jax.vmap(_ics_one_pk, in_axes=(0, 0) + (None,) * 8))


def build_pk_inputs(theta_list, *, z=PK_Z, k_nodes=None, thermo_kwargs=THERMO_KW, tol_factor=None):
    """All arrays the P(k) kernel needs for a batch. Returns (arrays, objs):
    k (N_K,), z_save (NZ,) = z of each save (descending), t0 (B, N_K), rtol / atol (N_K,), tau_save (B, NZ) ascending,
    tab (B, TAB_LEN) (pack_tab, each cosmology on its own knots), p (B, N_K, 7), y0 (B, N_K, NVAR_PK),
    src_tab (B, NZ, 4) = (a, opacity, visibility, exp(-kappa)) at the saves, tau0 (B,), and the primordial
    A_s, n_s, k_pivot, n_run and h (B,) for the assembly."""
    from gravitax.background import conformal_time
    k = pk_k_nodes() if k_nodes is None else np.asarray(k_nodes, dtype=np.float64)
    z_save = np.sort(np.asarray(z, dtype=np.float64))[::-1]
    rtol, atol = pk_tolerances(k, tol_factor)
    out = {n: [] for n in ("t0", "tau_save", "tab", "p", "y0", "src_tab", "tau0", "A_s", "n_s", "k_pivot", "n_run", "h")}
    objs = []
    for theta in theta_list:
        prm = _params(theta)
        bg = compute_background(prm)
        th = compute_thermodynamics(bg, prm, **(thermo_kwargs or {}))
        g = P.tabulate_perturbation_inputs(bg, th, uniform_interp=True, n_uniform=N_UNIFORM)
        sp = [g['sp_a']._u, g['sp_opacity']._u, g['sp_cs2']._u]
        U = np.asarray(sp[0]._x)
        for s in sp[1:]:
            if not (np.array_equal(np.asarray(s._x), U)):
                raise AssertionError
        one = dict(U=U[None], Y=np.stack([np.asarray(s._y) for s in sp])[None], S=np.stack([np.asarray(s._S) for s in sp])[None])
        tab = pack_tab(one, 0)
        tau = np.atleast_1d(np.array(conformal_time(jnp.asarray(1.0 / (1.0 + z_save)), bg), dtype=np.float64))
        tau0 = float(bg['tau0'])
        if not (np.all(np.diff(tau) > 0) and abs(tau[-1] - tau0) < 1e-6 * tau0):
            raise AssertionError((tau[-1], tau0))
        tau[-1] = tau0          # the table's last knot; conformal_time agrees to round-off
        bgv = np.asarray(g['bg_vec'])
        if not (np.allclose(bgv[6:], _BG_TAIL)):
            raise AssertionError(bgv)
        t0 = pk_start_times(k, tab)
        to = jnp.asarray(tau)
        out["t0"].append(t0); out["tau_save"].append(tau); out["tab"].append(tab)
        out["p"].append(np.stack([np.concatenate([[kk], bgv[:6]]) for kk in k]))
        out["y0"].append(np.asarray(_ics_batch_pk(jnp.asarray(k), jnp.asarray(t0), bg['grhornomass'], bg['grhob'],
                                                  bg['grhoc'], g['grho_rad'], bgv[6], bgv[5], bgv[7], bgv[8])))
        out["src_tab"].append(np.stack([np.asarray(g['sp_a'].evaluate(to)), np.asarray(g['sp_opacity'].evaluate(to)),
                                        np.asarray(g['sp_vis'].evaluate(to)), np.asarray(g['sp_exptau'].evaluate(to))], -1))
        out["tau0"].append(tau0)
        for n in ("A_s", "n_s", "k_pivot", "h"):
            out[n].append(float(prm[n]))
        out["n_run"].append(float(prm.get("n_run", 0.0)))
        objs.append(dict(params=prm, bg=bg, thermo=th, pgrid=g))
    arrays = dict(k=k, z_save=z_save, rtol=rtol, atol=atol, **{n: np.stack(v) if n in ("t0", "tau_save", "tab", "p", "y0",
                                                                                      "src_tab") else np.asarray(v)
                                                              for n, v in out.items()})
    return arrays, objs


def check_pk_tables(arrays, tol=1e-10):
    """Input check: the kernel lookup of a and opacity at each cosmology's saves against the JAX path's splines
    (src_tab columns 0, 1). Returns the worst |d ln|; raises above tol."""
    worst = 0.0
    for c in range(arrays['tab'].shape[0]):
        tab, u = jnp.asarray(arrays['tab'][c]), jnp.log(jnp.asarray(arrays['tau_save'][c]))
        for j in (0, 1):
            e = float(np.max(np.abs(np.log(np.asarray(_lookup_flat(tab, j, u))) - np.log(arrays['src_tab'][c, :, j]))))
            worst = max(worst, e)
    if not worst < tol:
        raise AssertionError(f"P(k) tables off reference by up to {worst:.3e} in ln")
    return worst


def reference_pk_sources(arrays, c, *, max_steps=PK_MAX_STEPS):
    """Stand-in solve of the P(k) kernel problem for cosmology c: the adaptive Kvaerno5 solver per mode on rhs_flat_pk, the JAX path's
    controller (PID 0.25 / 0.8, scale atol + rtol max(|y_n|, |y_n+1|)) on PK_NORM_IDX, per-mode rtol / atol and start.
    Returns (S (N_K, NZ, 3), n_accepted (N_K,), n_rejected (N_K,)). """
    import diffrax
    from gravitax.solver_status import diffeqsolve as _diffeqsolve
    idx = jnp.asarray(PK_NORM_IDX)

    @jax.jit
    def one(y0, t0, rt, at, prow, tab, ts, s4):
        ctrl = diffrax.PIDController(rtol=rt, atol=at, norm=lambda x: jnp.sqrt(jnp.mean(x[idx] ** 2)),
                                     pcoeff=0.25, icoeff=0.8, dcoeff=0.0)
        sol = _diffeqsolve(diffrax.ODETerm(lambda t, y, a: rhs_flat_pk(t, y, prow, tab)), diffrax.Kvaerno5(),
                                  t0=t0, t1=ts[-1], dt0=None, y0=y0, saveat=diffrax.SaveAt(ts=ts),
                                  stepsize_controller=ctrl, max_steps=max_steps, throw=False)
        ok = sol.result == diffrax.RESULTS.successful
        S = jax.vmap(lambda t, y, s: sources_flat_pk(t, y, prow, s))(ts, sol.ys, s4)
        S = jnp.where(ok, S, jnp.nan)       # a mode that stopped early is NaN (and raises below)
        return S, sol.stats['num_accepted_steps'], sol.stats['num_rejected_steps'], ok
    tab, ts, s4 = jnp.asarray(arrays['tab'][c]), jnp.asarray(arrays['tau_save'][c]), jnp.asarray(arrays['src_tab'][c])
    S, na, nr = [], [], []
    for i in range(arrays['k'].size):
        r = one(jnp.asarray(arrays['y0'][c, i]), float(arrays['t0'][c, i]), float(arrays['rtol'][i]),
                float(arrays['atol'][i]), jnp.asarray(arrays['p'][c, i]), tab, ts, s4)
        if not bool(r[3]):
            raise RuntimeError(f"reference_pk_sources: mode k = {arrays['k'][i]:.4e} did not finish ({int(r[1])} steps)")
        S.append(np.asarray(r[0])); na.append(int(r[1])); nr.append(int(r[2]))
    return np.stack(S), np.asarray(na), np.asarray(nr)


def pk_from_sources(dcb, arrays, c, k_out, *, spec=PK_PANELS):
    """P(k, z) [Mpc^3], shape (NZ, n_out), rows in arrays['z_save'] order, from delta_cb at the nodes (N_K, NZ)."""
    from gravitax.assembly import _panel_barycentric_interp1d
    k_n, k_out = np.asarray(arrays['k']), np.asarray(k_out, dtype=np.float64)
    T = np.asarray(_panel_barycentric_interp1d(jnp.log(jnp.asarray(k_out)), jnp.log(jnp.asarray(k_n)),
                                               jnp.asarray(dcb / k_n[:, None] ** 2), spec=spec))
    d = T * k_out[:, None] ** 2
    A_s, n_s, kp, nr = (float(arrays[n][c]) for n in ("A_s", "n_s", "k_pivot", "n_run"))
    Pr = 2.0 * np.pi ** 2 / k_out ** 3 * A_s * (k_out / kp) ** ((n_s - 1.0) + 0.5 * nr * np.log(k_out / kp))
    return (Pr[:, None] * d ** 2).T


def sigma8_from_pk(k, P0, h):
    """Top hat R = 8/h Mpc on a fine grid (trapezoid in k, compute_pk's formula); P0 at z = 0 on k."""
    x = k * 8.0 / h
    W = np.where(x < 1e-3, 1.0 - x ** 2 / 10.0, 3.0 * (np.sin(x) - x * np.cos(x)) / x ** 3)
    return float(np.sqrt(np.trapezoid(k ** 2 * P0 * W ** 2 / (2.0 * np.pi ** 2), k)))


def dump_pk_kernel_inputs(path, theta_list, *, z=PK_Z, k_nodes=None, tol_factor=None):
    """Write the P(k) kernel inputs: tab (B, TAB_LEN), p (B, N_K, 7), y0 (B, N_K, NVAR_PK), t0 (B, N_K), t_end (B,),
    rtol / atol (N_K,), k, z_save, tau_save (B, NZ), src_tab (B, NZ, 4), tau0, A_s, n_s, k_pivot, n_run, h (B,),
    norm_idx, nvar, psi_guard quad_idx (photon and neutrino quadrupoles, the C_ell indices), panels."""
    arrays, _ = build_pk_inputs(theta_list, z=z, k_nodes=k_nodes, tol_factor=tol_factor)
    check_pk_tables(arrays)
    np.savez(path, tab=arrays['tab'], p=arrays['p'], y0=arrays['y0'], t0=arrays['t0'], t_end=arrays['tau_save'][:, -1],
             rtol=arrays['rtol'], atol=arrays['atol'], k=arrays['k'], z_save=arrays['z_save'], tau_save=arrays['tau_save'],
             src_tab=arrays['src_tab'], tau0=arrays['tau0'], A_s=arrays['A_s'], n_s=arrays['n_s'],
             k_pivot=arrays['k_pivot'], n_run=arrays['n_run'], h=arrays['h'], norm_idx=np.asarray(PK_NORM_IDX),
             nvar=np.asarray(NVAR_PK), quad_idx=np.asarray((4 + 2, HIER_PK['ix_r'] + 2)),
             panels_edges=np.asarray(PK_PANELS[0]), panels_n=np.asarray(PK_PANELS[1]))
    return arrays


# ----------------------------------------------------------------------------------------------
# C_ell kernel problem with a longer massless-neutrino tower. The C_ell
# kernel truncates photons, polarisation and massless nu at LMAX = 12. make_flat_cl(lmaxnr) returns the same problem with the nu tower at
# lmaxnr: y[0:28] keep the C_ell layout (photons and polarisation at LMAX; ix_r = 28 and the psi-guard indices 6 / 30
# unchanged), the nu block is y[28:29 + lmaxnr]. lmaxnr = LMAX returns the existing objects (bitwise unchanged).
# ----------------------------------------------------------------------------------------------
_FLAT_CL_CACHE = {}


def make_flat_cl(lmaxnr=LMAX, lmaxg=LMAX):
    """(hier, nvar, rhs(t, y, p, tab), sources(t, y, p, s4) -> 5 channels, ics_batch(k, t0, ...)) at nu lmax lmaxnr and
    photon = polarisation lmax lmaxg. With lmaxg != LMAX the layout after the photon block moves: ix_pol = 4 + lmaxg + 1,
    ix_r = ix_pol + lmaxg - 1 (the psi guard's nu-quadrupole index is ix_r + 2; Theta_0 / Theta_1 stay at 4 / 5)."""
    lmaxnr, lmaxg = int(lmaxnr), int(lmaxg)
    if lmaxnr == LMAX and lmaxg == LMAX:
        return HIER, NVAR, rhs_flat, sources_flat, _ics_batch
    if (lmaxnr, lmaxg) in _FLAT_CL_CACHE:
        return _FLAT_CL_CACHE[(lmaxnr, lmaxg)]
    hier = P.make_hierarchy_config(lmaxnu=0, nqmax=0, lmaxg=lmaxg, lmaxpol=lmaxg, lmaxnr=lmaxnr)
    nvar = hier['nvar']

    def rhs(t, y, p, tab):
        u = jnp.log(t)
        a = _lookup_flat(tab, 0, u)
        opac = _lookup_flat(tab, 1, u)
        cs2 = _lookup_flat(tab, 2, u)
        bgv = jnp.concatenate([p[1:7], jnp.asarray(_BG_TAIL, dtype=p.dtype)])
        dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], bgv, logrhonu_spline=_ZERO, nvar=nvar, hier=hier)
        return dy

    def sources(t, y, p, s4):
        bgv = jnp.concatenate([p[1:7], jnp.asarray(_BG_TAIL, dtype=p.dtype)])
        ISW, mono, sig_vb, vis_o, polter, src_E, weyl = _compute_source_functions_jax(
            t, y, p[0], bgv, _Val(s4[0]), _Val(s4[1]), _Val(s4[2]), _Val(s4[3]), None,
            logrhonu_spline=_ZERO, logpnu_spline=_LN_THIRD, nqmax=0, ix_nu=hier['ix_nu'],
            ix_pol=hier['ix_pol'], ix_r=hier['ix_r'])
        return jnp.stack([ISW + vis_o * mono + 0.625 * vis_o * polter, vis_o * sig_vb, 1.875 * vis_o * polter, src_E, weyl])

    def _one(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu, grho_mnu, w0, wa):
        return P.initial_state_adiabatic(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu=amnu, grho_mnu=grho_mnu, nvar=nvar,
                               nqmax=0, ix_r=hier['ix_r'], ix_nu=hier['ix_nu'], w0_de=w0, wa_de=wa)
    out = (hier, nvar, rhs, sources, jax.jit(jax.vmap(_one, in_axes=(0, 0) + (None,) * 8)))
    _FLAT_CL_CACHE[(lmaxnr, lmaxg)] = out
    return out


# ----------------------------------------------------------------------------------------------
# MASSIVE NEUTRINOS ON THE FAST PATH.
# The bare concatenated core (no blends) with a massive block, for the C_l problem (photons 15, massless
# neutrinos 25: make_flat_cl(25, 15)'s layout) and the P(k) problem (photons 12, massless neutrinos 50: rhs_flat_pk's), in
# two layouts per problem: the hierarchy (n_q bins x (l_max_nu + 1) moments) before the switch, the fluid (3 variables)
# after it. Two launches per switching trajectory: launch 1 the hierarchy from t0 to t1 = min(tau_sw, t_end); then
# project_flat (JAX, differentiable); launch 2 the fluid from tau_sw to t_end. Nodes that do not
# switch run launch 1 to t_end. The physics is perturbations.py's (the same functions the JAX path runs).
#   p      (8,) = (k, grhog, grhornomass, grhoc, grhob, grhov, grho_mnu, amnu)          (pack_p_mnu)
#   tab    (TAB_MNU_LEN,) = pack_tab_mnu: the massless tab, then ln rho_nu and ln p_nu on 512 uniform ln-a knots
#   s7     (7,) source row at a save = (a, opacity, visibility, exp(-kappa), ln rho_nu, ln p_nu, d ln p_nu / d ln a)
#   C_l sources -> (5,) = (j0, j1, j2, E, weyl);  P(k) sources -> (4,) = (delta_cb, delta_c, delta_b, delta_nu)
# The massive block and the moment sums are Python loops (no dot, sum, scatter, tile or sigmoid) for the translator.
# ----------------------------------------------------------------------------------------------
SRC_ROW_MNU_FAST = 7
PK_NSRC_MNU = 4
_FLAT_MNU_CACHE = {}


def make_flat_mnu(lane='cl', nqmax=4, lmaxnu=20, fluid=False, lmaxnr=None, nr_fluid=False):
    """dict(hier, nvar, rhs(t, y, p, tab), sources(t, y, p, s7), ics_batch (hierarchy layout only, as make_flat_cl's))
    for problem 'cl' or 'pk', the hierarchy (fluid False or 'off') or the fluid layout: True or 'ncdmfa' (the standard neutrino fluid approximation),
    'dfa' (the dispersive fluid, same layout and inputs, only launch 2's right-hand side differs).
    lmaxnr: the massless-neutrino multipole cut of the layout (opts['lmax_nu_massless']); None = the default of the problem (25 for 'cl').
    nr_fluid (opt-in, needs a fluid layout): the massless neutrinos are the ultra-relativistic fluid approximation (UFA) too (3 variables instead of l_max_massless_nu + 1
    moments; lmaxnr then has no effect on the layout)."""
    from gravitax.solvers import MNU_FAST_LANES, mnu_lane_lmax_photon
    kind = {False: None, 'off': None, True: 'ncdmfa', 'ncdmfa': 'ncdmfa', 'dfa': 'dfa'}[fluid]
    L = MNU_FAST_LANES[lane]
    lmaxnr = L['l_max_massless_nu'] if lmaxnr is None else int(lmaxnr)
    lmaxg = mnu_lane_lmax_photon(lane)                  # opt-in MNU_LMAX_PHOTON_CL / _PK; unset = the default
    key = (lane, int(nqmax), int(lmaxnu), kind) if lmaxnr == L['l_max_massless_nu'] else (lane, int(nqmax), int(lmaxnu), kind, lmaxnr)
    if lmaxg != L['l_max_photon']:
        key = key + (('lmaxg', lmaxg),)
    if nr_fluid:
        if not (kind is not None):
            raise NotImplementedError("This configuration is not available in this release.")
        key = key + ('ur',)
    if key in _FLAT_MNU_CACHE:
        return _FLAT_MNU_CACHE[key]
    hier = P.make_hierarchy_config(nqmax=int(nqmax), lmaxnu=int(lmaxnu), lmaxg=lmaxg,
                                   lmaxpol=lmaxg, lmaxnr=lmaxnr, nu_fluid=kind is not None,
                                   nu_fluid_kind=kind or 'ncdmfa', **(dict(nr_fluid=True) if nr_fluid else {}))
    nvar = hier['nvar']

    def _bgv(p):
        return jnp.concatenate([p[1:8], jnp.asarray(_BG_TAIL[1:], dtype=p.dtype)])

    def rhs(t, y, p, tab):
        u = jnp.log(t)
        a = _lookup_flat(tab, 0, u)
        opac = _lookup_flat(tab, 1, u)
        cs2 = _lookup_flat(tab, 2, u)
        dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], _bgv(p),
                                             logrhonu_spline=_LnAUniform(tab, OFF_LNRHONU), nvar=nvar, hier=hier,
                                             logpnu_spline=_LnAUniform(tab, OFF_LNPNU))
        return dy

    if lane == 'cl':
        def sources(t, y, p, s7):
            ISW, mono, sig_vb, vis_o, polter, src_E, weyl = _compute_source_functions_jax(
                t, y, p[0], _bgv(p), _Val(s7[0]), _Val(s7[1]), _Val(s7[2]), _Val(s7[3]), None,
                logrhonu_spline=_Val(s7[4]), logpnu_spline=_ValD(s7[5], s7[6]), nqmax=hier['nqmax'],
                ix_nu=hier['ix_nu'], ix_pol=hier['ix_pol'], ix_r=hier['ix_r'], nu_fluid=hier['nu_fluid'],
                nr_fluid=hier.get('nr_fluid', False))
            return jnp.stack([ISW + vis_o * mono + 0.625 * vis_o * polter, vis_o * sig_vb, 1.875 * vis_o * polter,
                              src_E, weyl])
    else:
        def sources(t, y, p, s7):
            dc, db = y[1], y[2]
            if hier['nu_fluid']:
                dnu = y[hier['ix_nu']]
            else:
                drhonu, _, _ = P._nu_perturb_scalar(s7[0], p[7], y, ix_nu=hier['ix_nu'], nqmax=hier['nqmax'])
                dnu = drhonu / jnp.exp(s7[4])
            return jnp.stack([(p[3] * dc + p[4] * db) / (p[3] + p[4]), dc, db, dnu])

    ics_batch = None
    if kind is None:
        def _one(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu, grho_mnu, w0, wa):
            return P.initial_state_adiabatic(k, t0, grhornomass, grhob, grhoc, grho_rad, amnu=amnu, grho_mnu=grho_mnu,
                                   nvar=nvar, nqmax=hier['nqmax'], ix_r=hier['ix_r'], ix_nu=hier['ix_nu'],
                                   w0_de=w0, wa_de=wa)
        ics_batch = jax.jit(jax.vmap(_one, in_axes=(0, 0) + (None,) * 8))
    out = dict(hier=hier, nvar=nvar, rhs=rhs, sources=sources, ics_batch=ics_batch)
    _FLAT_MNU_CACHE[key] = out
    return out


def project_flat(t_sw, y_full, p, tab, lane='cl', nqmax=4, lmaxnu=20, lmaxnr=None, nr_fluid=False):
    """Launch 1's final state (hierarchy layout) -> launch 2's initial state (fluid layout) at t_sw, from the flat
    inputs; perturbations.nu_fluid_project with a = a(t_sw) and R, P from the tables. Differentiable in every
    argument. nr_fluid: the target layout has the massless neutrinos as the UFA fluid too (their moments l = 0, 1, 2 are
    kept, the rest dropped; perturbations.nu_fluid_project_ur). lmaxnr: launch 1's massless cut."""
    hf = make_flat_mnu(lane, nqmax, lmaxnu, False, lmaxnr)['hier']
    hu = make_flat_mnu(lane, nqmax, lmaxnu, True, lmaxnr)['hier']
    a = _lookup_flat(tab, 0, jnp.log(t_sw))
    if nr_fluid:
        hur = make_flat_mnu(lane, nqmax, lmaxnu, True, nr_fluid=True)['hier']
        return P.nu_fluid_project_ur(a, p[7], y_full, hf, hu, hur, _LnAUniform(tab, OFF_LNRHONU), _LnAUniform(tab, OFF_LNPNU))
    return P.nu_fluid_project(a, p[7], y_full, hf, hu, _LnAUniform(tab, OFF_LNRHONU), _LnAUniform(tab, OFF_LNPNU))


def _src_rows_mnu(g, tau):
    """(n, 7) source rows at the times tau: the JAX path's splines (a, opacity, visibility, exp(-kappa)) and the
    ln rho_nu, ln p_nu splines and d ln p_nu / d ln a at ln a(tau)."""
    to = jnp.asarray(tau)
    a_o = g['sp_a'].evaluate(to)
    lna = jnp.log(jnp.maximum(a_o, 1e-30))
    cols = [a_o, g['sp_opacity'].evaluate(to), g['sp_vis'].evaluate(to), g['sp_exptau'].evaluate(to),
            g['logrhonu_spline'].evaluate(lna), g['logpnu_spline'].evaluate(lna), g['logpnu_spline'].derivative(lna)]
    return np.stack([np.asarray(c) for c in cols], -1)


def build_kernel_inputs_mnu_fast(theta_list, *, lane='cl', opts=None, thermo_kwargs=THERMO_KW, tau_out=None,
                                 k_nodes=None, z=PK_Z, tol_factor=None):
    """Inputs of both launches for a batch on the massive fast path. Every theta must carry mnu > 0. opts: the
    massive-neutrino options (solvers.resolve_mnu_options; default = preset_mnu.json).

    problem 'cl' (as build_kernel_inputs_mnu): k (N_K,) (default the 160 Chebyshev nodes), t0, rtol, atol (N_K,),
    tau_out (N_TAU,) = cosmology 0's grid unless given, shared by the batch.
    problem 'pk' (as build_pk_inputs): k = pk_k_nodes() unless given, z_save (NZ,), t0 (B, N_K) floored at the tables,
    rtol / atol = pk_tolerances, tau_save (B, NZ) ascending to tau0, A_s, n_s, k_pivot, n_run, h (B,), and
    omega_mnu_h2 (B,), compute_pk's P_m weight (grho_mnu rho_nu(a = 1) / grhocrit_h2).
    Both: tab (B, TAB_MNU_LEN), p (B, N_K, 8), y0 (B, N_K, nvar of the hierarchy layout), src_tab (B, N_save, 7),
    tau0 (B,), t_end (B,), tau_switch (B, N_K) (inf = no switch; solvers.mnu_switch_times against each cosmology's
    t_end), t1 (B, N_K) = launch 1's end = min(tau_switch, t_end), nvar_full, nvar_fluid (0 with the fluid off),
    options. Returns (arrays, objs) as the other builders."""
    from gravitax.solvers import resolve_mnu_options, mnu_switch_times
    from gravitax.background import conformal_time
    from gravitax.constants import c_km_s
    opts = resolve_mnu_options(opts)
    lnr = opts.get('lmax_nu_massless') if lane == 'cl' else None
    full = make_flat_mnu(lane, opts['n_q'], opts['l_max_nu'], False, lnr)
    nvar_fluid = (make_flat_mnu(lane, opts['n_q'], opts['l_max_nu'], opts['fluid'], lnr, nr_fluid=opts.get('nu_ur') == 'ufa')['nvar']
                  if opts['fluid'] != 'off' else 0)
    if lane == 'cl':
        k = np.asarray(_cheb_k_nodes(N_K)) if k_nodes is None else np.asarray(k_nodes, dtype=np.float64)
        is_loose = k > DEFAULT_PER_K_TOL['k_split']
        rtol = np.where(is_loose, DEFAULT_PER_K_TOL['rtol_hi'], DEFAULT_PER_K_TOL['rtol_lo'])
        atol = np.where(is_loose, DEFAULT_PER_K_TOL['atol_hi'], DEFAULT_PER_K_TOL['atol_lo'])
        t0_cl = np.maximum(np.minimum(0.001 / k, 0.1), 1e-5)
        z_save = None
    elif lane == 'pk':
        k = pk_k_nodes() if k_nodes is None else np.asarray(k_nodes, dtype=np.float64)
        rtol, atol = pk_tolerances(k, tol_factor)
        z_save = np.sort(np.asarray(z, dtype=np.float64))[::-1]
    else:
        raise ValueError(f"lane must be 'cl' or 'pk', got {lane!r}")
    names = ("tab", "p", "y0", "src_tab", "tau0", "t_end", "tau_switch", "t0", "tau_save", "A_s", "n_s", "k_pivot",
             "n_run", "h", "omega_mnu_h2")
    out = {n: [] for n in names}
    objs = []
    for theta in theta_list:
        prm = _params(theta)
        if not (float(prm['mnu']) > 0.0):
            raise AssertionError("build_kernel_inputs_mnu_fast: theta without mnu > 0")
        bg = compute_background(prm)
        th = compute_thermodynamics(bg, prm, **(thermo_kwargs or {}))
        g = P.tabulate_perturbation_inputs(bg, th, uniform_interp=True, n_uniform=N_UNIFORM)
        sp = [g['sp_a']._u, g['sp_opacity']._u, g['sp_cs2']._u]
        U = np.asarray(sp[0]._x)
        for s in sp[1:]:
            if not (np.array_equal(np.asarray(s._x), U)):
                raise AssertionError
        one = dict(U=U[None], Y=np.stack([np.asarray(s._y) for s in sp])[None],
                   S=np.stack([np.asarray(s._S) for s in sp])[None])
        tab = pack_tab_mnu(one, 0, g['logrhonu_spline'], g['logpnu_spline'])
        bgv = np.asarray(g['bg_vec'])
        if not (np.allclose(bgv[7:], _BG_TAIL[1:]) and bgv[6] > 0):
            raise AssertionError(bgv)
        tau0 = float(bg['tau0'])
        if lane == 'cl':
            if tau_out is None:
                tau_out = np.asarray(place_tau_nodes(n_nodes=N_TAU, k_top=float(k[-1]), bg=bg, thermo=th,
                                                     tau_range=(1.0, tau0 - 1.0)))
            saves, t0 = np.asarray(tau_out), t0_cl
        else:
            saves = np.atleast_1d(np.array(conformal_time(jnp.asarray(1.0 / (1.0 + z_save)), bg), dtype=np.float64))
            if not (np.all(np.diff(saves) > 0) and abs(saves[-1] - tau0) < 1e-6 * tau0):
                raise AssertionError((saves[-1], tau0))
            saves[-1] = tau0
            t0 = pk_start_times(k, tab)
            out["tau_save"].append(saves)
            out["t0"].append(t0)
            for n in ("A_s", "n_s", "k_pivot", "h"):
                out[n].append(float(prm[n]))
            out["n_run"].append(float(prm.get("n_run", 0.0)))
            grhocrit_h2 = 3.0 * (100.0 / c_km_s) ** 2
            out["omega_mnu_h2"].append(float(bg['grho_mnu'] * np.exp(float(g['logrhonu_spline'].evaluate(0.0)))
                                             / grhocrit_h2))
        t_end = float(saves[-1])
        out["tab"].append(tab)
        out["p"].append(np.stack([np.concatenate([[kk], bgv[:7]]) for kk in k]))
        out["y0"].append(np.asarray(full['ics_batch'](jnp.asarray(k), jnp.asarray(t0), bg['grhornomass'], bg['grhob'],
                                                      bg['grhoc'], g['grho_rad'], bgv[6], bgv[5], bgv[7], bgv[8])))
        out["src_tab"].append(_src_rows_mnu(g, saves))
        out["tau0"].append(tau0)
        out["t_end"].append(t_end)
        out["tau_switch"].append(mnu_switch_times(k, t_end, opts))
        objs.append(dict(params=prm, bg=bg, thermo=th, pgrid=g))
    arrays = dict(k=k, rtol=rtol, atol=atol, lane=lane, options=opts, nvar_full=full['nvar'], nvar_fluid=nvar_fluid)
    if lane == 'cl':
        arrays.update(t0=t0_cl, tau_out=np.asarray(tau_out))
    else:
        arrays.update(z_save=z_save)
    for n, v in out.items():
        if v:
            arrays[n] = np.stack(v) if np.ndim(v[0]) else np.asarray(v)
    arrays['t1'] = np.minimum(arrays['tau_switch'], arrays['t_end'][:, None])
    return arrays, objs


def check_mnu_fast_flat(arrays, objs, c=0, n_points=100, seed=17):
    """Check of the fast-path flat functions for cosmology c against the JAX path on the JAX path's own objects,
    at random (k, tau, y): the right-hand sides of both layouts against perturbations._boltzmann_rhs_concat (splines),
    the sources at the saves against solvers._compute_source_functions_jax (C_l) or the delta_c / delta_b / delta_nu
    the JAX path saves (P(k)), and project_flat against perturbations.nu_fluid_project. Returns a dict of worst
    |diff| / max|ref| per item."""
    from gravitax.solvers import _delta_nu_from_ys
    lane, opts = arrays['lane'], arrays['options']
    g = objs[c]['pgrid']
    tab = jnp.asarray(arrays['tab'][c])
    p8 = arrays['p'][c]
    saves = arrays['tau_out'] if lane == 'cl' else arrays['tau_save'][c]
    gen = np.random.default_rng(seed)
    worst = {}

    def note(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        worst[name] = max(worst.get(name, 0.0), float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)))
    nr_ur = opts.get('nu_ur') == 'ufa'                      # the fluid layout with the massless neutrinos as the UFA fluid too
    layouts = [(False, False)] + ([(opts['fluid'], nr_ur)] if opts['fluid'] != 'off' else [])
    spl = (g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_cs2'])
    rho, pnu = g['logrhonu_spline'], g['logpnu_spline']
    for fl, nr in layouts:
        f = make_flat_mnu(lane, opts['n_q'], opts['l_max_nu'], fl, opts.get('lmax_nu_massless') if lane == 'cl' else None, nr_fluid=bool(nr))
        h = f['hier']
        rhs_flat_j = jax.jit(f['rhs'])
        src_flat_j = jax.jit(f['sources'])
        rhs_prod = jax.jit(lambda t, y, k: P._boltzmann_rhs_concat(t, y, k, *spl, logrhonu_spline=rho, nvar=h['nvar'],
                                                                   hier=h, logpnu_spline=pnu))
        if lane == 'cl':
            def src_prod(t, y, k):
                ISW, mono, svb, vis, polter, sE, weyl = _compute_source_functions_jax(
                    t, y, k, g['bg_vec'], g['sp_a'], g['sp_opacity'], g['sp_vis'], g['sp_exptau'], None,
                    logrhonu_spline=rho, logpnu_spline=pnu, nqmax=h['nqmax'], ix_nu=h['ix_nu'],
                    ix_pol=h['ix_pol'], ix_r=h['ix_r'], nu_fluid=h['nu_fluid'], nr_fluid=h.get('nr_fluid', False))
                return jnp.stack([ISW + vis * mono + 0.625 * vis * polter, vis * svb, 1.875 * vis * polter, sE, weyl])
        else:
            def src_prod(t, y, k):
                dnu = _delta_nu_from_ys(y[None, :], g['sp_a'].evaluate(t)[None], g['bg_vec'], rho, h)[0]
                return jnp.stack([(p8[0, 3] * y[1] + p8[0, 4] * y[2]) / (p8[0, 3] + p8[0, 4]), y[1], y[2], dnu])
        src_prod = jax.jit(src_prod)
        t_lo = float(np.min(arrays['t0'])) * 2.0
        for _ in range(n_points):
            ik = int(gen.integers(0, arrays['k'].size))
            k = float(arrays['k'][ik])
            y = jnp.asarray(gen.standard_normal(h['nvar']))
            t = float(np.exp(gen.uniform(np.log(max(t_lo, 1e-3)), np.log(float(saves[-1])))))
            note(f"rhs_{'fluid' if fl else 'hier'}", rhs_flat_j(t, y, jnp.asarray(p8[ik]), tab), rhs_prod(t, y, k))
            j = int(gen.integers(0, len(saves)))
            note(f"sources_{'fluid' if fl else 'hier'}",
                 src_flat_j(float(saves[j]), y, jnp.asarray(p8[ik]), jnp.asarray(arrays['src_tab'][c, j])),
                 src_prod(float(saves[j]), y, k))
    if opts['fluid'] != 'off':
        lnr = opts.get('lmax_nu_massless') if lane == 'cl' else None
        hf, hu = (make_flat_mnu(lane, opts['n_q'], opts['l_max_nu'], fl, lnr)['hier'] for fl in (False, opts['fluid']))
        proj = jax.jit(lambda t, y, p: project_flat(t, y, p, tab, lane, opts['n_q'], opts['l_max_nu'], lnr, nr_ur))
        for _ in range(n_points // 4):
            ik = int(gen.integers(0, arrays['k'].size))
            t = float(np.exp(gen.uniform(np.log(1.0), np.log(float(saves[-1])))))
            y = jnp.asarray(gen.standard_normal(hf['nvar']))
            ref = P.nu_fluid_project(g['sp_a'].evaluate(t), g['bg_vec'][6], y, hf, hu, rho, pnu)
            if nr_ur:
                hur = make_flat_mnu(lane, opts['n_q'], opts['l_max_nu'], opts['fluid'], nr_fluid=True)['hier']
                ref = P.nu_fluid_project_ur(g['sp_a'].evaluate(t), g['bg_vec'][6], y, hf, hu, hur, rho, pnu)
            note("project", proj(t, y, jnp.asarray(p8[ik])), ref)
    return worst


def dump_kernel_inputs_mnu_fast(path, arrays, cells=None):
    """Write a batch from build_kernel_inputs_mnu_fast to an npz (both launches' inputs, norm indices, layout sizes,
    table offsets, the options as JSON)."""
    import json
    keep = {n: v for n, v in arrays.items() if n not in ('lane', 'options')}
    np.savez(path, **keep, lane=np.asarray(arrays['lane']), options_json=np.asarray(json.dumps(arrays['options'])),
             norm_idx=np.asarray(NORM_IDX if arrays['lane'] == 'cl' else PK_NORM_IDX),
             tab_len=np.asarray(TAB_MNU_LEN), off_lnrhonu=np.asarray(OFF_LNRHONU), off_lnpnu=np.asarray(OFF_LNPNU),
             src_row=np.asarray(SRC_ROW_MNU_FAST), cells=np.asarray(cells if cells is not None else []))
