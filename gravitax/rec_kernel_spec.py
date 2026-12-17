"""Kernel specification: GRAVITAX's recombination ODE (RECFAST, 3 variables) as arrays plus a pure
point function, for a per-thread GPU solver (the companion of ``kernel_spec.py``).

The kernel solves the recombination ODE only. Everything before it (Saha above z = 2800, the initial
condition) and after it (``rec_stitch``: Saha regions and the helium override; then reionization on its
fixed dense window, visibility, opacity tables) stays in JAX.

Per-cosmology problem (massless-neutrino case, flat LCDM; one trajectory per cosmology):
    t = z, integrated DOWNWARD from t0 = REC_Z0 = 2800 to t1 = REC_Z1 = 0
    y = (x_H, x_He, T_mat)                         x_H = n_HII/n_H, x_He = n_HeII/n_He, T_mat [K]
    y(2800) = rec_y0(p)                            Saha: (1, saha_He1_point(2800, ...), T_cmb * 2801)
    dy/dz = rec_flat(z, y, p, tab)                 tab unused in this case (pass any array)
    save at REC_SAVE_Z (11201 points, 2800 -> 0 in steps of 0.25: z_arr[28800:])
    then rec_post(ys, p) = rec_stitch -> (z_arr, x_e, T_mat) on the 40001-point grid.
A solver that needs increasing time uses rec_flat_ascending(s, y, p, tab) with s = -z in [-2800, 0].

p (REC_P_NAMES, 9 per cosmology, from rec_params(bg, params)):
    T_cmb [K], f_He = n_He/n_H, Nnow = n_H(z=0) [m^-3], H0_SI [s^-1], omega_m = (wb + wc)/h^2,
    z_eq, grho_rad = grhog + grhornomass + grho_mnu, grho_m = grhoc + grhob, grhov   [Mpc^-2]
H(z) = sqrt((grho_rad + grho_m a + grhov a^4) / 3) / a^2 (c = 1), as background.grhoa2 with
rho_nu = 1 for the m = 0 species.

The right-hand side is ``thermodynamics.recfast_rhs_point`` (one copy of the physics).
Structure for the kernel: 3x3 dense Jacobian; three hard selects inside the right-hand side
(the singlet Sobolev factor with/without H continuum opacity at x_H = 0.9999999; the triplet decay rate at
x_H = 0.99999; the tight/loose T_mat branch at t_Compton = 1e-3 t_Hubble) and one on x_He < 1e-15.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import diffrax
from gravitax.solver_status import diffeqsolve as _diffeqsolve

from gravitax.constants import c_SI, G, Mpc_in_m, m_H
from gravitax import thermodynamics as TH
from gravitax.solver_status import _solve_lane

REC_Z0 = 2800.0
REC_Z1 = 0.0
REC_SAVE_Z = TH._REC_Z_ARR_NP[TH._REC_Z_ODE_START_IDX:].copy()          # (11201,) 2800 -> 0
if not (REC_SAVE_Z.shape == (11201,) and REC_SAVE_Z[0] == REC_Z0 and REC_SAVE_Z[-1] == REC_Z1):
    raise AssertionError
REC_P_NAMES = ("T_cmb", "f_He", "Nnow", "H0_SI", "omega_m", "z_eq", "grho_rad", "grho_m", "grhov")
REC_NVAR = 3


def rec_params(bg, params):
    """The 9 per-cosmology scalars, computed exactly as _compute_recombination_impl computes them."""
    for flag in ('de_dynamical', 'curved'):
        if bg.get(flag, False):
            raise ValueError("This configuration is not available in this release.")
    if float(params.get('mnu', 0.0)) != 0.0:
        raise ValueError("This configuration is not available in this release.")
    hub100_si = (100 * 1e3) / Mpc_in_m
    rho_c100 = 3 * hub100_si**2 / (8 * jnp.pi * G)
    baryon_dens = params['omega_b_h2'] * rho_c100
    n_H_today = (1 - bg['Y_He']) * baryon_dens / m_H
    hub0_si = (bg['H0'] * c_SI) / Mpc_in_m
    w_matter = params['omega_b_h2'] + params['omega_c_h2']
    om_matter = w_matter / params['h']**2
    grho_rad0 = bg['grhog'] + bg['grhornomass']
    grho_mat0 = bg['grhoc'] + bg['grhob']
    a_equal = grho_rad0 / grho_mat0
    z_equal = 1.0 / a_equal - 1.0
    return jnp.stack([jnp.asarray(v, dtype=jnp.float64) for v in (
        bg['T_cmb'], bg['f_He'], n_H_today, hub0_si, om_matter, z_equal,
        grho_rad0 + bg['grho_mnu'], grho_mat0, bg['grhov'])])


def _grhoa2(p):
    return lambda a: p[6] + p[7] * a + p[8] * a**4


# ---------------------------------------------------------------------------------------------
# Massive-neutrino case: H(z) needs grho_mnu * rho_nu(a), read from bg['logrhonu_spline'] (512 knots uniform
# in ln a, background.grhoa2). The kernel gets it as a table,
#     tab = [grho_mnu, lna0, dlna, Y_lnrhonu (512), S_lnrhonu (512)]          (REC_NU_TAB_LEN = 1027)
# with p[6] = grhog + grhornomass (rec_params_mnu). rec_flat uses the table only when tab has exactly that length.
# ---------------------------------------------------------------------------------------------
REC_NU_N = 512
REC_NU_TAB_LEN = 3 + 2 * REC_NU_N


def _lnrhonu(tab, lna):
    """Natural cubic on the table's uniform ln-a knots: CubicSpline.evaluate arithmetic."""
    n = REC_NU_N
    x0, dx = tab[1], tab[2]
    i = jnp.clip(jnp.floor((lna - x0) / dx).astype(jnp.int32), 0, n - 2)
    s = (lna - (x0 + i * dx)) / dx
    A, B = 1.0 - s, s
    Y, S = tab[3:3 + n], tab[3 + n:3 + 2 * n]
    return A * Y[i] + B * Y[i + 1] + ((A**3 - A) * S[i] + (B**3 - B) * S[i + 1]) * dx * dx / 6.0


def _grhoa2_mnu(p, tab):
    return lambda a: (p[6] + p[7] * a + p[8] * a**4
                      + tab[0] * jnp.exp(_lnrhonu(tab, jnp.log(jnp.maximum(a, 1e-30)))))


def rec_params_mnu(bg, params):
    """(p (9,), tab (REC_NU_TAB_LEN,)) for the massive case: rec_params with p[6] = grhog + grhornomass and the
    massive species from the table, as background.grhoa2 computes it. Traceable (vmap over cosmologies)."""
    p = rec_params(bg, {**params, 'mnu': 0.0})
    p = p.at[6].set(jnp.asarray(bg['grhog'] + bg['grhornomass'], dtype=jnp.float64))
    spl = bg['logrhonu_spline']
    x = jnp.asarray(spl._x)
    tab = jnp.concatenate([jnp.stack([jnp.asarray(bg['grho_mnu'], jnp.float64), x[0], (x[-1] - x[0]) / (x.shape[0] - 1)]),
                           jnp.asarray(spl._y), jnp.asarray(spl._S)])
    return p, tab


def rec_flat(t, y, p, tab=None):
    """dy/dz at z = t (flat parameters)."""
    g = _grhoa2_mnu(p, tab) if (tab is not None and tab.shape[0] == REC_NU_TAB_LEN) else _grhoa2(p)
    return TH.recfast_rhs_point(t, y, p[0], p[1], p[2], p[3], p[4], p[5], g,
                                REC_Z1, REC_Z0)


def rec_flat_ascending(s, y, p, tab=None):
    """dy/ds with s = -z, for solvers that need t1 > t0 (s from -2800 to 0)."""
    return -rec_flat(-s, y, p, tab)


def rec_y0(p):
    """Saha initial condition at z = 2800 (as y0_rec)."""
    return jnp.array([1.0, TH.saha_He1_point(REC_Z0, p[0], p[1], p[2]), p[0] * (1.0 + REC_Z0)])


def rec_post(ys, p, he_override=None):
    """(z_arr, x_e, T_mat) on the 40001-point grid from the kernel's saves ys (11201, 3)."""
    return TH.rec_stitch(ys, p[0], p[1], p[2], he_override=he_override)


# ---------------------------------------------------------------------------------------------
# JAX solvers on the same flat problem.
# ---------------------------------------------------------------------------------------------
def rec_segscan(p, cfg=None, tab=None, y0=None):
    """Segscan on rec_flat: n fixed Rodas5P steps on the clustered nodes + the resample.
    Returns ys (11201, 3) on REC_SAVE_Z. tab: the massive case's table.
    y0 = None: rec_y0(p); pass it explicitly to differentiate with respect to it."""
    cfg = dict(TH.CL_SAFE_RECOMB_SEGSCAN_FULL if cfg is None else cfg)
    he = (cfg['he_amp'], cfg['he_zc'], cfg['he_w'], cfg.get('lowz_amp', 0.0))
    z0 = jnp.asarray(REC_SAVE_Z)[0]
    y0 = rec_y0(p) if y0 is None else y0
    _, ys = TH._segscan_solve(lambda z, y: rec_flat(z, y, p, tab), z0, REC_Z1, y0, cfg['n_segments'], *he)
    zn = TH._segscan_nodes(z0, REC_Z1, cfg['n_segments'], *he)[::-1]
    yn = jnp.concatenate([y0[None, :], ys], axis=0)[::-1]
    zt = jnp.asarray(REC_SAVE_Z)
    if cfg['resample'] == 'cubic':
        from gravitax.spline import CubicSpline
        return jnp.stack([CubicSpline(zn, yn[:, j]).evaluate(zt) for j in range(3)], axis=1)
    return jnp.stack([jnp.interp(zt, zn, yn[:, j]) for j in range(3)], axis=1)


REC_DENSE_CFG = dict(n_segments=16000, z_saha_end=2800.0, he_amp=3.0, he_zc=2400.0, he_w=300.0,
                     lowz_amp=107.0, resample='cubic')


def rec_dense(p, n_segments=16000, tab=None):
    """Segscan with a dense step set plus the low-z density (dz <= 0.1 (1 + z) at low z)."""
    dense_cfg = dict(REC_DENSE_CFG, n_segments=n_segments)
    return rec_segscan(p, dense_cfg, tab)


def rec_converged(p, rtol=1e-8, atol=1e-11, max_steps=1_000_000, return_status=False):
    """Adaptive Kvaerno5 on rec_flat. Returns (ys (11201, 3), stats), ys NaN where the solve stopped early; with
    return_status=True (ys, stats, status), status an int32 scalar (0 complete, 1 max_steps reached, 2 step size too
    small, 3 other failure)."""
    sol, status = _solve_lane(_diffeqsolve(
        diffrax.ODETerm(lambda z, y, args: rec_flat(z, y, p)), diffrax.Kvaerno5(),
        t0=REC_Z0, t1=REC_Z1, dt0=-0.01, y0=rec_y0(p),
        saveat=diffrax.SaveAt(ts=jnp.asarray(REC_SAVE_Z)),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps, adjoint=diffrax.DirectAdjoint(), throw=False))
    return (sol.ys, sol.stats, status) if return_status else (sol.ys, sol.stats)


def build_rec_inputs(theta_list, params_fn=None, seg_cfg=None):
    """Flat kernel inputs for a batch plus the reference solve arrays, batched with vmap:
    p (B, 9), y0 (B, 3); on REC_SAVE_Z (B, 11201, 3): seg (segscan, or seg_cfg), ref, ref_check; and on the 40001-point grid
    after rec_post: z_arr, xe_*/T_* for seg, ref, ref_check (B, 40001). Uses the module switches as set."""
    from gravitax.background import compute_background
    if params_fn is None:
        from gravitax.kernel_spec import _params as params_fn
    P = []
    for th in theta_list:
        prm = params_fn(th)
        P.append(np.asarray(rec_params(compute_background(prm), prm)))
    P = jnp.asarray(np.stack(P))
    out = dict(p=np.asarray(P), y0=np.asarray(jax.vmap(rec_y0)(P)), save_z=REC_SAVE_Z, t0=REC_Z0, t1=REC_Z1,
               p_names=np.array(REC_P_NAMES), z_arr=TH._REC_Z_ARR_NP,
               tmat_floor_rates_only=True, he_override='none',
               seg_cfg=repr(dict(TH.CL_SAFE_RECOMB_SEGSCAN_FULL if seg_cfg is None else seg_cfg)),
               ref_cfg=repr(REC_DENSE_CFG))
    runs = dict(seg=jax.jit(jax.vmap(lambda p: rec_segscan(p, seg_cfg))),
                ref=jax.jit(jax.vmap(lambda p: rec_dense(p))),
                ref_check=jax.jit(jax.vmap(lambda p: rec_dense(p, 32000))))
    post = jax.jit(jax.vmap(rec_post))
    for name, f in runs.items():
        ys = f(P)
        _, xe, T = post(ys, P)
        out[name] = np.asarray(ys); out[f"xe_{name}"] = np.asarray(xe); out[f"T_{name}"] = np.asarray(T)
    return out


def dump_rec_inputs(path, theta_list, seg_cfg=None):
    """np.savez of build_rec_inputs."""
    np.savez(path, **build_rec_inputs(theta_list, seg_cfg=seg_cfg))
