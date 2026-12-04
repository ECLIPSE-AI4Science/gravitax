"""Evolution of the linear perturbations of one Fourier mode: its Einstein and Boltzmann equations.

The Einstein and Boltzmann equations for one Fourier mode in the synchronous gauge,
written in the frame of the cold dark matter. While the photon-baryon fluid is
strongly coupled, a tight-coupling closure replaces the stiff early-time equations;
the full multipole hierarchy is used once the photon mean free path is no longer
short against the wavelength of the mode.

Supports massive neutrinos: the state vector always includes slots for
NQMAX momentum bins x (LMAXNU+1) multipoles. When mnu=0, these slots
are zero and do not affect the evolution (the bg_vec entries grho_mnu
and amnu are zero, so all massive-nu source terms vanish).
"""

import dataclasses as _dc
import jax
import jax.numpy as jnp
import os as _os
from gravitax.constants import barssc0
from gravitax.background import (grhoa2, dtauda, get_neutrino_momentum_bins,
                                  de_density_factor)
from gravitax._nu_quadrature import momentum_bins_py
from gravitax import modified_gravity as _mg
from gravitax.spline import CubicSpline, UniformCubicSpline, UniformLinearSpline, LogTauUniformSpline


# Hierarchy truncation
# The photon, polarisation and massless-neutrino hierarchies are truncated at l = 25.
LMAXG = 25       # photon temperature multipoles, l = 0 .. LMAXG
LMAXPOL = 25     # photon E-mode multipoles, l = 2 .. LMAXPOL
LMAXNR = 25      # massless-neutrino multipoles, l = 0 .. LMAXNR

# Massive neutrino hierarchy
LMAXNU = 15      # massive neutrino multipole truncation (standard value)
NQMAX = 5        # number of momentum quadrature bins (must match get_neutrino_momentum_bins)

# Positions of the variables in the state vector, which is one flat array
IX_ETAK, IX_CLXC, IX_CLXB, IX_VB, IX_G = range(5)   # IX_G starts the photon block: multipole l sits in slot IX_G + l
IX_POL = IX_G + LMAXG + 1                   # polarisation block: E_l sits in slot IX_POL + l - 2
IX_R = IX_POL + LMAXPOL - 1                 # massless-neutrino block: multipole l sits in slot IX_R + l
IX_NU = IX_R + LMAXNR + 1                   # first slot of the massive-neutrino block
# Massive nu layout: grouped by ell, then q within each ell
# [psi_0(q0)..psi_0(qN), psi_1(q0)..psi_1(qN), ..., psi_LMAXNU(q0)..psi_LMAXNU(qN)]
NVAR = IX_NU + NQMAX * (LMAXNU + 1)

# --- Layout of optional extra state ----------------------------------
# Optional scalar physics that adds ODE state appends its variables after the
# massive-neutrino block (the last block), so the indices
# (IX_ETAK/IX_CLXC/IX_CLXB/IX_VB/IX_G/IX_POL/IX_R/IX_NU) do not change. Each
# extension grows NVAR by its block size at the append point (`IX_<new> = NVAR`, then
# `NVAR += N_<new>_VARS`) and has its own index constant:
#   * Dynamical dark energy: N_FLD_VARS = 2 fluid perturbations
#     (delta_fld, theta_fld) at IX_FLD = (current NVAR), IX_FLD + 1.
# This is a convention and a size constant only: the default state vector is unchanged.
N_FLD_VARS = 2   # Dynamical DE reserves 2 dark-energy fluid perturbations (delta_fld, theta_fld)
N_NU_FLUID = 3   # massive-neutrino fluid: delta, u = theta / k, sigma (make_hierarchy_config nu_fluid)


def make_hierarchy_config(lmaxg=LMAXG, lmaxpol=LMAXPOL, lmaxnr=LMAXNR,
                          lmaxnu=LMAXNU, nqmax=NQMAX,
                          rsa_threshold=160.0, ufa_threshold=240.0,
                          tca_apply_slip=True, tca_sigmoid_coef=2000.0,
                          bare_rhs=False, drop_polarization=False,
                          de_dynamical=False, de_model='fluid', curved=False,
                          nu_fluid=False, nu_fluid_kind='ncdmfa', nr_fluid=False):
    """Compute hierarchy index layout for given truncation parameters.

    Returns a dict of Python ints (not traced by JAX), so shapes remain
    static for JIT compilation. Two canonical configs:
      - Full (mnu>0): make_hierarchy_config()           -> NVAR=160
      - Massless:     make_hierarchy_config(lmaxnu=0, nqmax=0) -> NVAR=80

    RSA/UFA thresholds control when the Radiation Streaming and
    Ultra-relativistic Fluid approximations activate (kτ values).
    Set to a very large value to disable.

    `tca_apply_slip` and `tca_sigmoid_coef` switch the two
    TCA options: whether the full slip of Ma & Bertschinger 1995 is applied (`_tca_rates`) and the
    steepness of the tight-coupling blend sigmoid. The P(k) path sets both for the Silk-damping scales.

    `bare_rhs` (default False) disables all TCA/RSA/UFA sigmoid blends
    inside `_mode_equations` by forcing w_tc = w_rsa = w_ufa = 0. Used by
    solvers whose own scheme replaces the blends. The default solver path
    keeps this False.

    `drop_polarization` (default False) omits the photon polarisation
    tower E_ℓ entirely. Polarisation is fully decoupled from the matter
    sector (it never enters dgrho/dgq/dgpi and is never read for P(k)); it
    influences matter only through a ~15% Thomson correction to the photon
    quadrupole Θ₂. For P(k)-only solves this drops ~(lmaxpol-1) states. C_ℓ paths must keep this False (E_ℓ feeds
    the polarisation spectra). `has_pol` in the returned dict controls the
    polarisation branches in `_mode_equations`.

    `nu_fluid` (default False): the massive-neutrino block is the three fluid variables of Lesgourgues & Tram 2011
    (delta, theta / k, sigma) instead of nqmax x (lmaxnu + 1) moments; nqmax still names the quadrature of
    the projection onto the fluid (``nu_fluid_project``). Bare core, flat universe.
    `nu_fluid_kind`: 'ncdmfa' (the fluid of Lesgourgues & Tram 2011, with c_eff^2 = c_g^2) or 'dfa' (the dispersive
    fluid of Nasiri, Saravanan & Nascimento 2026, a k-dependent c_eff^2; ``_nu_dfa_dp_over_rho``). Same three variables.

    `nr_fluid` (default False; needs `nu_fluid`): the MASSLESS neutrinos are the ultra-relativistic fluid
    (delta_r, q_r, pi_r = the moments l = 0, 1, 2; Blas, Lesgourgues & Tram 2011) instead of the l <= lmaxnr hierarchy;
    `lmaxnr` is then 2 whatever is passed (the layout keeps ix_r, ix_nu = ix_r + 3). The right-hand side closes the
    shear with the same fluid closure as the standard blend (``_ufa_pi_rate``). Bare core, flat universe.
    """
    ix_g = 4
    ix_pol = ix_g + lmaxg + 1
    if drop_polarization:
        # Omit the entire E block. ix_pol is left == ix_r as a sentinel, but the
        # RHS never dereferences it (has_pol=False). Do not express this as
        # lmaxpol=0: the `ix_r = ix_pol + lmaxpol - 1` arithmetic would then put
        # ix_r = ix_pol - 1, overlapping the neutrino block onto the photon
        # tower.
        has_pol = False
        ix_r = ix_pol
    else:
        has_pol = True
        ix_r = ix_pol + lmaxpol - 1
    if nr_fluid:
        if not nu_fluid:
            raise ValueError("nr_fluid (massless-neutrino fluid) needs nu_fluid (the fluid layout of the massive neutrinos)")
        lmaxnr = 2
    ix_nu = ix_r + lmaxnr + 1
    if de_model != 'fluid':
        raise NotImplementedError(
            "This configuration is not available in this release.")
    if curved:
        raise NotImplementedError("This configuration is not available in this release.")
    if nu_fluid_kind not in ('ncdmfa', 'dfa'):
        raise ValueError(f"nu_fluid_kind must be 'ncdmfa' or 'dfa', got {nu_fluid_kind!r}")
    if nu_fluid:
        if nqmax <= 0 or curved:
            raise ValueError("nu_fluid needs nqmax > 0 (the projection's quadrature) and a flat hierarchy")
        nvar = ix_nu + N_NU_FLUID
    else:
        nvar = ix_nu + nqmax * (lmaxnu + 1)
    # Dynamical DE: append the 2 fluid slots (delta_fld, theta_fld) after the
    # last species block; ix_fld = current nvar. Default (de_dynamical=False) leaves
    # nvar / layout unchanged (ix_fld=None, no fluid slots).
    if de_dynamical:
        ix_fld = nvar
        nvar = nvar + N_FLD_VARS
    else:
        ix_fld = None
    out = {'lmaxg': lmaxg, 'lmaxpol': lmaxpol, 'lmaxnr': lmaxnr,
            'lmaxnu': lmaxnu, 'nqmax': nqmax,
            'ix_g': ix_g, 'ix_pol': ix_pol, 'ix_r': ix_r,
            'ix_nu': ix_nu, 'nvar': nvar, 'has_pol': has_pol,
            'de_dynamical': de_dynamical, 'ix_fld': ix_fld,
            'de_model': de_model, 'curved': curved,
            'drop_polarization': drop_polarization,
            'rsa_threshold': rsa_threshold, 'ufa_threshold': ufa_threshold,
            'tca_apply_slip': tca_apply_slip,
            'tca_sigmoid_coef': tca_sigmoid_coef,
            'bare_rhs': bare_rhs, 'nu_fluid': nu_fluid, 'nu_fluid_kind': nu_fluid_kind}
    if nr_fluid:                      # only the opt-in layout carries the key: the default dict is unchanged
        out['nr_fluid'] = True
    return out


# Splines on tau_grid (a, opacity, c_s^2) from one tridiagonal solve (opt-in; CubicSpline.shared_knots).
_SHARED_KNOT_SPLINES = False

# E2E_TAB_TAU_END (opt-in; unset = the table ends at tau0): the uniform ln-tau table of the three hot
# splines (uniform_interp=True: a, opacity, c_s^2) ends at a FIXED conformal time [Mpc] instead
# of at tau0, so the knots do not move with tau0(theta). Without it u_j = ln tau_min + j (ln tau0 - ln tau_min) / (n - 1). The knot
# count is unchanged (n_uniform is a kernel build constant), so the spacing grows by ln(TAU_END / tau0) / ln(tau0 / tau_min).
# Beyond tau0 (where the source splines end) the three log-tables are continued C2 in u = ln tau from their own value,
# slope and curvature at tau0 (_log_table_c2; a c_s^2 floored at tau0 is continued flat); the kernels never look up
# tau > tau0. A cosmology with tau0 > TAU_END uses the grid that ends at tau0. TAU_END = 20000 Mpc covers tau0 in [10410, 18986] Mpc.
_TAB_TAU_END = float(_os.environ["E2E_TAB_TAU_END"]) if _os.environ.get("E2E_TAB_TAU_END") else None
# E2E_OPAC_HE2 (default on; E2E_OPAC_HE2=0 selects x_e = 1 + f_He ahead of the table): the analytic
# opacity ahead of the start of the thermodynamics table (z > 1e4) takes x_e = 1 + 2 f_He (helium doubly ionised, as in the
# thermodynamics grid at z = 1e4).
_OPAC_HE2 = _os.environ.get("E2E_OPAC_HE2", "1") != "0"


def _log_table_c2(sp, floor, tau_uni, u_uni, tau_end):
    """E2E_TAB_TAU_END: ln max(sp(tau), floor) on the knots with tau <= tau_end (tau_end = tau0, sp's last knot) and, beyond,
    the C2 continuation in u = ln tau, F(u_e) + F'(u_e) d + F''(u_e) d^2 / 2 with d = u - ln tau_end, F = ln sp, from sp's own
    value, first derivative and end curvature (S[-1]) at tau_end; flat when sp(tau_end) <= floor."""
    v_in = jnp.log(jnp.maximum(sp.evaluate(jnp.minimum(tau_uni, tau_end)), floor))
    ve = sp.evaluate(tau_end)
    ok = ve > floor
    ves = jnp.where(ok, ve, 1.0)
    g1 = sp.derivative(tau_end) / ves                     # (dv/dtau) / v
    g2 = sp._S[-1] / ves                                  # (d2v/dtau2) / v at the last knot
    F1 = jnp.where(ok, tau_end * g1, 0.0)                 # dF/du
    F2 = jnp.where(ok, tau_end * g1 + tau_end ** 2 * (g2 - g1 * g1), 0.0)   # d2F/du2
    d = u_uni - jnp.log(tau_end)
    v_out = jnp.log(jnp.maximum(ve, floor)) + F1 * d + 0.5 * F2 * d * d
    return jnp.where(tau_uni <= tau_end, v_in, v_out)


def tabulate_perturbation_inputs(bg, thermo, *, uniform_interp=False, n_uniform=16000,
                            background_interp='cubic'):
    """Tabulate the background and thermodynamic functions of conformal time that the mode equations look up.

    The solvers evaluate a(tau), the opacity and the baryon sound speed at times of their own choosing, so each is
    stored as a JAX spline on a conformal-time grid. The grid starts well inside radiation domination (a ~ 1e-9) and
    ends today (a = 1). The splines are PyTrees: they pass through the ODE solvers as ordinary arguments and stay
    differentiable.
    """
    # Early-time expansion rate in conformal units, adot = a^2 H ~ sqrt(grho_rad / 3) a while a is small.
    # Massive neutrinos are still relativistic then, so their density is counted with the radiation.
    rad_grho = bg['grhog'] + bg['grhornomass'] + bg['grho_mnu']
    third_of_rad = rad_grho / 3.0
    adot_rad_early = jnp.sqrt(third_of_rad)

    # tau(a): cumulative trapezoid of dtau/da on a log-spaced grid in a. The sum starts at a_min, so the stretch
    # from a = 0 to a_min is added back separately. In the radiation era a = adot_rad_early * tau, hence
    # tau(a_min) = a_min / adot_rad_early (about 5e-4 Mpc for a_min = 1e-9). The offset matters near tau = 0.01 Mpc
    # and, through the 1/a^2 weighting, for the early densities.
    n_a_nodes = 10000
    a_nodes = jnp.logspace(-9, 0, n_a_nodes)
    dtau_da_nodes = jax.vmap(lambda a: dtauda(a, bg))(a_nodes)
    da_step = jnp.diff(a_nodes)
    dtau_da_mid = 0.5 * (dtau_da_nodes[:-1] + dtau_da_nodes[1:])
    strip_area = dtau_da_mid * da_step
    tau_above_amin = jnp.cumsum(strip_area)
    tau_at_amin = a_nodes[0] / adot_rad_early
    tau_grid = jnp.concatenate([jnp.array([tau_at_amin]), tau_at_amin + tau_above_amin])

    # a(tau): the inverse of the relation just built, which is the direction the integrations query
    if not _SHARED_KNOT_SPLINES:
        sp_a = CubicSpline(tau_grid, a_nodes)

    # Before the thermodynamics grid starts the gas is treated as fully ionised and closed forms are used; inside
    # the grid the thermodynamics splines take over. Both branches are evaluated on the whole grid and jnp.where
    # selects one per point, so no boolean indexing is needed.
    thermo_tau = thermo['tau_arr']
    thermo_tau_first = thermo_tau[0]

    # Opacity: closed form at early times, thermodynamics spline afterwards
    opac_analytic = ((1.0 + 2.0 * bg['f_He']) if _OPAC_HE2 else (1.0 + bg['f_He'])) * bg['akthom'] / a_nodes**2   # E2E_OPAC_HE2
    opac_from_thermo = thermo['opacity_interp'].evaluate(tau_grid)
    opacity_full = jnp.where(tau_grid < thermo_tau_first, opac_analytic, opac_from_thermo)
    if not _SHARED_KNOT_SPLINES:
        sp_opacity = CubicSpline(tau_grid, opacity_full)

    # Baryon sound speed: closed form at early times (hydrogen and both helium electrons free), thermodynamics values afterwards
    he_per_h = bg['f_He']
    free_e_early = 1.0 + 2.0 * he_per_h
    he_mass_frac = bg['Y_He']
    gas_mass_factor = 1.0 - 0.75 * he_mass_frac + (1.0 - he_mass_frac) * free_e_early
    barssc_early = barssc0 * gas_mass_factor
    four_thirds_barssc = (4.0 / 3.0) * barssc_early
    cs2_analytic = four_thirds_barssc * bg['T_cmb'] / a_nodes
    # 'cs2_b_interp' is present only when the thermodynamics module built it together with the other tau_arr splines.
    cs2_thermo_spline = thermo['cs2_b_interp'] if 'cs2_b_interp' in thermo else CubicSpline(thermo_tau, thermo['cs2_b'])
    cs2_from_thermo = cs2_thermo_spline.evaluate(tau_grid)
    cs2_full = jnp.where(tau_grid < thermo_tau_first, cs2_analytic, cs2_from_thermo)
    if _SHARED_KNOT_SPLINES:
        # a, opacity and c_s^2 on tau_grid from a single tridiagonal solve (opt-in; same arithmetic per column).
        sp_a, sp_opacity, sp_cs2 = CubicSpline.shared_knots(tau_grid, [a_nodes, opacity_full, cs2_full])
    else:
        sp_cs2 = CubicSpline(tau_grid, cs2_full)

    if uniform_interp:
        # Resample the 3 hot per-step splines (sp_a, sp_opacity, sp_cs2 — all on the SAME non-uniform
        # tau_grid) onto ONE uniform ln(tau) grid in log-value space, so the per-RHS-eval lookup is a
        # search-free arithmetic floor-index (+ an analytic ln/exp) instead of 3 searchsorted binary
        # searches. log(tau)+log(value) is used because these quantities span ~8 decades and a
        # linear-tau cubic would overshoot into negative values at early tau; in
        # (ln tau, ln value) they are near-linear so a cubic is near-exact. Resampling = evaluating the
        # existing differentiable splines on a fixed grid -> differentiable. Opt-in; default off, in which
        # case the searchsorted path is used.
        if _TAB_TAU_END is None:
            u_uni = jnp.linspace(jnp.log(tau_grid[0]), jnp.log(tau_grid[-1]), n_uniform)
        else:   # E2E_TAB_TAU_END: a fixed end (tau0 when tau0 is larger)
            u_uni = jnp.linspace(jnp.log(tau_grid[0]),
                                 jnp.log(jnp.maximum(jnp.asarray(_TAB_TAU_END, dtype=tau_grid.dtype), tau_grid[-1])), n_uniform)
        tau_uni = jnp.exp(u_uni)
        # a and opacity are strictly positive power-laws (clean in log-log). cs2 (baryon sound speed²)
        # is a power-law with a recombination kink down to ~1e-14, then crosses zero into tiny negative
        # noise at late tau where it is dynamically negligible (the RHS clamps cs2>=0). cs2 is floored at
        # 1e-15 before the logarithm. 1e-15 is well below
        # the recombination-era cs2 (~1e-10) and keeps the relevant tail (~1e-14) intact.
        # background_interp='cubic' (default) keeps the 6-gather UniformCubicSpline;
        # 'linear' swaps in the 2-gather UniformLinearSpline (fast interpolation) to cut the
        # per-step RHS gather count.
        if background_interp == 'linear':
            _UniSpline = UniformLinearSpline
        elif background_interp == 'cubic':
            _UniSpline = UniformCubicSpline
        else:
            raise ValueError(f"background_interp must be 'cubic' or 'linear', got {background_interp!r}")
        if _TAB_TAU_END is None:
            sp_a = LogTauUniformSpline(_UniSpline(u_uni, jnp.log(sp_a.evaluate(tau_uni))))
            sp_opacity = LogTauUniformSpline(
                _UniSpline(u_uni, jnp.log(jnp.maximum(sp_opacity.evaluate(tau_uni), 1e-300))))
            sp_cs2 = LogTauUniformSpline(
                _UniSpline(u_uni, jnp.log(jnp.maximum(sp_cs2.evaluate(tau_uni), 1e-15))))
        else:   # E2E_TAB_TAU_END: knots past tau0 take the C2 continuation (the source splines end at tau0 = tau_grid[-1])
            te = tau_grid[-1]
            sp_a = LogTauUniformSpline(_UniSpline(u_uni, _log_table_c2(sp_a, 1e-300, tau_uni, u_uni, te)))
            sp_opacity = LogTauUniformSpline(_UniSpline(u_uni, _log_table_c2(sp_opacity, 1e-300, tau_uni, u_uni, te)))
            sp_cs2 = LogTauUniformSpline(_UniSpline(u_uni, _log_table_c2(sp_cs2, 1e-15, tau_uni, u_uni, te)))

    # Visibility and exptau splines (already JAX CubicSpline from compute_thermodynamics)
    sp_vis = thermo.get('visibility_interp')     # absent only in the P(k) lean thermo (params['_pk_lean'])
    sp_exptau = thermo.get('exptau_interp')

    # Layout of bg_vec: the densities grhog, grhornomass, grhoc, grhob, grhov, then grho_mnu and amnu for the massive
    # neutrinos, then w0, wa and cs2_fld, then the curvature K at index 10. With mnu = 0 both grho_mnu and amnu are
    # zero and every massive-neutrino term drops out exactly. w0, wa and cs2_fld are the dark-energy parameters
    # (kept as traced values so that derivatives reach them); K = 0.
    bg_vec = jnp.array([bg['grhog'], bg['grhornomass'], bg['grhoc'],
                        bg['grhob'], bg['grhov'],
                        bg['grho_mnu'], bg['amnu'],
                        bg['w0'], bg['wa'], bg['cs2_fld'], bg['K']])
    # Modified gravity: the mu/Sigma tail follows index 10 (gravitax/modified_gravity.py). Its static
    # length switches the RHS and source code paths; without the key bg_vec keeps 11 entries.
    if 'mg_vec' in bg:
        bg_vec = jnp.concatenate([bg_vec, bg['mg_vec']])

    return {
        'sp_a': sp_a,
        'sp_opacity': sp_opacity,
        'sp_cs2': sp_cs2,
        'sp_vis': sp_vis,
        'sp_exptau': sp_exptau,
        'bg_vec': bg_vec,
        'adotrad': adot_rad_early,
        'grho_rad': rad_grho,
        'tau0': bg['tau0'],
        'logrhonu_spline': bg['logrhonu_spline'],
        'logpnu_spline': bg['logpnu_spline'],
    }


# Curved initial conditions carry kf1 = 1 - 3K/k^2, the curvature factor of the dipole-to-quadrupole coupling
# (Challinor & Lasenby 1999, ApJ 513, 1; Lewis, Challinor & Lasenby 2000, ApJ 538, 473). False drops it (flat-only form).
_IC_CURV_KF = True


def _pol_closure_weights(lmax):
    r"""Weights of the truncated top rung of the photon polarisation (E-mode) hierarchy.

    The E_l (l = 2..lmax) obey  E_l' = k [ l/(2l+1) E_{l-1} - (l+3)(l-1)/((l+1)(2l+1)) E_{l+1} ] - opacity E_l
    (+ source terms for l = 2). Free-streaming solutions of this system are E_l = n_l eps_l(x), x = k tau, with the
    spin-2 radial functions eps_l = j_l(x)/x^2 (Hu & White 1997, PRD 56, 596; Zaldarriaga & Seljak 1997, PRD 55, 1830) and
    n_l = l (l-1): inserting E_l = n_l eps_l reproduces the two coupling coefficients above through
    eps_l' = [(l-2) eps_{l-1} - (l+3) eps_{l+1}]/(2l+1), which follows from the recurrences of the spherical Bessel
    functions.  The truncation of Ma & Bertschinger 1995 (their eq. 51) closes the
    hierarchy with the Bessel recurrence eps_{l+1} = (2l+1)/x eps_l - eps_{l-1}.  Applied at l = lmax this gives

        E_{lmax+1} = n_{lmax+1} [ (2 lmax + 1) E_lmax / (n_lmax k tau) - E_{lmax-1} / n_{lmax-1} ],

    and the top rung becomes  E_lmax' = -opacity E_lmax + to_below k E_{lmax-1} - to_self E_lmax / tau.
    Returns (to_below, to_self) as exact rational numbers (``fractions.Fraction``): to_below = lmax/(lmax-2) and
    to_self = lmax+3, evaluated here from the closure.
    """
    from fractions import Fraction
    ell = int(lmax)
    if ell < 3:
        raise ValueError(f"the polarisation hierarchy needs lmaxpol >= 3 (E_2 plus at least one higher rung), got {ell}")

    def norm(m):
        return Fraction(m * (m - 1))

    couple_below = Fraction(ell, 2 * ell + 1)
    couple_above = Fraction((ell + 3) * (ell - 1), (ell + 1) * (2 * ell + 1))
    to_below = couple_below + couple_above * norm(ell + 1) / norm(ell - 1)
    to_self = couple_above * norm(ell + 1) / norm(ell) * (2 * ell + 1)
    return to_below, to_self


def _pol_edge_rate(lmax, k, opacity, inv_tau, e_below, e_edge):
    """dE_lmax/dtau for the highest retained polarisation multipole, closed with ``_pol_closure_weights``.

    ``inv_tau`` is 1/tau in a flat universe and sqrt(K) cot(sqrt(K) tau) in a curved one; ``e_below`` and
    ``e_edge`` are E_{lmax-1} and E_lmax. The caller applies any tight-coupling blend weight.
    """
    to_below, to_self = _pol_closure_weights(lmax)
    return (-opacity * e_edge + k * to_below.numerator / to_below.denominator * e_below
            - float(to_self) * inv_tau * e_edge)


def _rad_era_adiabatic_mode(k, x, omega_tau, r_nu, kf1):
    r"""Growing adiabatic mode in the radiation era, as a series in x = k tau with the first matter correction.

    Notation of Ma & Bertschinger 1995 (MB95), synchronous gauge, their section 5 and
    eq. (96); the general primordial mode of Bucher, Moodley & Turok 2000 (PRD 62, 083508) reduces to it when
    the isocurvature amplitudes vanish.  The amplitude constant is C = -1/2 (eta -> 2 C kf1 as tau -> 0), which sets
    the overall sign and size, and is folded into the numbers below.
    r_nu = rho_nu/(rho_nu + rho_gamma) is the neutrino fraction of the radiation (massive neutrinos count as
    radiation at the start), R_nu in MB95.  omega_tau = omega tau, where the matter-to-radiation expansion-rate ratio
    omega = (grho_b + grho_c)/sqrt(3 grho_rad) enters the scale factor as a(tau) = a_rad tau (1 + omega tau/4).
    kf1 = 1 - 3K/k^2 is the factor that spatial curvature K puts on the density, heat-flux and eta terms (1 when flat).

    In MB95 variables (C kept explicit; R15 = 15 + 4 r_nu):

        delta_gamma = delta_nu = -(2/3) C kf1 x^2 (1 - omega tau/5),    delta_b = delta_c = (3/4) delta_gamma
        theta_gamma = theta_b  = -(C/18) k kf1 x^3 (1 - omega tau/5)
        theta_nu               = -C (4 r_nu + 23) / (18 R15) k kf1 x^3
        sigma_nu               = 4 C / (3 R15) x^2 [1 + (omega tau/4)(4 r_nu - 5)/(2 r_nu + 15)]
        F_nu3                  = 8 C / (21 R15) x^3
        eta                    = 2 C kf1 [1 - (x^2/12)(kf1 - 10/R15)]

    Which terms are exact.  A symbolic solution of the synchronous-gauge Einstein equations (MB95 eq. 21) and the
    photon, baryon, CDM and massless-neutrino equations in powers of x and omega tau
    gives every x^2 and x^3 coefficient above (the octupole from
    F_3' = 3k F_2/7), the omega tau coefficient of delta_gamma (hence of delta_nu, delta_b, delta_c) and that of
    sigma_nu.  The heat flux and baryon velocity carry the density factor (1 - omega tau/5), and theta_nu, F_nu3 and eta
    carry no omega tau term.

    Returns (delta_gamma, q_gamma, q_nu, pi_nu, F_nu3, k eta): the hierarchy's variables, with the heat fluxes
    q = 4 theta/(3k), the neutrino anisotropic stress pi_nu = 2 sigma_nu and the metric variable k eta.
    delta_nu = delta_gamma, and theta_b = theta_gamma makes the baryon velocity theta_b/k equal to (3/4) q_gamma.
    """
    r15 = 4.0 * r_nu + 15.0
    x2 = x * x
    delta_g = kf1 * x2 / 3.0 * (1.0 - omega_tau / 5.0)                          # C = -1/2: -(2/3) C = 1/3
    q_g = delta_g * x / 9.0                                                    # q = (4/3) theta/k, same factor
    q_nu = kf1 * (4.0 * r_nu + 23.0) / r15 * x2 * x / 27.0
    pi_nu = -4.0 / 3.0 * x2 / r15 * (1.0 + omega_tau / 4.0 * (4.0 * r_nu - 5.0) / (2.0 * r_nu + 15.0))
    f_nu3 = -4.0 / 21.0 / r15 * x2 * x
    eta_k = -k * kf1 * (1.0 - x2 / 12.0 * (-10.0 / r15 + kf1))
    return delta_g, q_g, q_nu, pi_nu, f_nu3, eta_k


def initial_state_adiabatic(k, tau_start, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                   amnu=0.0, grho_mnu=0.0, nvar=NVAR, nqmax=NQMAX,
                   ix_r=IX_R, ix_nu=IX_NU,
                   de_dynamical=False, ix_fld=None, w0_de=-1.0, wa_de=0.0,
                   de_model='fluid', K_curv=None):
    r"""State vector at tau_start for the adiabatic growing mode, with k tau << 1 and the era radiation-dominated.

    The photon, baryon, CDM and massless-neutrino variables come from the series of ``_rad_era_adiabatic_mode``
    (Ma & Bertschinger 1995). Photon multipoles l >= 2 and the polarisation start at
    zero (tight coupling); neutrino multipoles above the octupole start at zero.

    Massive neutrinos are relativistic at the start, so the momentum-dependent perturbations follow MB95 eq. (97):
    psi_l(q) = -(1/4) dlnf0/dlnq F_l, with F_0, F_1/v, F_2 the massless-neutrino moments (F_1 carries 1/v with
    v = q/epsilon, MB95 eq. 96) and f0 the Fermi-Dirac distribution. ``grho_mnu`` adds to the neutrino fraction of
    the radiation. They are skipped when ``nqmax`` = 0.

    Dark energy (``de_dynamical`` with the fluid model) starts adiabatically: delta_fld = (1 + w) delta_c and
    v_fld = v_b, the adiabatic condition delta_i/(1 + w_i) = common value (Bucher, Moodley & Turok 2000,
    PRD 62, 083508). The PPF model starts from Gamma = 0, which is the zeros already in the vector.

    K_curv : spatial curvature K [Mpc^-2]; callers pass it only on a curved hierarchy. None (flat) keeps kf1 = 1.0
        at trace time, so the flat graph is bitwise unchanged (a traced K = 0 changes round-off).

    JAX-traceable and vmap-able: the background quantities are scalars.
    """
    tau = tau_start
    x = k * tau

    r_nu = (bg_grhornomass + grho_mnu) / grho_rad
    omega_tau = (bg_grhob + bg_grhoc) / jnp.sqrt(3.0 * grho_rad) * tau
    kf1 = (1.0 - 3.0 * K_curv / (k * k)) if (_IC_CURV_KF and K_curv is not None) else 1.0

    delta_g, q_g, q_nu, pi_nu, f_nu3, eta_k = _rad_era_adiabatic_mode(k, x, omega_tau, r_nu, kf1)
    delta_nu = delta_g                             # adiabatic: the neutrinos share the photon density contrast
    delta_m = 0.75 * delta_g                       # delta_b = delta_c = (3/4) delta_gamma
    v_b = 0.75 * q_g                               # theta_b = theta_gamma, q_gamma = 4 theta_gamma/(3k)

    # One update per variable, in this order.
    y0 = jnp.zeros(nvar)
    for slot, value in ((IX_ETAK, eta_k), (IX_G, delta_g), (IX_G + 1, q_g), (IX_CLXC, delta_m), (IX_CLXB, delta_m),
                        (IX_VB, v_b), (ix_r, delta_nu), (ix_r + 1, q_nu), (ix_r + 2, pi_nu), (ix_r + 3, f_nu3)):
        y0 = y0.at[slot].set(value)

    a_start = jnp.sqrt(grho_rad / 3.0) * tau_start      # a ~ a_rad tau in the radiation era

    if nqmax > 0:
        q_bins, _ = get_neutrino_momentum_bins(nqmax)
        dlnf0_dlnq = -q_bins / (1.0 + jnp.exp(-q_bins))           # Fermi-Dirac
        v_q = 1.0 / jnp.sqrt(1.0 + (a_start * amnu / q_bins) ** 2)   # v = q/epsilon at the start
        iq0, iq1, iq2 = ix_nu, ix_nu + nqmax, ix_nu + 2 * nqmax   # layout: psi_0(q_1..q_n), psi_1(...), psi_2(...)
        y0 = y0.at[iq0:iq1].set(-0.25 * dlnf0_dlnq * delta_nu)
        if _NU_IC_ALT:
            y0 = y0.at[iq1:iq2].set(-dlnf0_dlnq * q_nu / (v_q * k * 3.0))
            y0 = y0.at[iq2:iq2 + nqmax].set(-0.5 * dlnf0_dlnq * pi_nu)
        else:
            y0 = y0.at[iq1:iq2].set(-0.25 * dlnf0_dlnq * q_nu / v_q)
            y0 = y0.at[iq2:iq2 + nqmax].set(-0.25 * dlnf0_dlnq * pi_nu)
        # higher multipoles start at zero

    if de_dynamical and de_model == 'fluid':
        w_start = w0_de + wa_de * (1.0 - a_start)
        y0 = y0.at[ix_fld].set((1.0 + w_start) * delta_m)
        y0 = y0.at[ix_fld + 1].set(v_b)

    return y0


# Massive-neutrino background pressure in the tight-coupling slip (acc_conf) and the PPF-DE closure:
# 8piG a^2 p_nu = grho_mnu * p_nu(a) / a^2 from logpnu_spline when the caller passes it, else the relativistic
# limit rho_mnu_t / 3 (exact for the m = 0 species; accurate in tight coupling, where the slip term acts). The massive
# species is present even at mnu = 0, because background.py splits N_eff into massless + one massive species.
_GPRES_NU_ZERO_ALT = False

# Massive-neutrino moment conventions. The hierarchy (psi_0..psi_2 equations in _mode_equations) maps onto
# the massless (clxr, qr, pir) equations exactly under psi_l = -(1/4) dlnf0/dlnq F_l (Ma & Bertschinger 1995), with
# F_0 = clxr, F_1 = qr, F_2 = pir. At mnu = 0 the massive block then carries exactly the massless moments
# (drhonu/clxr, fnu/qr, shearnu/pir = 1).
# _NU_SHEAR_FACTOR scales the massive-neutrino shear moment.
_NU_IC_ALT = False
_NU_SHEAR_FACTOR = 1.0

# Tight-coupling switch. The blend weight uses max(k, 1/tau) / opacity: tight coupling ends when either
# k / opacity or 1 / (tau opacity) exceeds its threshold, so that at low k the expansion term 1 / (tau opacity) also ends it
# during recombination.
_TCA_K_ONLY_ALT = False

# Massive-neutrino shear derivative. The ISW potential derivative needs the full d/dtau of the v-weighted
# shear moment, sum w (psi_2' v + psi_2 dv/dtau) with dv/dtau = -v^3 (a amnu / q)^2 aH (the second term grows with
# mass and is zero at mnu = 0).
_NU_SHEARDOT_ALT = False


def _gpres_mnu_t(a, grho_mnu, rho_mnu_t, logpnu_spline):
    """8 pi G a^2 p of the massive species (same units as rho_mnu_t)."""
    if _GPRES_NU_ZERO_ALT:
        return 0.0
    if logpnu_spline is not None:
        pnu_bg = jnp.exp(logpnu_spline.evaluate(jnp.log(jnp.maximum(a, 1e-30))))
        return grho_mnu * pnu_bg / (a * a)
    return rho_mnu_t / 3.0


def _nu_perturb(a, amnu, y, ix_nu=IX_NU, nqmax=NQMAX):
    """Compute massive neutrino density, flux, and shear perturbations.

    Integrates over momentum bins using standard quadrature weights.
    Returns (drhonu, fnu, shearnu) in units of one massless species.
    """
    q_bins, w = get_neutrino_momentum_bins(nqmax)
    aq = a * amnu / q_bins
    v = 1.0 / jnp.sqrt(1 + aq ** 2)

    iq0 = ix_nu
    iq1 = iq0 + nqmax
    iq2 = iq1 + nqmax
    iq3 = iq2 + nqmax

    psi0 = y[iq0:iq1]  # l=0 for all q bins
    psi1 = y[iq1:iq2]  # l=1 for all q bins
    psi2 = y[iq2:iq3]  # l=2 for all q bins

    drhonu = jnp.dot(w, psi0 / v)
    fnu = jnp.dot(w, psi1)
    shearnu = jnp.dot(w, psi2 * v) * _NU_SHEAR_FACTOR

    return drhonu, fnu, shearnu


# ---- Massive neutrinos on the bare concatenated core (fast path) ------------------------------------
# The bare core's massive block is written with Python
# loops over the momentum bins and multipoles (no dot, sum, scatter, tile or sigmoid), the form gradsolve's translator
# takes as it stands. Same equations as the scatter RHS's massive block.

def _nu_bins_py(nqmax):
    """(q_i, w_i, dlnf0/dlnq(q_i)) of the momentum quadrature as Python floats, so a traced graph holds them as
    literals. Evaluated eagerly even inside a trace (the quadrature is constant)."""
    return tuple(list(v) for v in momentum_bins_py(nqmax))   # the stored literals (_nu_quadrature.py)


def _nu_v_scalar(a, amnu, qs):
    """v_i = q_i / eps_i = 1 / sqrt(1 + (a amnu / q_i)^2), one scalar per bin (the scatter RHS's formula)."""
    return [1.0 / jnp.sqrt(1 + (a * amnu / q) ** 2) for q in qs]


def _nu_perturb_scalar(a, amnu, y, ix_nu=IX_NU, nqmax=NQMAX):
    """``_nu_perturb`` accumulated bin by bin: (drhonu, fnu, shearnu) = sum_i w_i (psi_0/v, psi_1, psi_2 v)_i."""
    qs, ws, _ = _nu_bins_py(nqmax)
    vs = _nu_v_scalar(a, amnu, qs)
    drhonu = fnu = shearnu = None
    for i, (w, v) in enumerate(zip(ws, vs)):
        d0 = w * (y[ix_nu + i] / v)
        d1 = w * y[ix_nu + nqmax + i]
        d2 = w * (y[ix_nu + 2 * nqmax + i] * v)
        if drhonu is None:
            drhonu, fnu, shearnu = d0, d1, d2
        else:
            drhonu, fnu, shearnu = drhonu + d0, fnu + d1, shearnu + d2
    return drhonu, fnu, shearnu * _NU_SHEAR_FACTOR


def _nu_hierarchy_block_scalar(a, amnu, y, k, z, dgq, cothxor, ix_nu, nqmax, lmaxnu):
    """d psi_l(q_i) / dtau for l = 0..lmaxnu, i = 0..nqmax-1, in the state's order (l outer, q inner), as a list of
    scalars. The scatter RHS's massive block (``_mode_equations``), term by term."""
    if lmaxnu < 3:
        raise ValueError(f"massive-neutrino hierarchy needs lmaxnu >= 3, got {lmaxnu}")
    qs, _, dlfs = _nu_bins_py(nqmax)
    vs = _nu_v_scalar(a, amnu, qs)
    hdot = 2.0 * k * z
    etadot = 0.5 * dgq / k

    def moment(ell, i):
        return y[ix_nu + ell * nqmax + i]

    bins = range(nqmax)
    rows = [-k * vs[i] * moment(1, i) + hdot / 6.0 * dlfs[i] for i in bins]
    rows += [k * vs[i] / 3.0 * (moment(0, i) - 2.0 * moment(2, i)) for i in bins]
    rows += [k * vs[i] / 5.0 * (2.0 * moment(1, i) - 3.0 * moment(3, i)) - (hdot / 15.0 + 2.0 * etadot / 5.0) * dlfs[i]
             for i in bins]
    interior_ells = range(3, lmaxnu)
    for ell in interior_ells:
        rows += [k * vs[i] / float(2 * ell + 1) * (float(ell) * moment(ell - 1, i) - float(ell + 1) * moment(ell + 1, i))
                 for i in bins]
    rows += [k * vs[i] * moment(lmaxnu - 1, i) - (lmaxnu + 1) * cothxor * moment(lmaxnu, i) for i in bins]
    return rows


# Massive-neutrino fluid after the switch: the sub-Hubble fluid approximation of Lesgourgues & Tram 2011 (JCAP 09, 032;
# arXiv:1104.2935), their Sec. 3. Well inside the Hubble radius the moments l >= 3 decouple from the first three, and the
# species is followed by a fluid (delta, theta, sigma) closed by a sound speed, a viscosity speed and a shear equation.
# GRAVITAX uses their closure with c_eff^2 = c_g^2 and c_vis^2 = 3 w c_g^2 and the shear equation without the eta' term
# (their default variant); it is the fluid selected by nu_fluid_kind = 'ncdmfa'.
# Variables: delta, u = theta / k, sigma (synchronous gauge, h'/2 = k z). R and P are the background energy density and
# pressure of the species in units of one massless species (the ln rho_nu and ln p_nu tables), so w = P / R. Their
# pseudo-pressure p~ = (4 pi / 3) (T / a)^4 int f0 q^6 / eps^3 dq obeys dp/dln a = p~ - 5 p; with p a^4 = P this gives
# p~ / p = 1 + d ln P / d ln a, which is what the table slope supplies.

def _nu_fluid_background(a, logrhonu_spline, logpnu_spline):
    """(R, P, d ln P / d ln a) of the species at scale factor a, from the two tables (R is the lookup that
    _common_terms_from_a makes)."""
    lna = jnp.log(jnp.maximum(a, 1e-30))
    R = jnp.exp(logrhonu_spline.evaluate(lna))
    P = jnp.exp(logpnu_spline.evaluate(lna))
    return R, P, logpnu_spline.derivative(lna)


def _nu_fluid_closure(R, P, dlnP):
    """(w, p~/p, c_g^2, c_vis^2) of the species at one time, from the background tables alone.
    Adiabatic sound speed c_g^2 = dp/drho-dot = w (dp/dt / p) / (drho/dt / rho), with drho/dt = -3 H (1 + w) rho and
    dp/dt = H (p~ - 5 p): c_g^2 = w (5 - p~/p) / (3 (1 + w)) (L&T 2011, Sec. 3.2). Viscosity speed c_vis^2 = 3 w c_g^2
    (Sec. 3.4). Massless limit: w = 1/3, p~/p = 1, c_g^2 = c_vis^2 = 1/3."""
    w = P / R
    pseudo_over_p = 1.0 + dlnP
    cg2 = w * (5.0 - pseudo_over_p) / (3.0 * (1.0 + w))
    return w, pseudo_over_p, cg2, 3.0 * w * cg2


def _nu_fluid_rhs(delta, u, sig, k, z, adotoa, inv_tau, R, P, dlnP, dfa=None):
    """(delta', u', sigma') of the fluid, synchronous gauge, with theta = k u and h' = 2 k z. L&T 2011, Sec. 3.1 gives
        delta' = -(1 + w) (theta + h'/2) - 3 H (c_eff^2 - w) delta
        theta' = -H (1 - 3 c_eff^2) theta + c_eff^2 k^2 delta / (1 + w) - k^2 sigma
    (the term 9 H^2 (1 + w) (c_eff^2 - c_g^2) theta / k^2 of their continuity equation vanishes for c_eff = c_g), and
    Sec. 3.5 the shear
        sigma' = -3 [1/tau + H (2/3 - c_g^2 - p~/(3 p))] sigma + (4/3) c_vis^2 / (1 + w) (2 theta + h').
    Divided by k and written in u:  delta' = -(1 + w) k (u + z) - 3 H (c_g^2 - w) delta,
    u' = -H (1 - 3 c_g^2) u + c_g^2 k delta / (1 + w) - k sigma, and the shear source is (8/3) c_vis^2 / (1 + w) k (u + z).
    dfa = (sigma_metric, a, amnu, grho_m_t) selects the dispersive fluid: c_g^2 delta becomes delta p / rho of
    ``_nu_dfa_dp_over_rho`` in the first two equations; the shear equation is unchanged (Nasiri et al. 2026, Sec. 2.2,
    keep the closures of L&T for the velocity-weighted shear, Theta and f_3)."""
    w, pseudo_over_p, cg2, cvis2 = _nu_fluid_closure(R, P, dlnP)
    opw = 1.0 + w
    kuz = k * (u + z)
    if dfa is None:
        d_delta = -opw * kuz - 3.0 * adotoa * (cg2 - w) * delta
        d_u = -adotoa * (1.0 - 3.0 * cg2) * u + cg2 * k * delta / opw - k * sig
    else:
        dp = _nu_dfa_dp_over_rho(delta, k, adotoa, w, cg2, *dfa)
        d_delta = -opw * kuz - 3.0 * adotoa * (dp - w * delta)
        d_u = -adotoa * (1.0 - 3.0 * cg2) * u + k * dp / opw - k * sig
    d_sig = (-3.0 * (inv_tau + adotoa * (2.0 / 3.0 - cg2 - pseudo_over_p / 3.0)) * sig
             + 8.0 / 3.0 * cvis2 / opw * kuz)
    return d_delta, d_u, d_sig


# Dispersive fluid (DFA; Nasiri, Saravanan & Nascimento 2026, arXiv 2610.40275 sec. 2.2; its sound speed is defined in
# Nascimento 2023, arXiv 2303.09580, sec. 2 and the appendix on other gauges), implemented from the equations of those papers.
#   Newtonian-gauge sound speed  c_eff^2(a, k) = c_g^2 + exp(-(4/3) k_fs / k) (c_asp^2 - c_g^2)
#     c_g^2 = P'/rho' (the adiabatic sound speed of L&T 2011, _nu_fluid_closure)
#     c_asp^2 = (1/3)(1 + w)/(1 + lambda), lambda rho = (1/3) a^-4 int q^2 eps (eps/q)^2 f0 dq, i.e. in units of one
#       massless species lambda = Lam / R with Lam = (1/3F) int q^3 f0 / v^3 dq (_nu_dfa_lambda)
#     k_fs = sqrt((3/2) Omega_m(a)) H / c_asp, Omega_m(a) the matter fraction including neutrinos; with
#       H^2 = 8 pi G a^2 rho_tot / 3 this is sqrt(grho_m / 2) / c_asp, with
#       grho_m = 8 pi G a^2 (rho_c + rho_b + rho_nu - 3 p_nu) (the neutrinos' non-relativistic part, as in the
#       standard Omega_m(a)). Taking Omega_m(a) = Omega_m0 a^-3 (H0 / H)^2 instead counts the
#       neutrinos as cold at every time; k_fs then differs by at most Omega_nu0 / (2 Omega_m0), and only while the
#       neutrinos are relativistic.
#   Synchronous gauge (2303.09580 appendix on other gauges; 2610.40275 sec. 2.2):
#     delta p / rho = c_eff^2 delta + alpha (c_eff^2 - c_g^2) rho'/rho, rho'/rho = -3 H (1 + w),
#     alpha = (h' + 6 eta') / (2 k^2) = sigma_metric / k in GRAVITAX's variables
#     (h' = 2 k z, eta' = dgq / (2k), sigma_metric = z + 1.5 dgq / k^2).
#   Massless limit: lambda = w = 1/3, so c_asp^2 = c_g^2 = 1/3 and the DFA is the fluid of L&T 2011.
# lambda is a moment that the ln rho_nu, ln p_nu tables do not hold (1/v^3); it is taken from the 15-node
# Gauss-Laguerre rule of _nu_quadrature (a amnu = 1e-3..3e3),
# in a scalar loop, at every evaluation.
_NU_DFA_LAMBDA_NODES = 15


def _nu_dfa_lambda(a, amnu):
    """lambda = Lam / R = (1/3) sum_i w_i / v_i^3 / sum_i w_i / v_i on the 15-node rule (scalar loop)."""
    qs, ws, _ = _nu_bins_py(_NU_DFA_LAMBDA_NODES)
    lam = rho = None
    for q, w in zip(qs, ws):
        v = 1.0 / jnp.sqrt(1 + (a * amnu / q) ** 2)
        r = w / v
        l3 = r / (v * v)
        lam, rho = (l3, r) if lam is None else (lam + l3, rho + r)
    return lam / (3.0 * rho)


def _nu_dfa_dp_over_rho(delta, k, adotoa, w, ca2, sigma_metric, a, amnu, grho_m_t):
    """delta p / rho of the dispersive fluid in synchronous gauge (see the block above)."""
    c2asp = (1.0 + w) / (1.0 + _nu_dfa_lambda(a, amnu)) / 3.0
    k_fs = jnp.sqrt(0.5 * grho_m_t / c2asp)
    ceff2 = ca2 + (c2asp - ca2) * jnp.exp(-4.0 / 3.0 * k_fs / k)
    return ceff2 * delta + sigma_metric / k * (ceff2 - ca2) * (-3.0 * adotoa * (1.0 + w))


def _nu_fluid_sheardot(sig, d_sig, adotoa, R, P, dlnP):
    """d shearnu / dtau for shearnu = (3/2)(R + P) sigma: (3/2)[(R + P) sigma' + H (R - 4P + P~) sigma], where
    d(R + P)/d ln a = (R - 3P) + (P~ - P) follows from the energy conservation of the species (d R / d ln a = R - 3P in
    these units) and the pseudo-pressure P~ = P (1 + d ln P / d ln a) of ``_nu_fluid_closure``."""
    slope_factor = 1.0 + dlnP
    pressure_tilde = P * slope_factor
    return 1.5 * ((R + P) * d_sig + adotoa * (R - 4.0 * P + pressure_tilde) * sig)


def nu_fluid_project(a, amnu, y_full, hier_full, hier_fluid, logrhonu_spline, logpnu_spline):
    """Hierarchy state -> fluid state at the switch. Every non-neutrino slot is copied;
    delta = sum w psi_0 / v / R, u = sum w psi_1 / (R + P), sigma = (2/3) sum w v psi_2 / (R + P), with the bare
    core's sums (``_nu_perturb_scalar``), so dgrho, dgq and dgpi are continuous to round-off."""
    ix_nu, nq = hier_full['ix_nu'], hier_full['nqmax']
    if not (hier_fluid['nu_fluid'] and not hier_full['nu_fluid'] and hier_fluid['ix_nu'] == ix_nu
            and hier_fluid['nqmax'] == nq):
        raise ValueError("nu_fluid_project: hier_full must be the hierarchy layout, hier_fluid its fluid layout")
    R, P, _ = _nu_fluid_background(a, logrhonu_spline, logpnu_spline)
    drhonu, fnu, shearnu = _nu_perturb_scalar(a, amnu, y_full, ix_nu=ix_nu, nqmax=nq)
    parts = [y_full[:ix_nu], jnp.stack([drhonu / R, fnu / (R + P), 2.0 / 3.0 * shearnu / (R + P)])]
    if hier_full['ix_fld'] is not None:
        parts.append(y_full[hier_full['ix_fld']:hier_full['ix_fld'] + N_FLD_VARS])
    return jnp.concatenate(parts)


def nu_fluid_project_ur(a, amnu, y_full, hier_full, hier_mid, hier_ur, logrhonu_spline, logpnu_spline):
    """Hierarchy state -> state with BOTH neutrino blocks as fluids at the switch. The massive block is projected as in
    nu_fluid_project (hier_mid = the layout with the massless hierarchy and the massive fluid); the massless block is cut to
    its moments l = 0, 1, 2 (delta_r, q_r, pi_r), the mapping the P(k) route uses between its launches
    (its remap_index). hier_ur = the layout with both fluids (make_hierarchy_config nr_fluid)."""
    if not (hier_ur.get('nr_fluid') and not hier_mid.get('nr_fluid') and hier_ur['ix_r'] == hier_mid['ix_r']
            and hier_ur['nvar'] == hier_ur['ix_nu'] + N_NU_FLUID and hier_ur['ix_nu'] == hier_ur['ix_r'] + 3
            and hier_ur['ix_fld'] is None):
        raise ValueError("nu_fluid_project_ur: hier_mid must be the massless-hierarchy fluid layout, hier_ur its massless-fluid twin")
    ym = nu_fluid_project(a, amnu, y_full, hier_full, hier_mid, logrhonu_spline, logpnu_spline)
    ix_r, ix_nu = hier_ur['ix_r'], hier_mid['ix_nu']
    return jnp.concatenate([ym[:ix_r + 3], ym[ix_nu:ix_nu + N_NU_FLUID]])


@_dc.dataclass(frozen=True)
class MetricFluidTerms:
    """Result of the shared metric and fluid evaluation at one (scale factor, state) point.

    Plain attribute container (not a tuple, so it cannot be unpacked by position) and a registered pytree.
    Groups: the state slots that were read (matter, photons, massless neutrinos, the metric variable etak), the
    summed perturbations (dgrho, dgq) with the metric potentials built from them (z, sigma), the expansion rate,
    and the 8 pi G a^2 densities of each species.  shearnu is the massive-neutrino shear stress (the float 0.0 when
    there is no massive block) and de_gammadot is the dark-energy slot's source (the float 0.0 here).
    """
    clxc: object
    clxb: object
    vb: object
    clxg: object
    qg: object
    pig: object
    clxr: object
    qr: object
    pir: object
    etak: object
    shearnu: object
    dgrho: object
    dgq: object
    z: object
    sigma: object
    a: object
    adotoa: object
    grhob_t: object
    grhoc_t: object
    grhog_t: object
    grhor_t: object
    grho_mnu_t: object
    de_gammadot: object


jax.tree_util.register_dataclass(
    MetricFluidTerms, data_fields=[f.name for f in _dc.fields(MetricFluidTerms)], meta_fields=[])


def _metric_and_fluid_terms(tau, y, k, bg_vec, sp_a, logrhonu_spline,
                   ix_r=IX_R, ix_nu=IX_NU, nqmax=NQMAX,
                   de_dynamical=False, ix_fld=None, de_model='fluid',
                   curved=False, logpnu_spline=None, mg_ok=False, nu_fluid=False):
    """Metric and fluid terms at conformal time ``tau``, as a ``MetricFluidTerms``.

    Looks up the scale factor from ``sp_a`` and hands over to ``_common_terms_from_a``, the single core that the
    log-a path calls directly with a = exp(ln a). Traceable by JAX (the splines are pytrees). The massive-neutrino
    background density always comes from ``logrhonu_spline``; its perturbations are added only when ``nqmax`` > 0,
    a Python-level switch that jit resolves at trace time.
    """
    return _common_terms_from_a(sp_a.evaluate(tau), y, k, bg_vec, logrhonu_spline,
                                ix_r=ix_r, ix_nu=ix_nu, nqmax=nqmax,
                                de_dynamical=de_dynamical, ix_fld=ix_fld,
                                de_model=de_model, curved=curved,
                                logpnu_spline=logpnu_spline, mg_ok=mg_ok, nu_fluid=nu_fluid)


def _common_terms_from_a(a, y, k, bg_vec, logrhonu_spline,
                         ix_r=IX_R, ix_nu=IX_NU, nqmax=NQMAX,
                         de_dynamical=False, ix_fld=None, de_model='fluid',
                         curved=False, logpnu_spline=None, nu_scalar=False, nu_fluid=False, mg_ok=False):
    """Background densities, expansion rate and Einstein-equation sums at scale factor ``a``, as a ``MetricFluidTerms``.

    ``adotoa`` (conformal Hubble aH) is DERIVED from ``a`` via Friedmann and equals
    ``background.aH_of_lna(ln a, bg)`` exactly (grhoa2(a)/a^2 = this local grho_a2
    sum, term by term) — so the tau path (a from sp_a) and the lna path (a = exp(lna))
    share this one core.

    Modified gravity: the returned z and sigma are GR's. The callers that carry the mu/Sigma closure
    (_mode_equations, _boltzmann_rhs_concat_core, solvers._compute_source_functions_jax) pass mg_ok=True and apply
    it; any other caller handed a bg_vec with the modified-gravity tail raises.
    ``nu_scalar`` (the bare core's massive block): the massive-neutrino sums in Python loops
    (``_nu_perturb_scalar``) instead of dot products. Default False: unchanged.
    ``nu_fluid``: y[ix_nu:ix_nu + 3] is the fluid (delta, u, sigma); needs logpnu_spline.
    dgrho += grho_mnu R delta / a^2, dgq += grho_mnu (R + P) u / a^2, shearnu = (3/2)(R + P) sigma.
    """
    if _mg.mg_present(bg_vec) and not mg_ok:
        raise NotImplementedError(
            "This configuration is not available in this release.")
    (grhog, grhornomass, grhoc, grhob, grhov, grho_mnu, amnu) = (
        bg_vec[0], bg_vec[1], bg_vec[2], bg_vec[3], bg_vec[4], bg_vec[5], bg_vec[6])

    # 8 pi G a^2 rho of each species at this scale factor: radiation scales as a^-2, matter as a^-1
    a_sq = a * a
    rho_phot_t = grhog / a_sq
    rho_nur_t = grhornomass / a_sq
    rho_cdm_t = grhoc / a
    rho_bar_t = grhob / a

    # Background expansion rate (always includes massive neutrinos)
    rhonu_bg = jnp.exp(logrhonu_spline.evaluate(
        jnp.log(jnp.maximum(a, 1e-30))))
    rho_mnu_t = grho_mnu * rhonu_bg / a_sq
    # Dark-energy comoving density 8piG*rho_de(a)*a^2 (= grhoa2_DE/a^2). Neutral
    # (constant Lambda) is grhov*a_sq, identical; CPL uses the closed-form factor.
    if de_dynamical:
        w0_de, wa_de = bg_vec[7], bg_vec[8]
        grho_de_t = grhov * de_density_factor(a, w0_de, wa_de) / a_sq
    else:
        grho_de_t = grhov * a_sq
    grho_a2 = rho_phot_t + rho_nur_t + rho_cdm_t + rho_bar_t + grho_de_t + rho_mnu_t
    third_of_grho = grho_a2 / 3.0
    adotoa = jnp.sqrt(third_of_grho)

    # Metric, CDM and baryon slots first, then the photon and massless-neutrino multipoles that enter the sources
    etak, clxc, clxb, vb = y[IX_ETAK], y[IX_CLXC], y[IX_CLXB], y[IX_VB]
    clxg, qg, pig = y[IX_G], y[IX_G + 1], y[IX_G + 2]
    clxr, qr, pir = y[ix_r], y[ix_r + 1], y[ix_r + 2]

    k_sq = k * k

    # When nqmax == 0, there are no massive neutrino perturbation slots.
    # But background.py always splits N_eff = N_massless + N_massive (for vmap
    # compatibility), so rho_nur_t only has N_massless species.  The massless
    # neutrino perturbation clxr represents ALL neutrino species in this case,
    # so weight it by (rho_nur_t + rho_mnu_t) to get the correct total.
    if nqmax > 0:
        rho_nur_eff_t = rho_nur_t
    else:
        rho_nur_eff_t = rho_nur_t + rho_mnu_t

    dgrho_bar = rho_bar_t * clxb
    dgrho = dgrho_bar + rho_cdm_t * clxc + rho_phot_t * clxg + rho_nur_eff_t * clxr
    dgq_baryon = rho_bar_t * vb
    dgq = dgq_baryon + rho_phot_t * qg + rho_nur_eff_t * qr

    # Massive neutrino perturbation contributions to Einstein equations.
    # Only when massive nu perturbation slots exist in the state vector (nqmax > 0).
    if nqmax > 0 and nu_fluid:
        R_nu, P_nu, _ = _nu_fluid_background(a, logrhonu_spline, logpnu_spline)
        dgrho = dgrho + grho_mnu * (R_nu * y[ix_nu]) / a_sq
        dgq = dgq + grho_mnu * ((R_nu + P_nu) * y[ix_nu + 1]) / a_sq
        shearnu = 1.5 * (R_nu + P_nu) * y[ix_nu + 2]
    elif nqmax > 0:
        _perturb = _nu_perturb_scalar if nu_scalar else _nu_perturb
        drhonu, fnu, shearnu = _perturb(a, amnu, y, ix_nu=ix_nu, nqmax=nqmax)
        dgrho = dgrho + grho_mnu * drhonu / a_sq
        dgq = dgq + grho_mnu * fnu / a_sq
    else:
        shearnu = 0.0

    # Dark-energy perturbations gravitate (fluid model): clxq=delta_fld, vq feed the sums.
    # Synchronous gauge, standard convention (grho_de_t = 8piG*rho_de*a^2, w = w0 + wa(1-a)).
    de_gammadot = 0.0        # kept in the returned tuple
    if de_dynamical:
        w_de = bg_vec[7] + bg_vec[8] * (1.0 - a)
        clxq, vq = y[ix_fld], y[ix_fld + 1]
        dgrho = dgrho + grho_de_t * clxq
        dgq = dgq + grho_de_t * (1.0 + w_de) * vq

    half_dgrho_over_k = 0.5 * dgrho / k
    z = (half_dgrho_over_k + etak) / adotoa
    shear_flux = 1.5 * dgq / k_sq
    sigma = z + shear_flux

    return MetricFluidTerms(
        clxc=clxc, clxb=clxb, vb=vb, clxg=clxg, qg=qg, pig=pig, clxr=clxr, qr=qr, pir=pir, etak=etak,
        shearnu=shearnu, dgrho=dgrho, dgq=dgq, z=z, sigma=sigma, a=a, adotoa=adotoa,
        grhob_t=rho_bar_t, grhoc_t=rho_cdm_t, grhog_t=rho_phot_t, grhor_t=rho_nur_t, grho_mnu_t=rho_mnu_t,
        de_gammadot=de_gammadot)


# ---------------------------------------------------------------------------------------------------------------------
# Closures of the standard blends of the scatter right-hand side below: tight coupling of photons and baryons (Ma &
# Bertschinger 1995, ApJ 455, 7, their subsection "Tight-coupling approximation") and the ultra-relativistic fluid
# approximation of the massless neutrinos (Blas, Lesgourgues & Tram 2011, JCAP 07, 034, arXiv:1104.2933, Sec. 3).
# Variables of this module: v_b = theta_b / k, q_g = (4/3) theta_g / k (so the photon velocity is theta_g / k = (3/4) q_g),
# Pi_g = F_g2 = 2 sigma_g, R = (4/3) rho_g / rho_b, kappa' = the opacity, and the slip s = (theta_b - theta_g) / k.

def _tca_quadrupole(k, opacity, sigma, vb):
    """Photon quadrupole Pi_g in tight coupling, to lowest order in 1/kappa'. The l = 2 equation of the hierarchy with the
    Thomson term (here with polarisation, where E_2 = Pi_g / 4 in tight coupling and the collision term is
    -(3/4) kappa' Pi_g) reads 0 = (2 k / 5) q_g + (8 / 15) k sigma - (3/4) kappa' Pi_g, and q_g = (4/3) v_b at lowest order:
    Pi_g = (32 / 45) (k / kappa') (sigma + v_b). (M&B's version without polarisation has 9/10 in place of 3/4.)"""
    return 32.0 / 45.0 * k / opacity * (sigma + vb)


def _rel_monopole_rate(k, z, flux):
    """d delta / dtau of a relativistic species in synchronous gauge, -k (4/3 z + q): q is the species' heat flux
    (4/3) theta / k and h' / 2 = k z."""
    return -k * (4.0 / 3.0 * z + flux)


def _thomson_quadrupole_source(pig, E2):
    """Thomson source of the photon quadrupole equation, Pi_g / 10 + (9/15) E_2. E_2 is the float 0.0 when the
    polarisation tower is dropped."""
    return pig / 10.0 + 9.0 / 15.0 * E2


def _tca_rates(k, adotoa, acc, opacity, dopacity, r_gb, cs2_b, dp_baryon, clxg, vb, qg, pig, E2, sigma, z,
               apply_slip=True, kf1=None):
    """(v_b', delta_g', q_g', Pi_g', E_2') of the tight-coupling branch. acc = a''/a (conformal), dp_baryon = c_s^2 delta_b,
    kf1 = 1 - 3K/k^2 on a curved hierarchy (None when flat). With tau_c = 1/kappa', M&B combine the photon and baryon
    Euler equations into the momentum equation
        (1 + R) theta_b' + H theta_b - c_s^2 k^2 delta_b - k^2 R (delta_g/4 - sigma_g) + R (theta_g' - theta_b') = 0,
    differentiate the slip
        theta_b - theta_g = tau_c / (1 + R) [-H theta_b + k^2 (c_s^2 delta_b - delta_g/4 + sigma_g) + theta_g' - theta_b']
    and obtain the slip rate (their eq. for theta_b' - theta_g', with sigma_g' neglected at this order)
        theta_b' - theta_g' = (2 R / (1 + R)) H (theta_b - theta_g)
              + tau_c / (1 + R) [-(a''/a) theta_b - H k^2 delta_g/2 + k^2 (c_s^2 delta_b' - delta_g'/4)].
    The factor 2 R H / (1 + R) is 2 H - 2 H / (1 + R), where the first 2 H is d ln tau_c / d tau for n_e proportional to a^-3;
    here it is the measured d ln tau_c / d tau = -kappa'' / kappa'. Putting the slip rate in the momentum equation gives v_b';
    the photon Euler equation gives q_g'. Divided by k, with the variables above."""
    R = r_gb
    pi_tc = _tca_quadrupole(k, opacity, sigma, vb)
    clxgdot = _rel_monopole_rate(k, z, qg)            # photon continuity: delta_g' = -(4/3) theta_g - (2/3) h'
    clxbdot = -k * (z + vb)                           # baryon continuity
    slip_damp = -(2.0 * adotoa / (1.0 + R) + dopacity / opacity) * (vb - 0.75 * qg)
    slip_drive = -acc * vb - 0.5 * k * adotoa * clxg + k * (cs2_b * clxbdot - 0.25 * clxgdot)
    slip_rate = slip_damp + slip_drive / (opacity * (1.0 + R))
    pi_tc_vb = pi_tc if kf1 is None else pi_tc * kf1
    euler_src = -adotoa * vb + k * dp_baryon
    vbdot = (euler_src + k / 4.0 * R * (clxg - 2.0 * pi_tc_vb)) / (1.0 + R)
    if apply_slip:
        vbdot = vbdot + R / (1.0 + R) * slip_rate
    c_qg = 2.0 * k / 3.0 if kf1 is None else 2.0 * k / 3.0 * kf1
    qgdot = (4.0 / 3.0 * (-vbdot - adotoa * vb + k * dp_baryon) / R + k / 3.0 * clxg - c_qg * pi_tc)
    return vbdot, clxgdot, qgdot, opacity * (pi_tc - pig), opacity * (pi_tc / 4.0 - E2)


def _ufa_pi_rate(k, z, qr, pir, tau=None, cot=None):
    """d pi_r / d tau of the massless neutrinos in the ultra-relativistic fluid approximation, flat (BLT 2011, Sec. 3,
    their closure for sigma_ur' deep inside the Hubble radius: sigma' = -(3/tau) sigma + (2/3) theta + (1/3) h'). With
    pi_r = F_2 = 2 sigma, theta = (3/4) k q_r and h' = 2 k z: pi_r' = -3 pi_r / tau + k (q_r + (4/3) z).
    The caller gives tau, or cot = 1 / tau when it holds the reciprocal already (the bare core's cothxor); the two
    differ in the last bit only, and passing cot saves one division."""
    damping = -3.0 * cot * pir if cot is not None else -3.0 / tau * pir
    return damping + k * (qr + 4.0 / 3.0 * z)


def _mode_equations(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                    logrhonu_spline=None, nvar=NVAR, hier=None, logpnu_spline=None):
    """Time derivative dy/dtau of the state vector of one mode at conformal time tau.

    The splines are pytrees and the state is updated with .at[].set(), so the function traces under jit, vmap and
    the differentiation transforms and can be handed straight to an ODE solver. Tight coupling, the massless-neutrino
    fluid approximation and the full hierarchy are combined with sigmoid weights.

    The massive-neutrino multipoles are evolved only when the hierarchy has nqmax > 0. Their background density is
    always taken from logrhonu_spline.

    Parameters
    ----------
    hier : dict or None
        Hierarchy configuration from make_hierarchy_config(). None selects the module-level sizes (LMAXG = 25 and
        so on). A smaller configuration serves P(k)-only runs (for example 11 multipoles).
    """
    if hier is not None:
        if hier.get('nu_fluid', False):
            raise NotImplementedError("_mode_equations: the massive-neutrino fluid runs on the bare concatenated core")
        lmaxg = hier['lmaxg']
        lmaxpol = hier['lmaxpol']
        lmaxnr = hier['lmaxnr']
        lmaxnu = hier['lmaxnu']
        nqmax_h = hier['nqmax']
        ix_pol = hier['ix_pol']
        ix_r = hier['ix_r']
        ix_nu = hier['ix_nu']
        de_dynamical = hier.get('de_dynamical', False)
        ix_fld = hier.get('ix_fld', None)
        de_model = hier.get('de_model', 'fluid')
        curved = hier.get('curved', False)
    else:
        lmaxg = LMAXG
        lmaxpol = LMAXPOL
        lmaxnr = LMAXNR
        lmaxnu = LMAXNU
        nqmax_h = NQMAX
        curved = False
        ix_pol = IX_POL
        ix_r = IX_R
        de_dynamical = False
        ix_fld = None
        de_model = 'fluid'
        ix_nu = IX_NU
    # RSA/UFA thresholds (kτ values). Default: enabled at standard thresholds.
    # Set to a very large value to disable.
    rsa_threshold = hier.get('rsa_threshold', 160.0) if hier is not None else 160.0
    ufa_threshold = hier.get('ufa_threshold', 240.0) if hier is not None else 240.0
    # TCA options: whether the full slip of M&B 1995 (_tca_rates) is applied, and the blend steepness.
    # The defaults are used for the C_ℓ paths; the P(k) path sets both through hier.
    tca_apply_slip = hier.get('tca_apply_slip', True) if hier is not None else True
    tca_sigmoid_coef = hier.get('tca_sigmoid_coef', 2000.0) if hier is not None else 2000.0
    # when bare_rhs=True, force w_tc = w_rsa = w_ufa = 0 so the RHS evaluates
    # the un-blended Boltzmann hierarchy. Default False.
    bare_rhs = hier.get('bare_rhs', False) if hier is not None else False
    # P(k)-only drop_polarization: when False the photon polarisation tower E_ℓ
    # is omitted from the state vector (see make_hierarchy_config). Static Python
    # bool, so the branches below are resolved at trace time (no shape issues).
    has_pol = hier.get('has_pol', True) if hier is not None else True

    mt = _metric_and_fluid_terms(tau, y, k, bg_vec, sp_a, logrhonu_spline,
                                 ix_r=ix_r, ix_nu=ix_nu, nqmax=nqmax_h,
                                 de_dynamical=de_dynamical, ix_fld=ix_fld, de_model=de_model,
                                 curved=curved, logpnu_spline=logpnu_spline, mg_ok=True)
    clxb, vb = mt.clxb, mt.vb
    clxg, qg, pig = mt.clxg, mt.qg, mt.pig
    clxr, qr, pir = mt.clxr, mt.qr, mt.pir
    etak, shearnu = mt.etak, mt.shearnu
    dgrho, dgq, z, sigma = mt.dgrho, mt.dgq, mt.z, mt.sigma
    a, adotoa = mt.a, mt.adotoa
    rho_bar_t, rho_cdm_t, rho_phot_t, rho_nur_t, rho_mnu_t = mt.grhob_t, mt.grhoc_t, mt.grhog_t, mt.grhor_t, mt.grho_mnu_t
    opacity = jnp.maximum(sp_opacity.evaluate(tau), 1e-30)
    dopacity = sp_opacity.derivative(tau)
    cs2_b = jnp.maximum(sp_cs2.evaluate(tau), 0.0)
    phot_over_bar = rho_phot_t / rho_bar_t
    r_gb = 4.0 / 3.0 * phot_over_bar
    dp_baryon = cs2_b * clxb

    # E2 (and E3 below): only present when polarisation is carried. Under
    # drop_polarization, ix_pol aliases the neutrino monopole slot, so we must
    # NOT read it — feed E2=E3=0, which makes quad_src = pig/10 (the no-pol Θ₂
    # Thomson closure) and zeroes the unused E2dot terms.
    E2 = y[ix_pol] if has_pol else 0.0
    # Flat space only: the free-streaming closure term is cothxor = 1/tau.
    cothxor = 1.0 / jnp.maximum(tau, 1e-30)

    # --- Modified gravity. Static switch on the
    #     bg_vec length: without the tail this block is not traced. sigma gets the
    #     mu/Sigma shear; z and eta' get the closure, with the anisotropic-stress derivative taken from the
    #     quadrupole equations as this RHS evolves them (tight-coupling, streaming and neutrino-fluid blends included).
    mg = _mg.mg_present(bg_vec)
    if mg:
        if de_dynamical or curved:
            raise NotImplementedError("This configuration is not available in this release.")
        a2_mg = a * a
        grhor_eff_mg = rho_nur_t if nqmax_h > 0 else rho_nur_t + rho_mnu_t
        gpres_nu_mg = _gpres_mnu_t(a, bg_vec[5], rho_mnu_t, logpnu_spline)
        gpp_mg = _mg.gpp_background(rho_phot_t, rho_nur_t, rho_cdm_t, rho_bar_t, rho_mnu_t, gpres_nu_mg)
        grho_de_mg = bg_vec[4] * a2_mg
        grho_a2_mg = rho_phot_t + rho_nur_t + rho_cdm_t + rho_bar_t + grho_de_mg + rho_mnu_t
        photon_pi_mg = rho_phot_t * pig
        dgpi_mg = photon_pi_mg + grhor_eff_mg * pir
        if nqmax_h > 0:
            dgpi_mg = dgpi_mg + bg_vec[5] * shearnu / a2_mg
        mgc = _mg.closure(a, adotoa, k, bg_vec, grho_a2_mg, gpp_mg, grho_de_mg, dgrho, dgq, dgpi_mg)
        sigma = sigma + mgc['dsig']
        z = z + mgc['dsig']                       # z at the GR eta'; the eta' correction follows
        # Blend weights exactly as below (k tau and opacity; thresholds from hier).
        _tcp = (k if _TCA_K_ONLY_ALT else jnp.maximum(k, 1.0 / tau)) / opacity
        _w_tc = jnp.zeros_like(_tcp) if bare_rhs else jax.nn.sigmoid(-tca_sigmoid_coef * (_tcp - 0.005))
        _w_rsa = 0.0 if bare_rhs else jax.nn.sigmoid(0.1 * (k * tau - rsa_threshold))
        _w_ufa = 0.0 if bare_rhs else jax.nn.sigmoid(0.1 * (k * tau - ufa_threshold))
        # Photon quadrupole: tight-coupling / full blend, then the streaming freeze (as dy[IX_G + 2] below).
        _pig_tc = _tca_quadrupole(k, opacity, sigma, vb)
        _quad_src = _thomson_quadrupole_source(pig, E2)
        _pig_stream = 2.0 * k / 5.0 * qg - 3.0 * k / 5.0 * y[IX_G + 3]
        _pig_thomson = opacity * (pig - _quad_src)
        _pigdot_full = _pig_stream - _pig_thomson + 8.0 / 15.0 * k * sigma
        _pigdot = (1.0 - _w_rsa) * (_w_tc * opacity * (_pig_tc - pig) + (1.0 - _w_tc) * _pigdot_full)
        # Massless-neutrino quadrupole: hierarchy, streaming freeze, fluid closure (its z part goes in cP).
        _pirdot_h = 2.0 * k / 5.0 * qr - 3.0 * k / 5.0 * y[ix_r + 3] + 8.0 / 15.0 * k * sigma
        _pirdot0 = ((1.0 - _w_ufa) * (1.0 - _w_rsa) * _pirdot_h
                    + _w_ufa * _ufa_pi_rate(k, 0.0, qr, pir, tau=jnp.maximum(tau, 1e-10)))
        cP_mg = grhor_eff_mg * _w_ufa * (4.0 / 3.0) * k
        grhor_eff_dot = -2.0 * adotoa * rho_nur_t
        if nqmax_h == 0:
            grhor_eff_dot = grhor_eff_dot - adotoa * (rho_mnu_t + 3.0 * gpres_nu_mg)
        Pdot0_mg = (-2.0 * adotoa * rho_phot_t * pig + rho_phot_t * _pigdot
                    + grhor_eff_dot * pir + grhor_eff_mg * _pirdot0)
        if nqmax_h > 0:
            # Massive-neutrino shear: psi_2' depends on the metric only through sigma = k alpha.
            _qb, _wq = get_neutrino_momentum_bins(nqmax_h)
            _aq = a * bg_vec[6] / _qb
            _v = 1.0 / jnp.sqrt(1.0 + _aq ** 2)
            _dl = -_qb / (1.0 + jnp.exp(-_qb))
            _i0 = ix_nu
            _psi1 = y[_i0 + nqmax_h:_i0 + 2 * nqmax_h]
            _psi2 = y[_i0 + 2 * nqmax_h:_i0 + 3 * nqmax_h]
            _psi3 = y[_i0 + 3 * nqmax_h:_i0 + 4 * nqmax_h]
            _dpsi2 = k * _v / 5.0 * (2.0 * _psi1 - 3.0 * _psi3) - 2.0 / 15.0 * k * sigma * _dl
            _dv = -_v ** 3 * _aq ** 2 * adotoa
            _sheardot = jnp.dot(_wq, _dpsi2 * _v + _psi2 * _dv) * _NU_SHEAR_FACTOR
            Pdot0_mg = Pdot0_mg + bg_vec[5] * (_sheardot - 2.0 * adotoa * shearnu) / a2_mg
        mg_deta = _mg.eta_correction(mgc, k, adotoa, gpp_mg, dgq, dgpi_mg, sigma, Pdot0_mg, cP_mg)
        z = z - 3.0 * mg_deta / k

    dy = jnp.zeros(nvar)

    # --- Common: metric, CDM, baryon density (etak' gains +K*z under curvature) ---
    etak_src = 0.5 * dgq
    if mg:
        etak_src = etak_src + k * mg_deta
    dy = dy.at[IX_ETAK].set(etak_src)
    dy = dy.at[IX_CLXC].set(-k * z)
    dy = dy.at[IX_CLXB].set(-k * (z + vb))

    # --- dark energy: the fluid model ---
    if de_dynamical:
        clxq_de, vq_de = y[ix_fld], y[ix_fld + 1]
        w0_de, wa_de, cs2_de = bg_vec[7], bg_vec[8], bg_vec[9]
        w_de = w0_de + wa_de * (1.0 - a)
        opw_de = 1.0 + w_de
        dy = dy.at[ix_fld].set(
            -3.0 * adotoa * (cs2_de - w_de) * (clxq_de + 3.0 * adotoa * opw_de * vq_de / k)
            - opw_de * k * vq_de - opw_de * k * z)
        dy = dy.at[ix_fld + 1].set(
            -adotoa * (1.0 - 3.0 * cs2_de) * vq_de + k * cs2_de * clxq_de / opw_de)

    # --- Common: massless neutrinos (curvature: Kf on l->l+1 up-couplings) ---
    dy = dy.at[ix_r].set(_rel_monopole_rate(k, z, qr))
    c_nr1 = 2.0
    c_nr2 = 3.0 * k / 5.0
    up_nr = k * (jnp.arange(3, lmaxnr) + 1) / (2 * jnp.arange(3, lmaxnr) + 1)
    dy = dy.at[ix_r + 1].set(k / 3.0 * (clxr - c_nr1 * pir))
    N3 = y[ix_r + 3]
    dy = dy.at[ix_r + 2].set(2.0 * k / 5.0 * qr - c_nr2 * N3 + 8.0 / 15.0 * k * sigma)
    ell_nr = jnp.arange(3, lmaxnr)
    dy = dy.at[ix_r + ell_nr].set(
        k * ell_nr / (2*ell_nr + 1) * y[ix_r + ell_nr - 1]
        - up_nr * y[ix_r + ell_nr + 1])
    nr_top = ix_r + lmaxnr
    nr_top_rate = k * y[nr_top - 1] - (lmaxnr + 1) * cothxor * y[nr_top]
    dy = dy.at[nr_top].set(nr_top_rate)

    # --- Smooth blending between tight-coupling and full hierarchy ---
    # w_tc ~ 1 in TC regime, ~ 0 in full regime. The sigmoid saturates
    # sharply so that in deep tight coupling (tc_param → 0) the full-hierarchy term is not mixed in.
    # The coefficient (tca_sigmoid_coef, default 2000) makes w_tc ~ 1 at tc_param = 0.
    tc_param = (k if _TCA_K_ONLY_ALT else jnp.maximum(k, 1.0 / tau)) / opacity
    w_tc = jax.nn.sigmoid(-tca_sigmoid_coef * (tc_param - 0.005))
    if bare_rhs:
        w_tc = jnp.zeros_like(w_tc)

    # --- Tight-coupling branch (M&B 1995; see _tca_rates) ---
    # Background pressure of everything: a''/a = (H^2 - 8 pi G a^2 p) / 2 (conformal acceleration equation), with
    # gpres = 8 pi G a^2 p = (radiation)/3 + massive neutrinos + dark energy. Neutral dark energy has p = -rho:
    # -grhov_t; CPL has w(a) grho_de_t, grho_de_t = 8 pi G rho_de(a) a^2 (the closed-form factor / a^2).
    grhov_t = bg_vec[4] * a * a
    if de_dynamical:
        w_de_p = bg_vec[7] + bg_vec[8] * (1.0 - a)
        grho_de_t_p = bg_vec[4] * de_density_factor(a, bg_vec[7], bg_vec[8]) / (a * a)
        gpres_de = w_de_p * grho_de_t_p
    else:
        gpres_de = -grhov_t
    # Massive-species pressure.
    gpres_nu = _gpres_mnu_t(a, bg_vec[5], rho_mnu_t, logpnu_spline)
    gpres_noDE = gpres_nu + (rho_nur_t + rho_phot_t) / 3.0
    gpres = gpres_noDE + gpres_de
    hubble_sq_less_p = adotoa * adotoa - gpres
    acc_conf = 0.5 * hubble_sq_less_p
    # Photon up-coupling coefficients of the full branch below.
    c_qg = 2.0 * k / 3.0        # dipole <- quadrupole
    c_pig = 3.0 * k / 5.0       # quadrupole <- l=3
    vbdot_tc, clxgdot_tc, qgdot_tc, pigdot_tc, E2dot_tc = _tca_rates(
        k, adotoa, acc_conf, opacity, dopacity, r_gb, cs2_b, dp_baryon, clxg, vb, qg, pig, E2, sigma, z,
        apply_slip=tca_apply_slip, kf1=None)

    # --- Full hierarchy branch ---
    quad_src = _thomson_quadrupole_source(pig, E2)
    vb_euler = -adotoa * vb + k * dp_baryon
    vbdot_full = vb_euler - phot_over_bar * opacity * (4.0 / 3.0 * vb - qg)
    clxgdot_full = _rel_monopole_rate(k, z, qg)
    qgdot_full = (4.0 / 3.0 * (-vbdot_full - adotoa * vb + k * dp_baryon) / r_gb
                  + k / 3.0 * clxg - c_qg * pig)
    Theta3 = y[IX_G + 3]
    pig_stream = 2.0 * k / 5.0 * qg - c_pig * Theta3
    pig_thomson = opacity * (pig - quad_src)
    pigdot_full = pig_stream - pig_thomson + 8.0 / 15.0 * k * sigma
    E3 = y[ix_pol + 1] if has_pol else 0.0
    c_E3 = k / 3.0
    E2dot_full = -opacity * (E2 - quad_src) - c_E3 * E3

    # --- Blend vb, photon monopole, dipole, quadrupole, E2 ---
    dy = dy.at[IX_VB].set(w_tc * vbdot_tc + (1.0 - w_tc) * vbdot_full)
    dy = dy.at[IX_G].set(w_tc * clxgdot_tc + (1.0 - w_tc) * clxgdot_full)
    dy = dy.at[IX_G + 1].set(w_tc * qgdot_tc + (1.0 - w_tc) * qgdot_full)
    dy = dy.at[IX_G + 2].set(w_tc * pigdot_tc + (1.0 - w_tc) * pigdot_full)
    if has_pol:
        dy = dy.at[ix_pol].set(w_tc * E2dot_tc + (1.0 - w_tc) * E2dot_full)

    # --- Higher photon multipoles (only active in full regime, damped by w_tc) ---
    ell_g = jnp.arange(3, lmaxg)
    up_g = k * (ell_g + 1) / (2*ell_g + 1)
    g_from_below = k * ell_g / (2*ell_g + 1) * y[IX_G + ell_g - 1]
    g_net = g_from_below - up_g * y[IX_G + ell_g + 1]
    full_vals_g = g_net - opacity * y[IX_G + ell_g]
    dy = dy.at[IX_G + ell_g].set((1.0 - w_tc) * full_vals_g)
    g_top = IX_G + lmaxg
    g_top_net = k * y[g_top - 1] - (lmaxg + 1) * cothxor * y[g_top]
    full_val_lmax = g_top_net - opacity * y[g_top]
    dy = dy.at[g_top].set((1.0 - w_tc) * full_val_lmax)

    # --- Higher polarisation multipoles (only active in full regime) ---
    if has_pol:
        ell_pol = jnp.arange(3, lmaxpol)
        idx_pol = ix_pol + ell_pol - 2
        pol_num = (ell_pol + 3) * (ell_pol - 1)
        polfac = pol_num / (ell_pol + 1)
        up_pol = polfac * k / (2*ell_pol + 1)
        pol_scat = -opacity * y[idx_pol]
        pol_net = pol_scat + k * ell_pol / (2*ell_pol + 1) * y[idx_pol - 1]
        full_vals_pol = pol_net - up_pol * y[idx_pol + 1]
        dy = dy.at[idx_pol].set((1.0 - w_tc) * full_vals_pol)
        idx_last = ix_pol + lmaxpol - 2
        # Top rung closed with the Bessel recurrence of the polarisation radial functions (MB95 eq. 51 applied to
        # the E hierarchy), see _pol_closure_weights.
        full_val_last = _pol_edge_rate(lmaxpol, k, opacity, cothxor, y[idx_last - 1], y[idx_last])
        dy = dy.at[idx_last].set((1.0 - w_tc) * full_val_last)

    # --- RSA: Radiation Streaming Approximation ---
    # After recombination, photon/neutrino l>=2 oscillate freely but don't
    # contribute to sources (visibility ~ 0). Freezing their RHS removes
    # stiffness and allows the adaptive ODE solver to take larger steps.
    # Smooth sigmoid blend for differentiability (like TCA above).
    rsa_ktau = k * tau
    w_rsa = jax.nn.sigmoid(0.1 * (rsa_ktau - rsa_threshold))
    if bare_rhs:
        w_rsa = jnp.zeros_like(w_rsa)

    # Photon Theta_1: under RSA, simplified to dTheta_1/dtau = k/3 * Theta_0
    theta_g_rsa = k / 3.0 * y[IX_G]
    dy = dy.at[IX_G + 1].set((1.0 - w_rsa) * dy[IX_G + 1] + w_rsa * theta_g_rsa)

    # Photon Theta_l (l>=2) and polarisation E_l (l>=2): freeze under RSA
    # Explicit get-multiply-set.
    rsa_ell_g = jnp.arange(IX_G + 2, IX_G + lmaxg + 1)
    dy = dy.at[rsa_ell_g].set(dy[rsa_ell_g] * (1.0 - w_rsa))
    if has_pol:
        rsa_ell_pol = jnp.arange(ix_pol, ix_pol + lmaxpol - 1)
        dy = dy.at[rsa_ell_pol].set(dy[rsa_ell_pol] * (1.0 - w_rsa))

    # Massless neutrino N_1: simplified under RSA
    theta_r_rsa = k / 3.0 * y[ix_r]
    dy = dy.at[ix_r + 1].set((1.0 - w_rsa) * dy[ix_r + 1] + w_rsa * theta_r_rsa)

    # Massless neutrino N_l (l>=2): freeze under RSA
    rsa_ell_nr = jnp.arange(ix_r + 2, ix_r + lmaxnr + 1)
    dy = dy.at[rsa_ell_nr].set(dy[rsa_ell_nr] * (1.0 - w_rsa))

    # --- UFA: ultra-relativistic fluid approximation (BLT 2011; see _ufa_pi_rate) ---
    # Late-time shear closure of the massless neutrinos, blended in at k tau = ufa_threshold. The hierarchy equation of
    # the quadrupole is replaced by the fluid closure (flat: 1/tau).
    w_ufa = jax.nn.sigmoid(0.1 * (rsa_ktau - ufa_threshold))
    if bare_rhs:
        w_ufa = jnp.zeros_like(w_ufa)
    shear_r_ufa = _ufa_pi_rate(k, z, y[ix_r + 1], y[ix_r + 2], tau=jnp.maximum(tau, 1e-10))
    dy = dy.at[ix_r + 2].set((1.0 - w_ufa) * dy[ix_r + 2] + w_ufa * shear_r_ufa)

    # --- Massive neutrino Boltzmann hierarchy ---
    # Only evolved when massive nu perturbation slots exist (nqmax_h > 0).
    # When mnu=0, amnu=0 so all source terms vanish; perturbations stay at zero.
    if nqmax_h > 0:
        amnu = bg_vec[6]
        q_bins, _ = get_neutrino_momentum_bins(nqmax_h)
        aq = a * amnu / q_bins
        v = 1.0 / jnp.sqrt(1 + aq ** 2)
        dlfdlq = -q_bins / (1.0 + jnp.exp(-q_bins))

        # Metric source terms for massive neutrino equations:
        # hprime = (2*k^2*eta + dgrho) / adotoa, using etak=k*eta gives hprime=2*k*z
        # etaprime = d(eta)/dtau = 0.5*dgq/k  (from d(k*eta)/dtau = 0.5*dgq)
        hdot = 2.0 * k * z
        etadot = 0.5 * dgq / k
        if mg:
            etadot = etadot + mg_deta      # modified gravity: hdot/15 + 2 etadot/5 = 2 k sigma/15 (sigma_MG)

        iq0 = ix_nu
        # l=0: dpsi_0/dtau = -k*v*psi_1 + hdot/6 * dlfdlq
        dy = dy.at[iq0:iq0 + nqmax_h].set(
            -k * v * y[iq0 + nqmax_h:iq0 + 2 * nqmax_h]
            + hdot / 6.0 * dlfdlq
        )

        # l=1: dpsi_1/dtau = k*v/3 * (psi_0 - 2*psi_2)
        dy = dy.at[iq0 + nqmax_h:iq0 + 2 * nqmax_h].set(
            k * v / 3.0 * (y[iq0:iq0 + nqmax_h]
                           - 2.0 * y[iq0 + 2 * nqmax_h:iq0 + 3 * nqmax_h])
        )

        # l=2: dpsi_2/dtau = k*v/5*(2*psi_1 - 3*psi_3) - (hdot/15 + 2*etadot/5)*dlfdlq
        dy = dy.at[iq0 + 2 * nqmax_h:iq0 + 3 * nqmax_h].set(
            k * v / 5.0 * (2.0 * y[iq0 + nqmax_h:iq0 + 2 * nqmax_h]
                           - 3.0 * y[iq0 + 3 * nqmax_h:iq0 + 4 * nqmax_h])
            - (hdot / 15.0 + 2.0 * etadot / 5.0) * dlfdlq
        )

        # l=3..lmaxnu-1: standard Boltzmann hierarchy (vectorized)
        ell_nu = jnp.arange(3, lmaxnu)
        # Tile v (nqmax,) for each ell, repeat ell for each q bin
        v_tiled = jnp.tile(v, lmaxnu - 3)
        den_nu = jnp.repeat(2*ell_nu + 1, nqmax_h)
        ell_rep = jnp.repeat(ell_nu, nqmax_h)
        # Flat index range: iq0 + 3*nqmax to iq0 + lmaxnu*nqmax
        dy = dy.at[iq0 + 3*nqmax_h:iq0 + lmaxnu*nqmax_h].set(
            k * v_tiled / den_nu * (
                ell_rep * y[iq0 + 2*nqmax_h:iq0 + (lmaxnu - 1)*nqmax_h]
                - (ell_rep + 1) * y[iq0 + 4*nqmax_h:iq0 + (lmaxnu + 1)*nqmax_h]
            )
        )

        # l=lmaxnu: truncation (free-streaming closure)
        base_last = iq0 + lmaxnu * nqmax_h
        dy = dy.at[base_last:base_last + nqmax_h].set(
            k * v * y[base_last - nqmax_h:base_last]
            - (lmaxnu + 1) * cothxor * y[base_last:base_last + nqmax_h]
        )

    return dy


def _boltzmann_rhs_concat(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                          logrhonu_spline=None, nvar=NVAR, hier=None, logpnu_spline=None):
    """Bare-hierarchy RHS in conformal time tau (built by concatenation).

    Thin wrapper: looks up the tau-path background ``a = sp_a.evaluate(tau)`` and
    thermo ``opacity``/``cs2`` at ``tau``, then evaluates the shared
    ``_boltzmann_rhs_concat_core``.
    """
    dy, _adotoa = _boltzmann_rhs_concat_core(
        sp_a.evaluate(tau), sp_opacity.evaluate(tau), sp_cs2.evaluate(tau), tau,
        y, k, bg_vec, logrhonu_spline=logrhonu_spline, nvar=nvar, hier=hier,
        logpnu_spline=logpnu_spline)
    return dy


def _nr_fluid_block(k, z, cothxor, clxr, qr, pir):
    """(delta_r', q_r', pi_r') of the massless neutrinos as the ultra-relativistic fluid, flat (Blas, Lesgourgues & Tram
    2011, Sec. 3): delta_r' and q_r' are the l = 0, 1 equations of the hierarchy (Ma & Bertschinger 1995), the shear
    closes with ``_ufa_pi_rate``, as in the standard blend and in the P(k) route."""
    return jnp.array([_rel_monopole_rate(k, z, qr),
                      k / 3.0 * (clxr - 2.0 * pir),
                      _ufa_pi_rate(k, z, qr, pir, cot=cothxor)])


def _boltzmann_rhs_concat_core(a, opacity_in, cs2_in, tau, y, k, bg_vec,
                               logrhonu_spline=None, nvar=NVAR, hier=None, logpnu_spline=None):
    """Shared bare-hierarchy RHS core taking EXPLICIT background/thermo VALUES.

    Inputs are the scale factor ``a``, raw ``opacity_in``/``cs2_in`` (clamped here
    exactly as the tau path did), and conformal time ``tau`` (used only for the
    explicit free-streaming term ``cothxor = 1/tau``). The tau path supplies these
    from its splines at ``tau``; the native log-a path supplies a = exp(lna) +
    uniform-lna thermo + tau(lna), so both share this one
    assembly.

    Returns ``(dy/dtau, adotoa)``: ``adotoa`` (= conformal Hubble aH, derived from
    ``a``) is a free intermediate the lna RHS reuses for the chain-rule factor
    dy/dlna = (dy/dtau) / aH — so the multiplier matches the physics exactly.

    Computes the SAME bare (no TCA/RSA/UFA) hierarchy as ``_mode_equations(...,
    hier=make_hierarchy_config(bare_rhs=True, rsa_threshold=1e9, ufa_threshold=1e9))``
    but assembles ``dy`` by concatenating fresh per-species blocks (no scatter /
    read-modify-write) — the block-dense implicit Jacobian fuses on GPU.
    """
    if hier is not None:
        lmaxg = hier['lmaxg']
        lmaxpol = hier['lmaxpol']
        lmaxnr = hier['lmaxnr']
        lmaxnu = hier['lmaxnu']
        nqmax_h = hier['nqmax']
        ix_pol = hier['ix_pol']
        ix_r = hier['ix_r']
        ix_nu = hier['ix_nu']
        de_dynamical = hier.get('de_dynamical', False)
        ix_fld = hier.get('ix_fld', None)
        de_model = hier.get('de_model', 'fluid')
        curved = hier.get('curved', False)
        nu_fluid = hier.get('nu_fluid', False)
        nu_dfa = nu_fluid and hier.get('nu_fluid_kind', 'ncdmfa') == 'dfa'
        nr_fluid = hier.get('nr_fluid', False)
    else:
        lmaxg = LMAXG
        lmaxpol = LMAXPOL
        lmaxnr = LMAXNR
        lmaxnu = LMAXNU
        nqmax_h = NQMAX
        ix_pol = IX_POL
        ix_r = IX_R
        ix_nu = IX_NU
        de_dynamical = False
        ix_fld = None
        de_model = 'fluid'
        curved = False
        nu_fluid = nu_dfa = False
        nr_fluid = False

    # Massive neutrinos (nqmax > 0): the bare hierarchy block after the massless one, sums in scalar
    # loops; or, with nu_fluid, the three fluid variables (logpnu_spline is read only then).
    mt = _common_terms_from_a(a, y, k, bg_vec, logrhonu_spline,
                              ix_r=ix_r, ix_nu=ix_nu, nqmax=nqmax_h,
                              de_dynamical=de_dynamical, ix_fld=ix_fld, de_model=de_model,
                              curved=curved, mg_ok=True, nu_scalar=nqmax_h > 0,
                              logpnu_spline=logpnu_spline if nu_fluid else None, nu_fluid=nu_fluid)
    clxb, vb = mt.clxb, mt.vb
    clxg, qg, pig = mt.clxg, mt.qg, mt.pig
    clxr, qr, pir = mt.clxr, mt.qr, mt.pir
    dgrho, dgq, z, sigma = mt.dgrho, mt.dgq, mt.z, mt.sigma
    a, adotoa = mt.a, mt.adotoa
    rho_bar_t, rho_cdm_t, rho_phot_t, rho_nur_t, rho_mnu_t = mt.grhob_t, mt.grhoc_t, mt.grhog_t, mt.grhor_t, mt.grho_mnu_t
    opacity = jnp.maximum(opacity_in, 1e-30)
    cs2_b = jnp.maximum(cs2_in, 0.0)
    phot_over_bar = rho_phot_t / rho_bar_t
    r_gb = 4.0 / 3.0 * phot_over_bar
    dp_baryon = cs2_b * clxb
    E2 = y[ix_pol]
    # Flat space only: the free-streaming closure term is cothxor = 1/tau.
    cothxor = 1.0 / jnp.maximum(tau, 1e-30)

    # --- Modified gravity: the bare hierarchy's
    #     quadrupoles are the full-branch equations, no blends, no z dependence (cP = 0). Static switch (bg_vec length).
    mg = _mg.mg_present(bg_vec)
    if mg:
        if de_dynamical or curved or nr_fluid:
            raise NotImplementedError("This configuration is not available in this release.")
        gpres_nu_mg = _gpres_mnu_t(a, bg_vec[5], rho_mnu_t, None)
        gpp_mg = _mg.gpp_background(rho_phot_t, rho_nur_t, rho_cdm_t, rho_bar_t, rho_mnu_t, gpres_nu_mg)
        grho_de_mg = bg_vec[4] * a * a
        grho_a2_mg = rho_phot_t + rho_nur_t + rho_cdm_t + rho_bar_t + grho_de_mg + rho_mnu_t
        grhor_eff_mg = rho_nur_t + rho_mnu_t            # nqmax == 0 here
        photon_pi_mg = rho_phot_t * pig
        dgpi_mg = photon_pi_mg + grhor_eff_mg * pir
        mgc = _mg.closure(a, adotoa, k, bg_vec, grho_a2_mg, gpp_mg, grho_de_mg, dgrho, dgq, dgpi_mg)
        sigma = sigma + mgc['dsig']
        z = z + mgc['dsig']
        _quad_src = _thomson_quadrupole_source(pig, E2)
        _pig_stream = 2.0 * k / 5.0 * qg - 3.0 * k / 5.0 * y[IX_G + 3]
        _pig_thomson = opacity * (pig - _quad_src)
        _pigdot = _pig_stream - _pig_thomson + 8.0 / 15.0 * k * sigma
        _pirdot = 2.0 * k / 5.0 * qr - 3.0 * k / 5.0 * y[ix_r + 3] + 8.0 / 15.0 * k * sigma
        grhor_eff_dot = -2.0 * adotoa * rho_nur_t - adotoa * (rho_mnu_t + 3.0 * gpres_nu_mg)
        Pdot0_mg = (-2.0 * adotoa * rho_phot_t * pig + rho_phot_t * _pigdot
                    + grhor_eff_dot * pir + grhor_eff_mg * _pirdot)
        mg_deta = _mg.eta_correction(mgc, k, adotoa, gpp_mg, dgq, dgpi_mg, sigma, Pdot0_mg, 0.0)
        z = z - 3.0 * mg_deta / k

    # --- scalars: metric eta (+K*z curved), CDM density, baryon density ---
    etak_src = 0.5 * dgq
    if mg:
        etak_src = etak_src + k * mg_deta
    eta_block = jnp.array([etak_src])
    clxc_block = jnp.array([-k * z])
    clxb_block = jnp.array([-k * (z + vb)])

    # --- baryon velocity (bare = full branch; no TCA slip) ---
    vb_euler = -adotoa * vb + k * dp_baryon
    vbdot_full = vb_euler - phot_over_bar * opacity * (4.0 / 3.0 * vb - qg)
    vb_block = jnp.array([vbdot_full])

    # --- photon hierarchy: Theta_0, Theta_1, Theta_2, Theta_3..lmaxg ---
    quad_src = _thomson_quadrupole_source(pig, E2)
    clxgdot_full = _rel_monopole_rate(k, z, qg)
    c_qg = 2.0 * k / 3.0        # dipole <- quadrupole
    c_pig = 3.0 * k / 5.0       # quadrupole <- l=3
    qgdot_full = (4.0 / 3.0 * (-vbdot_full - adotoa * vb + k * dp_baryon) / r_gb
                  + k / 3.0 * clxg - c_qg * pig)
    Theta3 = y[IX_G + 3]
    pig_stream = 2.0 * k / 5.0 * qg - c_pig * Theta3
    pig_thomson = opacity * (pig - quad_src)
    pigdot_full = pig_stream - pig_thomson + 8.0 / 15.0 * k * sigma
    ell_g = jnp.arange(3, lmaxg)
    up_g = k * (ell_g + 1) / (2*ell_g + 1)
    g_from_below = k * ell_g / (2*ell_g + 1) * y[IX_G + ell_g - 1]
    g_net = g_from_below - up_g * y[IX_G + ell_g + 1]
    higher_g = g_net - opacity * y[IX_G + ell_g]
    g_top = IX_G + lmaxg
    g_top_net = k * y[g_top - 1] - (lmaxg + 1) * cothxor * y[g_top]
    g_lmax = g_top_net - opacity * y[g_top]
    photon_block = jnp.concatenate([
        jnp.array([clxgdot_full, qgdot_full, pigdot_full]),
        higher_g,
        jnp.array([g_lmax]),
    ])

    # --- polarisation hierarchy: E_2, E_3..lmaxpol ---
    pol_slot_next = ix_pol + 1
    E3 = y[pol_slot_next]
    c_E3 = k / 3.0
    E2dot_full = -opacity * (E2 - quad_src) - c_E3 * E3
    ell_pol = jnp.arange(3, lmaxpol)
    idx_pol = ix_pol + ell_pol - 2
    pol_num = (ell_pol + 3) * (ell_pol - 1)
    polfac = pol_num / (ell_pol + 1)
    up_pol = polfac * k / (2*ell_pol + 1)
    pol_scat = -opacity * y[idx_pol]
    pol_net = pol_scat + k * ell_pol / (2*ell_pol + 1) * y[idx_pol - 1]
    higher_pol = pol_net - up_pol * y[idx_pol + 1]
    idx_last = ix_pol + lmaxpol - 2
    pol_last = _pol_edge_rate(lmaxpol, k, opacity, cothxor, y[idx_last - 1], y[idx_last])
    pol_block = jnp.concatenate([
        jnp.array([E2dot_full]),
        higher_pol,
        jnp.array([pol_last]),
    ])

    # --- massless neutrino hierarchy: N_0, N_1, N_2, N_3..lmaxnr (or, nr_fluid, the UFA fluid: 3 variables) ---
    if nr_fluid:
        nu_massless_block = _nr_fluid_block(k, z, cothxor, clxr, qr, pir)
    else:
        N3 = y[ix_r + 3]
        nr0 = _rel_monopole_rate(k, z, qr)
        c_nr1 = 2.0
        c_nr2 = 3.0 * k / 5.0
        up_nr = k * (jnp.arange(3, lmaxnr) + 1) / (2 * jnp.arange(3, lmaxnr) + 1)
        nr1 = k / 3.0 * (clxr - c_nr1 * pir)
        nr2 = 2.0 * k / 5.0 * qr - c_nr2 * N3 + 8.0 / 15.0 * k * sigma
        ell_nr = jnp.arange(3, lmaxnr)
        higher_nr = (k * ell_nr / (2*ell_nr + 1) * y[ix_r + ell_nr - 1]
                     - up_nr * y[ix_r + ell_nr + 1])
        nr_edge_in = k * y[ix_r + lmaxnr - 1]
        nr_lmax = nr_edge_in - (lmaxnr + 1) * cothxor * y[ix_r + lmaxnr]
        nu_massless_block = jnp.concatenate([
            jnp.array([nr0, nr1, nr2]),
            higher_nr,
            jnp.array([nr_lmax]),
        ])

    blocks = [eta_block, clxc_block, clxb_block, vb_block,
              photon_block, pol_block, nu_massless_block]
    if nqmax_h > 0 and nu_fluid:
        R_nu, P_nu, dlnP_nu = _nu_fluid_background(a, logrhonu_spline, logpnu_spline)
        dfa = None
        if nu_dfa:   # sigma_metric, a, amnu, 8 pi G a^2 (rho_c + rho_b + rho_nu - 3 p_nu)
            dfa = (sigma, a, bg_vec[6], rho_cdm_t + rho_bar_t + rho_mnu_t * (1.0 - 3.0 * P_nu / R_nu))
        blocks.append(jnp.stack(_nu_fluid_rhs(y[ix_nu], y[ix_nu + 1], y[ix_nu + 2], k, z, adotoa,
                                              1.0 / jnp.maximum(tau, 1e-30), R_nu, P_nu, dlnP_nu, dfa=dfa)))
    elif nqmax_h > 0:
        blocks.append(jnp.stack(_nu_hierarchy_block_scalar(a, bg_vec[6], y, k, z, dgq, cothxor, ix_nu, nqmax_h,
                                                           lmaxnu)))

    # --- dark energy (appended last; ix_fld = nvar_base, matches make_hierarchy_config) ---
    #   the fluid model
    if de_dynamical:
        clxq, vq = y[ix_fld], y[ix_fld + 1]
        w0_de, wa_de, cs2_de = bg_vec[7], bg_vec[8], bg_vec[9]
        w_de = w0_de + wa_de * (1.0 - a)
        opw = 1.0 + w_de
        clxqdot = (-3.0 * adotoa * (cs2_de - w_de) * (clxq + 3.0 * adotoa * opw * vq / k)
                   - opw * k * vq - opw * k * z)
        vqdot = -adotoa * (1.0 - 3.0 * cs2_de) * vq + k * cs2_de * clxq / opw
        blocks.append(jnp.array([clxqdot, vqdot]))

    dy = jnp.concatenate(blocks)
    return dy, adotoa
