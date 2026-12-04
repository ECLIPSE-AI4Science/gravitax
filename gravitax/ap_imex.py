"""Asymptotic-preserving IMEX for the cosmological perturbation hierarchy.

Implements:

- `_split_rhs_bare(tau, y, k, ...)` → (transport, collision) such that
  `transport + κ̇·collision == _mode_equations(bare)` to round-off.
- `_collision_jacobian(tau, y, k, ...)` → constant matrix M such that
  `collision_part(y) == M @ y` (collision_part is linear in y).
- `_ap_imex_rk1_step(tau, dtau, y, k, bg, thermo, pgrid, hier)` → one
  first-order AP-IMEX-RK step.
- `_evolve_single_k_ap(k, tau_grid, y0, bg, thermo, pgrid, hier)` → fixed-step
  AP-IMEX-RK1 integration loop using `jax.lax.scan`.

The split acts on the bare right-hand side, i.e. when `hier["bare_rhs"] is True`
(see `make_hierarchy_config`), without the TCA/RSA/UFA blends. The implicit step
recovers the tight-coupling limit.

State-vector index convention (must match `gravitax/perturbations.py`):
- IX_ETAK = 0           metric mode k·η
- IX_CLXC = 1           CDM density δ_c
- IX_CLXB = 2           baryon density δ_b
- IX_VB   = 3           baryon velocity v_b
- IX_G    = 4           photon Θ_0; Θ_ℓ at IX_G + ℓ for 0 ≤ ℓ ≤ LMAXG
- IX_POL  = IX_G + LMAXG + 1     photon E_2; E_ℓ at IX_POL + ℓ − 2 for 2 ≤ ℓ ≤ LMAXPOL
- IX_R    = IX_POL + LMAXPOL − 1 massless ν N_0; N_ℓ at IX_R + ℓ for 0 ≤ ℓ ≤ LMAXNR
- IX_NU   = IX_R + LMAXNR + 1    massive ν (grouped by ℓ then q)

κ̇-multiplied terms in the bare RHS (collision contribution, κ̇ factor pulled out):
- vb:    -photbar · (4/3·vb − qg)
- qg:    +(4/3·vb − qg)          (derivation: substitute vbdot_full into qgdot_full)
- Θ_2:   -(Θ_2 − polter)         polter = Θ_2/10 + (9/15)·E_2
- Θ_ℓ (3 ≤ ℓ ≤ LMAXG): -Θ_ℓ
- E_2:   -(E_2 − polter)
- E_ℓ (3 ≤ ℓ ≤ LMAXPOL): -E_ℓ

All other state components have zero collision contribution.
"""

import jax
import jax.numpy as jnp

from gravitax.perturbations import (
    _mode_equations, _metric_and_fluid_terms,
    IX_ETAK, IX_CLXC, IX_CLXB, IX_VB, IX_G,
)


# ============================================================================
# Operator split
# ============================================================================

def _split_rhs_bare(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                    logrhonu_spline=None, hier=None):
    """Return (transport, collision) such that transport + κ̇·collision ≡ bare RHS.

    Requires `hier["bare_rhs"]` is True.

    Both returned arrays have shape (nvar,).
    """
    if hier is None or not hier.get("bare_rhs", False):
        raise ValueError(
            "_split_rhs_bare requires hier with bare_rhs=True."
        )
    lmaxg = hier["lmaxg"]
    lmaxpol = hier["lmaxpol"]
    lmaxnr = hier["lmaxnr"]
    nqmax_h = hier["nqmax"]
    ix_pol = hier["ix_pol"]
    ix_r = hier["ix_r"]
    ix_nu = hier["ix_nu"]
    nvar = hier["nvar"]
    has_pol = hier.get("has_pol", True)
    de_dynamical = hier.get("de_dynamical", False)
    ix_fld = hier.get("ix_fld", None)
    de_model = hier.get("de_model", "fluid")

    mt = _metric_and_fluid_terms(tau, y, k, bg_vec, sp_a, logrhonu_spline,
                                 ix_r=ix_r, ix_nu=ix_nu, nqmax=nqmax_h,
                                 de_dynamical=de_dynamical, ix_fld=ix_fld, de_model=de_model)
    clxb, vb = mt.clxb, mt.vb
    clxg, qg, pig = mt.clxg, mt.qg, mt.pig
    clxr, qr, pir = mt.clxr, mt.qr, mt.pir
    de_gammadot = mt.de_gammadot
    dgq, z, sigma = mt.dgq, mt.z, mt.sigma
    a, adotoa = mt.a, mt.adotoa
    grhob_t, grhog_t = mt.grhob_t, mt.grhog_t
    cs2_b = jnp.maximum(sp_cs2.evaluate(tau), 0.0)
    r_gb = grhog_t / grhob_t            # photon-to-baryon density ratio
    dpress_b = cs2_b * clxb
    inv_tau = 1.0 / jnp.maximum(tau, 1e-30)
    pol2 = y[ix_pol] if has_pol else 0.0  # without polarization the source reduces to pig/10
    pol_quad = pig / 10.0
    pol_e = 9.0 / 15.0 * pol2
    pol_src = pol_quad + pol_e

    transport = jnp.zeros(nvar)

    # Metric and matter rows (they carry no opacity factor)
    transport = transport.at[IX_ETAK].set(0.5 * dgq)
    transport = transport.at[IX_CLXC].set(-k * z)
    transport = transport.at[IX_CLXB].set(-k * (z + vb))

    # Baryon velocity, transport part of  vb' = -adotoa*vb + k*dp_b
    transport = transport.at[IX_VB].set(-adotoa * vb + k * dpress_b)

    # Photon monopole: Theta_0' = -k*(4/3*z + qg), no opacity term
    transport = transport.at[IX_G].set(-k * (4.0 / 3.0 * z + qg))

    # Photon dipole: transport part is k/3*clxg - 2k/3*pig; the opacity part,
    # kappa'*(4/3*vb - qg), is assembled in the collision vector below.
    transport = transport.at[IX_G + 1].set(k / 3.0 * clxg - 2.0 * k / 3.0 * pig)

    # Photon quadrupole: free streaming plus the shear source
    th3 = y[IX_G + 3]
    quad_stream = 2.0 * k / 5.0 * qg - 3.0 * k / 5.0 * th3
    transport = transport.at[IX_G + 2].set(
        quad_stream + 8.0 / 15.0 * k * sigma
    )

    # Photon multipoles 3 <= l < lmaxg: plain free streaming
    ell_g = jnp.arange(3, lmaxg)
    den_g = 2 * ell_g + 1
    lower_g = y[IX_G + ell_g - 1]
    upper_g = y[IX_G + ell_g + 1]
    transport = transport.at[IX_G + ell_g].set(
        k * ell_g / den_g * lower_g - k * (ell_g + 1) / den_g * upper_g
    )

    # Photon truncation at l = lmaxg: free-streaming closure, no opacity term
    top_g = y[IX_G + lmaxg]
    transport = transport.at[IX_G + lmaxg].set(
        k * y[IX_G + lmaxg - 1] - (lmaxg + 1) * inv_tau * top_g
    )

    # Polarization transport (skipped when polarization is dropped)
    if has_pol:
        # E_2: only the coupling to E_3 is transport
        e3 = y[1 + ix_pol]
        transport = transport.at[ix_pol].set(-k / 3.0 * e3)

        # E_l for 3 <= l < lmaxpol: plain free streaming
        ell_pol = jnp.arange(3, lmaxpol)
        idx_pol = ix_pol + ell_pol - 2
        pol_den = 2 * ell_pol + 1
        pol_num = (ell_pol + 3) * (ell_pol - 1)
        pol_weight = pol_num / (ell_pol + 1)
        transport = transport.at[idx_pol].set(
            k * ell_pol / pol_den * y[idx_pol - 1]
            - pol_weight * k / pol_den * y[idx_pol + 1]
        )

        # truncation of the polarization hierarchy
        idx_last = ix_pol + lmaxpol - 2
        trunc_k = k * lmaxpol / jnp.maximum(lmaxpol - 2.0, 1.0)
        transport = transport.at[idx_last].set(
            trunc_k * y[idx_last - 1]
            - (lmaxpol + 3) * inv_tau * y[idx_last]
        )

    # Massless neutrinos are pure transport (no opacity)
    transport = transport.at[ix_r].set(-k * (4.0 / 3.0 * z + qr))
    transport = transport.at[ix_r + 1].set(k / 3.0 * (clxr - 2.0 * pir))
    nr3 = y[ix_r + 3]
    transport = transport.at[ix_r + 2].set(
        2.0 * k / 5.0 * qr - 3.0 * k / 5.0 * nr3 + 8.0 / 15.0 * k * sigma
    )
    ell_nr = jnp.arange(3, lmaxnr)
    den_nr = 2 * ell_nr + 1
    transport = transport.at[ix_r + ell_nr].set(
        k * ell_nr / den_nr * y[ix_r + ell_nr - 1]
        - k * (ell_nr + 1) / den_nr * y[ix_r + ell_nr + 1]
    )
    transport = transport.at[ix_r + lmaxnr].set(
        k * y[ix_r + lmaxnr - 1] - (lmaxnr + 1) * inv_tau * y[ix_r + lmaxnr]
    )

    # Massive neutrinos are pure transport: their rows are copied from the bare
    # right-hand side (they never contain an opacity contribution).
    if nqmax_h > 0:
        rhs_full = _mode_equations(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                                  logrhonu_spline=logrhonu_spline,
                                  nvar=nvar, hier=hier)
        nu_idx = jnp.arange(ix_nu, nvar)
        transport = transport.at[nu_idx].set(rhs_full[nu_idx])

    # Dark energy has no opacity coupling, so it sits wholly in the transport
    # vector and the implicit solve treats it as identity rows.  Two models:
    # 'fluid' (non-crossing fluid) and 'ppf' (parametrized, can cross w = -1;
    # Gamma' = de_gammadot from the common terms, the second slot is inert).
    if de_dynamical:
        if de_model == 'ppf':
            transport = transport.at[ix_fld].set(de_gammadot)
        else:
            de_delta = y[ix_fld]
            de_vel = y[1 + ix_fld]
            w0_de, wa_de, cs2_de = bg_vec[7], bg_vec[8], bg_vec[9]
            w_de = w0_de + wa_de * (1.0 - a)
            opw = 1.0 + w_de
            transport = transport.at[ix_fld].set(
                -3.0 * adotoa * (cs2_de - w_de) * (de_delta + 3.0 * adotoa * opw * de_vel / k)
                - opw * k * de_vel - opw * k * z)
            transport = transport.at[ix_fld + 1].set(
                -adotoa * (1.0 - 3.0 * cs2_de) * de_vel + k * cs2_de * de_delta / opw)

    # ------------------------------------------------------------------
    # Collision vector (the common opacity factor is divided out)
    # ------------------------------------------------------------------
    collision = jnp.zeros(nvar)

    # baryon velocity row
    collision = collision.at[IX_VB].set(-r_gb * (4.0 / 3.0 * vb - qg))
    # photon dipole row
    collision = collision.at[IX_G + 1].set(4.0 / 3.0 * vb - qg)
    # quadrupole row; without polarization pol_src = pig/10, so this is -(9/10)*pig
    collision = collision.at[IX_G + 2].set(-(pig - pol_src))
    # photon multipoles 3 <= l <= lmaxg
    ell_g_full = jnp.arange(3, lmaxg + 1)
    collision = collision.at[IX_G + ell_g_full].set(-y[IX_G + ell_g_full])
    # polarization rows (absent when polarization is dropped)
    if has_pol:
        # E_2 row
        collision = collision.at[ix_pol].set(-(pol2 - pol_src))
        # E_l for 3 <= l <= lmaxpol sit at state index ix_pol + l - 2
        ell_pol_full = jnp.arange(3, lmaxpol + 1)
        idx_pol_full = ix_pol + ell_pol_full - 2
        collision = collision.at[idx_pol_full].set(-y[idx_pol_full])

    return transport, collision


def _collision_part(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                    logrhonu_spline=None, hier=None):
    """Return only the collision component of `_split_rhs_bare`."""
    _, collision = _split_rhs_bare(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                                   logrhonu_spline=logrhonu_spline, hier=hier)
    return collision


def _collision_jacobian(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                        logrhonu_spline=None, hier=None):
    """Return M := ∂(collision_part)/∂y.

    Since `_collision_part` is linear in y, M is independent of y. Computed
    by automatic differentiation, for checks. AP-IMEX uses the
    analytical sparse representation (`_collision_M_sparse`).
    """
    return jax.jacfwd(_collision_part, argnums=1)(
        tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2, logrhonu_spline, hier
    )


def _collision_M_sparse(tau, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                        logrhonu_spline, hier):
    """Return the few non-zero entries of M := ∂(collision_part)/∂y analytically.

    The collision part is linear in y with only the following non-zero
    couplings (see derivation in `_split_rhs_bare`):

        collision(vb)  = -photbar · (4/3·vb − qg)
        collision(qg)  = +(4/3·vb − qg)
        collision(Θ_2) = -(Θ_2 − polter),   polter = Θ_2/10 + 9/15·E_2
        collision(E_2) = -(E_2 − polter)
        collision(Θ_ℓ) = -Θ_ℓ              (ℓ = 3..lmaxg)
        collision(E_ℓ) = -E_ℓ              (ℓ = 3..lmaxpol; state idx = ix_pol+ℓ-2)

    Returns a dict with the scalar coefficients needed by `_implicit_solve_sparse`.
    M only depends on (τ, k, bg) via `photbar(τ)` — k and y do not appear.

    Note `polter = Θ_2/10 + (9/15)·E_2 = Θ_2/10 + 0.6·E_2`. Hence:
        ∂collision(Θ_2)/∂Θ_2 = -(1 - 1/10) = -9/10
        ∂collision(Θ_2)/∂E_2 = +9/15      = +3/5
        ∂collision(E_2)/∂E_2 = -(1 - 9/15) = -6/15 = -2/5
        ∂collision(E_2)/∂Θ_2 = +1/10
    """
    # Background quantities needed for vb / qg coupling
    a = sp_a.evaluate(tau)
    a2 = a * a
    grhog_t = bg_vec[0] / a2
    grhob_t = bg_vec[3] / a
    ratio_gb = grhog_t / grhob_t
    # entries of the structured collision matrix
    return {
        "photbar": ratio_gb,
        # 2x2 {vb, qg} sub-block:
        #   M[vb, vb] = -4/3·photbar     M[vb, qg] = +photbar
        #   M[qg, vb] = +4/3             M[qg, qg] = -1
        # 2x2 {Θ_2, E_2} sub-block:
        #   M[Θ_2, Θ_2] = -9/10          M[Θ_2, E_2] = +3/5
        #   M[E_2, Θ_2] = +1/10          M[E_2, E_2] = -2/5
        # Higher multipoles: diagonal -1 (Θ_ℓ for 3≤ℓ≤lmaxg, E_ℓ for 3≤ℓ≤lmaxpol)
    }


def _implicit_solve_sparse(tau, dtau_eff, rhs, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                           logrhonu_spline, hier):
    """O(NVAR) implicit solve (I − dtau_eff · κ̇(τ) · M) · y = rhs.

    M is the sparse collision matrix from `_collision_M_sparse`. The implicit
    system has:
      - Identity row on every component without κ̇ coupling (CDM, baryons,
        η_k, massless ν, massive ν, Θ_0): y_new = rhs.
      - Diagonal solve on Θ_ℓ (ℓ ∈ [3, lmaxg]) and E_ℓ (ℓ ∈ [3, lmaxpol]):
        y_new = rhs / (1 + dtau_eff · κ̇).
      - 2×2 inverse on {vb, qg} and {Θ_2, E_2}.
    """
    opacity = jnp.maximum(sp_opacity.evaluate(tau), 1e-30)
    M_info = _collision_M_sparse(tau, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                                 logrhonu_spline, hier)
    r_gb = M_info["photbar"]
    s = dtau_eff * opacity  # scale factor multiplying M
    nvar = hier["nvar"]
    lmaxg = hier["lmaxg"]
    lmaxpol = hier["lmaxpol"]
    ix_pol = hier["ix_pol"]
    has_pol = hier.get("has_pol", True)

    # Start from identity-rows. Components without κ̇ coupling: y_new = rhs.
    y_new = rhs

    # --- 2x2 {vb, qg} sub-block ---
    # I - s·M_{vb-qg} =
    #   [ 1 + s·4/3·photbar     -s·photbar        ]
    #   [ -s·4/3                 1 + s            ]
    # Solve [a b; c d]·[x; y] = [r1; r2]
    a11 = 1.0 + s * (4.0 / 3.0) * r_gb
    a12 = -s * r_gb
    a21 = -s * (4.0 / 3.0)
    a22 = 1.0 + s
    det = a11 * a22 - a12 * a21
    rhs_vb, rhs_qg = rhs[IX_VB], rhs[IX_G + 1]
    vb_new = (a22 * rhs_vb - a12 * rhs_qg) / det
    qg_new = (-a21 * rhs_vb + a11 * rhs_qg) / det
    y_new = y_new.at[IX_VB].set(vb_new)
    y_new = y_new.at[IX_G + 1].set(qg_new)

    # --- {Θ_2, E_2} collision block ---
    if has_pol:
        # 2x2:  I - s·M_{Θ_2-E_2} =
        #   [ 1 + s·9/10    -s·3/5         ]   (Θ_2 row)
        #   [ -s·1/10        1 + s·2/5     ]   (E_2 row)
        b11 = 1.0 + s * (9.0 / 10.0)
        b12 = -s * (3.0 / 5.0)
        b21 = -s * (1.0 / 10.0)
        b22 = 1.0 + s * (2.0 / 5.0)
        det_b = b11 * b22 - b12 * b21
        rhs_th2, rhs_e2 = rhs[IX_G + 2], rhs[ix_pol]
        th2_new = (b22 * rhs_th2 - b12 * rhs_e2) / det_b
        e2_new = (-b21 * rhs_th2 + b11 * rhs_e2) / det_b
        y_new = y_new.at[IX_G + 2].set(th2_new)
        y_new = y_new.at[ix_pol].set(e2_new)
    else:
        # drop_polarization: polter = Θ_2/10 ⟹ M[Θ_2,Θ_2] = -9/10, no E_2 coupling.
        # 1x1:  (1 + s·9/10)·Θ_2_new = rhs[Θ_2].
        y_new = y_new.at[IX_G + 2].set(rhs[IX_G + 2] / (1.0 + s * (9.0 / 10.0)))

    # --- Diagonal -1 entries on Θ_ℓ for 3 ≤ ℓ ≤ lmaxg ---
    one_plus_s = 1.0 + s
    ell_g_full = jnp.arange(3, lmaxg + 1)
    y_new = y_new.at[IX_G + ell_g_full].set(rhs[IX_G + ell_g_full] / one_plus_s)

    # --- Diagonal -1 entries on E_ℓ for 3 ≤ ℓ ≤ lmaxpol  (state idx = ix_pol+ℓ-2) ---
    if has_pol:
        ell_pol_full = jnp.arange(3, lmaxpol + 1)
        idx_pol_full = ix_pol + ell_pol_full - 2
        y_new = y_new.at[idx_pol_full].set(rhs[idx_pol_full] / one_plus_s)

    return y_new


def _compute_F_I_sparse(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                       logrhonu_spline, hier):
    """Return F_I(y) = κ̇(τ) · M(τ) · y using the analytical sparse representation.

    Cheap alternative to `opacity * (M_dense @ y)`: only the non-zero rows
    of M contribute.
    """
    opacity = jnp.maximum(sp_opacity.evaluate(tau), 1e-30)
    M_info = _collision_M_sparse(tau, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                                 logrhonu_spline, hier)
    r_gb = M_info["photbar"]
    nvar = hier["nvar"]
    lmaxg = hier["lmaxg"]
    lmaxpol = hier["lmaxpol"]
    ix_pol = hier["ix_pol"]
    has_pol = hier.get("has_pol", True)

    vb, qg, th2 = y[IX_VB], y[IX_G + 1], y[IX_G + 2]
    pol2 = y[ix_pol] if has_pol else 0.0  # without polarization the source is th2/10
    pol_src = th2 / 10.0 + (9.0 / 15.0) * pol2

    F_I = jnp.zeros(nvar)
    F_I = F_I.at[IX_VB].set(opacity * (-r_gb * (4.0 / 3.0 * vb - qg)))
    F_I = F_I.at[IX_G + 1].set(opacity * (4.0 / 3.0 * vb - qg))
    F_I = F_I.at[IX_G + 2].set(opacity * (-(th2 - pol_src)))
    if has_pol:
        F_I = F_I.at[ix_pol].set(opacity * (-(pol2 - pol_src)))

    ell_g_full = jnp.arange(3, lmaxg + 1)
    F_I = F_I.at[IX_G + ell_g_full].set(-opacity * y[IX_G + ell_g_full])

    if has_pol:
        ell_pol_full = jnp.arange(3, lmaxpol + 1)
        idx_pol_full = ix_pol + ell_pol_full - 2
        F_I = F_I.at[idx_pol_full].set(-opacity * y[idx_pol_full])

    return F_I


# ============================================================================
# AP-IMEX-RK1 single step (Filbet-Jin §3)
# ============================================================================

def _ap_imex_rk1_step(tau, dtau, y, k, bg, thermo, pgrid, hier):
    """One first-order AP-IMEX-RK step.

    y* = y + Δτ · transport(τ, y)
    (I − Δτ · κ̇(τ+Δτ) · M) · y_{n+1} = y*

    M is the (y-independent) collision Jacobian. κ̇ is evaluated at τ+Δτ.

    Parameters
    ----------
    tau, dtau : scalar
        Current conformal time and step.
    y : (nvar,)
        State vector at τ.
    k : scalar
        Wavenumber [Mpc⁻¹].
    bg, thermo : dict
        Outputs of `compute_background`, `compute_thermodynamics`.
    pgrid : dict
        Output of `tabulate_perturbation_inputs`.
    hier : dict
        Output of `make_hierarchy_config(..., bare_rhs=True)`.

    Returns
    -------
    y_next : (nvar,)
    """
    sp_a = pgrid["sp_a"]
    sp_opacity = pgrid["sp_opacity"]
    sp_cs2 = pgrid["sp_cs2"]
    bg_vec = pgrid["bg_vec"]
    logrhonu_spline = pgrid["logrhonu_spline"]

    transport, _ = _split_rhs_bare(
        tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    y_star = y + dtau * transport

    tau_next = tau + dtau
    opacity_next = jnp.maximum(sp_opacity.evaluate(tau_next), 1e-30)
    M = _collision_jacobian(
        tau_next, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    nvar = hier["nvar"]
    A = jnp.eye(nvar) - dtau * opacity_next * M
    y_next = jnp.linalg.solve(A, y_star)
    return y_next


# ============================================================================
# AP-IMEX-ARS222 single step (Ascher-Ruuth-Spiteri 1997, IMEX-RK(2,2,2))
# Second-order, L-stable, globally stiffly accurate.
# ============================================================================

import math
_ARS222_GAMMA = (2.0 - math.sqrt(2.0)) / 2.0          # ≈ 0.2928932
_ARS222_DELTA = 1.0 - 1.0 / (2.0 * _ARS222_GAMMA)     # = -√2/2 ≈ -0.7071068


def _transport_part(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                    logrhonu_spline=None, hier=None):
    """Return only the transport component of `_split_rhs_bare`."""
    transport, _ = _split_rhs_bare(tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                                   logrhonu_spline=logrhonu_spline, hier=hier)
    return transport


def _implicit_solve(tau, dtau_eff, y_rhs, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                    logrhonu_spline, hier):
    """Solve (I − dtau_eff · κ̇(τ) · M(τ)) · y = y_rhs."""
    opacity = jnp.maximum(sp_opacity.evaluate(tau), 1e-30)
    M = _collision_jacobian(
        tau, y_rhs, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    nvar = hier["nvar"]
    A = jnp.eye(nvar) - dtau_eff * opacity * M
    return jnp.linalg.solve(A, y_rhs)


def _ap_imex_ars222_step(tau, dtau, y, k, bg, thermo, pgrid, hier):
    """One ARS(2,2,2) IMEX-RK step (pgrid-wrapper interface).

    Uses the O(NVAR) sparse implicit solve (`_implicit_solve_sparse`) and the
    analytical sparse `F_I` (`_compute_F_I_sparse`) — no dense LU.
    """
    sp_a = pgrid["sp_a"]
    sp_opacity = pgrid["sp_opacity"]
    sp_cs2 = pgrid["sp_cs2"]
    bg_vec = pgrid["bg_vec"]
    logrhonu_spline = pgrid["logrhonu_spline"]

    tau_2 = tau + _ARS222_GAMMA * dtau
    tau_3 = tau + dtau

    F_E_1 = _transport_part(
        tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    rhs_2 = y + _ARS222_GAMMA * dtau * F_E_1
    y_2 = _implicit_solve_sparse(
        tau_2, _ARS222_GAMMA * dtau, rhs_2, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier,
    )

    F_E_2 = _transport_part(
        tau_2, y_2, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    F_I_2 = _compute_F_I_sparse(
        tau_2, y_2, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier,
    )

    rhs_3 = (
        y
        + dtau * (_ARS222_DELTA * F_E_1 + (1.0 - _ARS222_DELTA) * F_E_2)
        + dtau * (1.0 - _ARS222_GAMMA) * F_I_2
    )
    y_3 = _implicit_solve_sparse(
        tau_3, _ARS222_GAMMA * dtau, rhs_3, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier,
    )
    return y_3


# ============================================================================
# Fixed-step single-k loops
# ============================================================================

def _evolve_single_k_ap(k, tau_grid, y0, bg, thermo, pgrid, hier):
    """Evolve y from tau_grid[0] to tau_grid[-1] via fixed-step AP-IMEX-RK1.

    Returns y_history of shape (len(tau_grid), nvar).
    """
    dtaus = jnp.diff(tau_grid)

    def step(y_prev, inputs):
        tau, dtau = inputs
        y_next = _ap_imex_rk1_step(tau, dtau, y_prev, k, bg, thermo, pgrid, hier)
        return y_next, y_next

    _, y_seq = jax.lax.scan(step, y0, (tau_grid[:-1], dtaus))
    return jnp.concatenate([y0[None, :], y_seq], axis=0)


def _evolve_single_k_ars222(k, tau_grid, y0, bg, thermo, pgrid, hier):
    """Evolve y from tau_grid[0] to tau_grid[-1] via fixed-step AP-IMEX-ARS222.

    Returns y_history of shape (len(tau_grid), nvar).
    """
    dtaus = jnp.diff(tau_grid)

    def step(y_prev, inputs):
        tau, dtau = inputs
        y_next = _ap_imex_ars222_step(tau, dtau, y_prev, k, bg, thermo, pgrid, hier)
        return y_next, y_next

    _, y_seq = jax.lax.scan(step, y0, (tau_grid[:-1], dtaus))
    return jnp.concatenate([y0[None, :], y_seq], axis=0)


# ============================================================================
# Low-level AP-IMEX evolution that matches the _evolve_single_k API
# ============================================================================

def _ap_imex_ars222_step_lowlevel(tau, dtau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
                                  logrhonu_spline, hier):
    """ARS222 step using low-level spline + bg_vec args (no pgrid wrapper).

    Uses sparse-M implicit solve + analytical sparse F_I. Plugs into
    `gravitax.solvers._evolve_single_k` via `solver_name='ap_imex'`.
    """
    tau_2 = tau + _ARS222_GAMMA * dtau
    tau_3 = tau + dtau

    F_E_1 = _transport_part(
        tau, y, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    rhs_2 = y + _ARS222_GAMMA * dtau * F_E_1
    y_2 = _implicit_solve_sparse(
        tau_2, _ARS222_GAMMA * dtau, rhs_2, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier,
    )

    F_E_2 = _transport_part(
        tau_2, y_2, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline=logrhonu_spline, hier=hier,
    )
    F_I_2 = _compute_F_I_sparse(
        tau_2, y_2, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier,
    )

    rhs_3 = (
        y
        + dtau * (_ARS222_DELTA * F_E_1 + (1.0 - _ARS222_DELTA) * F_E_2)
        + dtau * (1.0 - _ARS222_GAMMA) * F_I_2
    )
    y_3 = _implicit_solve_sparse(
        tau_3, _ARS222_GAMMA * dtau, rhs_3, k, bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier,
    )
    return y_3


def _loga_spaced_tau_grid(tau_start, tau_end, n_ap_steps, sp_a, oversample=8):
    """Place n_ap_steps+1 tau points UNIFORMLY IN log a (dense in the early /
    recombination era, where log a compresses the early universe; sparse late).
    This is a fixed placement that still integrates the tau-RHS, so no
    log-a RHS is needed. Built from sp_a (a(tau)).

    A real a(tau) is radiation-like (a ~ tau) then matter-like (a ~ tau^2), so
    log a is concave in tau and the returned tau steps GROW with tau. When log a
    happens to be linear in tau the result reduces to the uniform-tau grid.
    """
    tau_dense = jnp.linspace(tau_start, tau_end, oversample * n_ap_steps + 1)
    lna_dense = jnp.log(jax.vmap(sp_a.evaluate)(tau_dense))
    lna_targets = jnp.linspace(lna_dense[0], lna_dense[-1], n_ap_steps + 1)
    tau_grid = jnp.interp(lna_targets, lna_dense, tau_dense)
    return tau_grid.at[0].set(tau_start).at[-1].set(tau_end)  # pin endpoints exactly


def _evolve_to_tau_out_ars222_y(
    k, tau_start, tau_out, y0,
    bg_vec, sp_a, sp_opacity, sp_cs2,
    logrhonu_spline, hier, n_ap_steps=50000, tau_grid_internal=None,
):
    """Fixed-step ARS222 evolution + linear interpolation onto tau_out.

    Returns y_at_tau_out of shape (len(tau_out), nvar). This is the
    shared core of the two AP-IMEX wrappers: the source-functions
    wrapper (compute_cls path) and the matter-perturbations wrapper
    (compute_pk path) both call this and then post-process the
    interpolated state.

    `tau_grid_internal` (opt-in): an explicit non-uniform internal grid
    (e.g. log-a-spaced via `_loga_spaced_tau_grid`). Default None reproduces the
    uniform `linspace(tau_start, tau_end, n_ap_steps+1)` path;
    when provided, its length sets the scan trip count (n_ap_steps is ignored).

    Pipeline-level docstring lives on _evolve_to_tau_out_ars222.
    """
    tau_end = tau_out[-1]

    if tau_grid_internal is not None:
        # Optional path with a non-uniform internal grid (e.g. log-a-spaced): scan + interp.
        dtaus = jnp.diff(tau_grid_internal)

        def step(y_prev, inputs):
            tau, dtau = inputs
            y_next = _ap_imex_ars222_step_lowlevel(
                tau, dtau, y_prev, k,
                bg_vec, sp_a, sp_opacity, sp_cs2,
                logrhonu_spline, hier,
            )
            return y_next, y_next

        _, y_seq = jax.lax.scan(step, y0, (tau_grid_internal[:-1], dtaus))
        y_hist = jnp.concatenate([y0[None, :], y_seq], axis=0)

        def _interp_comp(col):
            return jnp.interp(tau_out, tau_grid_internal, col)
        return jax.vmap(_interp_comp, in_axes=1, out_axes=1)(y_hist)

    # Default path: uniform-Δτ checkpoint-save nested scan.
    # The uniform Δτ is kept (the
    # transport CFL k·Δτ<~0.30 sets the step count; a non-uniform save-at-τ_out scheme
    # would have wide late-time intervals) but only
    # `n_save` checkpoints (≪ n_ap_steps) are materialised, then interpolated onto tau_out. Only `n_save` checkpoints are stored.
    n_save = min(int(n_ap_steps), 4000)                  # checkpoints kept (caps the HBM tensor)
    n_inner = (int(n_ap_steps) + n_save - 1) // n_save   # uniform substeps per checkpoint
    n_total = n_save * n_inner                           # ≥ n_ap_steps, so the step is never coarser than requested
    span_tau = tau_end - tau_start
    h_uni = span_tau / n_total                           # uniform step

    def _outer_step(y_prev, i):
        block_start = tau_start + (i * n_inner) * h_uni

        def _inner_body(y, j):
            tau_local = block_start + j * h_uni
            y_next = _ap_imex_ars222_step_lowlevel(
                tau_local, h_uni, y, k,
                bg_vec, sp_a, sp_opacity, sp_cs2,
                logrhonu_spline, hier,
            )
            return y_next, None

        # jax.checkpoint on the inner body: each inner block (length n_inner) restarts
        # from its saved checkpoint. The step is a pure function.
        y_chk, _ = jax.lax.scan(jax.checkpoint(_inner_body), y_prev,
                                jnp.arange(n_inner))
        return y_chk, y_chk                              # save only the block-end state

    _, y_checkpts = jax.lax.scan(_outer_step, y0, jnp.arange(n_save))   # (n_save, NVAR)
    tau_checkpts = tau_start + (jnp.arange(1, n_save + 1) * n_inner) * h_uni
    y_hist = jnp.concatenate([y0[None, :], y_checkpts], axis=0)         # (n_save+1, NVAR)
    tau_hist = jnp.concatenate([jnp.array([tau_start], dtype=tau_out.dtype), tau_checkpts])

    def _interp_comp(col):
        return jnp.interp(tau_out, tau_hist, col)
    return jax.vmap(_interp_comp, in_axes=1, out_axes=1)(y_hist)


def _evolve_to_tau_out_ars222(k, tau_start, tau_out, y0,
                              bg_vec, sp_a, sp_opacity, sp_cs2,
                              sp_vis, sp_exptau,
                              tau0, logrhonu_spline, logpnu_spline,
                              hier, channel_mask=None, n_ap_steps=10000,
                              tau_grid_internal=None):
    """Evolve via fixed-step ARS222 from tau_start to tau_out[-1]; sample at tau_out.

    Pipeline-level wrapper used by `solvers._evolve_single_k(solver_name='ap_imex')`:
    1. Run _evolve_to_tau_out_ars222_y to get y at the tau_out points.
    2. Evaluate the source pieces at each tau_out with the same
       `_compute_source_functions_jax` that the other solvers use.

    Returns: (src_j0, src_j1, src_j2, src_E, weyl_vals) of shape (len(tau_out),) each.
    """
    # Avoid an import cycle: source-function extraction lives in solvers.py.
    from gravitax.solvers import _compute_source_functions_jax

    y_at_tau_out = _evolve_to_tau_out_ars222_y(
        k, tau_start, tau_out, y0,
        bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier, n_ap_steps, tau_grid_internal,
    )

    nqmax = hier["nqmax"]
    def _source_at_tau(tau_y):
        tau_i, y_i = tau_y[0], tau_y[1:]
        return _compute_source_functions_jax(
            tau_i, y_i, k, bg_vec, sp_a, sp_opacity,
            sp_vis, sp_exptau, tau0,
            logrhonu_spline=logrhonu_spline,
            logpnu_spline=logpnu_spline,
            nqmax=nqmax, ix_nu=hier["ix_nu"],
            ix_pol=hier["ix_pol"], ix_r=hier["ix_r"],
        )

    tau_y_stacked = jnp.column_stack([tau_out[:, None], y_at_tau_out])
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
    return src_j0, src_j1, src_j2, src_E, weyl_vals


def _evolve_to_tau_out_ars222_transfer(
    k, tau_start, tau_out, y0,
    bg_vec, sp_a, sp_opacity, sp_cs2,
    logrhonu_spline, hier, n_ap_steps=50000,
):
    """AP-IMEX wrapper for the matter-perturbations (compute_pk) path.

    Mirrors _evolve_to_tau_out_ars222 but returns (delta_c, delta_b, delta_nu)
    at tau_out instead of the C_ell source functions. The expensive ARS222
    scan + interpolation is shared via _evolve_to_tau_out_ars222_y.

    delta_nu is the massive-neutrino density contrast at each
    saved time (zeros when there is no massive-nu block) so compute_pk can
    build the nu-inclusive P_m.
    Returns: (delta_c, delta_b, delta_nu) of shape (len(tau_out),) each.
    """
    import jax
    from gravitax.perturbations import IX_CLXC, IX_CLXB
    from gravitax.solvers import _delta_nu_from_ys

    y_at_tau_out = _evolve_to_tau_out_ars222_y(
        k, tau_start, tau_out, y0,
        bg_vec, sp_a, sp_opacity, sp_cs2,
        logrhonu_spline, hier, n_ap_steps,
    )
    a_out = jax.vmap(sp_a.evaluate)(tau_out)
    delta_nu = _delta_nu_from_ys(y_at_tau_out, a_out, bg_vec,
                                 logrhonu_spline, hier)
    return y_at_tau_out[:, IX_CLXC], y_at_tau_out[:, IX_CLXB], delta_nu
