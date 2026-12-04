"""Sparse Jacobian support for Rodas5P via graph coloring.

Exploits the structured sparsity of the Boltzmann hierarchy:
- Tridiagonal coupling for high-ell multipoles (ell >= 3)
- Dense coupling only for the ~8-11 Einstein/low-ell variables

Reduces Jacobian computation from NVAR to about 14 evaluations
via colored seed vectors.
"""

import numpy as np
import jax.numpy as jnp


def build_sparsity_pattern(hier):
    """Build the analytical Jacobian sparsity pattern for the Boltzmann hierarchy.

    Derives the nonzero structure of dF/dy from the known RHS coupling:
    - Metric/matter rows (0-3) couple to low-ell modes of all species
    - Low-ell rows (0,1,2) of each species couple to metric variables
    - High-ell rows (>=3) are tridiagonal within their species block
    - Massive neutrino psi_1 rows are purely local (no metric coupling)

    Returns boolean array S of shape (nvar, nvar) where S[i,j]=True means
    d(dy[i])/d(y[j]) can be nonzero.
    """
    nvar = hier['nvar']
    lmaxg = hier['lmaxg']
    lmaxpol = hier['lmaxpol']
    lmaxnr = hier['lmaxnr']
    lmaxnu = hier['lmaxnu']
    nqmax = hier['nqmax']
    ix_g = hier['ix_g']
    ix_pol = hier['ix_pol']
    ix_r = hier['ix_r']
    ix_nu = hier['ix_nu']

    has_mnu = nqmax > 0
    S = np.zeros((nvar, nvar), dtype=bool)

    # Column groups from _metric_and_fluid_terms (Einstein constraint equations)
    # z depends on: etak, clxc, clxb, clxg, clxr, and massive nu density (psi_0)
    # sigma depends on: z + vb, qg, qr, and massive nu flux (psi_1)
    psi0 = list(range(ix_nu, ix_nu + nqmax)) if has_mnu else []
    psi1 = list(range(ix_nu + nqmax, ix_nu + 2 * nqmax)) if has_mnu else []

    z_cols = [0, 1, 2, ix_g, ix_r] + psi0
    dgq_cols = [3, ix_g + 1, ix_r + 1] + psi1
    sigma_cols = sorted(set(z_cols + dgq_cols))

    def mark(row, cols):
        for c in cols:
            S[row, c] = True

    # --- Metric and matter variables ---
    # Row 0 (etak): d(etak)/dtau = 0.5*dgq
    mark(0, dgq_cols)
    # Row 1 (clxc): d(clxc)/dtau = -k*z
    mark(1, z_cols)
    # Row 2 (clxb): d(clxb)/dtau = -k*(z + vb)
    mark(2, z_cols + [3])
    # Row 3 (vb): blended TC/full; TC uses sigma+vb, full uses vb,clxb,qg
    mark(3, sigma_cols)

    # --- Photon temperature hierarchy ---
    # l=0: d(Theta0)/dtau = -k*(4/3*z + qg)
    mark(ix_g, z_cols + [ix_g + 1])
    # l=1: depends on vbdot (sigma_cols in TC), clxg, pig
    mark(ix_g + 1, sigma_cols + [ix_g + 2])
    # l=2: depends on sigma, qg, Theta3, polter(=pig/10+9/15*E2)
    mark(ix_g + 2, sigma_cols + [ix_g + 1, ix_g + 2, ix_g + 3, ix_pol])
    # l=3..lmaxg-1: tridiagonal
    for step in range(lmaxg - 3):
        ell = step + 3
        mark(ix_g + ell, [ix_g + ell - 1, ix_g + ell, ix_g + ell + 1])
    # l=lmaxg: truncation (depends on l-1 and self)
    mark(ix_g + lmaxg, [ix_g + lmaxg - 1, ix_g + lmaxg])

    # --- Photon polarization hierarchy ---
    # E2 (ix_pol): TC depends on sigma+vb, full depends on pig,E2,E3
    mark(ix_pol, sigma_cols + [ix_g + 2, ix_pol, ix_pol + 1])
    # E3..E_{lmaxpol-1}: tridiagonal within pol block
    for step in range(lmaxpol - 3):
        ell = step + 3
        idx = ix_pol + ell - 2
        mark(idx, [idx - 1, idx, idx + 1])
    # E_lmaxpol (last)
    if lmaxpol > 2:
        idx_last = ix_pol + lmaxpol - 2
        mark(idx_last, [idx_last - 1, idx_last])

    # --- Massless neutrino hierarchy ---
    # N0: d(clxr)/dtau = -k*(4/3*z + qr)
    mark(ix_r, z_cols + [ix_r + 1])
    # N1: d(qr)/dtau = k/3*(clxr - 2*pir)
    mark(ix_r + 1, [ix_r, ix_r + 2])
    # N2: depends on sigma, qr, N3
    mark(ix_r + 2, sigma_cols + [ix_r + 1, ix_r + 3])
    # N3..N_{lmaxnr-1}: tridiagonal
    for step in range(lmaxnr - 3):
        ell = step + 3
        mark(ix_r + ell, [ix_r + ell - 1, ix_r + ell, ix_r + ell + 1])
    # N_lmaxnr: truncation
    mark(ix_r + lmaxnr, [ix_r + lmaxnr - 1, ix_r + lmaxnr])

    # --- Massive neutrino hierarchy ---
    if has_mnu:
        # hdot = 2*k*z depends on z_cols
        # etadot = 0.5*dgq/k depends on dgq_cols
        for q in range(nqmax):
            # l=0: dpsi_0/dtau = -k*v*psi_1 + hdot/6*dlfdlq
            mark(ix_nu + q, z_cols + [ix_nu + nqmax + q])
            # l=1: dpsi_1/dtau = k*v/3*(psi_0 - 2*psi_2) — purely local!
            mark(ix_nu + nqmax + q, [ix_nu + q, ix_nu + 2 * nqmax + q])
            # l=2: depends on psi_1, psi_3, hdot, etadot
            mark(ix_nu + 2 * nqmax + q,
                 sigma_cols + [ix_nu + nqmax + q, ix_nu + 3 * nqmax + q])
            # l=3..lmaxnu-1: tridiagonal (strided by nqmax)
            for step in range(lmaxnu - 3):
                ell = step + 3
                row = ix_nu + ell * nqmax + q
                mark(row, [ix_nu + (ell - 1) * nqmax + q,
                           ix_nu + (ell + 1) * nqmax + q])
            # l=lmaxnu: truncation
            row = ix_nu + lmaxnu * nqmax + q
            mark(row, [ix_nu + (lmaxnu - 1) * nqmax + q, row])

    return S


def build_sparsity_pattern_reduced(hier):
    """Sparsity pattern for the reduced-state RHS (tca_reduced_rhs).

    State layout (massless-nu path, NQMAX=0):
        [0]  etak       [4]  Theta_0    [5]  N_0
        [1]  clxc       [5+l]  N_l for l in [1, lmaxnr]
        [2]  clxb
        [3]  vb

    Pattern derived row-by-row from the reduced tight-coupling right-hand side.
    Conservative w.r.t. coloring: marks exactly the columns each row reads.

    Returns boolean array S of shape (D, D) with D = 5 + lmaxnr + 1.
    """
    if hier['nqmax'] != 0:
        raise NotImplementedError(
            "This configuration is not available in this release.")
    lmaxnr = hier['lmaxnr']
    D = 5 + lmaxnr + 1
    S = np.zeros((D, D), dtype=bool)

    # State indices
    i_etak, i_clxc, i_clxb, i_vb, i_thg = 0, 1, 2, 3, 4
    i_nu0 = 5
    i_nu1 = i_nu0 + 1
    i_nu2 = i_nu0 + 2

    # dgrho cols (z numerator): clxb, clxc, Theta_0, N_0
    # z_cols: etak + dgrho cols = {etak, clxc, clxb, Theta_0, N_0}
    z_cols = [i_etak, i_clxc, i_clxb, i_thg, i_nu0]
    # dgq cols: vb (via grhob*vb + grhog*(4/3)*vb), N_1 (via grhor_eff*qr)
    dgq_cols = [i_vb, i_nu1]
    # sigma cols = z_cols U dgq_cols
    sigma_cols = sorted(set(z_cols + dgq_cols))

    def mark(row, cols):
        for c in cols:
            S[row, c] = True

    # Row 0 (etak): dy = 0.5 * dgq -> dgq_cols
    mark(i_etak, dgq_cols)
    # Row 1 (clxc): dy = -k * z -> z_cols
    mark(i_clxc, z_cols)
    # Row 2 (clxb): dy = -k * (z + vb) -> z_cols + {vb}
    mark(i_clxb, z_cols + [i_vb])
    # Row 3 (vb): vbdot_leading + slip_tc -> sigma_cols (covers vb, clxb, clxg).
    mark(i_vb, sigma_cols)
    # Row 4 (Theta_0): dy = -k*(4/3*z + qg_alg) -> z_cols + {vb} (qg_alg=4/3*vb)
    mark(i_thg, z_cols + [i_vb])
    # Row 5 (N_0): dy = -k*(4/3*z + qr) -> z_cols + {N_1}
    mark(i_nu0, z_cols + [i_nu1])
    # Row 6 (N_1): dy = (k/3)*(N_0 - 2*N_2) -> {N_0, N_2}
    mark(i_nu1, [i_nu0, i_nu2])
    # Row 7 (N_2): dy = (2k/5)*N_1 - (3k/5)*N_3 + (8k/15)*sigma
    #           -> sigma_cols + {N_1, N_3}; N_1 already in sigma_cols.
    mark(i_nu2, sigma_cols + [i_nu0 + 3])

    # Rows N_l for 3 <= l < lmaxnr: pure recursion (no diagonal)
    for step in range(lmaxnr - 3):
        row = i_nu0 + step + 3
        mark(row, [row - 1, row + 1])
    # Boundary row N_lmaxnr: depends on N_{lmaxnr-1} and self (truncation)
    row = i_nu0 + lmaxnr
    mark(row, [row - 1, row])

    return S


def greedy_column_coloring(S):
    """Greedy graph coloring on columns of sparsity pattern S.

    Two columns i, j conflict if any row has non-zeros in both.
    Uses a largest-degree-first heuristic.

    Returns colors array of shape (ncol,) with color assignments.
    """
    _, ncol = S.shape
    colors = np.full(ncol, -1, dtype=int)

    # Process densest columns first
    col_order = np.argsort(-S.sum(axis=0))

    for col in col_order:
        rows = np.where(S[:, col])[0]
        used = set()
        for r in rows:
            for cc in np.where(S[r, :])[0]:
                if colors[cc] >= 0:
                    used.add(colors[cc])
        c = 0
        while c in used:
            c += 1
        colors[col] = c

    return colors


def get_sparse_jacobian_config(hier):
    """Compute seed matrix, color array, and sparsity mask for sparse Jacobian.

    The seed matrix has shape (n_colors, nvar). Each row is a sum of unit
    vectors for columns sharing the same color. A single product with a seed
    row recovers all Jacobian columns of that color simultaneously.

    The sparsity mask zeros out off-pattern entries introduced by the
    color-based reconstruction (different columns sharing a color can
    create spurious cross-talk in positions where the true Jacobian is zero).

    Returns
    -------
    seed_matrix : jax array (n_colors, nvar)
    colors : jax int array (nvar,)
    mask : jax array (nvar, nvar) — binary sparsity mask
    """
    S = build_sparsity_pattern(hier)
    colors = greedy_column_coloring(S)
    n_colors = int(colors.max()) + 1
    nvar = hier['nvar']

    seed = np.zeros((n_colors, nvar), dtype=np.float64)
    for j in range(nvar):
        seed[colors[j], j] = 1.0

    return (jnp.array(seed), jnp.array(colors, dtype=jnp.int32),
            jnp.array(S, dtype=jnp.float64))


def get_sparse_jacobian_config_reduced(hier):
    """Reduced-state version of get_sparse_jacobian_config.

    Returns (seed_matrix (n_colors, D), colors (D,), mask (D, D))
    suitable for a Rosenbrock step's coloured-Jacobian hook when integrating the
    reduced state.
    """
    S = build_sparsity_pattern_reduced(hier)
    colors = greedy_column_coloring(S)
    n_colors = int(colors.max()) + 1
    D = S.shape[0]
    seed = np.zeros((n_colors, D), dtype=np.float64)
    for j in range(D):
        seed[colors[j], j] = 1.0
    return (jnp.array(seed), jnp.array(colors, dtype=jnp.int32),
            jnp.array(S, dtype=jnp.float64))
