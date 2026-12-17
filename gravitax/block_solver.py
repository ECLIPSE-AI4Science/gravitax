"""Block-structured LU solver for the Rosenbrock matrix W = I - h gamma J via Schur complement (passed to gradsolve's Rodas5P step through its solve_w= hook).

Exploits the block structure of the Boltzmann hierarchy Jacobian:
~11 "interface" variables (Einstein + low-ell) with dense coupling, and
~69 "internal" variables (high-ell multipoles) that form independent
tridiagonal blocks within each species.

A Schur complement approach reduces the O(NVAR^3) dense LU to:
- O(n_internal) tridiagonal Thomas solves
- O(n_iface^3) dense LU on the small Schur complement
"""

import jax
import jax.numpy as jnp


def get_block_config(hier):
    """Compute the block structure partition for Schur complement solver.

    Partitions NVAR variables into interface (metric/matter + low-ell)
    and internal (high-ell tridiagonal blocks per species).

    Returns dict with JAX permutation arrays and Python-int block sizes.
    Runs once at trace time (not JIT-traced).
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

    # Interface: metric/matter (0-3), photon l=0,1,2, E2, neutrino l=0,1,2.
    # drop_polarization (P(k)-only): the E tower is absent and ix_pol is a
    # sentinel aliasing ix_r, so the E2 interface var is skipped (has_pol=False).
    has_pol = hier.get('has_pol', True)
    iface = list(range(0, ix_g + 3))
    if has_pol:
        iface.append(ix_pol)
    iface.extend([ix_r, ix_r + 1, ix_r + 2])

    if nqmax > 0:
        for l in range(3):
            iface.extend(range(ix_nu + l * nqmax, ix_nu + (l + 1) * nqmax))

    iface = sorted(iface)
    n_iface = len(iface)

    # Internal tridiagonal blocks
    blocks = []
    if lmaxg >= 3:
        blocks.append(list(range(ix_g + 3, ix_g + lmaxg + 1)))
    if has_pol and lmaxpol >= 3:
        blocks.append(list(range(ix_pol + 1, ix_pol + lmaxpol - 1)))
    if lmaxnr >= 3:
        blocks.append(list(range(ix_r + 3, ix_r + lmaxnr + 1)))
    if nqmax > 0 and lmaxnu > 2:
        for q in range(nqmax):
            chain = [ix_nu + l * nqmax + q for l in range(3, lmaxnu + 1)]
            blocks.append(chain)

    internal = []
    block_sizes = []
    block_starts = []
    pos = 0
    for blk in blocks:
        block_starts.append(pos)
        block_sizes.append(len(blk))
        internal.extend(blk)
        pos += len(blk)

    perm = iface + internal
    if not (len(perm) == nvar and len(set(perm)) == nvar):
        raise AssertionError

    inv_perm = [0] * nvar
    for i, p in enumerate(perm):
        inv_perm[p] = i

    return {
        'perm': jnp.array(perm, dtype=jnp.int32),
        'inv_perm': jnp.array(inv_perm, dtype=jnp.int32),
        'n_iface': n_iface,
        'n_internal': nvar - n_iface,
        'n_blocks': len(blocks),
        'block_sizes': block_sizes,
        'block_starts': block_starts,
        'nvar': nvar,
    }


def get_block_config_reduced(hier):
    """Schur partition for the reduced state.

    Interface (dense-coupled): [etak, clxc, clxb, vb, Theta_0, N_0, N_1, N_2]
                               (indices 0..7, 8 vars)
    Internal  (tridiagonal): [N_3, ..., N_lmaxnr]
                               (indices 8..D-1, lmaxnr-2 vars,
                                single tridiagonal chain)

    Same partition as the full-state solver ("neutrino l=0,1,2 in iface, l>=3 in tridiag"),
    restricted to the reduced layout (no photon hierarchy, no polarisation).
    """
    if hier['nqmax'] != 0:
        raise NotImplementedError("This configuration is not available in this release.")
    lmaxnr = hier['lmaxnr']
    D = 5 + lmaxnr + 1
    iface = [0, 1, 2, 3, 4, 5, 6, 7]
    internal = list(range(8, D))
    perm = iface + internal
    inv_perm = [0] * D
    for i, p in enumerate(perm):
        inv_perm[p] = i
    if len(internal) > 0:
        n_blocks = 1
        block_sizes = [len(internal)]
        block_starts = [0]
    else:
        n_blocks = 0
        block_sizes = []
        block_starts = []
    return {
        'perm': jnp.array(perm, dtype=jnp.int32),
        'inv_perm': jnp.array(inv_perm, dtype=jnp.int32),
        'n_iface': 8,
        'n_internal': D - 8,
        'n_blocks': n_blocks,
        'block_sizes': block_sizes,
        'block_starts': block_starts,
        'nvar': D,
    }


def _thomas_factor(diag, lower, upper):
    """Thomas algorithm forward sweep for tridiagonal LU.

    Returns modified diagonal and multipliers for back-substitution.
    Uses jax.lax.scan for JIT compatibility.
    """
    def step(d_prev, inputs):
        lo, di, up = inputs
        w = lo / d_prev
        d_new = di - w * up
        return d_new, (d_new, w)

    _, (d_rest, mults) = jax.lax.scan(step, diag[0], (lower, diag[1:], upper))
    mod_diag = jnp.concatenate([diag[:1], d_rest])
    return mod_diag, mults


def _thomas_solve(mod_diag, mults, upper, rhs):
    """Solve tridiagonal system using precomputed Thomas factors."""
    # Forward elimination
    def fwd_step(y_prev, inputs):
        w, r = inputs
        y_new = r - w * y_prev
        return y_new, y_new

    _, y_rest = jax.lax.scan(fwd_step, rhs[0], (mults, rhs[1:]))
    y = jnp.concatenate([rhs[:1], y_rest])

    # Back substitution (reversed)
    def bwd_step(x_next, inputs):
        d, u, yi = inputs
        x_new = (yi - u * x_next) / d
        return x_new, x_new

    x_last = y[-1] / mod_diag[-1]
    _, x_rev = jax.lax.scan(
        bwd_step, x_last,
        (mod_diag[-2::-1], upper[::-1], y[-2::-1])
    )
    x = jnp.concatenate([x_rev[::-1], x_last[None]])
    return x


def block_factorize(W, cfg):
    """Factorize W = [A B; C D] via Schur complement with Thomas on D.

    D is block-diagonal tridiagonal (one block per species high-ell chain).
    Returns factorization data for block_solve().
    """
    ni = cfg['n_iface']
    perm = cfg['perm']

    W_perm = W[perm][:, perm]
    A = W_perm[:ni, :ni]
    B = W_perm[:ni, ni:]
    C = W_perm[ni:, :ni]
    D_full = W_perm[ni:, ni:]

    thomas_factors = []
    Z = jnp.zeros_like(C)

    for k in range(cfg['n_blocks']):
        s = cfg['block_starts'][k]
        sz = cfg['block_sizes'][k]
        blk = D_full[s:s+sz, s:s+sz]
        diag = jnp.diag(blk)

        if sz == 1:
            # Store only JAX arrays (no Python ints — those stay in cfg)
            thomas_factors.append((diag, jnp.zeros(0), jnp.zeros(0)))
            Z = Z.at[s, :].set(C[s, :] / diag[0])
        else:
            lower = jnp.diag(blk, -1)
            upper = jnp.diag(blk, 1)
            mod_diag, mults = _thomas_factor(diag, lower, upper)
            thomas_factors.append((mod_diag, mults, upper))

            C_block = C[s:s+sz, :]
            Z_block = jax.vmap(
                lambda rhs: _thomas_solve(mod_diag, mults, upper, rhs),
                in_axes=1, out_axes=1
            )(C_block)
            Z = Z.at[s:s+sz, :].set(Z_block)

    S = A - B @ Z
    S_LU, S_piv = jax.scipy.linalg.lu_factor(S)

    return {
        'thomas_factors': thomas_factors,
        'Z': Z,
        'S_LU': S_LU,
        'S_piv': S_piv,
        'B': B,
    }


def block_solve(fact, rhs, cfg=None):
    """Solve W x = rhs using precomputed block Schur factorization.

    Parameters
    ----------
    fact : dict from block_factorize
    rhs : array (nvar,)
    cfg : dict — block config from get_block_config(). Required.
        Contains static Python ints (n_iface, block_starts, block_sizes)
        that must NOT be traced under vmap.
    """
    if cfg is None:
        cfg = fact.get('cfg')
        if cfg is None:
            raise ValueError("cfg must be provided to block_solve")
    ni = cfg['n_iface']
    perm = cfg['perm']
    inv_perm = cfg['inv_perm']

    rhs_perm = rhs[perm]
    rhs_i = rhs_perm[:ni]
    rhs_n = rhs_perm[ni:]

    # z = D^{-1} rhs_n (static indexing from cfg, dynamic arrays from fact)
    z = jnp.zeros_like(rhs_n)
    for k in range(cfg['n_blocks']):
        s = cfg['block_starts'][k]
        sz = cfg['block_sizes'][k]
        mod_diag, mults, upper = fact['thomas_factors'][k]
        rhs_block = rhs_n[s:s+sz]
        if sz == 1:
            z = z.at[s].set(rhs_block[0] / mod_diag[0])
        else:
            z_block = _thomas_solve(mod_diag, mults, upper, rhs_block)
            z = z.at[s:s+sz].set(z_block)

    # x_i = S^{-1} (rhs_i - B z)
    x_i = jax.scipy.linalg.lu_solve(
        (fact['S_LU'], fact['S_piv']), rhs_i - fact['B'] @ z)

    # x_n = z - Z x_i
    x_n = z - fact['Z'] @ x_i

    x_perm = jnp.concatenate([x_i, x_n])
    return x_perm[inv_perm]
