"""Kernel specification for binned mu(a, k) and Sigma(a, k) (binned modified gravity).

The massless C_l and P(k) kernel problems of gravitax/kernel_spec.py (unchanged), with
the mu-Sigma closure of the JAX implementation (gravitax/modified_gravity.py)
switched on inside the formulas of (perturbations._boltzmann_rhs_concat_core,
solvers._compute_source_functions_jax). Nothing here re-implements physics: the per-trajectory row p is unpacked into
the bg_vec the core reads, with the modified-gravity tail in the time-coefficient layout
(modified_gravity.tc_layout).

Basis: mu - 1 = S(a) sum_ij m_ij T_i(ln a; w_a) T_j(ln k; w_k), Sigma - 1 likewise with s_ij,
T(x; lo, hi, w) = [tanh((x - lo)/w) - tanh((x - hi)/w)]/2, S(a) = [1 + tanh((ln a - ln a_on)/w_on)]/2. For one mode k
the amplitudes enter only through the 2 n_a time coefficients

    c_i(k) = sum_j m_ij T_j(ln k),    d_i(k) = sum_j s_ij T_j(ln k),

which ride in p. The edges in ln a, w_a and the switch are compile-time constants of the kernel; the k edges and w_k
live only in the pre stage's linear map (amplitudes_to_coefficients).

Per-trajectory row (P = 15 for the default grid):
    p = (k, grhog, grhornomass, grhoc, grhob, grhov, grho_mnu, c_0 .. c_{n_a-1}, d_0 .. d_{n_a-1})
c_i, d_i are ordered by ascending ln a (i = 0 is the highest-redshift bin). p[0:7] is kernel_spec's massless row.
Tables, y0, t0, tolerances, saves and the error norm are the massless problem's (MG is off at the initial time:
S(a = 1e-9) = 0 to double precision, so the GR adiabatic ICs hold and dy0/dc = dtab/dc = 0).
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from gravitax import kernel_spec as KS
from gravitax import modified_gravity as MG
from gravitax import perturbations as P
from gravitax.solvers import _compute_source_functions_jax

# ----------------------------------------------------------------------------------------------
# The default binning (4 x 4 per function)
# ----------------------------------------------------------------------------------------------
Z_EDGES = tuple(4.0 ** (i / 4.0) - 1.0 for i in range(5))      # 0, 0.414, 1, 1.828, 3: steps of ln(4)/4 in ln(1 + z)
TOP_LNA_EDGE = 0.5                                              # the z = 0 edge sits at ln a = +0.5
# [1/Mpc]. Lowest edge k_min = 0.003: GR below it, because
# mu-Sigma on super-horizon scales breaks the conservation of the curvature perturbation (Bertschinger 2006,
# astro-ph/0604485).
K_EDGES = (0.003, 0.01, 0.03, 0.1, 10.0)
K_EDGES_OLD = (1e-4, 0.01, 0.03, 0.1, 10.0)                     # alternative binning with the lowest edge at 1e-4
WIDTH_LNA = 0.1
WIDTH_LNK = 0.3
SWITCH_LNA = MG.DEFAULT_SWITCH_LNA                              # -ln 31 (z_on = 30)
SWITCH_W = MG.DEFAULT_SWITCH_W                                  # 0.2


def lna_edges_from_z(z_edges, top=TOP_LNA_EDGE):
    """Ascending ln a edges from redshift edges (z_edges ascending, first = 0); the z = 0 edge moved to ln a = top."""
    lna = [-math.log1p(float(z)) for z in z_edges]
    if float(z_edges[0]) != 0.0:
        raise ValueError("lna_edges_from_z: the first redshift edge must be 0")
    lna[0] = float(top)
    return tuple(lna[::-1])


class Grid:
    """A mu-Sigma binning. Time part (kernel constants): lna_edges, width_lna, switch_lna, switch_width. Scale part
    (pre stage only): lnk_edges, width_lnk."""

    def __init__(self, z_edges=Z_EDGES, k_edges=K_EDGES, width_lna=WIDTH_LNA, width_lnk=WIDTH_LNK,
                 switch_lna=SWITCH_LNA, switch_width=SWITCH_W, top_lna_edge=TOP_LNA_EDGE):
        self.z_edges = tuple(float(z) for z in z_edges)
        self.k_edges = tuple(float(k) for k in k_edges)
        self.lna_edges = lna_edges_from_z(self.z_edges, top_lna_edge)
        self.lnk_edges = tuple(math.log(k) for k in self.k_edges)
        self.width_lna, self.width_lnk = float(width_lna), float(width_lnk)
        self.switch_lna, self.switch_width = float(switch_lna), float(switch_width)
        self.n_a, self.n_k = len(self.lna_edges) - 1, len(self.lnk_edges) - 1
        self.np = len(KS.P_NAMES) + 2 * self.n_a
        if np.any(np.diff(self.lna_edges) <= 0) or np.any(np.diff(self.lnk_edges) <= 0):
            raise ValueError("Grid: edges must be strictly ascending")

    def key(self):
        return (self.lna_edges, self.width_lna, self.switch_lna, self.switch_width)

    def p_names(self):
        return KS.P_NAMES + tuple(f"c{i}" for i in range(self.n_a)) + tuple(f"d{i}" for i in range(self.n_a))

    def tail_const(self):
        """bg_vec[6:] up to the time coefficients: the base tail (amnu, w0, wa, cs2_fld, K) = (0, -1, 0, 1, 0), then
        the time-coefficient header (switch_lna, switch_width, width_lna) and the ln a edges. All constants."""
        return np.concatenate([np.asarray(KS._BG_TAIL, dtype=np.float64),
                               np.asarray([self.switch_lna, self.switch_width, self.width_lna], dtype=np.float64),
                               np.asarray(self.lna_edges, dtype=np.float64)])

    def lane_dict(self, mu_pix, Sigma_pix):
        """params['modified_gravity'] for the JAX implementation with this binning (pixel layout; rows ascending ln a)."""
        return dict(lna_edges=list(self.lna_edges), lnk_edges=list(self.lnk_edges), width_lna=self.width_lna,
                    width_lnk=self.width_lnk, switch_lna=self.switch_lna, switch_width=self.switch_width,
                    mu_pix=jnp.asarray(mu_pix, dtype=jnp.float64), Sigma_pix=jnp.asarray(Sigma_pix, dtype=jnp.float64))


PRESET_GRID = Grid()
NP_MG = PRESET_GRID.np                  # 15
P_NAMES_MG = PRESET_GRID.p_names()


# ----------------------------------------------------------------------------------------------
# Pre stage: the fixed linear map from the 2 n_a n_k amplitudes to the 2 n_a time coefficients per k node
# ----------------------------------------------------------------------------------------------
def k_basis(k, grid=PRESET_GRID):
    """T_j(ln k) at the nodes: (N_K, n_k). c(k_n) = mu_pix @ k_basis(k)[n]."""
    lnk_e = jnp.asarray(grid.lnk_edges, dtype=jnp.float64)
    return np.asarray(jax.vmap(lambda kk: MG._tophats(jnp.log(kk), lnk_e, grid.width_lnk)[0])(
        jnp.asarray(k, dtype=jnp.float64)))


def amplitudes_to_coefficients(mu_pix, Sigma_pix, k, grid=PRESET_GRID):
    """(N_K, 2 n_a) = [c_0..c_{n_a-1}, d_0..d_{n_a-1}] at the nodes k, from the (n_a, n_k) amplitude arrays (rows
    ascending ln a). The operation of the lane's pixel branch (modified_gravity.time_coefficients); traceable."""
    c, d = MG.time_coefficients(mu_pix, Sigma_pix, grid.lnk_edges, grid.width_lnk, jnp.asarray(k, dtype=jnp.float64))
    return jnp.concatenate([c, d], axis=-1)


def coefficient_jacobian(k, grid=PRESET_GRID):
    """The linear map as a matrix: (N_K, 2 n_a, 2 n_a n_k), d coeff / d vec(amplitudes) with
    vec = (mu_pix.ravel(), Sigma_pix.ravel()) (row-major, rows ascending ln a). Entry [n, i, i*n_k + j] = T_j(ln k_n)
    for mu, and [n, n_a + i, n_a n_k + i*n_k + j] = T_j(ln k_n) for Sigma; every other entry 0."""
    T = k_basis(k, grid)
    na, nk = grid.n_a, grid.n_k
    J = np.zeros((T.shape[0], 2 * na, 2 * na * nk))
    for i in range(na):
        J[:, i, i * nk:(i + 1) * nk] = T
        J[:, na + i, na * nk + i * nk:na * nk + (i + 1) * nk] = T
    return J


def pack_p_mg(p7, mu_pix, Sigma_pix, grid=PRESET_GRID):
    """(N_K, 7 + 2 n_a) rows from kernel_spec's massless rows p7 (N_K, 7) (p7[:, 0] = k) and the amplitudes."""
    p7 = np.asarray(p7, dtype=np.float64)
    coef = np.asarray(amplitudes_to_coefficients(mu_pix, Sigma_pix, p7[:, 0], grid))
    return np.concatenate([p7, coef], axis=1)


# ----------------------------------------------------------------------------------------------
# The kernel functions. rhs(t, y, p, tab) -> dy/dtau; sources(t, y, p, s4) -> (j0, j1, j2, E, weyl) for C_l, or
# (delta_cb, delta_c, delta_b) for P(k). tab and s4 are kernel_spec's (TAB_LEN, and (a, opacity, visibility,
# exp(-kappa)) at the save time).
# ----------------------------------------------------------------------------------------------
def _bgv_mg(p, tail_const, n_a):
    """bg_vec for the core: p[1:7], the constant tail, then the 2 n_a time coefficients (one concatenate,
    no stack, as kernel_spec._bgv_de)."""
    return jnp.concatenate([p[1:7], jnp.asarray(tail_const, dtype=p.dtype), p[7:7 + 2 * n_a]])


_FLAT_MG_CACHE = {}


def make_flat_cl_mg(lmaxnr=25, lmaxg=15, grid=PRESET_GRID):
    """(hier, nvar, np, rhs, sources, ics_batch) of the mu-Sigma C_l kernel at neutrino lmax lmaxnr and photon =
    polarisation lmax lmaxg. The defaults are (25, 15):
    NVAR 60, the layout of kernel_spec.make_flat_cl(25, 15). ics_batch is make_flat_cl's (GR ICs)."""
    key = ("cl", int(lmaxnr), int(lmaxg), grid.key())
    if key in _FLAT_MG_CACHE:
        return _FLAT_MG_CACHE[key]
    hier, nvar, _, _, ics = KS.make_flat_cl(lmaxnr, lmaxg)
    tail, n_a = grid.tail_const(), grid.n_a

    def rhs(t, y, p, tab):
        u = jnp.log(t)
        a = KS._lookup_flat(tab, 0, u)
        opac = KS._lookup_flat(tab, 1, u)
        cs2 = KS._lookup_flat(tab, 2, u)
        dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], _bgv_mg(p, tail, n_a),
                                             logrhonu_spline=KS._ZERO, nvar=nvar, hier=hier)
        return dy

    def sources(t, y, p, s4):
        ISW, mono, sig_vb, vis_o, polter, src_E, weyl = _compute_source_functions_jax(
            t, y, p[0], _bgv_mg(p, tail, n_a), KS._Val(s4[0]), KS._Val(s4[1]), KS._Val(s4[2]), KS._Val(s4[3]),
            None, logrhonu_spline=KS._ZERO, logpnu_spline=KS._LN_THIRD, nqmax=0, ix_nu=hier['ix_nu'],
            ix_pol=hier['ix_pol'], ix_r=hier['ix_r'])
        return jnp.stack([ISW + vis_o * mono + 0.625 * vis_o * polter, vis_o * sig_vb, 1.875 * vis_o * polter,
                          src_E, weyl])

    out = (hier, nvar, grid.np, rhs, sources, ics)
    _FLAT_MG_CACHE[key] = out
    return out


def make_flat_pk_mg(grid=PRESET_GRID):
    """(hier, nvar, np, rhs, sources, ics_batch) of the mu-Sigma P(k) kernel: kernel_spec.rhs_flat_pk's problem
    (photons 12, massless nu PK_LMAXNR = 50, NVAR 79) with the closure. sources = kernel_spec.sources_flat_pk
    (reads p[3], p[4] only; delta_cb is the synchronous-gauge CDM + baryon density)."""
    key = ("pk", grid.key())
    if key in _FLAT_MG_CACHE:
        return _FLAT_MG_CACHE[key]
    hier, nvar = KS.HIER_PK, KS.NVAR_PK
    tail, n_a = grid.tail_const(), grid.n_a

    def rhs(t, y, p, tab):
        u = jnp.log(t)
        a = KS._lookup_flat(tab, 0, u)
        opac = KS._lookup_flat(tab, 1, u)
        cs2 = KS._lookup_flat(tab, 2, u)
        dy, _ = P._boltzmann_rhs_concat_core(a, opac, cs2, t, y, p[0], _bgv_mg(p, tail, n_a),
                                             logrhonu_spline=KS._ZERO, nvar=nvar, hier=hier)
        return dy

    out = (hier, nvar, grid.np, rhs, KS.sources_flat_pk, KS._ics_batch_pk)
    _FLAT_MG_CACHE[key] = out
    return out


def dump_kernel_inputs_mg(path, theta_list, amplitudes, *, k_nodes=None, lmaxnr=25, lmaxg=15, grid=PRESET_GRID):
    """Flat C_l inputs for a batch, as kernel_spec.dump_kernel_inputs, with the mu-Sigma rows. amplitudes: one
    (mu_pix, Sigma_pix) pair per cosmology, each (n_a, n_k). k_nodes default: the default 149 panel nodes.
    Writes tab (B, TAB_LEN), p (B, N_K, np), y0 (B, N_K, nvar) (GR ICs), t0, t_end, rtol / atol (kernel_spec's per-k
    rule; the default tolerance setting), k, tau_out, src_tab (B, N_TAU, 4), bgv,
    mu_pix / Sigma_pix (B, n_a, n_k), coef_jac (N_K, 2 n_a, 2 n_a n_k), norm_idx, nvar, np."""
    from gravitax.assembly import _cheb_panel_nodes
    k = np.asarray(_cheb_panel_nodes()) if k_nodes is None else np.asarray(k_nodes, dtype=np.float64)
    arrays, objs = KS.build_kernel_inputs(theta_list, k_nodes=k)
    KS.check_packed_tables(arrays)
    hier, nvar, npar, _, _, ics = make_flat_cl_mg(lmaxnr, lmaxg, grid)
    B = len(theta_list)
    if len(amplitudes) != B:
        raise ValueError("dump_kernel_inputs_mg: one (mu_pix, Sigma_pix) pair per cosmology")
    y0, rows = [], []
    for c, o in enumerate(objs):
        bg, g, b = o['bg'], o['pgrid'], arrays['bgv'][c]
        if not (np.allclose(b[6:], KS._BG_TAIL)):
            raise AssertionError(b)
        y0.append(np.asarray(ics(jnp.asarray(k), jnp.asarray(arrays['t0']), bg['grhornomass'], bg['grhob'], bg['grhoc'],
                                 g['grho_rad'], b[6], b[5], b[7], b[8])))
        rows.append(pack_p_mg(KS.pack_p(arrays, c), *amplitudes[c], grid=grid))
    np.savez(path, tab=np.stack([KS.pack_tab(arrays, c) for c in range(B)]), p=np.stack(rows), y0=np.stack(y0),
             t0=arrays['t0'], t_end=np.full(B, arrays['tau_out'][-1]), rtol=arrays['rtol'], atol=arrays['atol'], k=k,
             tau_out=arrays['tau_out'], src_tab=arrays['src_tab'], bgv=arrays['bgv'],
             mu_pix=np.stack([np.asarray(a[0]) for a in amplitudes]),
             Sigma_pix=np.stack([np.asarray(a[1]) for a in amplitudes]), coef_jac=coefficient_jacobian(k, grid),
             norm_idx=np.asarray(KS.NORM_IDX), nvar=np.asarray(nvar), np=np.asarray(npar))
    return arrays


# The four kernel builds passed to gradsolve.
HIER_MG, NVAR_MG, _, rhs_flat_mg, sources_flat_mg, ics_batch_mg = make_flat_cl_mg()          # NVAR 60, P 15
HIER_PK_MG, NVAR_PK_MG, _, rhs_flat_pk_mg, sources_flat_pk_mg, ics_batch_pk_mg = make_flat_pk_mg()   # NVAR 79, P 15
if not (NVAR_MG == 60 and NVAR_PK_MG == 79 and NP_MG == 15):
    raise AssertionError
MG_SLOTS = tuple(range(len(KS.P_NAMES), NP_MG))   # p slots 7..14: the 8 MG tangent seeds (unit vectors)
