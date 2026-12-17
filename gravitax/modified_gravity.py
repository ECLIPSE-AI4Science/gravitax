"""Phenomenological modified gravity: mu(a, k) and Sigma(a, k).

Definitions (Newtonian gauge, 8 pi G absorbed; D = 8piG a^2 rho Delta, P = 8piG a^2 rho Pi = dgpi):

    k^2 Psi         = -(mu / 2) (D + 2 P)          (Zucca et al. 2019, arXiv:1901.05956, eq. 2.8)
    k^2 (Phi + Psi) = -Sigma (D + P)               (Zucca et al. 2019 eq. 2.10; Wang et al. 2023, arXiv:2305.05667)

the direct mu-Sigma form (no conversion to a slip gamma). The synchronous-gauge closure used by the RHS and the
line-of-sight sources is derived from the gauge relations
Phi = eta - H alpha, Psi = alpha' + H alpha and total stress-energy conservation. It is written as
GR + terms that each carry (mu - 1), (Sigma - 1) or their derivatives, so mu = Sigma = 1 adds exact zeros.

mu - 1 and Sigma - 1 are the sum of three pieces, all multiplied by a smooth early-time switch S(a):
  - smooth top-hat pixels in ln a times ln k (the free-form basis; amplitudes are the parameters),
  - the Omega_DE-scaled form mu0 Omega_DE(a)/Omega_DE(1),
  - the Bertschinger-Zukin form (mu-gamma parameterization), mapped to Sigma = mu (1 + gamma)/2.

Storage: everything rides at the end of perturbations' bg_vec (after its 11 base entries), so the static array
length switches the code path and no static argument has to be threaded through the solvers. Layout of the tail:

    [ HEADER (N_HEADER) | lna_edges (n+1) | lnk_edges (n+1) | mu_pix (n*n) | Sigma_pix (n*n) ]

with n = max(n_a, n_k): the pixel arrays are padded to an n x n square with zero amplitudes, so the tail length
N_HEADER + 2 (n + 1) + 2 n^2 fixes n.
"""

import math

import jax.numpy as jnp
import numpy as np

BG_VEC_BASE = 11          # perturbations.tabulate_perturbation_inputs's bg_vec length without modified gravity

# Header indices
H_OMEGA_DE0 = 0
H_MU0 = 1
H_SIGMA0 = 2
H_BZ_B1 = 3
H_BZ_LAM1 = 4
H_BZ_B2 = 5
H_BZ_LAM2 = 6
H_BZ_S = 7
H_SWITCH_LNA = 8
H_SWITCH_W = 9
H_WIDTH_LNA = 10
H_WIDTH_LNK = 11
N_HEADER = 12

# Defaults (switch-on around z = 30, width 0.2 in ln a)
DEFAULT_SWITCH_LNA = -math.log(31.0)
DEFAULT_SWITCH_W = 0.2
DEFAULT_WIDTH_LNA = 0.1
DEFAULT_WIDTH_LNK = 0.3

_KNOWN_KEYS = {'mu_pix', 'Sigma_pix', 'lna_edges', 'lnk_edges', 'width_lna', 'width_lnk',
               'mu0', 'Sigma0', 'bz', 'switch_lna', 'switch_width', 'force_closure'}
_BZ_KEYS = {'B1', 'lambda1_2', 'B2', 'lambda2_2', 's'}


# ----------------------------------------------------------------------------------------------------------------
# Neutral values: a concrete mu = Sigma = 1 skips the closure (the standard graph, bitwise), as the w0/wa closure does
# at w = -1. A traced value (a derivative at the GR point) or force_closure=True keeps the closure on.
# ----------------------------------------------------------------------------------------------------------------

def is_neutral(mg):
    """True when every amplitude is concrete and gives mu = Sigma = 1 (and force_closure is not set)."""
    import jax
    if mg.get('force_closure', False):
        return False
    if any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mg)):
        return False
    for key in ('mu_pix', 'Sigma_pix', 'mu0', 'Sigma0'):
        if key in mg and np.any(np.asarray(mg[key], dtype=float) != 0.0):
            return False
    bz = mg.get('bz', {})
    if float(bz.get('B1', 1.0)) != 1.0 or float(bz.get('B2', 1.0)) != 1.0:
        return False
    return True


def active(params):
    """True when params carry a modified-gravity key that needs the closure."""
    return 'modified_gravity' in params and not is_neutral(params['modified_gravity'])


# ----------------------------------------------------------------------------------------------------------------
# Building and unpacking the tail
# ----------------------------------------------------------------------------------------------------------------

def _tail_length(n):
    return N_HEADER + 2 * (n + 1) + 2 * n * n


def _n_from_tail(n_tail):
    """The square side n from the static tail length (raises if the length is not a valid layout)."""
    # 2 n^2 + 2 n + (N_HEADER + 2) = n_tail
    disc = 4.0 + 8.0 * (n_tail - N_HEADER - 2)
    n = int(round((-2.0 + math.sqrt(max(disc, 0.0))) / 4.0))
    if _tail_length(n) != n_tail:
        raise ValueError(f"bg_vec tail of length {n_tail} is not a modified-gravity layout")
    return n


def mg_present(bg_vec):
    """Static: True when bg_vec carries the modified-gravity tail."""
    return bg_vec.shape[-1] > BG_VEC_BASE


def _pad_edges(edges, n):
    """Pad an ascending edge vector to n + 1 entries (padded pixels carry zero amplitude, so any finite edge does)."""
    edges = jnp.atleast_1d(jnp.asarray(edges, dtype=jnp.float64))
    m = edges.shape[0]
    if m == n + 1:
        return edges
    extra = edges[-1] + jnp.arange(1, n + 2 - m, dtype=jnp.float64)
    return jnp.concatenate([edges, extra])


def _pad_amps(amps, n):
    amps = jnp.asarray(amps, dtype=jnp.float64)
    na, nk = amps.shape
    return jnp.pad(amps, ((0, n - na), (0, n - nk)))


def build_mg_vec(mg, bg):
    """The bg_vec tail for params['modified_gravity'] (params['modified_gravity']). Every numeric entry may be traced."""
    unknown = set(mg) - _KNOWN_KEYS
    if unknown:
        raise ValueError(f"modified_gravity: unknown keys {sorted(unknown)}; known: {sorted(_KNOWN_KEYS)}")
    bz = dict(mg.get('bz', {}))
    unknown_bz = set(bz) - _BZ_KEYS
    if unknown_bz:
        raise ValueError(f"modified_gravity['bz']: unknown keys {sorted(unknown_bz)}; known: {sorted(_BZ_KEYS)}")
    from gravitax.background import grhoa2
    if bg.get('de_dynamical', False) or bg.get('curved', False):
        raise NotImplementedError("This configuration is not available in this release.")
    omega_de0 = bg['grhov'] / grhoa2(1.0, bg)

    has_pix = ('mu_pix' in mg) or ('Sigma_pix' in mg)
    if has_pix:
        if 'lna_edges' not in mg or 'lnk_edges' not in mg:
            raise ValueError("modified_gravity: pixel amplitudes need 'lna_edges' and 'lnk_edges'")
        lna_e = jnp.atleast_1d(jnp.asarray(mg['lna_edges'], dtype=jnp.float64))
        lnk_e = jnp.atleast_1d(jnp.asarray(mg['lnk_edges'], dtype=jnp.float64))
        na, nk = lna_e.shape[0] - 1, lnk_e.shape[0] - 1
        if na < 1 or nk < 1:
            raise ValueError("modified_gravity: need at least two edges in ln a and in ln k")
        import jax
        if not any(isinstance(x, jax.core.Tracer) for x in (lna_e, lnk_e)):   # concrete edges: must ascend
            if np.any(np.diff(np.asarray(lna_e)) <= 0) or np.any(np.diff(np.asarray(lnk_e)) <= 0):
                raise ValueError("modified_gravity: 'lna_edges' and 'lnk_edges' must be strictly ascending")
        zeros = jnp.zeros((na, nk), dtype=jnp.float64)
        mu_pix = jnp.asarray(mg.get('mu_pix', zeros), dtype=jnp.float64)
        sig_pix = jnp.asarray(mg.get('Sigma_pix', zeros), dtype=jnp.float64)
        if mu_pix.shape != (na, nk) or sig_pix.shape != (na, nk):
            raise ValueError(f"modified_gravity: pixel amplitudes must have shape (n_a, n_k) = ({na}, {nk}); "
                             f"got {mu_pix.shape} and {sig_pix.shape}")
        n = max(na, nk)
        edges_a = _pad_edges(lna_e, n)
        edges_k = _pad_edges(lnk_e, n)
        amps_mu = _pad_amps(mu_pix, n).ravel()
        amps_sig = _pad_amps(sig_pix, n).ravel()
    else:
        n = 0
        edges_a = jnp.zeros(1, dtype=jnp.float64)
        edges_k = jnp.zeros(1, dtype=jnp.float64)
        amps_mu = jnp.zeros(0, dtype=jnp.float64)
        amps_sig = jnp.zeros(0, dtype=jnp.float64)

    def _field(key, default, src=mg):
        raw = src.get(key, default)
        return jnp.asarray(raw, dtype=jnp.float64)

    header = jnp.stack([
        jnp.asarray(omega_de0, dtype=jnp.float64),
        _field('mu0', 0.0), _field('Sigma0', 0.0),
        _field('B1', 1.0, bz), _field('lambda1_2', 0.0, bz), _field('B2', 1.0, bz), _field('lambda2_2', 0.0, bz), _field('s', 4.0, bz),
        _field('switch_lna', DEFAULT_SWITCH_LNA), _field('switch_width', DEFAULT_SWITCH_W),
        _field('width_lna', DEFAULT_WIDTH_LNA), _field('width_lnk', DEFAULT_WIDTH_LNK),
    ])
    tail = jnp.concatenate([header, edges_a, edges_k, amps_mu, amps_sig])
    if not (tail.shape[0] == _tail_length(n)):
        raise AssertionError
    return tail


def _unpack(bg_vec):
    tail = bg_vec[BG_VEC_BASE:]
    n = _n_from_tail(tail.shape[0])
    o = N_HEADER
    edges_a = tail[o:o + n + 1]
    o += n + 1
    edges_k = tail[o:o + n + 1]
    o += n + 1
    mu = tail[o:o + n * n].reshape((n, n))
    o += n * n
    sig = tail[o:o + n * n].reshape((n, n))
    return tail[:N_HEADER], n, edges_a, edges_k, mu, sig


# ----------------------------------------------------------------------------------------------------------------
# mu, Sigma and their ln a derivatives
# ----------------------------------------------------------------------------------------------------------------

def _sech2(u):
    """sech^2(u) without overflow."""
    e = jnp.exp(-2.0 * jnp.abs(u))
    return 4.0 * e / (1.0 + e) ** 2


def _tophats(x, edges, w):
    """Smooth top hats T_i(x) = [tanh((x - e_i)/w) - tanh((x - e_{i+1})/w)]/2 and dT_i/dx."""
    shifted = x - edges
    u = shifted / w
    t = jnp.tanh(u)
    s2 = _sech2(u)
    return 0.5 * (t[:-1] - t[1:]), 0.5 / w * (s2[:-1] - s2[1:])


def mu_sigma(a, k, omega_de, dln_omega_de_dlna, bg_vec):
    """(mu - 1, Sigma - 1, d(mu - 1)/d ln a, d(Sigma - 1)/d ln a) at scale factor a and wavenumber k [1/Mpc].

    omega_de = Omega_DE(a) and its logarithmic derivative come from the caller's background (perturbation RHS).
    Each piece is exactly zero when its amplitudes are zero.
    """
    hdr, n, edges_a, edges_k, mu_pix, sig_pix = _unpack(bg_vec)
    lna = jnp.log(jnp.maximum(a, 1e-30))

    # Omega_DE-scaled form
    f_de = omega_de / hdr[H_OMEGA_DE0]
    df_de = f_de * dln_omega_de_dlna
    dmu = hdr[H_MU0] * f_de
    dsig = hdr[H_SIGMA0] * f_de
    dmu_x = hdr[H_MU0] * df_de
    dsig_x = hdr[H_SIGMA0] * df_de

    # Bertschinger-Zukin: mu - 1 = (B1 - 1) x1/(1 + x1), gamma - 1 = (B2 - 1) x2/(1 + x2), Sigma = mu (1 + gamma)/2
    s_bz = hdr[H_BZ_S]
    ak = k * k * jnp.exp(s_bz * lna)
    x1 = hdr[H_BZ_LAM1] * ak
    x2 = hdr[H_BZ_LAM2] * ak
    dmu_bz = (hdr[H_BZ_B1] - 1.0) * x1 / (1.0 + x1)
    dgam_bz = (hdr[H_BZ_B2] - 1.0) * x2 / (1.0 + x2)
    dmu_bz_x = (hdr[H_BZ_B1] - 1.0) * s_bz * x1 / (1.0 + x1) ** 2
    dgam_bz_x = (hdr[H_BZ_B2] - 1.0) * s_bz * x2 / (1.0 + x2) ** 2
    dmu = dmu + dmu_bz
    dsig = dsig + (dmu_bz + 0.5 * dgam_bz + 0.5 * dmu_bz * dgam_bz)
    dmu_x = dmu_x + dmu_bz_x
    dsig_x = dsig_x + (dmu_bz_x * (1.0 + 0.5 * dgam_bz) + 0.5 * dgam_bz_x * (1.0 + dmu_bz))

    # Smooth top-hat pixels in ln a x ln k
    if n > 0:
        ta, dta = _tophats(lna, edges_a, hdr[H_WIDTH_LNA])
        tk, _ = _tophats(jnp.log(k), edges_k, hdr[H_WIDTH_LNK])
        mk = mu_pix @ tk
        sk = sig_pix @ tk
        dmu = dmu + ta @ mk
        dsig = dsig + ta @ sk
        dmu_x = dmu_x + dta @ mk
        dsig_x = dsig_x + dta @ sk

    # Early-time switch S(a)
    u = (lna - hdr[H_SWITCH_LNA]) / hdr[H_SWITCH_W]
    S = 0.5 * (1.0 + jnp.tanh(u))
    dS = 0.5 / hdr[H_SWITCH_W] * _sech2(u)
    return S * dmu, S * dsig, dS * dmu + S * dmu_x, dS * dsig + S * dsig_x


# ----------------------------------------------------------------------------------------------------------------
# Time-coefficient layout (used by the GPU route). For ONE mode k the pixel amplitudes enter only through
#     c_i(k) = sum_j mu_pix[i, j] T_j(ln k),   d_i(k) = sum_j Sigma_pix[i, j] T_j(ln k),
# so a per-mode solver needs those 2 n_a numbers instead of the 2 n_a n_k amplitudes.
# Tail after the 11 base entries of bg_vec:
#     [ switch_lna, switch_width, width_lna | lna_edges (n_a + 1) | c (n_a) | d (n_a) ]      length 4 + 3 n_a
# A pixel tail has length 2 n^2 + 2 n + 14, which is never 1 mod 3; a time-coefficient tail always is, so the static
# length tells the two apart (tc_layout). With c = mu_pix @ T(ln k) (time_coefficients) the numbers are the pixel layout's: the same operations on the
# same values, the extra pixel-layout terms being exact zeros.
# ----------------------------------------------------------------------------------------------------------------
TC_HEADER = 3            # switch_lna, switch_width, width_lna


def tc_tail_length(n_a):
    return TC_HEADER + 1 + 3 * n_a


def tc_layout(bg_vec):
    """Static: True when bg_vec carries a time-coefficient tail (False for no tail and for a pixel tail)."""
    n_tail = bg_vec.shape[-1] - BG_VEC_BASE
    return n_tail > 0 and (n_tail - TC_HEADER - 1) % 3 == 0 and n_tail >= tc_tail_length(1)


def build_tc_tail(c, d, lna_edges, width_lna=DEFAULT_WIDTH_LNA, switch_lna=DEFAULT_SWITCH_LNA,
                  switch_width=DEFAULT_SWITCH_W):
    """The time-coefficient tail (traceable in c and d). lna_edges ascending, (n_a + 1,); c, d (n_a,)."""
    e = jnp.atleast_1d(jnp.asarray(lna_edges, dtype=jnp.float64))
    c = jnp.atleast_1d(jnp.asarray(c, dtype=jnp.float64))
    d = jnp.atleast_1d(jnp.asarray(d, dtype=jnp.float64))
    if c.shape != (e.shape[0] - 1,) or d.shape != c.shape:
        raise ValueError(f"build_tc_tail: c, d must have shape ({e.shape[0] - 1},); got {c.shape}, {d.shape}")
    hdr = jnp.asarray([switch_lna, switch_width, width_lna], dtype=jnp.float64)
    return jnp.concatenate([hdr, e, c, d])


def time_coefficients(mu_pix, Sigma_pix, lnk_edges, width_lnk, k):
    """(c, d), each (..., n_a): the pixel amplitudes contracted with the scale top hats at wavenumber(s) k [1/Mpc],
    the operation mu_sigma's pixel branch performs (mk = mu_pix @ tk). Linear in the amplitudes."""
    lnk_e = jnp.atleast_1d(jnp.asarray(lnk_edges, dtype=jnp.float64))
    mu_pix = jnp.asarray(mu_pix, dtype=jnp.float64)
    sig_pix = jnp.asarray(Sigma_pix, dtype=jnp.float64)

    def one(kk):
        tk, _ = _tophats(jnp.log(kk), lnk_e, width_lnk)
        return mu_pix @ tk, sig_pix @ tk
    k = jnp.asarray(k, dtype=jnp.float64)
    if k.ndim == 0:
        return one(k)
    import jax
    return jax.vmap(one)(k)


def mu_sigma_tc(a, bg_vec):
    """(mu - 1, Sigma - 1, d(mu - 1)/d ln a, d(Sigma - 1)/d ln a) from a time-coefficient tail."""
    tail = bg_vec[BG_VEC_BASE:]
    n = (tail.shape[0] - TC_HEADER - 1) // 3
    o = TC_HEADER
    edges_a = tail[o:o + n + 1]
    c = tail[o + n + 1:o + 2 * n + 1]
    d = tail[o + 2 * n + 1:o + 3 * n + 1]
    lna = jnp.log(jnp.maximum(a, 1e-30))
    ta, dta = _tophats(lna, edges_a, tail[2])
    dmu = ta @ c
    dsig = ta @ d
    dmu_x = dta @ c
    dsig_x = dta @ d
    u = (lna - tail[0]) / tail[1]
    S = 0.5 * (1.0 + jnp.tanh(u))
    dS = 0.5 / tail[1] * _sech2(u)
    return S * dmu, S * dsig, dS * dmu + S * dmu_x, dS * dsig + S * dsig_x


def mu_sigma_numpy(mg, a, k, omega_de_of_a, bg):
    """Convenience: evaluate (mu, Sigma) for a params['modified_gravity'] dict on arrays (a, k) broadcast together.

    omega_de_of_a: callable a -> Omega_DE(a); its log-derivative is taken numerically.
    """
    tail = build_mg_vec(mg, bg)
    bgv = jnp.concatenate([jnp.zeros(BG_VEC_BASE), tail])
    import jax
    a, k = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(k, dtype=float))

    def one(ai, ki):
        om = omega_de_of_a(ai)
        dln = jax.grad(lambda la: jnp.log(omega_de_of_a(jnp.exp(la))))(jnp.log(ai))
        dm, ds, _, _ = mu_sigma(ai, ki, om, dln, bgv)
        return 1.0 + dm, 1.0 + ds
    mu, sig = jax.vmap(one)(jnp.asarray(a.ravel()), jnp.asarray(k.ravel()))
    return np.asarray(mu).reshape(a.shape), np.asarray(sig).reshape(a.shape)


# ----------------------------------------------------------------------------------------------------------------
# The synchronous-gauge closure
# ----------------------------------------------------------------------------------------------------------------

def closure(a, adotoa, k, bg_vec, grho_a2, gpp, grho_de_t, dgrho, dgq, dgpi):
    """Shear correction and the pieces of the eta' correction.

    grho_a2 = 8piG a^2 rho (total background), gpp = 8piG a^2 (rho + p), grho_de_t = 8piG a^2 rho_Lambda;
    dgrho, dgq, dgpi: the density, heat-flux and anisotropic-stress sums of the current state.
    Returns a dict with dsig = sigma_MG - sigma_GR (also z's shift at fixed eta') and what eta_correction needs.
    """
    if tc_layout(bg_vec):           # static: the GPU route's per-mode layout
        dmu, dsg, dmu_x, dsg_x = mu_sigma_tc(a, bg_vec)
    else:
        omega_de = grho_de_t / grho_a2
        dln_om = 3.0 * gpp / grho_a2
        dmu, dsg, dmu_x, dsg_x = mu_sigma(a, k, omega_de, dln_om, bg_vec)
    D = dgrho + 3.0 * adotoa * dgq / k
    dA = 0.5 * dmu - dsg                  # (mu/2 - Sigma) + 1/2
    B = dmu - dsg                         # mu - Sigma
    dsig = -(dA * D + B * dgpi) / (k * adotoa)
    return dict(dmu=dmu, dSigma=dsg, dSigma_p=adotoa * dsg_x,
                dA=dA, B=B, dA_p=adotoa * (0.5 * dmu_x - dsg_x), B_p=adotoa * (dmu_x - dsg_x),
                D=D, dsig=dsig)


def eta_correction(c, k, adotoa, gpp, dgq, dgpi, sigma_mg, Pdot0, cP):
    """Delta = eta'_MG - dgq/(2k).

    Pdot0, cP: the anisotropic-stress derivative d(dgpi)/dtau = Pdot0 + cP z of the evolved system.
    """
    k2 = k * k
    D = c['D']
    alpha = sigma_mg / k
    psi_gr = -(D + 2.0 * dgpi) / (2.0 * k2)
    G1 = -(adotoa * (D + 2.0 * dgpi) + k * dgq) / k2 - alpha * gpp
    num = (c['dmu'] * adotoa * psi_gr + c['dA'] * G1
           + c['B'] * (Pdot0 / k2 + cP * (alpha / k - 1.5 * dgq / (k2 * k2)))
           + (c['dA_p'] * D + c['B_p'] * dgpi) / k2)
    N = 1.0 + 1.5 * gpp / k2 - 3.0 * c['dA'] * gpp / k2 + 3.0 * c['B'] * cP / (k2 * k)
    return num / N


def gpp_background(grhog_t, grhor_t, grhoc_t, grhob_t, grho_mnu_t, gpres_mnu_t):
    """8piG a^2 (rho + p) of the background (Lambda contributes zero)."""
    return (4.0 / 3.0) * (grhog_t + grhor_t) + grhoc_t + grhob_t + grho_mnu_t + gpres_mnu_t


def check_supported(params, bg, *, solver=None, de_dynamical=False, curved=False, time_variable='tau',
                    where='compute_cls'):
    """Check that the configuration is one the modified-gravity closure covers."""
    has_key = active(params)
    has_vec = 'mg_vec' in bg
    if has_key != has_vec:
        raise ValueError(f"{where}: params['modified_gravity'] and the background disagree; build bg with "
                         f"compute_background(params) from the same params")
    if not has_key:
        return False
    if de_dynamical or curved:
        raise NotImplementedError(f"{where}: modified_gravity needs a flat Lambda background (no w0/wa, no omk)")
    if solver not in (None, 'kvaerno5', 'rodas5p', 'rodas5'):
        raise NotImplementedError(f"{where}: modified_gravity is available for solver 'kvaerno5' and 'rodas5p' only "
                                  f"(got {solver!r})")
    if time_variable != 'tau':
        raise NotImplementedError(f"{where}: modified_gravity is available on the conformal-time path only")
    return True


def leaves_traced(params):
    """True when any leaf of params['modified_gravity'] is a JAX tracer."""
    import jax
    mg = params.get('modified_gravity')
    if mg is None:
        return False
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(mg))
