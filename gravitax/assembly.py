"""Angular power spectra from the perturbation solutions.

The module chains the stages of the scalar CMB computation: the mode-by-mode
Boltzmann solve, interpolation of the stored sources onto a denser wavenumber
grid, the line-of-sight projection with spherical Bessel functions, and the
final assembly of D_ell for TT, EE and TE.
"""

import numpy as np
import time as _time
import warnings

import jax
import jax.numpy as jnp
import diffrax
import interpax

from gravitax.grids import place_k_nodes, place_tau_nodes, build_ells_compute
from gravitax.grids_jax import place_k_nodes_jax
from gravitax.primordial import primordial_pk


from gravitax._verbose import vprint as _vprint  # noqa: E402


def _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, cl):
    """Interpolate per-knot C_l onto every integer ell.

    SPARSE ell-knot sets (~100 knots, ~40-wide gaps at high ell) use a
    C2 GLOBAL spline (cubic2). Dense knot sets keep 'cubic' (C1~=C2 at tight spacing).

    Rule: the C1 'cubic' only when the knots are both many (>= 150) and dense
    (mean spacing, output multipoles per knot len(ells_all_f) / len(ells_compute), <= 10);
    'cubic2' otherwise. Both shapes are static at trace time (a Python branch, not a traced op).

    A spectrum with a non-finite knot value (an ODE solve that stopped early returns NaN) is NaN at every output
    multipole: the spline is fed zeros in place of the non-finite values, so that the C2 spline's linear solve gets finite
    input (equinox raises on non-finite input, also under jit and the derivative transforms), and its output is multiplied
    by NaN (by 1.0 when every knot is finite, which leaves finite results unchanged), so that its derivatives are NaN too.
    """
    n_knots = ells_compute_jax.shape[0]
    dense = n_knots >= 150 and ells_all_f.shape[0] / n_knots <= 10.0
    method = 'cubic' if dense else 'cubic2'
    finite = jnp.isfinite(cl)
    out = interpax.interp1d(ells_all_f, ells_compute_jax, jnp.where(finite, cl, 0.0), method=method)
    return out * jnp.where(jnp.all(finite, axis=0), 1.0, jnp.nan)


def _cheb_k_nodes(n, k_min=1e-5, k_max=0.5):
    """n Chebyshev points of the 2nd kind in ln k (ascending, endpoints included).

    The spectral ODE k-grid for ``k_interp='cheb'``. Cosmology-INDEPENDENT
    (fixed [k_min, k_max] = the default k-range), so unlike the
    equidistributed ``place_k_nodes`` no grid-motion tangents arise under AD.
    """
    lnk = np.log(k_min) + (1.0 - np.cos(np.pi * np.arange(n) / (n - 1))) / 2.0 \
        * (np.log(k_max) - np.log(k_min))
    return np.exp(lnk)


def _barycentric_interp1d(xq, xn, f):
    """Barycentric interpolation through Chebyshev(2nd-kind)-spaced nodes ``xn``.

    Weights (-1)^j (halved at the two ends) are exact for 2nd-kind Chebyshev
    spacing in any affinely-mapped coordinate (here: ln k). Linear in ``f``,
    so AD passes through exactly; exact node hits are handled explicitly.
    ``f``: (n,) or (n, m) -> (nq,) or (nq, m).
    """
    n_nodes = xn.shape[0]
    n_int = n_nodes - 1
    w = np.power(-1.0, np.arange(n_int + 1))
    w[0] *= 0.5
    w[-1] *= 0.5
    d = xq[:, None] - xn[None, :]
    hit = jnp.abs(d) < 1e-12
    c = jnp.asarray(w)[None, :] / jnp.where(hit, 1.0, d)
    den = jnp.sum(c, axis=1)
    out = (c @ f) / (den if f.ndim == 1 else den[:, None])
    hitm = jnp.where(hit, 1.0, 0.0)
    fhit = hitm @ f
    # A query sitting on a node returns the node value; under AD a moving query (or node) still needs the
    # interpolant's slope there, p'(x_j) = sum_{i != j} (w_i / w_j) (f_i - f_j) / (x_j - x_i). The term below is
    # exactly zero in value (dq - stop_gradient(dq)), so the value is unchanged.
    dx = xn[:, None] - xn[None, :]
    offd = ~np.eye(n_int + 1, dtype=bool)
    Dm = jnp.where(offd, (w[None, :] / w[:, None]) / jnp.where(offd, dx, 1.0), 0.0)
    Dm = Dm - jnp.diag(jnp.sum(Dm, axis=1))
    slope_hit = hitm @ (Dm @ f)
    dq = jnp.sum(jnp.where(hit, d, 0.0), axis=1)
    dq = dq - jax.lax.stop_gradient(dq)
    fhit = fhit + (dq * slope_hit if f.ndim == 1 else dq[:, None] * slope_hit)
    anyhit = jnp.any(hit, axis=1)
    out = jnp.where(anyhit if f.ndim == 1 else anyhit[:, None], fhit, out)
    # Outside [xn[0], xn[-1]] the interpolant is continued linearly with the end slope (C^1 at the ends).
    slopes = Dm @ f
    lo = xq < xn[0]; hi = xq > xn[-1]
    if f.ndim == 1:
        out = jnp.where(lo, f[0] + (xq - xn[0]) * slopes[0], out)
        out = jnp.where(hi, f[-1] + (xq - xn[-1]) * slopes[-1], out)
    else:
        out = jnp.where(lo[:, None], f[0][None, :] + (xq - xn[0])[:, None] * slopes[0][None, :], out)
        out = jnp.where(hi[:, None], f[-1][None, :] + (xq - xn[-1])[:, None] * slopes[-1][None, :], out)
    return out


# Composite ("panel") Chebyshev k-nodes, opt-in k_interp='cheb_panels'.
# The late-time (reionization-era) sources oscillate in k with period ~2 pi / (tau - tau_*) ~ 1e-3 Mpc^-1;
# the panel layout resolves these oscillations. Panels place Chebyshev nodes (2nd kind, in ln k) per k interval, shared
# edge nodes counted once, and interpolate panel by panel with the same barycentric formula.
# Default spec:
#   [1e-5, 1e-4] 8, [1e-4, 7e-4] 16, [7e-4, 8e-3] 40, [8e-3, 0.5] 88 nodes -> 149 nodes (42 in [1e-3, 1e-2]);
#   the top panel keeps the global set's ln-k spacing at k > 0.03.
# Spec: (panel edges in k, nodes per panel). The total node count is sum(n) - (len(n) - 1).
CHEB_PANELS_DEFAULT = ((1e-5, 1e-4, 7e-4, 8e-3, 0.5), (8, 16, 40, 88))


def _cheb_panel_spec(spec=None):
    edges, ns = CHEB_PANELS_DEFAULT if spec is None else spec
    edges = tuple(float(e) for e in edges); ns = tuple(int(n) for n in ns)
    if len(edges) != len(ns) + 1 or any(n < 3 for n in ns) or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"cheb panel spec must be (edges, nodes per panel) with len(edges) = len(nodes) + 1, "
                         f"increasing edges and >= 3 nodes per panel; got {spec!r}")
    return edges, ns


def _cheb_panel_n(spec=None):
    _, ns = _cheb_panel_spec(spec)
    return sum(ns) - (len(ns) - 1)


def _cheb_panel_nodes(spec=None):
    """Composite Chebyshev (2nd kind) nodes in ln k, ascending, one shared node at each inner edge."""
    edges, ns = _cheb_panel_spec(spec)
    out = []
    for p, m in enumerate(ns):
        a, b = np.log(edges[p]), np.log(edges[p + 1])
        x = a + (1.0 - np.cos(np.pi * np.arange(m) / (m - 1))) / 2.0 * (b - a)
        out.append(x if p == 0 else x[1:])
    return np.exp(np.concatenate(out))


def _panel_barycentric_interp1d(xq, xn, f, spec=None):
    """Panel-by-panel barycentric interpolation through _cheb_panel_nodes(spec) (xn = their ln k).
    Each query uses the panel that contains it (an inner edge belongs to the lower panel; queries outside
    [xn[0], xn[-1]] use the end panels, as the global formula's callers never pass them). Linear in f."""
    _, ns = _cheb_panel_spec(spec)
    if xn.shape[0] != _cheb_panel_n(spec):
        raise ValueError(f"k_interp='cheb_panels': {xn.shape[0]} nodes given, the panel spec has {_cheb_panel_n(spec)}")
    starts = np.cumsum([0] + [m - 1 for m in ns])
    out = None
    final_panel = len(ns) - 1
    for p in range(len(ns)):
        i0, i1 = int(starts[p]), int(starts[p + 1])
        # Each panel is evaluated only at the queries routed to it (the selection below: the last panel whose
        # start is below the query, else panel 0); the others sit at the panel's centre.
        use = jnp.ones(xq.shape, bool) if p == 0 else (xq > xn[i0])
        if p < final_panel:
            use = use & ~(xq > xn[i1])
        sub = _barycentric_interp1d(jnp.where(use, xq, 0.5 * (xn[i0] + xn[i1])), xn[i0:i1 + 1], f[i0:i1 + 1])
        if out is None:
            out = sub
        else:
            m = xq > xn[i0]
            out = jnp.where(m if f.ndim == 1 else m[:, None], sub, out)
    return out


def _k_interp_col(k_interp, lnk_fine, lnk_ode, col):
    """The source k-interpolation of one column (or a block of columns) for every k_interp scheme."""
    if k_interp == 'cheb':
        return _barycentric_interp1d(lnk_fine, lnk_ode, col)
    if k_interp == 'cheb_panels':
        return _panel_barycentric_interp1d(lnk_fine, lnk_ode, col)
    return interpax.interp1d(lnk_fine, lnk_ode, col, method='cubic')


def _grid_inputs_at_value(bg, thermo, params):
    """bg, thermo and params as compute_cls's grid placement reads them. Under jax.jacfwd, jax.jvp or jax.grad (outside
    jit) every traced leaf is replaced by its value, so the grids compute_cls places itself are those of the cosmology's
    value and carry no tangent, as when the cosmology is concrete. Concrete inputs, and traced inputs without a value
    (under jit or vmap), are returned unchanged."""
    if not any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves((bg, thermo, params))):
        return bg, thermo, params

    def value(x):
        return np.asarray(jax.lax.stop_gradient(x)) if isinstance(x, jax.core.Tracer) else x
    try:
        return tuple(jax.tree_util.tree_map(value, d) for d in (bg, thermo, params))
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return bg, thermo, params


def _float_value(x):
    """float(x); under jax.jacfwd, jax.jvp or jax.grad the value of a traced scalar (its tangent is dropped)."""
    return float(np.asarray(jax.lax.stop_gradient(x)))


def _place_k_nodes_traceable(*, purpose, **kwargs):
    # The two default purposes go through the JAX routine, so that
    # tangents reach the interior nodes.
    if purpose in ('acoustic', 'envelope'):
        return place_k_nodes_jax(purpose=purpose, **kwargs)
    return place_k_nodes(purpose=purpose, **kwargs)
from gravitax.perturbations import tabulate_perturbation_inputs
from gravitax.solvers import _evolve_single_k, _evolve_batch_k
from gravitax.los_integration import _tabulate_jl, _uniform_lookup, _interp_uniform_table_hermite
from gravitax.parallel import pmap_over_k
from gravitax.solver_status import _raise_if_failed, _worst_status
from gravitax.presets import DEFAULT_PER_K_TOL, DEFAULT_PER_K_TOL_RODAS5P  # per-k tolerance schedules (sentinels)



def _simpson_integrate(y, x, axis=-1):
    """Composite Simpson's 1/3 rule for non-uniform grids.

    For each pair of adjacent intervals, applies Simpson's rule with
    non-uniform spacing correction. If odd number of panels, the last
    panel uses trapezoidal rule.

    Fully JAX-traceable: uses jnp operations only.
    """
    y = jnp.moveaxis(y, axis, -1)
    n = x.shape[0]
    n_pairs = (n - 1) // 2

    i_start = jnp.arange(n_pairs) * 2
    h1 = x[i_start + 1] - x[i_start]
    h2 = x[i_start + 2] - x[i_start + 1]

    w0 = (h1 + h2) / 6.0 * (2.0 - h2 / h1)
    w1 = (h1 + h2) / 6.0 * (h1 + h2)**2 / (h1 * h2)
    w2 = (h1 + h2) / 6.0 * (2.0 - h1 / h2)

    y0 = y[..., i_start]
    y1 = y[..., i_start + 1]
    y2 = y[..., i_start + 2]

    result = jnp.sum(w0 * y0 + w1 * y1 + w2 * y2, axis=-1)

    if n % 2 == 0:
        h_last = x[-1] - x[-2]
        result = result + 0.5 * h_last * (y[..., -2] + y[..., -1])

    return result


def _chunked_map(fn, xs, chunk_size):
    """vmap fn over chunks of xs, lax.map over chunks.

    Compiles fn for chunk_size elements (via vmap), then loops over
    chunks sequentially (via lax.map). This is a middle ground between
    full vmap and lax.map (sequential).
    Suited to GPU: SIMD parallelism within each chunk.

    ``xs`` may be a single array OR a PyTree of arrays sharing a common
    leading axis (e.g. ``(k_arr, rtol_arr, atol_arr)`` for the per-k tolerance
    schedule). The pad/reshape is applied per-leaf via ``jax.tree.map``
    so the tuple case maps each element in lock-step; a single array is a degenerate tree.
    """
    leaves = jax.tree_util.tree_leaves(xs)
    n = leaves[0].shape[0]
    remainder = n % chunk_size
    pad_size = (chunk_size - remainder) if remainder > 0 else 0

    def _pad_and_reshape(x):
        if pad_size > 0:
            x = jnp.concatenate(
                [x, jnp.broadcast_to(x[-1:], (pad_size,) + x.shape[1:])])
        n_chunks = x.shape[0] // chunk_size
        return x.reshape((n_chunks, chunk_size) + x.shape[1:])

    chunks = jax.tree.map(_pad_and_reshape, xs)
    results = jax.lax.map(lambda chunk: jax.vmap(fn)(chunk), chunks)
    return jax.tree.map(lambda r: r.reshape((-1,) + r.shape[2:])[:n], results)


def _resolve_per_k_tol(per_k_tol, solver):
    """The per-k tolerance schedule compute_cls applies. The signature default (DEFAULT_PER_K_TOL_RODAS5P) resolves per
    solver: its own schedule for 'rodas5p', DEFAULT_PER_K_TOL for 'kvaerno5', none for the other solvers;
    DEFAULT_PER_K_TOL with another solver than 'kvaerno5' resolves to none. Any other schedule needs 'rodas5p' or
    'kvaerno5'."""
    if per_k_tol is DEFAULT_PER_K_TOL_RODAS5P:
        return {'rodas5p': DEFAULT_PER_K_TOL_RODAS5P, 'kvaerno5': DEFAULT_PER_K_TOL}.get(solver)
    if per_k_tol is DEFAULT_PER_K_TOL and solver != 'kvaerno5':
        return None
    if per_k_tol is not None and solver not in ('kvaerno5', 'rodas5p'):
        raise ValueError("This configuration is not available in this release.")
    return per_k_tol


def _make_per_k_tols(k_arr, per_k_tol):
    """Build per-k ``(rtol_arr, atol_arr)`` from a ``per_k_tol`` scheme dict.

    Per-k tolerance: high-k modes (k>k_split) run at a looser ODE tolerance than
    low-k and still hit matched accuracy. This returns the per-k tolerance arrays
    that the tau-path kvaerno5 solve consumes (mapped alongside ``k`` through
    ``_evolve_single_k``; the per-k scalars feed both the implicit-solver root finder and
    the step-size controller).

    ``per_k_tol`` keys (all required): ``k_split``, ``rtol_lo``/``atol_lo`` (k<=k_split,
    TIGHT) and ``rtol_hi``/``atol_hi`` (k>k_split, LOOSE). Selection:
    ``k > k_split`` -> LOOSE; the boundary lands TIGHT.
    Returns two ``(N_k,)`` float64 arrays (traced, but the tolerances are
    constants).
    """
    k_split = per_k_tol['k_split']
    is_loose = k_arr > k_split
    rtol_arr = jnp.where(is_loose, per_k_tol['rtol_hi'], per_k_tol['rtol_lo']).astype(jnp.float64)
    atol_arr = jnp.where(is_loose, per_k_tol['atol_hi'], per_k_tol['atol_lo']).astype(jnp.float64)
    return rtol_arr, atol_arr


# Opt-in cosmology params hashed into the source-cache key ONLY when non-neutral, so a
# default cosmology keeps a stable key while two
# cosmologies differing only in an opt-in param never share cached sources. (key, neutral):
_OPT_IN_CACHE_PARAMS = (
    ('w0', -1.0), ('wa', 0.0), ('cs2_fld', 1.0), ('omk', 0.0),
    ('r', 0.0), ('pivot_tensor', 0.05),
    ('delta_zrei', 0.5), ('helium_redshift', 3.5),
    ('helium_delta_redshift', 0.4), ('reion_exponent', 1.5),
)


def _build_cache_cosmology(params):
    """Whitelist of cosmology params for the source-cache key.

    The base flat-LCDM keys are always present. Opt-in extension params are added ONLY
    when non-neutral, so default cosmologies give a stable cache key while two cosmologies
    differing only in an opt-in param get distinct keys.
    """
    cc = {
        'omega_b_h2': float(params['omega_b_h2']),
        'omega_c_h2': float(params['omega_c_h2']),
        'h': float(params['h']),
        'n_s': float(params['n_s']),
        'A_s': float(params['A_s']),
        'tau_reion': float(params['tau_reion']),
        'N_eff': float(params['N_eff']),
        'T_cmb': float(params['T_cmb']),
        'Y_He': float(params['Y_He']),
        'k_pivot': float(params['k_pivot']),
        'ell_max': int(params['ell_max']),
        'mnu': float(params.get('mnu', 0.0)),
        'n_run': float(params.get('n_run', 0.0)),
    }
    for key, neutral in _OPT_IN_CACHE_PARAMS:
        v = params.get(key, neutral)
        if v is not None and float(v) != float(neutral):
            cc[key] = float(v)
    nt = params.get('n_t', None)
    if nt is not None:
        cc['n_t'] = float(nt)
    # Reionization input switch — a MODEL choice that changes the thermo
    # (the z-input branch skips the root find). Add to the key only when non-default so the
    # default key is unchanged. z_reion enters only in the z-input branch.
    if not params.get('input_tau_reion', True):
        cc['input_tau_reion'] = False
        z_reion = params.get('z_reion', None)
        if z_reion is not None:
            cc['z_reion'] = float(z_reion)
    if params.get('nonlinear', False):
        cc['nonlinear'] = True
    # DE perturbation backend (kept in the key).
    dem = params.get('dark_energy_model', 'fluid')
    if dem != 'fluid':
        cc['dark_energy_model'] = str(dem)
    nh = params.get('neutrino_hierarchy', 'degenerate')
    if nh != 'degenerate':
        cc['neutrino_hierarchy'] = str(nh)
    # Recombination model choice: the alternative hydrogen-rate option, or the variant with
    # refitted constants and a helium rate correction ('recfast_he_fit'), gives a different
    # x_e(z) and therefore different sources. The fudge knob shifts x_e under any model.
    recomb = params.get('recombination', 'recfast')
    if recomb != 'recfast':
        cc['recombination'] = str(recomb)
    rfudge = params.get('recombination_fudge', 1.0)
    if float(rfudge) != 1.0:
        cc['recombination_fudge'] = float(rfudge)
    # Modified gravity: every leaf of params['modified_gravity'] enters the key (absent or neutral:
    # the default key).
    from gravitax.modified_gravity import active as _mg_active
    if _mg_active(params):
        import hashlib
        _leaves = jax.tree_util.tree_flatten_with_path(params['modified_gravity'])[0]
        _h = hashlib.sha256()
        for _path, _leaf in _leaves:
            _h.update(jax.tree_util.keystr(_path).encode())
            _h.update(np.ascontiguousarray(np.asarray(_leaf, dtype=np.float64)).tobytes())
        cc['modified_gravity'] = _h.hexdigest()
    return cc


def _apply_over_ells(fn, n_ell, mode):
    """Evaluate ``fn(il)`` for il in [0, n_ell) and stack the results along a new leading axis.

    ``fn`` returns a PyTree of arrays with the same leaf shapes for every il.
    ``mode`` chooses the dispatch: 'vmap' (all indices at once, most memory), 'map' (sequential
    ``lax.map``, constant memory) or 'scan' (a ``lax.scan`` over the indices with an empty carry,
    also constant memory). All three agree to round-off.
    """
    idx = jnp.arange(n_ell)
    if mode == 'vmap':
        return jax.vmap(fn)(idx)
    if mode == 'map':
        return jax.lax.map(fn, idx)
    if mode == 'scan':
        return jax.lax.scan(lambda carry, il: (carry, fn(il)), None, idx)[1]
    raise ValueError(f"ell_loop mode must be 'vmap'|'map'|'scan', got {mode!r}")


def _chunked_vmap(fn, n, chunk_size):
    """Evaluate ``fn(i)`` for i in [0, n): vmap inside tiles of ``chunk_size`` indices, tiles run in sequence.

    The index list is padded to a whole number of tiles by repeating the last index; the padded
    results are dropped. ``chunk_size >= n`` is a single vmap.
    """
    n_tiles = -(-n // chunk_size)
    padded = jnp.minimum(jnp.arange(n_tiles * chunk_size), n - 1).reshape(n_tiles, chunk_size)
    tiles = jax.lax.map(jax.vmap(fn), padded)
    return jax.tree.map(lambda a: a.reshape((n_tiles * chunk_size,) + a.shape[2:])[:n], tiles)


# Envelope nodes on which the Limber C_L^phiphi samples the Weyl source (see compute_cls).
_LIMBER_N_K_FINE = 4000


def _kfine_trapu(k_lo, k_hi, n):
    """(k, w): n nodes and weights in ln k of the alias-free fine-k rule (grids.kfine_trapezoid) over [k_lo, k_hi].
    The nodes depend only on the range; a traced end point is read at its value."""
    from gravitax.grids import kfine_trapezoid

    def _f(x):
        try:
            return float(x)
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError, TypeError):
            return float(jax.lax.stop_gradient(x))
    return kfine_trapezoid(_f(k_lo), _f(k_hi), 1.0, n_nodes=int(n))


def _limber_cut_panel(chi_up, integ_up, m_up, chi_cut, weyl_cut, chi_ls, P_R_cut):
    """Correction to jnp.trapezoid(integ_up, chi_up) of a Limber integrand (chi ascending, zero outside the mask m_up)
    whose lower limit is the wavenumber cut chi_cut = (L + 1/2) / k_max. The nodes move with tau0, so the plain sum would
    jump whenever a node crosses chi_cut; the panel between the first node inside and the node below it is replaced by
    the partial panel [chi_cut, first node inside], with the integrand at chi_cut (Weyl source weyl_cut, primordial power
    P_R_cut). The integral is then continuous in tau0, and equal to the plain sum when a node sits on chi_cut."""
    j = jnp.argmax(m_up)                                       # first node inside, in increasing chi
    jm = jnp.maximum(j - 1, 0)
    has_cut = jnp.any(m_up) & (j > 0) & (chi_cut > chi_up[jm]) & (chi_cut < chi_up[j])
    W_cut = (chi_ls - chi_cut) / (chi_ls * chi_cut)
    f_cut = chi_cut * P_R_cut * (weyl_cut * W_cut) ** 2
    f_j = integ_up[j]
    old_panel = 0.5 * (chi_up[j] - chi_up[jm]) * f_j           # the trapezoid's panel (integrand 0 below)
    new_panel = 0.5 * (chi_up[j] - chi_cut) * (f_cut + f_j)
    return jnp.where(has_cut, new_panel - old_panel, 0.0)


def _weyl_at_last_k(tau_cut, tau_out, w_last):
    """The Weyl source at the table's last wavenumber and the time tau_cut (a scalar inside tau_out), with w_last the
    table's last row (n_tau,): the value of interpax.interp2d(lnk[-1:], [tau_cut], lnk, tau_out, table, method='cubic').
    On its last k node the bicubic patch is the cubic Hermite in tau of that row with interpax's 'cubic' derivative
    estimate along tau (approx_df, row by row), so the two agree to round-off. Written without a matrix product, so that
    XLA does not merge it with the product of the main Limber interpolation, which shares interp2d's 16 x 16 matrix (the
    merged product needs a concatenated copy of that interpolation's operand)."""
    fy = interpax.approx_df(tau_out, w_last, method='cubic', axis=0)
    j = jnp.clip(jnp.searchsorted(tau_out, tau_cut, side='right'), 1, tau_out.shape[0] - 1)
    dy = tau_out[j] - tau_out[j - 1]
    t = (tau_cut - tau_out[j - 1]) * jnp.where(dy == 0, 0.0, 1.0 / dy)
    f0, f1 = w_last[j - 1], w_last[j]
    d0, d1 = fy[j - 1] * dy, fy[j] * dy
    c2 = -3.0 * f0 + 3.0 * f1 - 2.0 * d0 - d1
    c3 = 2.0 * f0 - 2.0 * f1 + d0 + d1
    return f0 + t * (d0 + t * (c2 + t * c3))


def _compute_cl_pp_limber_jax(
    sources_weyl,
    k_arr,
    tau_out,
    tau0,
    tau_star,
    ells,
    A_s,
    n_s,
    k_pivot,
    k_ext_max=1.4,
    fit_k_min=0.3,
    n_ext=100,
    n_run=0.0,
):
    """JAX-traceable Limber-hybrid C_L^φφ.

    Differentiable end-to-end so that the outer compute_cls path is differentiable.

    Parameters
    ----------
    sources_weyl : (n_k_ode, n_tau)  Weyl potential source on ODE k-grid.
    k_arr        : (n_k_ode,)        ODE k-grid (concrete).
    tau_out      : (n_tau,)          output tau grid (concrete).
    tau0, tau_star : scalars         (traced).
    ells         : (nell,)           ells to evaluate (concrete float).
    A_s, n_s, k_pivot : scalars      primordial-power params.

    Returns
    -------
    Cl_pp_raw_limber : (nell,) JAX array.

    Math
    ----
    Cl_pp_raw(L) = pi / (2 (L+0.5)^3) ·
                   integral chi · P_R(k_L(chi)) · [sources_weyl(k_L(chi), tau(chi)) · W(chi)]^2 dchi,
    with W(chi) = (chi_*-chi)/(chi_* chi), k_L(chi) = (L+0.5)/chi,
    tau(chi) = tau_0 - chi, chi_* = tau_0 - tau_*.
    """
    chi_ls = tau0 - tau_star
    chi_arr = tau0 - tau_out

    # --- 1. Per-tau power-law fit on log|sources_weyl|, k in [fit_k_min, k_arr[-1]].
    # Binary weights replace boolean indexing so the function is traceable.
    lnk_full_fit = jnp.log(k_arr)                            # (n_k_ode,)
    fit_w = ((k_arr >= fit_k_min) & (k_arr <= k_arr[-1])).astype(lnk_full_fit.dtype)
    lnabs_full = jnp.log(jnp.abs(sources_weyl) + 1e-300)     # (n_k_ode, n_tau)

    n_fit = jnp.sum(fit_w)
    sx = jnp.sum(lnk_full_fit * fit_w)
    sxx = jnp.sum((lnk_full_fit ** 2) * fit_w)
    sy = jnp.sum(lnabs_full * fit_w[:, None], axis=0)            # (n_tau,)
    sxy = jnp.sum(lnk_full_fit[:, None] * lnabs_full * fit_w[:, None], axis=0)
    det = n_fit * sxx - sx * sx
    slope = (n_fit * sxy - sx * sy) / det                    # (n_tau,)
    intercept = (sxx * sy - sx * sxy) / det                  # (n_tau,)

    # --- 2. Extrapolate sources_weyl to k_ext_max via geomspace.
    k_ext = jnp.geomspace(k_arr[-1], k_ext_max, n_ext + 1)[1:]   # (n_ext,)
    lnk_ext = jnp.log(k_ext)
    sign_boundary = jnp.sign(sources_weyl[-1, :])                # (n_tau,)
    sw_ext = sign_boundary[None, :] * jnp.exp(
        intercept[None, :] + slope[None, :] * lnk_ext[:, None]
    )                                                            # (n_ext, n_tau)
    k_full = jnp.concatenate([k_arr, k_ext])                     # (n_k_full,)
    sw_full = jnp.concatenate([sources_weyl, sw_ext], axis=0)    # (n_k_full, n_tau)
    lnk_full = jnp.log(k_full)

    # --- 3. Per-L Limber chi-integration via a bicubic interpolation.
    chi_valid = (chi_arr > 1.0) & (chi_arr < (chi_ls - 0.5))

    def _cl_at_one_L(L):
        L_half = L + 0.5
        k_of_chi = L_half / jnp.maximum(chi_arr, 1e-10)          # (n_tau,)
        k_mask = (k_of_chi >= k_full[0]) & (k_of_chi <= k_full[-1])
        full_mask = chi_valid & k_mask                            # (n_tau,)

        lnk_query = jnp.log(jnp.where(k_of_chi > 1e-30, k_of_chi, 1e-30))
        weyl = interpax.interp2d(
            lnk_query, tau_out, lnk_full, tau_out, sw_full,
            method='cubic', extrap=False,
        )                                                        # (n_tau,)
        # Points outside the k range are masked out.
        weyl = jnp.where(full_mask, weyl, 0.0)
        W = jnp.where(
            chi_arr > 1e-10,
            (chi_ls - chi_arr) / (chi_ls * chi_arr),
            0.0,
        )                                                        # (n_tau,)
        P_R = primordial_pk(
            A_s, n_s, k_pivot, n_run,
            jnp.where(k_of_chi > 1e-30, k_of_chi, 1.0),
        )
        integrand = chi_arr * P_R * (weyl * W) ** 2
        integrand_masked = jnp.where(full_mask, integrand, 0.0)

        # chi_arr = tau0 - tau_out is monotonically DECREASING in array order;
        # trapezoid wants increasing x. Reverse both before integrating.
        chi_up, integ_up = chi_arr[::-1], integrand_masked[::-1]
        total = jnp.trapezoid(integ_up, chi_up)

        # Lower limit at the exact wavenumber cut k_full[-1] (continuous in tau0; see _limber_cut_panel).
        tau_cut = jnp.clip(tau0 - L_half / k_full[-1], tau_out[0], tau_out[-1])
        weyl_cut = _weyl_at_last_k(tau_cut, tau_out, sw_full[-1])     # interp2d at (lnk_full[-1], tau_cut), to round-off
        total = total + _limber_cut_panel(chi_up, integ_up, full_mask[::-1], L_half / k_full[-1], weyl_cut, chi_ls,
                                          primordial_pk(A_s, n_s, k_pivot, n_run, k_full[-1]))
        return jnp.pi / (2.0 * L_half ** 3) * total

    cl_pp_raw_limber = jax.vmap(_cl_at_one_L)(ells)
    return cl_pp_raw_limber




def _los_and_assemble_from_sources(
        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl,
        k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
        tau0_jax, tau_star_jax,
        jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
        ells_compute_jax,
        x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
        A_s, n_s, k_pivot, T_cmb, ells_all_f,
        ell_loop='map',
        los_k_chunk_size=None,
        n_run=0.0,
        curved=False,
        k_interp='cubic',
        los_chi=None, los_chi_w=None, los_live=None, los_Wk=None, los_k_chunk=250,
        los_proj_dtype=None, los_proj_precision=None, los_kernel_tables=None,
        k_fine_weights=None, los_cl_wk=None, los_late_k0=None, los_late_keep=None, los_late_k1=None, los_late_pp=False,
        los_stretch=None):
    """LOS + Bessel + power spectrum assembly from pre-computed source functions.

    ``los_stretch`` (default None: off; with ``los_chi``): this cosmology's stretch s = chi_*(its own) / chi_*(reference). The
    sources were saved at tau = tau0 - s chi_j on a SHARED reference grid chi_j, and ``k_fine_jax`` is the shared fine-k grid whose physical
    wave numbers are k / s (so k chi, hence the kernels and the Bessel tables, are shared). The physical chi of the saves is s chi_j (lensing
    weight), the physical k is k / s (P(k)), the chi quadrature weights are s times the shared ones (the sources are multiplied by s); the ln k
    weights are those of the shared grid (a constant shift of ln k). ``los_Wk`` must be this cosmology's interpolation matrix to k / s.

    ``los_late_k0`` / ``los_late_keep`` / ``los_late_k1`` (default None: off; with ``los_chi``): the late taper. The T and E
    sources of the fine modes above los_late_k0 are multiplied by los_late_keep (n_chi,) (1 at the kept saves, 0 at the dropped late ones)
    through a smooth step in k up to los_late_k1 (default twice k0), after the k interpolation (``los_gemm._late_mask``); los_late_pp=True
    tapers the lensing source too.

    ``los_cl_wk`` (default None: off): with ``los_chi``, the Simpson weights in ln k of
    the fine grid (``los_gemm.k_simpson_weights(lnk_fine)``). The k integrals are then summed chunk by chunk inside the
    line of sight (``los_gemm.los_cl_chi_nodes``), equal to the Simpson integrals below to round-off, and the returned
    Delta_T and Delta_E are None (never formed).

    ``k_fine_weights`` (default None: off): explicit quadrature weights in ln k for the k integrals,
    replacing Simpson on ``lnk_fine`` (the closed universe's blended discrete nu sum, ``_closed_k_fine``).

    ``los_chi`` (default None: off) switches to the shared-chi line of sight
    (``gravitax.los_gemm.los_transfer_chi_nodes``): the sources were saved at tau = tau0 - los_chi
    (``los_live`` marks the points at or after tau_min; the others are zeroed), ``los_chi_w`` are the
    Simpson weights in chi and ``los_Wk`` the k-interpolation matrix. Under vmap over cosmologies its
    kernels are shared and the projection is a batched matrix product.
    ``los_proj_dtype`` / ``los_proj_precision`` (default None: off): opt-in float32
    projection, see ``los_gemm.los_transfer_chi_nodes``; ``los_kernel_tables`` (default None) its precomputed
    kernels (``los_gemm.los_kernel_tables``).

    Same code as the second half of ``_compute_cls_inner``.

    Consumes the five source functions ``sources_{j0,j1,j2,E,weyl}`` on the
    ODE k-grid (shape ``(N_k_ode, N_tau)``) and returns the full
    ``(Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl)`` tuple
    returned by ``_compute_cls_inner``. ``sources_weyl`` is
    passed through unchanged so downstream callers that want the raw Weyl
    sources do not have to re-thread them.

    The joint ``compute_cls_and_pk`` entry point calls this directly,
    sourcing the five fields from ``_evolve_single_k_joint`` instead of the
    solo ``_evolve_single_k`` invoked inside ``_compute_cls_inner``.
    """
    lnk_ode = jnp.log(k_arr_jax)

    if los_chi is not None:
        # --- Shared-chi line of sight (opt-in) ---
        from gravitax.los_gemm import los_transfer_chi_nodes
        chi_ls = tau0_jax - tau_star_jax
        chi_p = los_chi if los_stretch is None else los_chi * los_stretch          # the saves' physical distances
        lens_w = jnp.where(chi_p > 1e-10, (chi_ls - chi_p) / (chi_ls * chi_p), 0.0)
        # The lensing weight is cut at chi_star: W = 0 behind last scattering (chi >= chi_ls); W is zero at chi_ls, so the
        # cut is continuous.
        lens_w = jnp.where(chi_p < chi_ls, lens_w, 0.0)
        _zero = jnp.zeros((), sources_j0.dtype)
        _live = los_live[None, :]
        s_nodes = jnp.stack([jnp.where(_live, _s, _zero) for _s in (sources_j0, sources_j1, sources_j2, sources_E)]
                            + [jnp.where(_live, sources_weyl * lens_w[None, :], _zero)])
        if los_stretch is not None:
            s_nodes = s_nodes * los_stretch                                         # chi weights: s times the shared grid's
        _k_pk = k_fine_jax if los_stretch is None else k_fine_jax / los_stretch    # physical wave numbers of the fine grid
        def _bessel_eval_chi(x, il):
            return (_interp_uniform_table_hermite(x, x0_tab, inv_dx_tab, n_x_tab,
                                                  jl_tab_jax[il], djl_tab_jax[il], bessel_dx),
                    _interp_uniform_table_hermite(x, x0_tab, inv_dx_tab, n_x_tab,
                                                  jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx))
        if los_cl_wk is not None:
            from gravitax.los_gemm import los_cl_chi_nodes
            if k_fine_weights is not None:
                raise ValueError("This configuration is not available in this release.")
            _wkPk = los_cl_wk * primordial_pk(A_s, n_s, k_pivot, n_run, _k_pk)
            _cl_raw = los_cl_chi_nodes(
                s_nodes, los_Wk, k_fine_jax, los_chi, los_chi_w, ells_compute_jax, _bessel_eval_chi, _wkPk, los_k_chunk,
                proj_dtype=los_proj_dtype, proj_precision=los_proj_precision, kernel_tables=los_kernel_tables,
                late_k0=los_late_k0, late_keep=los_late_keep, late_k1=los_late_k1, late_pp=los_late_pp)
            Delta_T = Delta_E = None
        else:
            Delta_T, Delta_E, Delta_phi = los_transfer_chi_nodes(
                s_nodes, los_Wk, k_fine_jax, los_chi, los_chi_w, ells_compute_jax, _bessel_eval_chi, los_k_chunk,
                proj_dtype=los_proj_dtype, proj_precision=los_proj_precision, kernel_tables=los_kernel_tables,
                late_k0=los_late_k0, late_keep=los_late_keep, late_k1=los_late_k1, late_pp=los_late_pp)
    else:
        # Resample every source onto the fine k grid
        def _interp_sources(sources):
            sources_t = jnp.swapaxes(sources, 0, 1)
            def interp_col(col):
                return _k_interp_col(k_interp, lnk_fine, lnk_ode, col)
            # chunked map over n_tau on swapped layout
            out_t = _chunked_map(interp_col, sources_t, 200)
            return jnp.swapaxes(out_t, 0, 1)

        kf_s0 = _interp_sources(sources_j0)
        kf_s1 = _interp_sources(sources_j1)
        kf_s2 = _interp_sources(sources_j2)
        kf_sE = _interp_sources(sources_E)
        kf_sW = _interp_sources(sources_weyl)

        # Line-of-sight quadrature
        kchi_2d = k_fine_jax[:, None] * (tau0_jax - tau_out_jax[None, :])

        # Lensing kernel W(chi) = (chi_ls - chi) / (chi_ls * chi), chi = tau0 - tau, where chi_ls
        # is the comoving distance to the last-scattering surface obtained from the thermal
        # history. The kernel is not clamped for chi > chi_ls.
        chi_vec = tau0_jax - tau_out_jax                       # (ntau,)
        chi_ls = tau0_jax - tau_star_jax                     # χ to last scattering
        w_lens = jnp.where(
            chi_vec > 1e-10,
            (chi_ls - chi_vec) / (chi_ls * chi_vec),
            0.0,
        )  # (ntau,)
        # Lensing source: the Weyl potential (Phi+Psi) weighted by W(chi). Any overall constant
        # squares to a positive factor that the |Delta|^2 normalisation absorbs.
        src_lens = kf_sW * w_lens[None, :]  # (nk, ntau)

        def _compute_one_ell(il):
            ell = ells_compute_jax[il]
            ell_l1 = ell * (ell + 1)

            if los_k_chunk_size is None:
                # Default 2-D path: operate on full (n_k_fine, n_tau) arrays.
                jl = _interp_uniform_table_hermite(kchi_2d, x0_tab, inv_dx_tab, n_x_tab,
                                                   jl_tab_jax[il], djl_tab_jax[il], bessel_dx)
                jl_next = _interp_uniform_table_hermite(kchi_2d, x0_tab, inv_dx_tab, n_x_tab,
                                                        jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx)
                x_recip = jnp.where(kchi_2d > 1e-30, 1.0 / kchi_2d, 0.0)
                jl_prime = jnp.where(kchi_2d > 1e-30, ell * x_recip * jl - jl_next, 0.0)
                jl_second = jnp.where(
                    kchi_2d > 1e-30,
                    -2.0 * x_recip * jl_prime + (ell_l1 * x_recip * x_recip - 1.0) * jl,
                    0.0,
                )
                term_mono = kf_s0 * jl
                term_dip = kf_s1 * jl_prime
                term_quad = kf_s2 * jl_second
                los_T = term_mono + term_dip + term_quad
                # E-mode: source_E = 15/8 * vis * polter (no 1/(kchi)^2 factor),
                # so we absorb 1/x^2 into the Bessel function
                jl_x2 = jnp.where(kchi_2d > 1e-10, jl / (kchi_2d**2), 0.0)
                los_E = kf_sE * jl_x2
                los_phi = src_lens * jl
                tr_T_row = _simpson_integrate(los_T, tau_out_jax, axis=1)
                tr_E_row = _simpson_integrate(los_E, tau_out_jax, axis=1)
                tr_phi_row = _simpson_integrate(los_phi, tau_out_jax, axis=1)
                return tr_T_row, tr_E_row, tr_phi_row

            # Chunked path: operate on one k-row at a time, tiled by _chunked_vmap.
            def _one_ik(ik):
                kchi_row = kchi_2d[ik, :]
                jl = _interp_uniform_table_hermite(kchi_row, x0_tab, inv_dx_tab, n_x_tab,
                                                   jl_tab_jax[il], djl_tab_jax[il], bessel_dx)
                jl_next = _interp_uniform_table_hermite(kchi_row, x0_tab, inv_dx_tab, n_x_tab,
                                                        jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx)
                x_recip = jnp.where(kchi_row > 1e-30, 1.0 / kchi_row, 0.0)
                jl_prime = jnp.where(kchi_row > 1e-30, ell * x_recip * jl - jl_next, 0.0)
                jl_second = jnp.where(
                    kchi_row > 1e-30,
                    -2.0 * x_recip * jl_prime + (ell_l1 * x_recip * x_recip - 1.0) * jl,
                    0.0,
                )
                row_s0 = kf_s0[ik, :]
                row_s1 = kf_s1[ik, :]
                row_s2 = kf_s2[ik, :]
                row_sE = kf_sE[ik, :]
                row_slen = src_lens[ik, :]
                term_mono = row_s0 * jl
                term_dip = row_s1 * jl_prime
                term_quad = row_s2 * jl_second
                los_T = term_mono + term_dip + term_quad
                jl_x2 = jnp.where(kchi_row > 1e-10, jl / (kchi_row**2), 0.0)
                los_E = row_sE * jl_x2
                los_phi = row_slen * jl
                tr_T_k = _simpson_integrate(los_T, tau_out_jax, axis=0)
                tr_E_k = _simpson_integrate(los_E, tau_out_jax, axis=0)
                tr_phi_k = _simpson_integrate(los_phi, tau_out_jax, axis=0)
                return tr_T_k, tr_E_k, tr_phi_k

            n_k_fine = kf_s0.shape[0]
            return _chunked_vmap(_one_ik, n_k_fine, los_k_chunk_size)

        nell = ells_compute_jax.shape[0]
        if ell_loop == 'vmap_scan':
            # Batched-ell + scan-tau line of sight.
            def _bessel_eval(x, il):
                return (_interp_uniform_table_hermite(x, x0_tab, inv_dx_tab, n_x_tab,
                                                      jl_tab_jax[il], djl_tab_jax[il], bessel_dx),
                        _interp_uniform_table_hermite(x, x0_tab, inv_dx_tab, n_x_tab,
                                                      jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx))
            Delta_T, Delta_E, Delta_phi = _los_transfer_vmap_scan(
                kf_s0, kf_s1, kf_s2, kf_sE, src_lens,
                k_fine_jax, tau_out_jax, tau0_jax, ells_compute_jax, _bessel_eval)
        else:
            Delta_T, Delta_E, Delta_phi = _apply_over_ells(_compute_one_ell, nell, ell_loop)

    # Primordial spectrum times transfer functions, then normalisation
    Pk = primordial_pk(A_s, n_s, k_pivot, n_run, k_fine_jax if (los_chi is None or los_stretch is None) else k_fine_jax / los_stretch)

    if los_chi is not None and los_cl_wk is not None:   # k integrals already summed in the line of sight (opt-in)
        Cl_TT, Cl_EE, Cl_TE, Cl_pp_raw = _cl_raw
    elif k_fine_weights is not None:
        Cl_TT = (Pk * Delta_T**2) @ k_fine_weights
        Cl_EE = (Pk * Delta_E**2) @ k_fine_weights
        Cl_TE = (Pk * Delta_T * Delta_E) @ k_fine_weights
        Cl_pp_raw = (Pk * Delta_phi**2) @ k_fine_weights
    else:
        Cl_TT = _simpson_integrate(Pk * Delta_T**2, lnk_fine, axis=1)
        Cl_EE = _simpson_integrate(Pk * Delta_E**2, lnk_fine, axis=1)
        Cl_TE = _simpson_integrate(Pk * Delta_T * Delta_E, lnk_fine, axis=1)
        Cl_pp_raw = _simpson_integrate(Pk * Delta_phi**2, lnk_fine, axis=1)

    ell_vec = ells_compute_jax
    ang_num = 4.0 * jnp.pi * ell_vec * (ell_vec + 1)
    cl_pref = ang_num / (2.0 * jnp.pi)
    pol_core = (ell_vec**2 - 1.0) * (ell_vec + 2)
    pol_pref = pol_core * ell_vec

    t0_muk2 = (T_cmb * 1e6)**2
    Cl_TT = Cl_TT * cl_pref * t0_muk2
    Cl_EE = Cl_EE * cl_pref * pol_pref * t0_muk2
    Cl_TE = Cl_TE * cl_pref * jnp.sqrt(pol_pref) * t0_muk2

    # Lensing potential: C_L^{phi phi} with the standard normalization
    # F_L = int dchi W(chi)(Phi+Psi) j_L, where W = (chi*-chi)/(chi**chi)
    # Weyl potential Psi_W = (Phi+Psi)/2, so phi_lens_L = -2*int W*Psi_W*j_L = -F_L
    # C_L^{pp} = 4*pi * Cl_pp_raw (standard angular expansion)
    # Output format: [L(L+1)]^2 * C_L^{pp}/(2*pi) = 2 * [L(L+1)]^2 * Cl_pp_raw
    ell_ell1 = ell_vec * (ell_vec + 1.0)
    Cl_pp = 2.0 * ell_ell1**2 * Cl_pp_raw

    # Interpolate to all integer ell
    Dl_TT = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_TT)
    Dl_EE = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_EE)
    Dl_TE = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_TE)
    Dl_pp = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_pp)

    return Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl


def _compute_cls_inner(k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
                       bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                       tau0_jax, tau_star_jax,
                       bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                       jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
                       ells_compute_jax,
                       x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
                       A_s, n_s, k_pivot, T_cmb, ells_all_f,
                       use_rodas5=False, logrhonu_spline=None,
                       logpnu_spline=None,
                       has_massive_nu_pert=False,
                       rtol=1e-4, atol=1e-8, max_steps=16384,
                       adjoint=None, lmax=None,
                       chunk_size=None, use_sparse=True, channel_mask=None,
                       y_init_per_k=None, tau_start_override=None,
                       ell_loop='map',
                       los_k_chunk_size=None,
                       solver_name=None, rhs_concat=False, n_ap_steps=None,
                       de_dynamical=False, de_model='fluid', curved=False,
                       time_variable='tau',
                       per_k_rtol=None, per_k_atol=None,
                       n_run=0.0, k_interp='cubic',
                       los_chi=None, los_chi_w=None, los_live=None, los_Wk=None, los_k_chunk=250,
                       k_fine_weights=None, return_status=False):
    """JIT-compiled inner pipeline: ODE evolution -> source interp -> LOS -> assembly.

    With ``return_status=True`` the status of every k-mode (int32, shape (N_k,): 0 complete, 1 max_steps reached,
    2 step size too small, 3 other failure) follows the seven outputs; the sources of a mode that did not complete are NaN.

    All inputs are JAX arrays or CubicSpline PyTrees. No Python control flow,
    no print statements, no numpy -- fully traceable by XLA.

    With ``y_init_per_k`` (shape (N_k, NVAR)) and ``tau_start_override``,
    inject a per-k state vector at ``tau_start_override`` instead of
    integrating from very early times via initial_state_adiabatic.

    """
    # --- ODE solve for every k mode, batched with vmap ---
    if per_k_rtol is not None:
        # Per-k ODE tolerance schedule. Map (k, rtol_k, atol_k) in
        # lock-step so each mode is solved at its own tolerance. The per-k scalars
        # feed _evolve_single_k's existing rtol/atol args -> the solver's
        # root finder and controller. per_k_rtol=None ->
        # the scalar branch above is taken instead.
        def _solve_one_k_tol(args):
            k, rtol_k, atol_k = args
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol_k, atol=atol_k, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse, channel_mask=channel_mask,
                rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
        _xs = (k_arr_jax, per_k_rtol, per_k_atol)
        if chunk_size is not None and chunk_size > 1:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = _chunked_map(_solve_one_k_tol, _xs, chunk_size)
        else:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.lax.map(_solve_one_k_tol, _xs)
    elif y_init_per_k is None:
        def _solve_one_k(k):
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol, atol=atol, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse, channel_mask=channel_mask,
                rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
        if chunk_size is not None and chunk_size > 1:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = _chunked_map(_solve_one_k, k_arr_jax, chunk_size)
        else:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.lax.map(_solve_one_k, k_arr_jax)
    else:
        def _solve_one_k(args):
            k, y_init = args
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol, atol=atol, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse, channel_mask=channel_mask,
                y_init_override=y_init, tau_start_override=tau_start_override,
                rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.lax.map(
            _solve_one_k, (k_arr_jax, y_init_per_k))

    out = _los_and_assemble_from_sources(
        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl,
        k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
        tau0_jax, tau_star_jax,
        jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
        ells_compute_jax,
        x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
        A_s, n_s, k_pivot, T_cmb, ells_all_f,
        ell_loop=ell_loop,
        los_k_chunk_size=los_k_chunk_size,
        n_run=n_run,
        curved=curved,
        k_interp=k_interp,
        los_chi=los_chi, los_chi_w=los_chi_w, los_live=los_live, los_Wk=los_Wk, los_k_chunk=los_k_chunk,
        k_fine_weights=k_fine_weights,
    )
    return (*out, _status) if return_status else out


# JIT-compiled version of the inner pipeline.
# (fp64 LU variant).
_compute_cls_inner_jit = jax.jit(
    _compute_cls_inner,
    static_argnames=('use_rodas5', 'has_massive_nu_pert', 'max_steps',
                     'adjoint', 'lmax', 'chunk_size', 'use_sparse',
                     'ell_loop', 'los_k_chunk_size', 'solver_name', 'rhs_concat', 'de_dynamical', 'de_model', 'curved', 'n_ap_steps',
                     'time_variable', 'k_interp', 'los_k_chunk', 'return_status'),
)
# Note: logrhonu_spline is a CubicSpline PyTree, so it is NOT
# a static argument -- it will be traced through by JAX.


def _compute_cls_inner_fp32lu(*args, **kwargs):
    """Wrapper that sets the fp32-LU dispatch flag before tracing the body.

    On first call, JAX traces this wrapper: the flag is set, then
    ``_compute_cls_inner`` is traced with ``_RODAS5_USE_FP32_LU=True``, so every
    Rodas5P built inside takes the fp32 factor / solve through gradsolve's solve_w=
    hook (``gravitax.rodas5p.solve_w_fp32``). The
    resulting HLO has the fp32 LU baked in. Subsequent calls hit the cached
    HLO directly — the Python flag-set runs only at trace time. Separate
    JIT object from ``_compute_cls_inner_jit`` so the two HLOs are cached
    independently.
    """
    from gravitax import solvers as _solvers
    _prev = _solvers._RODAS5_USE_FP32_LU
    _solvers._RODAS5_USE_FP32_LU = True
    try:
        return _compute_cls_inner(*args, **kwargs)
    finally:
        _solvers._RODAS5_USE_FP32_LU = _prev


_compute_cls_inner_jit_fp32lu = jax.jit(
    _compute_cls_inner_fp32lu,
    static_argnames=('use_rodas5', 'has_massive_nu_pert', 'max_steps',
                     'adjoint', 'lmax', 'chunk_size', 'use_sparse',
                     'ell_loop', 'los_k_chunk_size', 'solver_name', 'rhs_concat', 'de_dynamical', 'de_model', 'curved', 'n_ap_steps',
                     'time_variable', 'k_interp', 'los_k_chunk', 'return_status'),
)


def _compute_sources_ode_grid(k_arr_jax, tau_out_jax,
                               bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                               tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                               use_rodas5=False, logrhonu_spline=None,
                               logpnu_spline=None,
                               has_massive_nu_pert=False,
                               rtol=1e-4, atol=1e-8, max_steps=16384,
                               adjoint=None, lmax=None,
                               chunk_size=None, use_sparse=True,
                               rsa_threshold=160.0, ufa_threshold=240.0, channel_mask=None,
                               y_init_per_k=None, tau_start_override=None,
                               solver_name=None, rhs_concat=False, n_ap_steps=None,
                       de_dynamical=False, de_model='fluid', curved=False,
                               time_variable='tau',
                               per_k_rtol=None, per_k_atol=None, return_status=False):
    """JIT-compiled source function extraction on ODE k-grid only.

    With ``return_status=True`` the status of every k-mode (int32, shape (N_k_ode,): 0 complete, 1 max_steps reached,
    2 step size too small, 3 other failure) follows the five sources; the sources of a mode that did not complete are NaN.

    Returns 5 source arrays of shape (N_k_ode, N_tau) — no interpolation
    to fine grid. k-interpolation to fine
    grid is done in numpy by the caller.

    With ``y_init_per_k`` and ``tau_start_override`` set (e.g. by a
    snapshot emulator), each k uses the supplied initial condition at
    ``tau_start_override`` instead of running initial_state_adiabatic from very
    early times. y_init_per_k has shape (N_k_ode, NVAR).

    """
    if per_k_rtol is not None:
        # Per-k ODE tolerance schedule (mirror of the _compute_cls_inner
        # branch). Map (k, rtol_k, atol_k) in lock-step into _evolve_single_k.
        def _solve_one_k_tol(args):
            k, rtol_k, atol_k = args
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol_k, atol=atol_k, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse,
                rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                channel_mask=channel_mask, rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
        _xs = (k_arr_jax, per_k_rtol, per_k_atol)
        if chunk_size is not None and chunk_size > 1:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = _chunked_map(_solve_one_k_tol, _xs, chunk_size)
        else:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.lax.map(_solve_one_k_tol, _xs)
    elif y_init_per_k is None:
        def _solve_one_k(k):
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol, atol=atol, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse,
                rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                channel_mask=channel_mask, rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
        if chunk_size is not None and chunk_size > 1:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = _chunked_map(_solve_one_k, k_arr_jax, chunk_size)
        else:
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.lax.map(_solve_one_k, k_arr_jax)
    else:
        def _solve_one_k(args):
            k, y_init = args
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol, atol=atol, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse,
                rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                channel_mask=channel_mask, rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved,
                y_init_override=y_init, tau_start_override=tau_start_override)
        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.lax.map(
            _solve_one_k, (k_arr_jax, y_init_per_k))
    out = sources_j0, sources_j1, sources_j2, sources_E, sources_weyl
    return (*out, _status) if return_status else out


_compute_sources_ode_grid_jit = jax.jit(_compute_sources_ode_grid, static_argnames=('use_rodas5', 'has_massive_nu_pert', 'max_steps', 'adjoint', 'lmax', 'chunk_size', 'use_sparse', 'solver_name', 'rhs_concat', 'de_dynamical', 'de_model', 'curved', 'n_ap_steps', 'time_variable', 'return_status'))


def _compute_sources_batched(k_arr_jax, tau_out_jax,
                              bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                              tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                              logrhonu_spline=None, logpnu_spline=None,
                              has_massive_nu_pert=False,
                              rtol=1e-5, atol=1e-9, max_steps=4096,
                              adjoint=None, lmax=None, chunk_size=16,
                              channel_mask=None, de_dynamical=False, de_model='fluid', curved=False,
                              solver_name='rodas5p', return_status=False):
    """Compute sources with the shared-step batched Rodas5P solver (GPU-oriented).

    With ``return_status=True`` the status of every k-mode (int32, shape (N_k,); the modes of a batch share one status)
    follows the five sources; the sources of a batch that did not complete are NaN.

    Groups k-modes into batches of chunk_size and evolves each batch
    simultaneously (``solvers._evolve_batch_k``, ``Rodas5PBatched``): one adaptive
    while_loop per batch instead of chunk_size independent loops.
    """
    n = k_arr_jax.shape[0]
    remainder = n % chunk_size
    if remainder > 0:
        pad_size = chunk_size - remainder
        k_padded = jnp.concatenate([k_arr_jax, jnp.broadcast_to(k_arr_jax[-1:], (pad_size,))])
    else:
        k_padded = k_arr_jax
    n_batches = k_padded.shape[0] // chunk_size
    k_batches = k_padded.reshape((n_batches, chunk_size))

    def _solve_batch(k_batch):
        return _evolve_batch_k(
            k_batch, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
            sp_vis, sp_exptau,
            tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            logrhonu_spline=logrhonu_spline, logpnu_spline=logpnu_spline,
            has_massive_nu_pert=has_massive_nu_pert,
            rtol=rtol, atol=atol, max_steps=max_steps,
            adjoint=adjoint, lmax=lmax,
            channel_mask=channel_mask, de_dynamical=de_dynamical, de_model=de_model, curved=curved,
            solver_name=solver_name, return_status=True)

    # lax.map over batches (each batch runs ONE batched solver loop)
    results = jax.lax.map(_solve_batch, k_batches)

    # results: tuple of (n_batches, chunk_size, ntau) arrays
    # Reshape to (n_total, ntau) and trim padding
    def _flatten(arr):
        return arr.reshape((-1,) + arr.shape[2:])[:n]

    out = jax.tree.map(_flatten, results)
    return out if return_status else out[:-1]


_compute_sources_batched_jit = jax.jit(
    _compute_sources_batched,
    static_argnames=('has_massive_nu_pert', 'max_steps', 'adjoint', 'lmax', 'chunk_size', 'de_dynamical', 'de_model', 'curved', 'solver_name', 'return_status'))


def _los_transfer_vmap_scan(src_j0, src_j1, src_j2, src_E, src_lens,
                            k_fine, tau_out, tau0, ells_compute, bessel_eval):
    """Line-of-sight transfer integrals Delta_T, Delta_E, Delta_phi for all multipoles at once.

    The multipoles are batched with ``vmap``; the time integral is a ``lax.scan`` over the output times
    that adds one weighted slice per step, so no (n_ell, n_k, n_tau) array is ever built. The
    quadrature weights are those of ``_simpson_integrate`` along tau (read off its action on the identity
    matrix, so the result is the same sum as the sequential ``lax.map`` path) and are multiplied into
    the sources once, before the scan.
    ``bessel_eval(x, il) -> (j_l(x), j_{l+1}(x))``, each of shape (n_k,).
    Returns three arrays of shape (n_ell, n_k).
    """
    n_tau = tau_out.shape[0]
    w_tau = _simpson_integrate(jnp.eye(n_tau, dtype=k_fine.dtype), tau_out, axis=1)       # (n_tau,)
    chi = tau0 - tau_out                                                                  # (n_tau,)
    # (n_tau, 5, n_k): per output time, the five weighted sources T0, T1, T2, E, lensing
    slices = jnp.moveaxis(jnp.stack([src_j0, src_j1, src_j2, src_E, src_lens]) * w_tau, 2, 0)

    def transfer_one_ell(il):
        ell = ells_compute[il]
        ell_fac = ell * (ell + 1.0)

        def add_time(acc, step):
            src, chi_j = step
            x = k_fine * chi_j
            jl, jl_next = bessel_eval(x, il)
            positive = x > 1e-30
            inv_x = jnp.where(positive, 1.0 / x, 0.0)
            jl_d = jnp.where(positive, ell * inv_x * jl - jl_next, 0.0)
            jl_dd = jnp.where(positive, -2.0 * inv_x * jl_d + (ell_fac * inv_x * inv_x - 1.0) * jl, 0.0)
            jl_over_x2 = jnp.where(x > 1e-10, jl / (x * x), 0.0)
            return acc + jnp.stack([src[0] * jl + src[1] * jl_d + src[2] * jl_dd,
                                    src[3] * jl_over_x2,
                                    src[4] * jl]), None

        zero = jnp.zeros((3, k_fine.shape[0]), k_fine.dtype)
        total, _ = jax.lax.scan(jax.checkpoint(add_time), zero, (slices, chi))
        return total

    out = jax.vmap(transfer_one_ell)(jnp.arange(ells_compute.shape[0]))                  # (n_ell, 3, n_k)
    return out[:, 0], out[:, 1], out[:, 2]


def _los_assembly(sources_j0, sources_j1, sources_j2, sources_E, sources_weyl,
                   k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
                   jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
                   ells_compute_jax, tau0_jax, tau_star_jax,
                   x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
                   A_s, n_s, k_pivot, T_cmb, ells_all_f,
                   use_vmap_ell=False,
                   ell_loop='map',
                   los_k_chunk_size=None,
                   n_run=0.0, k_interp='cubic'):
    """LOS integration + power spectrum assembly from pre-computed sources.

    Takes source functions on the ODE k-grid and does:
    cubic interpolation → LOS integration → C_ell assembly.

    This is separated from source computation to enable bucketed evolution
    with different LMAX per k-bucket.
    """
    # use_vmap_ell=True selects ell_loop='vmap'.
    if use_vmap_ell:
        ell_loop = 'vmap'

    lnk_ode = jnp.log(k_arr_jax)

    # Resample every source onto the fine k grid
    def _interp_sources(sources):
        sources_t = jnp.swapaxes(sources, 0, 1)
        def interp_col(col):
            return _k_interp_col(k_interp, lnk_fine, lnk_ode, col)
        # chunked map over n_tau on swapped layout
        out_t = _chunked_map(interp_col, sources_t, 200)
        return jnp.swapaxes(out_t, 0, 1)

    kf_s0 = _interp_sources(sources_j0)
    kf_s1 = _interp_sources(sources_j1)
    kf_s2 = _interp_sources(sources_j2)
    kf_sE = _interp_sources(sources_E)
    kf_sW = _interp_sources(sources_weyl)

    # Line-of-sight quadrature
    kchi_2d = k_fine_jax[:, None] * (tau0_jax - tau_out_jax[None, :])

    # Lensing geometry: chi_ls is the comoving distance to last scattering and not the grid
    # maximum tau0 - tau_min (reasoning in _los_and_assemble_from_sources). The kernel is left
    # unmasked above chi_ls; the quadrature crosses tau_* smoothly.
    chi_vec = tau0_jax - tau_out_jax
    chi_ls = tau0_jax - tau_star_jax
    w_lens = jnp.where(
        chi_vec > 1e-10,
        (chi_ls - chi_vec) / (chi_ls * chi_vec),
        0.0,
    )
    src_lens = kf_sW * w_lens[None, :]

    def _compute_one_ell(il):
        ell = ells_compute_jax[il]
        ell_l1 = ell * (ell + 1)

        if los_k_chunk_size is None:
            # Default 2-D path: operate on full (n_k_fine, n_tau) arrays.
            jl = _interp_uniform_table_hermite(kchi_2d, x0_tab, inv_dx_tab, n_x_tab,
                                               jl_tab_jax[il], djl_tab_jax[il], bessel_dx)
            jl_next = _interp_uniform_table_hermite(kchi_2d, x0_tab, inv_dx_tab, n_x_tab,
                                                    jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx)
            x_recip = jnp.where(kchi_2d > 1e-30, 1.0 / kchi_2d, 0.0)
            jl_prime = jnp.where(kchi_2d > 1e-30, ell * x_recip * jl - jl_next, 0.0)
            jl_second = jnp.where(
                kchi_2d > 1e-30,
                -2.0 * x_recip * jl_prime + (ell_l1 * x_recip * x_recip - 1.0) * jl,
                0.0,
            )
            term_mono = kf_s0 * jl
            term_dip = kf_s1 * jl_prime
            term_quad = kf_s2 * jl_second
            los_T = term_mono + term_dip + term_quad
            jl_x2 = jnp.where(kchi_2d > 1e-10, jl / (kchi_2d**2), 0.0)
            los_E = kf_sE * jl_x2
            los_phi = src_lens * jl
            tr_T_row = _simpson_integrate(los_T, tau_out_jax, axis=1)
            tr_E_row = _simpson_integrate(los_E, tau_out_jax, axis=1)
            tr_phi_row = _simpson_integrate(los_phi, tau_out_jax, axis=1)
            return tr_T_row, tr_E_row, tr_phi_row

        # Chunked path: operate on one k-row at a time, tiled by _chunked_vmap.
        def _one_ik(ik):
            kchi_row = kchi_2d[ik, :]                                        # (n_tau,)
            jl = _interp_uniform_table_hermite(kchi_row, x0_tab, inv_dx_tab, n_x_tab,
                                               jl_tab_jax[il], djl_tab_jax[il], bessel_dx)
            jl_next = _interp_uniform_table_hermite(kchi_row, x0_tab, inv_dx_tab, n_x_tab,
                                                    jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx)
            x_recip = jnp.where(kchi_row > 1e-30, 1.0 / kchi_row, 0.0)
            jl_prime = jnp.where(kchi_row > 1e-30, ell * x_recip * jl - jl_next, 0.0)
            jl_second = jnp.where(
                kchi_row > 1e-30,
                -2.0 * x_recip * jl_prime + (ell_l1 * x_recip * x_recip - 1.0) * jl,
                0.0,
            )
            row_s0 = kf_s0[ik, :]
            row_s1 = kf_s1[ik, :]
            row_s2 = kf_s2[ik, :]
            row_sE = kf_sE[ik, :]
            row_slen = src_lens[ik, :]
            term_mono = row_s0 * jl
            term_dip = row_s1 * jl_prime
            term_quad = row_s2 * jl_second
            los_T = term_mono + term_dip + term_quad
            jl_x2 = jnp.where(kchi_row > 1e-10, jl / (kchi_row**2), 0.0)
            los_E = row_sE * jl_x2
            los_phi = row_slen * jl
            tr_T_k = _simpson_integrate(los_T, tau_out_jax, axis=0)
            tr_E_k = _simpson_integrate(los_E, tau_out_jax, axis=0)
            tr_phi_k = _simpson_integrate(los_phi, tau_out_jax, axis=0)
            return tr_T_k, tr_E_k, tr_phi_k

        n_k_fine = kf_s0.shape[0]
        return _chunked_vmap(_one_ik, n_k_fine, los_k_chunk_size)

    nell = ells_compute_jax.shape[0]
    if ell_loop == 'vmap_scan':
        # Batched-ell + scan-tau line of sight.
        def _bessel_eval(x, il):
            return (_interp_uniform_table_hermite(x, x0_tab, inv_dx_tab, n_x_tab,
                                                  jl_tab_jax[il], djl_tab_jax[il], bessel_dx),
                    _interp_uniform_table_hermite(x, x0_tab, inv_dx_tab, n_x_tab,
                                                  jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx))
        Delta_T, Delta_E, Delta_phi = _los_transfer_vmap_scan(
            kf_s0, kf_s1, kf_s2, kf_sE, src_lens,
            k_fine_jax, tau_out_jax, tau0_jax, ells_compute_jax, _bessel_eval)
    else:
        Delta_T, Delta_E, Delta_phi = _apply_over_ells(_compute_one_ell, nell, ell_loop)

    # Primordial spectrum times transfer functions, then normalisation
    Pk = primordial_pk(A_s, n_s, k_pivot, n_run, k_fine_jax)

    Cl_TT = _simpson_integrate(Pk * Delta_T**2, lnk_fine, axis=1)
    Cl_EE = _simpson_integrate(Pk * Delta_E**2, lnk_fine, axis=1)
    Cl_TE = _simpson_integrate(Pk * Delta_T * Delta_E, lnk_fine, axis=1)
    Cl_pp_raw = _simpson_integrate(Pk * Delta_phi**2, lnk_fine, axis=1)

    ell_vec = ells_compute_jax
    ang_num = 4.0 * jnp.pi * ell_vec * (ell_vec + 1)
    cl_pref = ang_num / (2.0 * jnp.pi)
    pol_core = (ell_vec**2 - 1.0) * (ell_vec + 2)
    pol_pref = pol_core * ell_vec

    t0_muk2 = (T_cmb * 1e6)**2
    Cl_TT = Cl_TT * cl_pref * t0_muk2
    Cl_EE = Cl_EE * cl_pref * pol_pref * t0_muk2
    Cl_TE = Cl_TE * cl_pref * jnp.sqrt(pol_pref) * t0_muk2

    ell_ell1 = ell_vec * (ell_vec + 1.0)
    Cl_pp = 2.0 * ell_ell1**2 * Cl_pp_raw

    Dl_TT = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_TT)
    Dl_EE = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_EE)
    Dl_TE = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_TE)
    Dl_pp = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_pp)

    return Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E


_los_assembly_jit = jax.jit(
    _los_assembly,
    static_argnames=('use_vmap_ell', 'ell_loop', 'los_k_chunk_size', 'k_interp'),
    donate_argnums=(1, 2),
)


# The k-dependent LMAX bucketing schemes solve low-k modes at a reduced multipole
# truncation.
_LMAX_BUCKETS = {
    25: [(0.02, 8), (0.08, 15), (np.inf, 25)],
    50: [(0.02, 15), (0.08, 25), (np.inf, 50)],
}

# Per-bucket max_steps caps.
_BUCKET_MAX_STEPS = {8: 4096, 11: 4096, 15: 8192, 25: 32768, 50: 32768}


def _get_lmax_buckets(lmax):
    """Get bucketing scheme for a given target lmax."""
    if lmax in _LMAX_BUCKETS:
        return _LMAX_BUCKETS[lmax]
    # Default: single bucket at the target lmax
    return [(np.inf, lmax)]


def _compute_cls_inner_vmap(k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
                       bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                       tau0_jax, tau_star_jax,
                       bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                       jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
                       ells_compute_jax,
                       x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
                       A_s, n_s, k_pivot, T_cmb, ells_all_f,
                       use_rodas5=False, logrhonu_spline=None,
                       logpnu_spline=None,
                       has_massive_nu_pert=False,
                       rtol=1e-4, atol=1e-8, max_steps=16384,
                       adjoint=None, lmax=None, use_sparse=True, channel_mask=None,
                       solver_name=None, rhs_concat=False, n_ap_steps=None,
                       de_dynamical=False, de_model='fluid', curved=False,
                       time_variable='tau',
                       per_k_rtol=None, per_k_atol=None,
                       n_run=0.0, k_interp='cubic', k_fine_weights=None, return_status=False):
    """GPU-optimized inner pipeline using vmap over k-modes and ℓ-loop.

    Same interface as _compute_cls_inner but uses jax.vmap instead of
    jax.lax.map over the k-modes (including ``return_status``).
    """
    lnk_ode = jnp.log(k_arr_jax)

    # --- ODE solve for every k mode, batched with vmap ---
    if per_k_rtol is not None:
        # Per-k ODE tolerance schedule (vmap variant). vmap over
        # (k, rtol_k, atol_k) in lock-step.
        def _solve_one_k_tol(k, rtol_k, atol_k):
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol_k, atol=atol_k, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse, channel_mask=channel_mask,
                rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.vmap(
            _solve_one_k_tol)(k_arr_jax, per_k_rtol, per_k_atol)
    else:
        def _solve_one_k(k):
            return _evolve_single_k(
                k, tau_out_jax, bg_vec, sp_a, sp_opacity, sp_cs2,
                sp_vis, sp_exptau,
                tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                return_status=True,
                use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                logpnu_spline=logpnu_spline,
                has_massive_nu_pert=has_massive_nu_pert,
                rtol=rtol, atol=atol, max_steps=max_steps,
                adjoint=adjoint, lmax=lmax, use_sparse=use_sparse, channel_mask=channel_mask,
                rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)

        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _status = jax.vmap(_solve_one_k)(k_arr_jax)

    # Resample every source onto the fine k grid
    def _interp_sources(sources):
        sources_t = jnp.swapaxes(sources, 0, 1)
        def interp_col(col):
            return _k_interp_col(k_interp, lnk_fine, lnk_ode, col)
        # chunked map over n_tau on swapped layout
        out_t = _chunked_map(interp_col, sources_t, 200)
        return jnp.swapaxes(out_t, 0, 1)

    kf_s0 = _interp_sources(sources_j0)
    kf_s1 = _interp_sources(sources_j1)
    kf_s2 = _interp_sources(sources_j2)
    kf_sE = _interp_sources(sources_E)
    kf_sW = _interp_sources(sources_weyl)

    # Line-of-sight quadrature
    kchi_2d = k_fine_jax[:, None] * (tau0_jax - tau_out_jax[None, :])

    # Lensing geometry: chi_ls is the comoving distance to last scattering and not the grid
    # maximum tau0 - tau_min (reasoning in _los_and_assemble_from_sources). The kernel is left
    # unmasked above chi_ls; the quadrature crosses tau_* smoothly.
    chi_vec = tau0_jax - tau_out_jax
    chi_ls = tau0_jax - tau_star_jax
    w_lens = jnp.where(
        chi_vec > 1e-10,
        (chi_ls - chi_vec) / (chi_ls * chi_vec),
        0.0,
    )
    src_lens = kf_sW * w_lens[None, :]

    def _compute_one_ell(il):
        ell = ells_compute_jax[il]
        jl = _interp_uniform_table_hermite(kchi_2d, x0_tab, inv_dx_tab, n_x_tab, jl_tab_jax[il], djl_tab_jax[il], bessel_dx)
        jl_next = _interp_uniform_table_hermite(kchi_2d, x0_tab, inv_dx_tab, n_x_tab, jl1_tab_jax[il], djl1_tab_jax[il], bessel_dx)

        x_recip = jnp.where(kchi_2d > 1e-30, 1.0 / kchi_2d, 0.0)
        jl_prime = jnp.where(kchi_2d > 1e-30, ell * x_recip * jl - jl_next, 0.0)
        ell_l1 = ell * (ell + 1)
        jl_second = jnp.where(
            kchi_2d > 1e-30,
            -2.0 * x_recip * jl_prime + (ell_l1 * x_recip * x_recip - 1.0) * jl,
            0.0,
        )

        term_mono = kf_s0 * jl
        term_dip = kf_s1 * jl_prime
        term_quad = kf_s2 * jl_second
        los_T = term_mono + term_dip + term_quad
        jl_x2 = jnp.where(kchi_2d > 1e-10, jl / (kchi_2d**2), 0.0)
        los_E = kf_sE * jl_x2
        tr_T_row = _simpson_integrate(los_T, tau_out_jax, axis=1)
        tr_E_row = _simpson_integrate(los_E, tau_out_jax, axis=1)

        los_phi = src_lens * jl
        tr_phi_row = _simpson_integrate(los_phi, tau_out_jax, axis=1)

        return tr_T_row, tr_E_row, tr_phi_row

    nell = ells_compute_jax.shape[0]
    Delta_T, Delta_E, Delta_phi = jax.vmap(_compute_one_ell)(jnp.arange(nell))

    # Primordial spectrum times transfer functions, then normalisation
    Pk = primordial_pk(A_s, n_s, k_pivot, n_run, k_fine_jax)

    if k_fine_weights is not None:
        Cl_TT = (Pk * Delta_T**2) @ k_fine_weights
        Cl_EE = (Pk * Delta_E**2) @ k_fine_weights
        Cl_TE = (Pk * Delta_T * Delta_E) @ k_fine_weights
        Cl_pp_raw = (Pk * Delta_phi**2) @ k_fine_weights
    else:
        Cl_TT = _simpson_integrate(Pk * Delta_T**2, lnk_fine, axis=1)
        Cl_EE = _simpson_integrate(Pk * Delta_E**2, lnk_fine, axis=1)
        Cl_TE = _simpson_integrate(Pk * Delta_T * Delta_E, lnk_fine, axis=1)
        Cl_pp_raw = _simpson_integrate(Pk * Delta_phi**2, lnk_fine, axis=1)

    ell_vec = ells_compute_jax
    ang_num = 4.0 * jnp.pi * ell_vec * (ell_vec + 1)
    cl_pref = ang_num / (2.0 * jnp.pi)
    pol_core = (ell_vec**2 - 1.0) * (ell_vec + 2)
    pol_pref = pol_core * ell_vec

    t0_muk2 = (T_cmb * 1e6)**2
    Cl_TT = Cl_TT * cl_pref * t0_muk2
    Cl_EE = Cl_EE * cl_pref * pol_pref * t0_muk2
    Cl_TE = Cl_TE * cl_pref * jnp.sqrt(pol_pref) * t0_muk2

    ell_ell1 = ell_vec * (ell_vec + 1.0)
    Cl_pp = 2.0 * ell_ell1**2 * Cl_pp_raw

    Dl_TT = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_TT)
    Dl_EE = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_EE)
    Dl_TE = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_TE)
    Dl_pp = _interp_cl_to_all_ell(ells_all_f, ells_compute_jax, Cl_pp)

    out = Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl
    return (*out, _status) if return_status else out


_compute_cls_inner_vmap_jit = jax.jit(_compute_cls_inner_vmap, static_argnames=('use_rodas5', 'has_massive_nu_pert', 'max_steps', 'adjoint', 'lmax', 'use_sparse', 'solver_name', 'rhs_concat', 'de_dynamical', 'de_model', 'curved', 'n_ap_steps', 'time_variable', 'k_interp', 'return_status'))


def _compute_cls_inner_vmap_fp32lu(*args, **kwargs):
    """Wrapper sibling of ``_compute_cls_inner_fp32lu`` for the vmap path."""
    from gravitax import solvers as _solvers
    _prev = _solvers._RODAS5_USE_FP32_LU
    _solvers._RODAS5_USE_FP32_LU = True
    try:
        return _compute_cls_inner_vmap(*args, **kwargs)
    finally:
        _solvers._RODAS5_USE_FP32_LU = _prev


_compute_cls_inner_vmap_jit_fp32lu = jax.jit(_compute_cls_inner_vmap_fp32lu, static_argnames=('use_rodas5', 'has_massive_nu_pert', 'max_steps', 'adjoint', 'lmax', 'use_sparse', 'solver_name', 'rhs_concat', 'de_dynamical', 'de_model', 'curved', 'n_ap_steps', 'time_variable', 'k_interp', 'return_status'))


def _coerce_parallel_mode_for_solver(parallel_mode, solver):
    """Resolve parallel_mode for the selected solver.

    A warning is issued when the mode is changed to 'chunked'. No change for solver='rodas5p'.
    """
    if solver != 'rodas5p' and parallel_mode in ('batched', 'vmap'):
        import warnings
        warnings.warn(
            f"parallel_mode={parallel_mode!r} is not used with solver={solver!r}; "
            f"using parallel_mode='chunked'. Pass parallel_mode='chunked' "
            f"explicitly to silence this.",
            UserWarning, stacklevel=3)
        return 'chunked'
    return parallel_mode


# The defaults below are those of the standard configuration: solver='rodas5p' (gradsolve's adaptive Rodas5P) with
# the per-k tolerance schedule per_k_tol=DEFAULT_PER_K_TOL_RODAS5P (the 'default' entry of PRECISION_PRESETS).
# solver='kvaerno5' with the default per_k_tol gives the 'kvaerno5_per_k' configuration; resolve_precision('reference')
# selects solver='rodas5p' and per_k_tol=None.
def compute_cls(bg, thermo, params, N_k_ode=160, N_k_fine=3000, N_tau=2800,
                k_arr=None, k_fine=None, tau_out=None, bessel_xmax=None,
                solver='rodas5p', rtol=1e-5, atol=1e-8, max_steps=262144,
                adjoint=None, lmax=12, los_method='trapezoid',
                fftlog_n_fftlog=16384, fftlog_n_k_dense=0, fftlog_bias=-1.1,
                bucketing=True, n_devices=None, parallel_mode='chunked',
                chunk_size=None, gpu_max_steps=16384,
                k_fine_mode='trapu',
                k_interp='cheb',
                source_cache_dir=None,
                ode_on_fine_grid=False,
                lens_method='limber_hybrid',
                limber_l_switch=40,
                limber_k_ext_max=1.4,
                rsa_threshold=1.0e9,
                ufa_threshold=1.0e9,
                channel_mask=None,
                bessel_dx: float = 0.1,
                bessel_tables=None,
                bessel_method='table',
                return_intermediates: bool = False,
                y_init_per_k=None,
                tau_start_override=None,
                ell_loop='vmap_scan',
                los_k_chunk_size=None,
                lu_precision="fp64",
                rhs_concat=True, n_ap_steps=None,
                uniform_interp=False,
                background_interp='cubic',
                time_variable='tau',
                ell_sampling='mid',
                per_k_tol=DEFAULT_PER_K_TOL_RODAS5P,
                tensors=False, l_tensor_max=500, tensor_grids=None,
                dark_energy_model=None, massive_neutrinos=None,
                los_chi=None, los_live=None, los_chi_w=None, los_Wk=None, los_k_chunk=250,
                k_fine_weights=None,
                ):
    """Compute the CMB angular power spectra of one cosmology, from the ODE solve to C_ell.

    The stages run in this order: every k node in k_arr is integrated through
    the Boltzmann hierarchy and the source functions along tau_out are kept;
    the sources are interpolated onto k_fine; each multipole then projects them
    with j_ell(k (tau_0 - tau)) along the line of sight; finally the squared
    transfer functions are integrated over k.

    A caller may pass k_arr, k_fine and tau_out itself. Any grid left as None
    is built from the matching count N_k_ode, N_k_fine or N_tau.

    Parameters
    ----------
    bg : dict
        Background quantities from compute_background.
    thermo : dict
        Thermodynamic quantities from compute_thermodynamics.
    params : dict
        Cosmological parameters.
    massive_neutrinos : bool, optional
        Concrete override for the massive-neutrino hierarchy structure (NVAR 80
        vs 160). Default None auto-detects from a CONCRETE ``params['mnu']``
        (mnu > 0 -> True). Pass True/False explicitly when differentiating w.r.t.
        ``mnu``, where mnu is a traced value and the
        structural NVAR choice cannot be read from it. The mnu VALUE still flows
        differentiably into the numerics; only the discrete hierarchy size is
        fixed by this flag. A traced mnu without this flag raises.
    N_k_ode : int
        Number of k-modes for ODE evolution.
    N_k_fine : int
        Number of fine k-modes for C_ell integration.
    k_fine_mode : str
        Rule of the fine k-grid built when ``k_fine`` is None. 'trapu' (default): the trapezoid rule of
        ``gravitax.grids.kfine_trapezoid``, N_k_fine nodes uniform in k + 0.01 ln k over the ODE k range with their
        weights; it integrates the oscillation of the transfer functions in k without aliasing, so that the derivatives
        of the C_ell on grids held fixed stay within about 1e-3 of their converged values at every multipole (N_k_fine
        3000, N_tau 2800). 'envelope': N_k_fine nodes placed on the envelope of the transfer functions, with Simpson's
        rule in ln k.
    k_fine_weights : array or None, optional
        Quadrature weights in ln k for the k integrals of the C_ell, one per node of ``k_fine`` (which must then be
        given). None (default): the rule of k_fine_mode for a grid built here; Simpson's rule in ln k for a given
        ``k_fine``.
    N_tau : int
        Number of tau output points.
    k_interp : str
        'cheb' (default): N_k_ode Chebyshev-in-lnk nodes + barycentric interpolation of the
        sources in k. With an explicit ``k_arr`` the caller must supply Chebyshev-in-lnk
        spacing (the barycentric weights assume it). 'cubic': equidistributed ODE k-grid +
        cubic source interpolation. 'cheb_panels': composite Chebyshev panels; requires
        N_k_ode equal to the number of panel nodes.
    bessel_xmax : float, optional
        Maximum x = k*chi for Bessel table construction (concrete value).
        If None, computed from the grids (at the value of tau0 under a derivative transform).

    Grids and derivatives: the grids left to compute_cls (k_arr, k_fine, tau_out, bessel_xmax and the Limber C_L^phiphi
    nodes) are placed from the values of bg, thermo and params. Under jax.jacfwd, jax.jvp or jax.grad they carry no
    tangent, so the derivative is that of the spectra on those grids, and it equals the derivative with the same grids
    passed as keywords. Grids passed as keywords are used as given.
    bessel_dx : float, default 0.1
        Grid spacing of the Bessel lookup tables. Smaller dx improves
        interpolation accuracy.
    bessel_tables : 8-tuple or None, default None
        Pre-built spherical-Bessel lookup tables (the 8-tuple returned by
        ``gravitax.precompute_bessel_tables``). If None (default), the
        in-memory + on-disk caches are consulted; on a miss, the tables are
        built in-process. Pass a tuple
        to bypass both caches. When the disk cache is pre-seeded via
        ``precompute_bessel_tables(..., save=True)``, the build is skipped across fresh processes.
    solver : str, optional
        ODE solver to use: 'rodas5p' (default; the Rosenbrock method Rodas5P on gradsolve's adaptive loop, with its
        own continuous extension) or 'kvaerno5' (implicit DIRK; with the default per_k_tol it gives the
        'kvaerno5_per_k' configuration).
    los_method : str, optional
        LOS integration method:
        - 'trapezoid' (default, JIT-compiled Bessel-table convolution)
    bucketing : bool, optional
        If True (default), use k-dependent LMAX bucketing: for lmax=25, low-k
        modes use smaller hierarchies (LMAX=8 for k<=0.02, LMAX=15 for
        k<=0.08, LMAX=25 above); for lmax=50 the buckets are 15 / 25 / 50.
        Any other lmax (the default is 12) forms a single bucket at that lmax. If False, all modes use the
        same LMAX. Bucketing is switched off when parallel_mode is 'vmap',
        'chunked' (the default) or 'batched', and it needs los_method='trapezoid'.
    parallel_mode : str, optional
        How to parallelize k-mode evolution:
        - 'chunked' (default).
        - 'auto': 'batched' if a GPU is detected, else 'sequential'.
        - 'batched': Rodas5PBatched processes chunk_size k-modes in
          ONE adaptive while_loop (GPU-optimized).
        - 'chunked': vmaps over small groups of k-modes, lax.maps over groups
          (GPU). Uses chunk_size parameter.
        - 'vmap': uses jax.vmap over all k-modes
        - 'sequential': uses jax.lax.map (CPU)
        In 'vmap', 'chunked', and 'batched' modes, bucketing is disabled (fixed NVAR).
    ell_loop : str, optional
        How to iterate the LOS step over multipoles:
        - 'vmap_scan' (default): ell batched with jax.vmap, time integral as a jax.lax.scan
          over the output times (no (n_ell, n_k, n_tau) array is built).
        - 'auto': same as 'map'.
        - 'vmap': jax.vmap over ell — full-parallel, full-memory.
        - 'map':  jax.lax.map over ell — sequential, constant memory.
        - 'scan': jax.lax.scan over ell, constant memory.
        The three modes agree to round-off on identical inputs.
    los_k_chunk_size : int or None, optional
        Tile the k axis inside the per-ell LOS function via
        _chunked_vmap. None (default) keeps the default 2-D path with full
        n_k_fine vectorization. Positive int activates per-k-row tiling
        with the given chunk size — reduces peak LOS scratch memory
        roughly proportionally.
    chunk_size : int, optional
        Number of k-modes per chunk for 'chunked'/'batched' parallel_mode (default: 16).
        For 'batched': batch size of the shared-step Rodas5P solve.
        Ignored for other parallel modes.
    gpu_max_steps : int, optional
        Maximum ODE steps of the parallel modes ('batched', 'chunked', 'vmap') on a GPU. Default 16384.
        On the CPU, max_steps applies.
    lens_method : str, optional
        Controls how C_L^{phi phi} (lensing potential power spectrum) is computed.
        Orthogonal to los_method — any combination is valid.
        - 'limber_hybrid' (default): Bessel LOS for L < limber_l_switch, then
          overrides high-L with the Limber approximation. Requires ODE weyl sources.
        - 'full_bessel': no Limber correction; uses whatever the main LOS computed
          for Delta_phi (the trapezoid Bessel LOS).
    limber_l_switch : int, optional
        L above which the Limber approximation replaces the Bessel LOS for Cphiphi
        (only used when lens_method='limber_hybrid'). Default 40.
    limber_k_ext_max : float, optional
        Maximum k [Mpc^-1] used in the Limber integration (default 1.4).

    Returns
    -------
    dict
        The spectra and their grids. The key ``'solver_status'`` is a float64 scalar: 0.0 when every ODE solve (the
        k-modes, the recombination solve and the tensor modes) completed, 1.0 when one reached max_steps, 2.0 when the
        step size of one became too small, 3.0 for any other solver failure (the worst over the modes). A mode that did
        not complete makes the spectra NaN. Called directly, the function raises RuntimeError in that case, naming the
        first failing mode. Under jax.jit, jax.vmap or a derivative transform it does not raise: the NaN stands and
        ``'solver_status'`` says why.
    """
    # Check the supported parameter values.
    from gravitax.params import _check_supported_params
    _check_supported_params(params)
    # jax.grad goes through gravitax.grad_via_jacfwd (the gradient from the forward-mode Jacobian); a reverse-mode adjoint
    # of the ODE solve is not offered.
    if adjoint is not None and not isinstance(adjoint, diffrax.ForwardMode):
        raise ValueError("compute_cls: adjoint accepts diffrax.ForwardMode() only. For jax.grad, wrap the function with "
                         "gravitax.grad_via_jacfwd.")
    if time_variable != 'tau':
        raise NotImplementedError(
            "This configuration is not available in this release.")

    # Dynamical dark energy: static dispatch on concrete w0/wa,
    # mirroring the tensors r>0 switch. Neutral (w0=-1, wa=0) -> de_dynamical False.
    # When traced, w0/wa are tracers -> de_dynamical True. The fluid model requires w != -1.
    _w0_val = params.get('w0', -1.0)
    _wa_val = params.get('wa', 0.0)
    _w_concrete = not (isinstance(_w0_val, jax.core.Tracer)
                       or isinstance(_wa_val, jax.core.Tracer))
    de_dynamical = (not _w_concrete) or (float(_w0_val) != -1.0 or float(_wa_val) != 0.0)
    _omk_val = params.get('omk', 0.0)
    if isinstance(_omk_val, jax.core.Tracer) or float(_omk_val) != 0.0:
        raise NotImplementedError("This configuration is not available in this release.")
    curved = False
    _k_fine_weights = None
    if k_fine_weights is not None:
        if k_fine is None or np.shape(k_fine_weights) != np.shape(k_fine):
            raise ValueError("k_fine_weights needs k_fine with one weight per node.")
        _k_fine_weights = np.asarray(k_fine_weights, dtype=np.float64)
    # de_model selects the DE perturbation backend.
    # compute_cls kwarg overrides the params value.
    de_model = (dark_energy_model if dark_energy_model is not None
                else params.get('dark_energy_model', 'fluid'))
    if de_model == 'ppf':
        raise NotImplementedError("This configuration is not available in this release.")
    if de_model != 'fluid':
        raise ValueError("This configuration is not available in this release.")
    if de_dynamical and _w_concrete and de_model == 'fluid':
        _opw_late = 1.0 + float(_w0_val)                       # a=1
        _opw_early = 1.0 + float(_w0_val) + float(_wa_val)     # a->0
        if min(abs(_opw_late), abs(_opw_early)) < 1e-3 or _opw_late * _opw_early < 0.0:
            raise NotImplementedError("This configuration is not available in this release.")

    # Tensor sector: opt-in via tensors=True, or auto-on when a
    # concrete r>0 is passed (a traced r needs tensors=True).
    # The branch must be statically resolvable (it controls a Python-level
    # branch), so a traced r does NOT auto-enable.
    _r_val = params.get('r', 0.0)
    _r_concrete = not isinstance(_r_val, jax.core.Tracer)
    _tensors_on = bool(tensors) or (_r_concrete and float(_r_val) != 0.0)

    # Validate los_method early so an unrecognised value surfaces before
    # any expensive setup (perturbation grid, thermo, etc.).
    if los_method in ('fftlog', 'fftlog-ibp'):
        raise ValueError(
            "This configuration is not available in this release."
        )
    if los_method != 'trapezoid':
        raise ValueError(
            f"Unknown los_method={los_method!r}; expected 'trapezoid' (default)."
        )

    # bessel_method: 'table' (uniform-grid Hermite tables).
    if bessel_method != 'table':
        raise ValueError(
            "This configuration is not available in this release.")

    # Solver dispatch.
    from gravitax.solvers import resolve_solver_alias
    solver = resolve_solver_alias(solver)
    # chunk_size None: the solver's default. Rodas5P on the CPU solves the k-modes one after the other (a vmap over a chunk
    # waits for its slowest mode at every step); other solvers and devices take chunks of 64.
    if chunk_size is None:
        chunk_size = 1 if (solver == 'rodas5p' and jax.default_backend() == 'cpu') else 64
    _ALLOWED_SOLVERS = ('rodas5p', 'kvaerno5', 'ap_imex')
    if solver not in _ALLOWED_SOLVERS:
        raise ValueError(
            f"Unknown solver={solver!r}; expected one of {_ALLOWED_SOLVERS}.")
    if lu_precision not in ('fp64', 'fp32'):
        raise ValueError(f"lu_precision must be 'fp64' or 'fp32', got {lu_precision!r}")
    use_rodas5 = False
    solver_name = solver  # propagates as kwarg through the inner JIT functions
    _SOLVER_LABELS = {'rodas5p': 'Rodas5P', 'kvaerno5': 'Kvaerno5',
                       'ap_imex': 'AP-IMEX'}
    # Modified gravity: params['modified_gravity'] applies on the kvaerno5 / rodas5p tau path.
    # Absent key: nothing happens here.
    from gravitax import modified_gravity as _mg
    _mg_on = _mg.check_supported(params, bg, solver=solver, de_dynamical=de_dynamical, curved=curved,
                                 time_variable=time_variable, where='compute_cls')

    # ================================================================
    # Fast-compile mode: standalone Rodas5
    # Produces TT, EE, TE, C_L^{φφ} — all observables except BB
    # ================================================================
    # sources_weyl is passed on to the C_L^{phi phi} post-process when the path provides it.
    _sources_weyl_np = None
    # Tuple (sources_j0, sources_E), filled when the path provides the sources.
    _intermediates_sources = None

    # Resolve parallel_mode and ell_loop. The ell_loop='scan' mode is an opt-in kwarg
    # and is not the auto-default on GPU.
    _backends = [d.platform for d in jax.devices()]
    _has_gpu = any(p in ('gpu', 'cuda') for p in _backends)
    if parallel_mode == 'auto':
        parallel_mode = 'batched' if _has_gpu else 'sequential'
    # parallel_mode is resolved for the selected solver.
    # The option checks below use the value the caller passed, not the resolved value.
    _parallel_mode_user = parallel_mode
    parallel_mode = _coerce_parallel_mode_for_solver(parallel_mode, solver)
    # Default differentiation settings per solver.
    _adjoint_user = adjoint
    if adjoint is None:
        if solver == 'kvaerno5':
            adjoint = diffrax.ForwardMode()
        else:
            adjoint = diffrax.DirectAdjoint()
    if ell_loop == 'auto':
        ell_loop = 'map'   # conservative on both CPU and GPU
    # Make the resolved solver path visible.
    _vprint(f"  [config] solver={solver!r} parallel_mode={parallel_mode!r} "
          f"ell_loop={ell_loop!r}"
          + (f" n_ap_steps={n_ap_steps}" if solver == 'ap_imex' else ""))
    if k_interp not in ('cubic', 'cheb', 'cheb_panels'):
        raise ValueError(f"k_interp must be 'cubic', 'cheb' or 'cheb_panels', got {k_interp!r}")
    if k_interp == 'cheb_panels' and N_k_ode != _cheb_panel_n():
        raise ValueError(f"k_interp='cheb_panels' places {_cheb_panel_n()} nodes (CHEB_PANELS_DEFAULT); "
                         f"pass N_k_ode={_cheb_panel_n()} (got {N_k_ode})")
    # vmap/chunked/batched modes disable bucketing (needs fixed NVAR for all k-modes)
    _bucketing_user = bucketing
    if parallel_mode in ('vmap', 'chunked', 'batched'):
        bucketing = False

    # Reduce max_steps for the parallel modes on a GPU (smaller XLA graph); on the CPU max_steps applies as given.
    if parallel_mode in ('vmap', 'chunked', 'batched') and jax.default_backend() != 'cpu':
        max_steps = min(max_steps, gpu_max_steps)

    # Disable sparse Jacobian + block solver for GPU-parallel modes
    _use_sparse = parallel_mode not in ('vmap', 'chunked', 'batched')

    _vprint("Preparing the perturbation grid...")
    pgrid = tabulate_perturbation_inputs(bg, thermo, uniform_interp=uniform_interp,
                                    background_interp=background_interp)
    tau0 = bg['tau0']

    # Grid construction: arrays given by the caller are used as they are, the rest are
    # generated. With ode_on_fine_grid=True the ODE k-grid is the fine k-grid itself, so the
    # cubic-spline k-interpolation of the sources in _interp_sources is bypassed and the sources sit directly on the grid that the
    # C_ell integral uses.
    def _fmt_k(v):
        """Format a k-value with :.1e, or '<traced>' if v is a JAX tracer."""
        try:
            return f"{v:.1e}"
        except TypeError:
            return "<traced>"

    # The grids compute_cls places itself are placed from the values of bg, thermo and params: under jax.jacfwd, jax.jvp or
    # jax.grad they carry no tangent, and the derivative is that of the spectra on those grids. Grids given by the caller are
    # used as given.
    bg_g, thermo_g, params_g = _grid_inputs_at_value(bg, thermo, params)
    tau0_g = bg_g['tau0']
    _k_fine_given = k_fine is not None
    _w_rule = None                                   # weights of the 'trapu' rule when it builds k_fine
    if ode_on_fine_grid:
        if k_fine is None:
            if k_fine_mode == 'trapu':
                k_fine, _w_rule = _kfine_trapu(1e-5, 0.5, N_k_fine)
            else:
                k_fine = _place_k_nodes_traceable(purpose=k_fine_mode, n_nodes=N_k_fine, bg=bg_g, thermo=thermo_g,
                                                  params=params_g)
        if k_arr is None:
            k_arr = k_fine
        nk = len(k_arr)
        _vprint(f"  [ode_on_fine_grid] {nk} k-modes from {_fmt_k(k_arr[0])} to {_fmt_k(k_arr[-1])} Mpc^-1 (no k-interp)")
    else:
        if k_arr is None:
            if k_interp == 'cheb':
                k_arr = _cheb_k_nodes(N_k_ode)
            elif k_interp == 'cheb_panels':
                k_arr = _cheb_panel_nodes()
            else:
                k_arr = _place_k_nodes_traceable(
                        purpose="acoustic",
                        n_nodes=N_k_ode,
                        bg=bg,
                        thermo=thermo,
                        params=params_g)
        elif k_interp == 'cheb':
            # Guard: the barycentric k-interpolation is exact only on Chebyshev (2nd kind) nodes in
            # ln k. k_interp='cheb' needs Chebyshev nodes.
            try:
                _ka = np.asarray(k_arr, dtype=np.float64)
            except Exception:      # traced k_arr: cannot be inspected here
                _ka = None
            if _ka is not None and _ka.size > 2:
                _ln = np.log(_ka)
                _exp = _ln[0] + (1.0 - np.cos(np.pi * np.arange(_ka.size) / (_ka.size - 1))) / 2.0 * (_ln[-1] - _ln[0])
                if not np.allclose(_ln, _exp, rtol=0, atol=1e-8):
                    raise ValueError(
                        "compute_cls: k_interp='cheb' (the default) needs k_arr on Chebyshev nodes in ln k "
                        "(assembly._cheb_k_nodes).")
        nk = len(k_arr)
        _vprint(f"  {nk} k-modes from {_fmt_k(k_arr[0])} to {_fmt_k(k_arr[-1])} Mpc^-1")
        if k_fine is None:
            if k_fine_mode == 'trapu':
                k_fine, _w_rule = _kfine_trapu(k_arr[0], k_arr[-1], N_k_fine)
            else:
                k_fine = _place_k_nodes_traceable(purpose=k_fine_mode, n_nodes=N_k_fine, bg=bg_g, thermo=thermo_g,
                                                  params=params_g, k_range=(k_arr[0], k_arr[-1]))
    if _k_fine_weights is None and _w_rule is not None:
        _k_fine_weights = np.asarray(_w_rule, dtype=np.float64)
    # Nodes on which the Limber C_L^phiphi samples the Weyl source: _LIMBER_N_K_FINE envelope nodes over the ODE k range,
    # whatever fine-k rule and k_fine the line of sight uses, so that the Limber integral does not depend on them.
    if ode_on_fine_grid:
        _k_limber_nodes = k_fine
    else:
        _k_limber_nodes = _place_k_nodes_traceable(purpose='envelope', n_nodes=_LIMBER_N_K_FINE, bg=bg_g, thermo=thermo_g,
                                                   params=params_g, k_range=(k_arr[0], k_arr[-1]))
    if tau_out is None:
        _k_top = 0.5 if isinstance(k_arr, jax.core.Tracer) else k_arr[-1]   # traced closed nodes end at k_max = 0.5
        tau_out = place_tau_nodes(n_nodes=N_tau, k_top=_k_top, bg=bg_g, thermo=thermo_g, tau_range=(1.0, float(tau0_g) - 1))
    ntau = len(tau_out)
    _vprint(f"  {ntau} time samples on the output grid")

    # --- Prepare JAX arrays ---
    tau_out_jax = jnp.array(tau_out)
    k_arr_jax = jnp.array(k_arr)
    k_fine_jax = jnp.array(k_fine)
    lnk_fine = jnp.log(k_fine_jax)

    # Per-k ODE tolerance schedule (tau path, Rodas5P or Kvaerno5). It is on in the standard
    # configuration: the per_k_tol default is DEFAULT_PER_K_TOL_RODAS5P. When
    # per_k_tol is a scheme dict, build per-k (rtol_arr, atol_arr) on the ODE
    # k-grid; these are mapped alongside k through the tau solve so each mode
    # is solved at its own tolerance (loose high-k, tight low-k).
    # per_k_tol=None -> per_k_rtol/per_k_atol stay None -> the scalar rtol/atol path
    # is taken. per_k_tol applies to the rodas5p and kvaerno5 tau paths. The default
    # schedule is dropped (set to None) when another solver is selected without an explicit
    # per_k_tol; an explicit per_k_tol with another solver raises ValueError.
    per_k_tol = _resolve_per_k_tol(per_k_tol, solver)
    if per_k_tol is not None:
        _missing = {'k_split', 'rtol_lo', 'atol_lo', 'rtol_hi', 'atol_hi'} - set(per_k_tol)
        if _missing:
            raise ValueError(f"per_k_tol missing keys: {sorted(_missing)}")
        per_k_rtol, per_k_atol = _make_per_k_tols(k_arr_jax, per_k_tol)
    else:
        per_k_rtol = per_k_atol = None

    bgv = pgrid['bg_vec']
    sp_a = pgrid['sp_a']
    sp_opacity = pgrid['sp_opacity']
    sp_cs2 = pgrid['sp_cs2']
    sp_vis = pgrid['sp_vis']
    sp_exptau = pgrid['sp_exptau']
    tau0_jax = jnp.float64(pgrid['tau0'])
    tau_star_jax = jnp.float64(thermo['tau_star'])  # for C_L^{φφ} kernel χ_*
    bg_grhornomass = jnp.float64(bg['grhornomass'])
    bg_grhob = jnp.float64(bg['grhob'])
    bg_grhoc = jnp.float64(bg['grhoc'])
    grho_rad = jnp.float64(pgrid['grho_rad'])
    logrhonu_spline = pgrid['logrhonu_spline']
    logpnu_spline = pgrid['logpnu_spline']
    # The massive-neutrino hierarchy size (NVAR 80 vs 160) is a STRUCTURAL choice
    # that controls a JIT static argument (has_massive_nu_pert) and the per-k state
    # layout — it must be a concrete Python bool, decided once. A comparison
    # `params.get('mnu',0.0) > 0` on a jax array element (e.g. theta[i] in a traced vector)
    # is unhashable as a static argument, and when traced mnu
    # is a Tracer whose value is unknowable, so the structure CANNOT be derived from it.
    # Resolve the flag concretely: an explicit `massive_neutrinos=` overrides; otherwise
    # read a concrete mnu; a traced mnu without the flag is a hard, explanatory error.
    # The mnu VALUE still flows differentiably into the numerics (amnu/grho_mnu/splines).
    _mnu_val = params.get('mnu', 0.0)
    if massive_neutrinos is not None:
        has_massive_nu_pert = bool(massive_neutrinos)
    elif isinstance(_mnu_val, jax.core.Tracer):
        raise ValueError(
            "mnu is a traced value, but the "
            "massive-neutrino hierarchy size (NVAR 80 vs 160) is a STRUCTURAL choice "
            "that cannot depend on a traced array. Pass massive_neutrinos=True (or "
            "False) to compute_cls to fix the structure concretely; the mnu VALUE then "
            "flows differentiably into the numerics.")
    else:
        has_massive_nu_pert = bool(float(_mnu_val) > 0.0)

    # --- Build ell-grid and Bessel tables (numpy/scipy -- not JIT-compiled) ---
    ell_hi = params['ell_max']
    ells_compute = build_ells_compute(ell_hi, ell_sampling)
    num_ell = len(ells_compute)
    _vprint(f"  {num_ell} ell-values from {ells_compute[0]} to {ells_compute[-1]}")
    if bessel_tables is None:
        if bessel_xmax is None:
            chi_max = _float_value(tau0_jax) - _float_value(tau_out_jax[0])
            bessel_xmax = _float_value(k_fine[-1]) * chi_max + 2.0
        (x0_tab, inv_dx_tab, n_x_tab,
         jl_tab, jl1_tab, djl_tab, djl1_tab, _bessel_dx_ret) = _tabulate_jl(
            ells_compute, bessel_xmax, bessel_dx
        )
        if not (_bessel_dx_ret == bessel_dx):
            raise AssertionError('_tabulate_jl dx mismatch')
    else:
        (x0_tab, inv_dx_tab, n_x_tab,
         jl_tab, jl1_tab, djl_tab, djl1_tab, _bessel_dx_ret) = bessel_tables
        if not (_bessel_dx_ret == bessel_dx):
            raise ValueError(f'bessel_tables dx mismatch: tables dx={_bessel_dx_ret}, '
            f'compute_cls bessel_dx={bessel_dx}')
        if not (jl_tab.shape[0] == len(ells_compute)):
            raise ValueError(f'bessel_tables n_ell mismatch: tables {jl_tab.shape[0]} rows, '
            f'expected {len(ells_compute)} (ell_max={params["ell_max"]})')

    # Warn when the Bessel table covers a narrower x_max than required (skipped under tracing).
    if not isinstance(tau0_jax, jax.core.Tracer):
        _loaded_x_max = x0_tab + (n_x_tab - 1) / inv_dx_tab
        _required_x_max = float(k_fine[-1]) * (float(tau0_jax) - float(tau_out_jax[0])) + 2.0
        if _loaded_x_max < _required_x_max:
            warnings.warn(
                f'Bessel table covers x_max={_loaded_x_max:.1f} but this cosmology '
                f'needs x_max={_required_x_max:.1f}. Interpolation will clamp at the '
                f'boundary; expect silent accuracy loss at the highest k*chi. Rebuild '
                f'with precompute_bessel_tables(..., x_max>={_required_x_max:.1f}).',
                RuntimeWarning,
            )
    jl_tab_jax = jnp.array(jl_tab)
    jl1_tab_jax = jnp.array(jl1_tab)
    djl_tab_jax = jnp.array(djl_tab)
    djl1_tab_jax = jnp.array(djl1_tab)
    ells_compute_jax = jnp.array(ells_compute, dtype=jnp.float64)
    ell_out = np.arange(2, 1 + ell_hi)
    ells_all_f = jnp.array(ell_out, dtype=jnp.float64)

    # --- Run inner pipeline ---
    # Use JIT-compiled version for eager execution, non-JIT for tracing
    _inner_args = (
        k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
        bgv, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
        tau0_jax, tau_star_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
        jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
        ells_compute_jax,
        x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
        params['A_s'], params['n_s'], params['k_pivot'], params['T_cmb'],
        ells_all_f,
    )
    _inner_kwargs = dict(use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                         logpnu_spline=logpnu_spline,
                         has_massive_nu_pert=has_massive_nu_pert,
                         rtol=rtol, atol=atol, max_steps=max_steps,
                         adjoint=adjoint, lmax=lmax,
                         chunk_size=chunk_size if parallel_mode == 'chunked' else None,
                         use_sparse=_use_sparse,
                         channel_mask=channel_mask,
                         y_init_per_k=y_init_per_k,
                         tau_start_override=tau_start_override,
                         ell_loop=ell_loop,
                         los_k_chunk_size=los_k_chunk_size,
                         rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved,
                         time_variable=time_variable,
                         per_k_rtol=per_k_rtol, per_k_atol=per_k_atol,
                         n_run=params.get('n_run', 0.0), k_interp=k_interp,
                         return_status=True)
    if _k_fine_weights is not None:
        _inner_kwargs['k_fine_weights'] = jnp.asarray(_k_fine_weights)
    if los_chi is not None:
        # Opt-in shared-chi line of sight (gravitax/los_gemm.py). tau_out must be the save times on that
        # chi grid (los_gemm.chi_save_times).
        if curved or los_method != 'trapezoid' or time_variable != 'tau':
            raise ValueError("This configuration is not available in this release.")
        if any(v is None for v in (los_live, los_chi_w, los_Wk)):
            raise ValueError("This configuration is not available in this release.")
        _inner_kwargs.update(los_chi=jnp.asarray(los_chi), los_chi_w=jnp.asarray(los_chi_w),
                             los_live=jnp.asarray(los_live), los_Wk=jnp.asarray(los_Wk),
                             los_k_chunk=int(los_k_chunk))

    # All eager trapezoid LOS calls go through _los_assembly_jit; route them via this closure.
    def _los_assembly_call(*a, **kw):
        return _los_assembly_jit(*a, k_interp=k_interp, **kw)

    # Detect if we're inside a JAX transformation (jit / differentiation) by checking if
    # a known concrete input is actually a tracer. Check every primordial
    # scalar that can be the *sole* differentiation target (e.g. a derivative wrt
    # n_run alone leaves A_s concrete) so the traced branch is taken whenever
    # any of them carries a tangent.
    _is_tracing = any(
        isinstance(params.get(_k), jax.core.Tracer)
        for _k in ('A_s', 'n_s', 'k_pivot', 'n_run')
    )
    # A derivative taken over a reionization knob (delta_zrei /
    # helium_redshift / helium_delta_redshift / reion_exponent / z_reion / tau_reion)
    # makes the *thermo* tables (visibility, opacity, xe) traced while A_s/n_s stay
    # concrete. Detect that too, otherwise the chunked/vmap fast path would call
    # block_until_ready on a traced array. xe/visibility are always present.
    if not _is_tracing:
        _is_tracing = any(
            isinstance(thermo.get(_k), jax.core.Tracer)
            for _k in ('visibility', 'opacity', 'xe', 'z_reion')
        )
    # Modified gravity: a derivative over mu/Sigma amplitudes leaves every cosmology key concrete.
    if not _is_tracing and _mg_on:
        _is_tracing = _mg.leaves_traced(params) or isinstance(bg.get('mg_vec'), jax.core.Tracer)

    _source_ode_args = (
        k_arr_jax, tau_out_jax,
        bgv, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
        tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
    )
    _source_ode_kwargs = dict(use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                              logpnu_spline=logpnu_spline,
                              has_massive_nu_pert=has_massive_nu_pert,
                              rtol=rtol, atol=atol, max_steps=max_steps,
                              adjoint=adjoint, lmax=lmax,
                              chunk_size=chunk_size if parallel_mode == 'chunked' else None,
                              use_sparse=_use_sparse,
                              channel_mask=channel_mask,
                              y_init_per_k=y_init_per_k,
                              tau_start_override=tau_start_override,
                              rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved,
                              per_k_rtol=per_k_rtol, per_k_atol=per_k_atol)

    # Determine if bucketing is applicable. Bucketing controls how the
    # source ODEs are SOLVED (per-bucket LMAX truncation); the source
    # values it produces are shape-identical to the non-bucketed path, so
    # any los_method that consumes (S_j0, S_j1, S_j2, S_E, S_weyl) on the
    # ODE k-grid can use bucketing (trapezoid).
    # A concrete call with bucketing solves each k-bucket at its own hierarchy truncation; a traced call cannot, so under a
    # JAX transform the bucketed configuration (parallel_mode 'sequential', or 'auto' resolving to it) is refused rather
    # than differentiated as a different function. Derivatives are taken with 'chunked' or 'vmap'.
    if _is_tracing and bucketing and los_method == 'trapezoid':
        raise ValueError("This configuration is not available in this release.")
    _use_bucketing = (
        bucketing
        and los_method == 'trapezoid'
        and not _is_tracing
    )
    if los_chi is not None and (_use_bucketing or not (_is_tracing or parallel_mode == 'chunked')):
        raise ValueError("This configuration is not available in this release.")

    # Determine pmap device count
    if n_devices is None:
        _n_devices = jax.local_device_count()
    else:
        _n_devices = n_devices
    _use_pmap = _n_devices > 1 and not _is_tracing

    if _is_tracing:
        # Under tracing: use non-JIT version (the outer transform will trace it).
        # Set the fp32-LU dispatch flag for the duration of the trace if requested.
        from gravitax import solvers as _solvers
        _prev_lu_flag = _solvers._RODAS5_USE_FP32_LU
        _solvers._RODAS5_USE_FP32_LU = (lu_precision == "fp32")
        try:
            if parallel_mode == 'vmap':
                _vmap_kwargs = {k: v for k, v in _inner_kwargs.items() if k not in ('chunk_size', 'y_init_per_k', 'tau_start_override', 'ell_loop', 'los_k_chunk_size')}
                Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl_inner, _ode_status = _compute_cls_inner_vmap(*_inner_args, **_vmap_kwargs)
            else:
                Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl_inner, _ode_status = _compute_cls_inner(*_inner_args, **_inner_kwargs)
        finally:
            _solvers._RODAS5_USE_FP32_LU = _prev_lu_flag
        _sources_weyl_np = sources_weyl_inner  # JAX array under tracing; jnp.asarray in post-step is a no-op
    elif _use_bucketing:
        # Bucketed source computation: split k-modes by LMAX bucket
        _solver_label = _SOLVER_LABELS[solver]
        pmap_label = f", pmap {_n_devices} devices" if _use_pmap else ""

        # --- Optional disk cache for Stage 1 (ODE source solve) ---
        # Skips the cold ODE-solver compile on cache hits. See
        # gravitax/source_cache.py for the rationale.
        _cache_hit = False
        if source_cache_dir is not None:
            from gravitax.source_cache import (
                make_cache_key, load_sources, save_sources,
            )
            _cache_cosmology = _build_cache_cosmology(params)
            _cache_grid = {
                'N_k_ode': int(nk),
                'N_k_fine': int(N_k_fine),
                'N_tau': int(ntau),
                'k_ode_first': float(k_arr[0]),
                'k_ode_last': float(k_arr[-1]),
                'tau_first': float(tau_out[0]),
                'tau_last': float(tau_out[-1]),
                'k_fine_mode': str(k_fine_mode),
            }
            _cache_solver = {
                'solver': str(solver),
                'rtol': float(rtol),
                'atol': float(atol),
                'max_steps': int(max_steps),
                'lmax': int(lmax) if lmax is not None else -1,
                'chunk_size': int(chunk_size) if chunk_size else 0,
                # The bucketing SCHEME, not just the on/off flag. A bool cannot tell two
                # schemes apart, so the resolved buckets + step caps are hashed.
                'bucketing': ('off' if not _use_bucketing else (
                    # str() on the edge keeps np.inf JSON-clean and deterministic.
                    tuple((str(float(_kb)), int(_lb)) for _kb, _lb in _get_lmax_buckets(lmax if lmax is not None else -1)),
                    tuple(sorted((int(_l), int(_ms)) for _l, _ms in _BUCKET_MAX_STEPS.items())),
                )),
                'ode_on_fine_grid': bool(ode_on_fine_grid),
                # Both flags change the computed sources, so they must be part of the cache key or a
                # stale result is returned.
                'rhs_concat': bool(rhs_concat),
                'uniform_interp': bool(uniform_interp),
                # The per-k tolerance schedule changes the computed sources.
                # Hash the SCHEME params so a per-k result is never confused
                # with a uniform-tol one. None -> 'uniform' (default path).
                'per_k_tol': ('uniform' if per_k_tol is None else
                              tuple(sorted((str(_k), float(_v)) for _k, _v in per_k_tol.items()))),
            }
            _cache_key = make_cache_key(_cache_cosmology, _cache_grid, _cache_solver)
            _cached = load_sources(
                source_cache_dir, _cache_key,
                _cache_cosmology, _cache_grid, _cache_solver,
            )
            if _cached is not None:
                _src_tuple, _k_arr_cached, _tau_out_cached = _cached
                # Cache entry must match the grids just built.
                # An entry with a non-finite source (written by an earlier release after a solve that stopped early) is not used.
                if (np.allclose(_k_arr_cached, np.asarray(k_arr), rtol=1e-12) and
                        np.allclose(_tau_out_cached, np.asarray(tau_out), rtol=1e-12) and
                        all(np.all(np.isfinite(_s)) for _s in _src_tuple[:5])):
                    _vprint(f"Loading sources from cache ({source_cache_dir}, key={_cache_key})...")
                    sources_j0 = jnp.asarray(_src_tuple[0])
                    sources_j1 = jnp.asarray(_src_tuple[1])
                    sources_j2 = jnp.asarray(_src_tuple[2])
                    sources_E = jnp.asarray(_src_tuple[3])
                    sources_weyl = jnp.asarray(_src_tuple[4])
                    _ode_status = jnp.zeros(sources_j0.shape[0], dtype=jnp.int32)   # only complete solves are cached
                    _cache_hit = True

        if not _cache_hit:
            _vprint(f"Computing sources with k-dependent LMAX bucketing ({_solver_label}{pmap_label})...")
            t0 = _time.time()

            k_arr_np = np.asarray(k_arr)
            all_j0, all_j1, all_j2, all_E, all_weyl, all_status = [], [], [], [], [], []
            prev_boundary = 0.0

            _target_lmax = lmax if lmax is not None else 25
            for k_boundary, bucket_lmax in _get_lmax_buckets(_target_lmax):
                if k_boundary == np.inf:
                    mask = k_arr_np >= prev_boundary
                else:
                    mask = (k_arr_np >= prev_boundary) & (k_arr_np < k_boundary)

                if not np.any(mask):
                    prev_boundary = k_boundary
                    continue

                k_bucket = jnp.array(k_arr_np[mask])
                n_bucket = int(np.sum(mask))
                _vprint(f"  Bucket lmax={bucket_lmax}: {n_bucket} k-modes "
                      f"({float(k_bucket[0]):.1e} to {float(k_bucket[-1]):.1e})")

                # Per-bucket max_steps caps (the Kvaerno5 lanes); the Rodas5P lane takes max_steps as given.
                _bucket_max_steps = (max_steps if solver == 'rodas5p' else
                                     min(max_steps, _BUCKET_MAX_STEPS.get(bucket_lmax, max_steps)))

                if _use_pmap:
                    def _solve_one_k_bucket(k, _bucket_lmax=bucket_lmax,
                                            _bms=_bucket_max_steps):
                        return _evolve_single_k(
                            k, tau_out_jax, bgv, sp_a, sp_opacity, sp_cs2,
                            sp_vis, sp_exptau,
                            tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                            return_status=True,
                            use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                            logpnu_spline=logpnu_spline,
                            has_massive_nu_pert=has_massive_nu_pert,
                            rtol=rtol, atol=atol, max_steps=_bms,
                            adjoint=adjoint, lmax=_bucket_lmax,
                            rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                            channel_mask=channel_mask, rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
                    src = pmap_over_k(_solve_one_k_bucket, k_bucket, _n_devices,
                                      chunk_size=chunk_size if chunk_size > 1 else None)
                else:
                    # Use chunked vmap within each bucket: vmap(chunk_size) groups
                    # + lax.map between groups. Sparse Jacobian + block solver
                    # are preserved (nested vmap over seed vectors is valid JAX).
                    _bucket_chunk = chunk_size if chunk_size > 1 else None
                    src = _compute_sources_ode_grid_jit(
                        k_bucket, tau_out_jax,
                        bgv, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                        tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                        return_status=True,
                        use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                        logpnu_spline=logpnu_spline,
                        has_massive_nu_pert=has_massive_nu_pert,
                        rtol=rtol, atol=atol, max_steps=_bucket_max_steps,
                        adjoint=adjoint, lmax=bucket_lmax,
                        chunk_size=_bucket_chunk, use_sparse=True,
                        rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                        channel_mask=channel_mask, rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)
                all_j0.append(src[0])
                all_j1.append(src[1])
                all_j2.append(src[2])
                all_E.append(src[3])
                all_weyl.append(src[4])
                all_status.append(src[5])
                prev_boundary = k_boundary

            # Concatenate all buckets (already in k-order)
            sources_j0 = jnp.concatenate(all_j0, axis=0)
            sources_j1 = jnp.concatenate(all_j1, axis=0)
            sources_j2 = jnp.concatenate(all_j2, axis=0)
            sources_E = jnp.concatenate(all_E, axis=0)
            sources_weyl = jnp.concatenate(all_weyl, axis=0)
            _ode_status = jnp.concatenate(all_status, axis=0)
            sources_j0.block_until_ready()
            t1 = _time.time()
            _vprint(f"  Sources computed in {t1-t0:.1f}s ({nk} k-modes, bucketed)")

            # --- Save to cache for later calls (a solve that did not complete is never written) ---
            if source_cache_dir is not None and bool(np.all(np.asarray(_ode_status) == 0)):
                try:
                    _saved_path = save_sources(
                        source_cache_dir, _cache_key,
                        (np.asarray(sources_j0), np.asarray(sources_j1),
                         np.asarray(sources_j2), np.asarray(sources_E),
                         np.asarray(sources_weyl)),
                        np.asarray(k_arr), np.asarray(tau_out),
                        _cache_cosmology, _cache_grid, _cache_solver,
                    )
                    _vprint(f"  Saved sources to cache: {_saved_path}")
                except Exception as _exc:
                    print(f"  WARNING: source cache save failed: {_exc}")

        # LOS integration + assembly (trapezoid).
        if los_method == 'trapezoid':
            _vprint("  Running LOS integration + assembly (trapezoid)...")
            t0 = _time.time()
            Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E = _los_assembly_call(
                sources_j0, sources_j1, sources_j2, sources_E, sources_weyl,
                k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
                jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
                ells_compute_jax, tau0_jax, tau_star_jax,
                x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
                params['A_s'], params['n_s'], params['k_pivot'], params['T_cmb'],
                ells_all_f,
                ell_loop=ell_loop, los_k_chunk_size=los_k_chunk_size,
                n_run=params.get('n_run', 0.0))
        else:
            raise AssertionError(
                f"_use_bucketing should not have allowed los_method="
                f"{los_method!r}; this is an internal dispatch error."
            )
        Dl_TT.block_until_ready()
        _sources_weyl_np = np.asarray(sources_weyl)
        if return_intermediates:
            _intermediates_sources = (sources_j0, sources_E)
        t1 = _time.time()
        _vprint(f"  LOS + assembly complete in {t1-t0:.1f}s ({num_ell} ell-values)")
    elif parallel_mode == 'batched' and not _is_tracing:
        _vprint(f"Computing sources with batched Rodas5P (batch_size={chunk_size}, "
              f"max_steps={max_steps})...")
        t0 = _time.time()
        sources = _compute_sources_batched_jit(
            k_arr_jax, tau_out_jax,
            bgv, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
            tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
            logrhonu_spline=logrhonu_spline, logpnu_spline=logpnu_spline,
            has_massive_nu_pert=has_massive_nu_pert,
            rtol=rtol, atol=atol, max_steps=max_steps,
            adjoint=adjoint, lmax=lmax, chunk_size=chunk_size,
            channel_mask=channel_mask, de_dynamical=de_dynamical, de_model=de_model, curved=curved,
            solver_name=solver, return_status=True)
        sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _ode_status = sources
        sources_j0.block_until_ready()
        t1 = _time.time()
        _vprint(f"  Sources computed in {t1-t0:.1f}s ({nk} k-modes, batched)")

        # LOS integration + assembly. The batched branch honors
        # the caller's ell_loop choice. The default ell_loop is 'vmap_scan'; 'auto' resolves to 'map'.
        _vprint(f"  Running LOS integration + assembly (ell_loop={ell_loop!r})...")
        t0 = _time.time()
        Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E = _los_assembly_call(
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl,
            k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
            jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
            ells_compute_jax, tau0_jax, tau_star_jax,
            x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
            params['A_s'], params['n_s'], params['k_pivot'], params['T_cmb'],
            ells_all_f,
            ell_loop=ell_loop, los_k_chunk_size=los_k_chunk_size,
            n_run=params.get('n_run', 0.0))
        Dl_TT.block_until_ready()
        _sources_weyl_np = np.asarray(sources_weyl)
        if return_intermediates:
            _intermediates_sources = (sources_j0, sources_E)
        t1 = _time.time()
        _vprint(f"  LOS + assembly complete in {t1-t0:.1f}s ({num_ell} ell-values)")
    elif parallel_mode == 'chunked' and not _is_tracing:
        _solver_label = _SOLVER_LABELS[solver]
        _vprint(f"Running chunked vmap pipeline ({_solver_label}, chunk_size={chunk_size})...")
        t0 = _time.time()
        _inner_jit = _compute_cls_inner_jit_fp32lu if lu_precision == "fp32" else _compute_cls_inner_jit
        Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl_inner, _ode_status = _inner_jit(*_inner_args, **_inner_kwargs)
        Dl_TT.block_until_ready()
        _sources_weyl_np = sources_weyl_inner
        t1 = _time.time()
        _vprint(f"  Pipeline complete in {t1-t0:.1f}s ({nk} k-modes, {num_ell} ell-values, chunked)")
    elif parallel_mode == 'vmap' and not _is_tracing:
        _solver_label = _SOLVER_LABELS[solver]
        _vprint(f"Running vmap pipeline ({_solver_label}, GPU-optimized)...")
        t0 = _time.time()
        _vmap_kwargs = {k: v for k, v in _inner_kwargs.items() if k not in ('chunk_size', 'y_init_per_k', 'tau_start_override', 'ell_loop', 'los_k_chunk_size')}
        _vmap_jit = _compute_cls_inner_vmap_jit_fp32lu if lu_precision == "fp32" else _compute_cls_inner_vmap_jit
        Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl_inner, _ode_status = _vmap_jit(*_inner_args, **_vmap_kwargs)
        Dl_TT.block_until_ready()
        _sources_weyl_np = sources_weyl_inner
        t1 = _time.time()
        _vprint(f"  Pipeline complete in {t1-t0:.1f}s ({nk} k-modes, {num_ell} ell-values, vmap)")
    else:
        _solver_label = _SOLVER_LABELS[solver]
        if _use_pmap:
            # pmap path for non-bucketed: evolve sources with pmap, then LOS
            _vprint(f"Computing sources with pmap ({_solver_label}, {_n_devices} devices)...")
            t0 = _time.time()

            def _solve_one_k_full(k):
                return _evolve_single_k(
                    k, tau_out_jax, bgv, sp_a, sp_opacity, sp_cs2,
                    sp_vis, sp_exptau,
                    tau0_jax, bg_grhornomass, bg_grhob, bg_grhoc, grho_rad,
                    return_status=True,
                    use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
                    logpnu_spline=logpnu_spline,
                    has_massive_nu_pert=has_massive_nu_pert,
                    rtol=rtol, atol=atol, max_steps=max_steps,
                    adjoint=adjoint, lmax=lmax,
                    rsa_threshold=rsa_threshold, ufa_threshold=ufa_threshold,
                    channel_mask=channel_mask, rhs_concat=rhs_concat, n_ap_steps=n_ap_steps, de_dynamical=de_dynamical, de_model=de_model, curved=curved)

            sources = pmap_over_k(_solve_one_k_full, k_arr_jax, _n_devices,
                                  chunk_size=chunk_size if chunk_size > 1 else None)
            sources_j0, sources_j1, sources_j2, sources_E, sources_weyl, _ode_status = sources
            sources_j0.block_until_ready()
            t1 = _time.time()
            _vprint(f"  Sources computed in {t1-t0:.1f}s ({nk} k-modes)")

            _vprint("  Running LOS integration + assembly...")
            t0 = _time.time()
            Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E = _los_assembly_call(
                sources_j0, sources_j1, sources_j2, sources_E, sources_weyl,
                k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
                jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
                ells_compute_jax, tau0_jax, tau_star_jax,
                x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
                params['A_s'], params['n_s'], params['k_pivot'], params['T_cmb'],
                ells_all_f,
                ell_loop=ell_loop, los_k_chunk_size=los_k_chunk_size,
                n_run=params.get('n_run', 0.0))
            Dl_TT.block_until_ready()
            _sources_weyl_np = np.asarray(sources_weyl)
            if return_intermediates:
                _intermediates_sources = (sources_j0, sources_E)
            t1 = _time.time()
            _vprint(f"  LOS + assembly complete in {t1-t0:.1f}s ({num_ell} ell-values)")
        else:
            _vprint(f"Running JIT-compiled pipeline ({_solver_label}, evolution + LOS + assembly)...")
            t0 = _time.time()
            _inner_jit = _compute_cls_inner_jit_fp32lu if lu_precision == "fp32" else _compute_cls_inner_jit
            Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, sources_weyl_inner, _ode_status = _inner_jit(*_inner_args, **_inner_kwargs)
            Dl_TT.block_until_ready()
            _sources_weyl_np = sources_weyl_inner
            t1 = _time.time()
            _vprint(f"  Pipeline complete in {t1-t0:.1f}s ({nk} k-modes, {num_ell} ell-values)")

    # Status of the ODE solves, one code per k-mode (0 complete, 1 max_steps reached, 2 step size too small, 3 other
    # failure); the sources of a mode that did not complete are NaN. Called directly (concrete status) this raises; under
    # jax.jit, jax.vmap or a derivative transform the NaN stands and 'solver_status' says why.
    _raise_if_failed(_ode_status, k=k_arr_jax, tracing=_is_tracing)

    # --- Lensing C_L^{phi phi} post-process ---
    # lens_method is orthogonal to los_method:
    #  'limber_hybrid' (default): JAX-traceable Limber approximation for L>=limber_l_switch.
    #  'full_bessel': keep whatever Dl_pp the main LOS (trapezoid Bessel) path computed.
    _lens_method_used = 'full_bessel'

    if lens_method == 'limber_hybrid':
        sources_weyl_for_limber = jnp.asarray(_sources_weyl_np)
        # The Limber phi-phi post-process interpolates the sources from the ODE k-grid to _k_limber_nodes.
        if sources_weyl_for_limber.shape[0] != k_fine_jax.shape[0]:
            _lnk_ode_for_lim = jnp.log(k_arr_jax)
            _k_limber = jnp.asarray(_k_limber_nodes)
            _lnk_fine_for_lim = jnp.log(_k_limber)
            def _interp_one_tau(col):
                return _k_interp_col(k_interp, _lnk_fine_for_lim, _lnk_ode_for_lim, col)
            _sources_weyl_in_t = jnp.swapaxes(sources_weyl_for_limber, 0, 1)
            # chunked map over n_tau on swapped layout
            _sources_weyl_out_t = _chunked_map(_interp_one_tau, _sources_weyl_in_t, 200)
            sources_weyl_for_limber = jnp.swapaxes(_sources_weyl_out_t, 0, 1)
            _k_for_limber = _k_limber
        else:
            _k_for_limber = k_arr_jax
        _vprint(f"  Limber-hybrid C_L^phiphi (L_switch={limber_l_switch}, "
              f"k_ext_max={limber_k_ext_max})...")
        _t0 = _time.time()
        cl_pp_raw_limber = _compute_cl_pp_limber_jax(
            sources_weyl_for_limber,
            _k_for_limber, tau_out_jax,
            tau0_jax, tau_star_jax,
            ells_compute_jax,
            params['A_s'], params['n_s'], params['k_pivot'],
            k_ext_max=limber_k_ext_max,
            n_run=params.get('n_run', 0.0),
        )
        ell_fac_c = ells_compute_jax * (ells_compute_jax + 1.0)
        Dl_pp_limber_compute = 2.0 * ell_fac_c ** 2 * cl_pp_raw_limber
        Dl_pp_limber_all = interpax.interp1d(
            ells_all_f, ells_compute_jax,
            Dl_pp_limber_compute, method='cubic',
        )
        mask_hi = ells_all_f >= jnp.float64(limber_l_switch)
        Dl_pp = jnp.where(mask_hi, Dl_pp_limber_all, Dl_pp)
        _lens_method_used = 'limber_hybrid'
        _vprint(f"  Limber post-process complete in {_time.time()-_t0:.1f}s")

    # ================================================================
    # Tensor sector: unlensed Dl_BB + tensor contributions to
    # TT/TE/EE. Default (tensors off / r=0) leaves a zero Dl_BB and does
    # not change the scalar channels.
    # ================================================================
    Dl_BB = jnp.zeros_like(Dl_TT)
    _tensor_status = jnp.int32(0)
    if _tensors_on:
        try:
            from gravitax.tensors import compute_tensor_cls, build_tensor_grids
        except ImportError as _e:
            raise ImportError("This configuration is not available in this release.") from _e
        _ten_adjoint = diffrax.ForwardMode
        _l_ten = min(int(l_tensor_max), int(ell_hi))
        # tensor_grids (static axes) may be passed in pre-built at a fiducial
        # cosmology and SHARED across an outer vmap-over-cosmologies (the batched
        # path). None -> build per-call (the single-cosmology default).
        _ten_grids = tensor_grids if tensor_grids is not None else \
            build_tensor_grids(bg, params, l_tensor_max=_l_ten)
        ten_tt, ten_te, ten_ee, ten_bb, _ten_status = compute_tensor_cls(
            bg, thermo, params, ells_all_f, _ten_grids, adjoint=_ten_adjoint,
            chunk_size=chunk_size, return_status=True)
        _raise_if_failed(_ten_status, tracing=_is_tracing)
        _tensor_status = _ten_status
        Dl_TT = Dl_TT + ten_tt
        Dl_TE = Dl_TE + ten_te
        Dl_EE = Dl_EE + ten_ee
        Dl_BB = ten_bb     # unlensed BB IS the tensor BB (scalar unlensed BB == 0)

    _vprint("Done!")
    _result = {
        'ells': ell_out,
        'Dl_TT': Dl_TT,    # D_ell^TT = ell(ell+1)C_ell^TT/(2pi) in muK^2
        'Dl_EE': Dl_EE,
        'Dl_TE': Dl_TE,
        'Dl_BB': Dl_BB,    # unlensed BB (tensor only; scalar unlensed BB == 0)
        'Dl_pp': Dl_pp,    # [L(L+1)]^2 C_L^{phi phi}/(2pi)
        'k_fine': k_fine,     # wavenumbers at which the transfer functions are sampled
        'ells_compute': ells_compute,   # multipoles integrated explicitly
        'Delta_T': Delta_T, 'Delta_E': Delta_E,   # T and E transfer: one row per multipole, columns follow k_fine
        'lens_method': _lens_method_used,
        # 0.0 complete; 1.0 max_steps reached; 2.0 step size too small; 3.0 other failure: the worst over the k-modes, the
        # recombination solve and the tensor modes. A float, so that jax.jacfwd of the whole dict works.
        'solver_status': jnp.maximum(jnp.maximum(_worst_status(_ode_status), _worst_status(_tensor_status)),
                                     _worst_status(thermo.get('solver_status', 0.0))),
    }
    if return_intermediates:
        if _intermediates_sources is not None:
            _src_j0_out, _src_E_out = _intermediates_sources
            _result['intermediates'] = {
                'k_arr': np.asarray(k_arr),        # ODE k-grid, shape (n_k,)
                'tau_out': np.asarray(tau_out),    # tau output grid, shape (n_tau,)
                'S_T': np.asarray(_src_j0_out),   # dominant T source (j0 term), shape (n_k, n_tau)
                'S_E': np.asarray(_src_E_out),     # E-mode source, shape (n_k, n_tau)
                'Delta_ell_T': np.asarray(Delta_T), # T transfer fn, shape (n_ell, n_k_fine)
                'Delta_ell_E': np.asarray(Delta_E), # E transfer fn, shape (n_ell, n_k_fine)
            }
        else:
            import warnings as _warnings_int
            _warnings_int.warn(
                "This configuration is not available in this release.",
                RuntimeWarning, stacklevel=2,
            )
    return _result


def compute_cls_batch(param_list, N_k_ode=400, N_k_fine=4000, N_tau=2000,
                      solver='rodas5p', rtol=1e-5, atol=1e-8, max_steps=262144,
                      lmax=None, bessel_xmax=None,
                      bessel_dx: float = 0.1, bessel_tables=None):
    """Batch-evaluate C_ell for multiple cosmologies using jax.vmap.

    Pre-computation (background, thermodynamics, grids) is done serially
    per cosmology. The ODE evolution + LOS integration + assembly is
    vmapped over the batch, sharing k/tau grids and Bessel tables from
    the first (fiducial) cosmology.

    Parameters
    ----------
    param_list : list of dict
        List of cosmological parameter dicts. All must have same ell_max.
    N_k_ode, N_k_fine, N_tau : int
        Grid sizes (shared across batch, built from first cosmology).
    solver : str
        ODE solver: 'rodas5p' (the default of this function; compute_cls itself defaults to
        'kvaerno5'), 'kvaerno5' or 'ap_imex'.
    rtol, atol : float
        ODE tolerances.
    max_steps : int
        Maximum ODE steps.
    lmax : int or None
        Hierarchy truncation.

    Returns
    -------
    dict with keys:
        'ells'  : (nell,) array
        'Dl_TT' : (batch, nell) array
        'Dl_EE' : (batch, nell) array
        'Dl_TE' : (batch, nell) array
        'Dl_pp' : (batch, nell) array
        'solver_status' : (batch,) float64 array. 0.0 complete, 1.0 max_steps reached, 2.0 step size too small,
            3.0 other solver failure. The spectra of a row with a status other than 0.0 are NaN. This function does not
            raise on a failed solve.
    """
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.spline import tree_stack

    from gravitax.solvers import resolve_solver_alias
    solver = resolve_solver_alias(solver)
    _ALLOWED_SOLVERS = ('rodas5p', 'kvaerno5', 'ap_imex')
    if solver not in _ALLOWED_SOLVERS:
        raise ValueError(f"Unknown solver={solver!r}; expected one of {_ALLOWED_SOLVERS}.")
    use_rodas5 = False
    solver_name = solver
    batch_size = len(param_list)
    _vprint(f"Batch of {batch_size} cosmologies")

    # --- 1. Serial pre-computation per cosmology ---
    all_bg = []
    all_thermo = []
    all_pgrid = []
    for i, params in enumerate(param_list):
        _vprint(f"  Pre-computing cosmology {i+1}/{batch_size}...")
        bg_i = compute_background(params)
        thermo_i = compute_thermodynamics(bg_i, params, raise_on_failure=False)
        pgrid_i = tabulate_perturbation_inputs(bg_i, thermo_i)
        all_bg.append(bg_i)
        all_thermo.append(thermo_i)
        all_pgrid.append(pgrid_i)

    # --- 2. Build shared grids from first cosmology (fiducial) ---
    bg0, thermo0, pgrid0, params0 = all_bg[0], all_thermo[0], all_pgrid[0], param_list[0]
    k_arr = place_k_nodes(purpose="acoustic", n_nodes=N_k_ode, bg=bg0, thermo=thermo0, params=params0)
    k_edge_lo, k_edge_hi = k_arr[0], k_arr[-1]
    k_fine = place_k_nodes(
            purpose="envelope",
            n_nodes=N_k_fine,
            bg=bg0,
            thermo=thermo0,
            params=params0,
            k_range=(k_edge_lo, k_edge_hi))
    tau_out = place_tau_nodes(
            n_nodes=N_tau,
            k_top=k_arr[-1],
            bg=bg0,
            thermo=thermo0,
            tau_range=(1.0, bg0['tau0'] - 1))
    nk = len(k_arr)
    ntau = len(tau_out)
    _vprint(f"  Shared grids: {nk} k-modes, {ntau} tau points")

    # --- 3. Prepare JAX arrays ---
    k_arr_jax = jnp.array(k_arr)
    k_fine_jax = jnp.array(k_fine)
    lnk_fine = jnp.log(k_fine_jax)
    tau_out_jax = jnp.array(tau_out)

    # --- 4. Build shared Bessel tables ---
    ell_hi = params0['ell_max']
    ells_compute = build_ells_compute(ell_hi, 'ours')
    num_ell = len(ells_compute)
    _vprint(f"  {num_ell} ell-values from {ells_compute[0]} to {ells_compute[-1]}")

    if bessel_tables is None:
        if bessel_xmax is None:
            chi_max = float(pgrid0['tau0']) - float(tau_out[0])
            bessel_xmax = float(k_fine[-1]) * chi_max + 2.0
        (x0_tab, inv_dx_tab, n_x_tab,
         jl_tab, jl1_tab, djl_tab, djl1_tab, _bessel_dx_ret) = _tabulate_jl(
            ells_compute, bessel_xmax, bessel_dx
        )
        if not (_bessel_dx_ret == bessel_dx):
            raise AssertionError('_tabulate_jl dx mismatch')
    else:
        (x0_tab, inv_dx_tab, n_x_tab,
         jl_tab, jl1_tab, djl_tab, djl1_tab, _bessel_dx_ret) = bessel_tables
        if not (_bessel_dx_ret == bessel_dx):
            raise ValueError(f'bessel_tables dx mismatch: tables dx={_bessel_dx_ret}, '
            f'compute_cls_batch bessel_dx={bessel_dx}')
        if not (jl_tab.shape[0] == len(ells_compute)):
            raise ValueError(f'bessel_tables n_ell mismatch: tables {jl_tab.shape[0]} rows, '
            f'expected {len(ells_compute)} (ell_max={params0["ell_max"]})')

    _loaded_x_max = x0_tab + (n_x_tab - 1) / inv_dx_tab
    _required_x_max = float(k_fine[-1]) * (float(pgrid0['tau0']) - float(tau_out[0])) + 2.0
    if _loaded_x_max < _required_x_max:
        warnings.warn(
            f'Bessel table covers x_max={_loaded_x_max:.1f} but the fiducial '
            f'cosmology needs x_max={_required_x_max:.1f}. Interpolation will '
            f'clamp at the boundary; expect silent accuracy loss at the highest '
            f'k*chi. Rebuild with precompute_bessel_tables(..., '
            f'x_max>={_required_x_max:.1f}).',
            RuntimeWarning,
        )
    jl_tab_jax = jnp.array(jl_tab)
    jl1_tab_jax = jnp.array(jl1_tab)
    djl_tab_jax = jnp.array(djl_tab)
    djl1_tab_jax = jnp.array(djl1_tab)
    ells_compute_jax = jnp.array(ells_compute, dtype=jnp.float64)
    ell_out = np.arange(2, 1 + ell_hi)
    ells_all_f = jnp.array(ell_out, dtype=jnp.float64)

    # --- 5. Stack per-cosmology data into batched arrays ---
    batched_bg_vec = jnp.stack([pg['bg_vec'] for pg in all_pgrid])
    batched_sp_a = tree_stack([pg['sp_a'] for pg in all_pgrid])
    batched_sp_opacity = tree_stack([pg['sp_opacity'] for pg in all_pgrid])
    batched_sp_cs2 = tree_stack([pg['sp_cs2'] for pg in all_pgrid])
    batched_sp_vis = tree_stack([pg['sp_vis'] for pg in all_pgrid])
    batched_sp_exptau = tree_stack([pg['sp_exptau'] for pg in all_pgrid])
    batched_logrhonu = tree_stack([pg['logrhonu_spline'] for pg in all_pgrid])
    batched_logpnu = tree_stack([pg['logpnu_spline'] for pg in all_pgrid])
    batched_tau0 = jnp.array([float(pg['tau0']) for pg in all_pgrid])
    batched_tau_star = jnp.array([float(th['tau_star']) for th in all_thermo])
    batched_grhornomass = jnp.array([float(bg['grhornomass']) for bg in all_bg])
    batched_grhob = jnp.array([float(bg['grhob']) for bg in all_bg])
    batched_grhoc = jnp.array([float(bg['grhoc']) for bg in all_bg])
    batched_grho_rad = jnp.array([float(pg['grho_rad']) for pg in all_pgrid])
    batched_A_s = jnp.array([p['A_s'] for p in param_list])
    batched_n_s = jnp.array([p['n_s'] for p in param_list])
    batched_n_run = jnp.array([p.get('n_run', 0.0) for p in param_list])

    k_pivot = params0['k_pivot']
    T_cmb = params0['T_cmb']

    # Force massive nu perturbations if any cosmology has mnu > 0
    has_massive_nu_pert = any(p.get('mnu', 0.0) > 0 for p in param_list)

    # --- 6. vmap the inner pipeline ---
    def _single(bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
                tau0, tau_star, grhornomass, grhob, grhoc, grho_rad,
                logrhonu_spline, logpnu_spline, A_s, n_s, n_run):
        out = _compute_cls_inner(
            k_arr_jax, tau_out_jax, k_fine_jax, lnk_fine,
            bg_vec, sp_a, sp_opacity, sp_cs2, sp_vis, sp_exptau,
            tau0, tau_star, grhornomass, grhob, grhoc, grho_rad,
            jl_tab_jax, jl1_tab_jax, djl_tab_jax, djl1_tab_jax,
            ells_compute_jax,
            x0_tab, inv_dx_tab, n_x_tab, bessel_dx,
            A_s, n_s, k_pivot, T_cmb,
            ells_all_f,
            use_rodas5=use_rodas5, solver_name=solver_name, logrhonu_spline=logrhonu_spline,
            logpnu_spline=logpnu_spline,
            has_massive_nu_pert=has_massive_nu_pert,
            rtol=rtol, atol=atol, max_steps=max_steps,
            lmax=lmax, n_run=n_run, return_status=True)
        # drop sources_weyl (7th output); the worst status over the k-modes of this cosmology
        return (*out[:6], jnp.max(out[7]))

    _vprint(f"Running vmapped pipeline ({batch_size} cosmologies)...")
    t0 = _time.time()
    # vmap over all per-cosmology inputs
    Dl_TT, Dl_EE, Dl_TE, Dl_pp, Delta_T, Delta_E, _ode_status = jax.vmap(_single)(
        batched_bg_vec, batched_sp_a, batched_sp_opacity, batched_sp_cs2,
        batched_sp_vis, batched_sp_exptau,
        batched_tau0, batched_tau_star,
        batched_grhornomass, batched_grhob, batched_grhoc,
        batched_grho_rad,
        batched_logrhonu, batched_logpnu,
        batched_A_s, batched_n_s, batched_n_run)
    Dl_TT.block_until_ready()
    t1 = _time.time()
    _vprint(f"  Pipeline complete in {t1-t0:.1f}s")

    return {
        'ells': ell_out,
        'Dl_TT': Dl_TT,
        'Dl_EE': Dl_EE,
        'Dl_TE': Dl_TE,
        'Dl_pp': Dl_pp,
        # (batch,) float64: 0.0 complete, 1.0 max_steps reached, 2.0 step size too small, 3.0 other failure (the worst over
        # the k-modes and the recombination solve of each cosmology). The batch never raises: a failed row is NaN.
        'solver_status': jnp.maximum(_ode_status.astype(jnp.float64),
                                     jnp.array([float(th.get('solver_status', 0.0)) for th in all_thermo])),
    }
