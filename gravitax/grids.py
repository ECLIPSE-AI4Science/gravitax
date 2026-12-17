"""Non-uniform node placement for the wavenumber and conformal-time axes.

Nodes are laid out by equidistributing the interpolation error: the local node
density follows the cube root of a curvature-like weight, so stretches where the
integrand bends sharply receive more points than smooth ones.
"""

from typing import NamedTuple

import numpy as np


_CUBE_ROOT = 1.0 / 3.0


def _gaussian_bump(x, centre, width):
    """Unit-height Gaussian exp(-0.5 z^2) with z = (x - centre) / width."""
    z = (x - centre) / width
    return np.exp(-0.5 * z ** 2)


def _damped_primordial(k, thermo, params):
    """Tilted primordial power k^(n_s + 2) times the small-scale damping cutoff."""
    tilted = k ** (params['n_s'] + 2)
    cutoff = np.exp(-0.5 * (k / thermo['k_D']) ** 2)
    return tilted * cutoff


def _cube_root_density(weight, floor_fraction):
    """Node density (weight + floor)^(1/3), the floor being a fraction of the peak weight."""
    peak = np.max(weight)
    return (weight + floor_fraction * peak) ** _CUBE_ROOT


def _ode_density(k, bg, thermo, params, acoustic):
    """Density for the source-evolution nodes: acoustic or smooth curvature, whichever is larger."""
    damped = _damped_primordial(k, thermo, params)
    kr = k * thermo['r_s']
    smooth = kr ** 2 / bg['tau_eq'] ** 2
    larger = np.maximum(acoustic, smooth)
    return _cube_root_density(larger * damped, 0.005)


def _invert_cumulative(density, axis, step, n_out):
    """Return n_out points of `axis` at equal increments of the normalised running integral of `density`."""
    cumulative = np.cumsum(density)
    running = cumulative * step
    running = running - running[0]
    running = running / running[-1]
    return np.interp(np.linspace(0, 1, n_out), running, axis)


class _KNodeDefaults(NamedTuple):
    """Default settings of `place_k_nodes`."""
    k_range: tuple = (1e-5, 0.5)
    ell_range: tuple = (2, 2500)
    n_ell_samples: int = 30
    n_mesh: int = 5000


class _TauNodeDefaults(NamedTuple):
    """Default settings of `place_tau_nodes`; an open upper end means the present-day time."""
    tau_range: tuple = (1.0, None)
    n_mesh: int = 10000


K_NODE_DEFAULTS = _KNodeDefaults()
TAU_NODE_DEFAULTS = _TauNodeDefaults()

#: Values accepted for the `purpose` argument of `place_k_nodes`.
K_PURPOSES = ("envelope", "acoustic", "acoustic_logk")


def place_k_nodes(
        *, purpose, n_nodes, bg, thermo, params,
        k_range=K_NODE_DEFAULTS.k_range,
        ell_range=K_NODE_DEFAULTS.ell_range,
        n_ell_samples=K_NODE_DEFAULTS.n_ell_samples,
        n_mesh=K_NODE_DEFAULTS.n_mesh):
    """Place wavenumber nodes so that the interpolation error is spread evenly.

    All arguments are keyword-only.

    Parameters
    ----------
    purpose : str
        "envelope"      weights follow the visibility envelope of a set of
                        multipoles; meant for the fine k grid of the C_ell integral.
        "acoustic"      weights follow the acoustic curvature; meant for the k nodes
                        at which the source evolution is solved.
        "acoustic_logk" the "acoustic" density plus a constant share per unit ln k,
                        which keeps the high-k end dense enough for later
                        interpolation of the sources onto a finer grid.
    n_nodes : int
        Number of k nodes returned.
    bg : dict
        Background quantities (tau0, tau_eq).
    thermo : dict
        Thermodynamic quantities (r_s, k_D, delta_tau_rec, tau_star).
    params : dict
        Cosmological parameters (n_s).
    k_range : (float, float)
        Smallest and largest node; both are returned exactly.
    ell_range : (int, int)
        Multipole span used by the "envelope" purpose.
    n_ell_samples : int
        Number of geometrically spaced multipoles sampled inside `ell_range`.
    n_mesh : int
        Size of the ln k mesh on which the cumulative density is inverted.
    """
    k_lo, k_hi = k_range
    ell_lo, ell_hi = ell_range
    ln_k = np.linspace(np.log(k_lo), np.log(k_hi), n_mesh)
    k = np.exp(ln_k)

    inv_rs = 1.0 / thermo['r_s']
    acoustic = inv_rs ** 2

    if purpose == "envelope":
        damped = _damped_primordial(k, thermo, params)
        inv_width = 1.0 / thermo['delta_tau_rec']
        chi_ls = bg['tau0'] - thermo['tau_star']
        sampled = np.geomspace(ell_lo, ell_hi, n_ell_samples)
        multipoles = np.unique(sampled.astype(int))
        curv_floor = np.maximum(acoustic, inv_width ** 2)
        weight = np.zeros_like(k)
        for ell in multipoles:
            window = _gaussian_bump(k, ell / chi_ls, 3.0 * inv_width)
            weight += (curv_floor * window) * damped
        density = _cube_root_density(weight, 1e-6)
    elif purpose == "acoustic_logk":
        # Take the "acoustic" density and add the same constant at every ln k
        # node. The constant totals half of the base density, i.e. one third of
        # the final budget.
        base = _ode_density(k, bg, thermo, params, acoustic)
        share = 0.5 * np.sum(base)
        density = base + share / len(ln_k)
    elif purpose == "acoustic":
        density = _ode_density(k, bg, thermo, params, acoustic)
    else:
        raise ValueError(f"place_k_nodes purpose must be one of {K_PURPOSES}, got {purpose!r}")

    ln_nodes = _invert_cumulative(density, ln_k, ln_k[1] - ln_k[0], n_nodes)
    nodes = np.exp(ln_nodes)
    nodes[0] = k_lo
    nodes[-1] = k_hi
    return nodes


def place_tau_nodes(
        *, n_nodes, k_top, bg, thermo,
        tau_range=TAU_NODE_DEFAULTS.tau_range,
        n_mesh=TAU_NODE_DEFAULTS.n_mesh):
    """Place conformal-time nodes for the line-of-sight integral.

    All arguments are keyword-only.

    Parameters
    ----------
    n_nodes : int
        Number of time nodes returned.
    k_top : float
        Largest wavenumber; sets how finely the acoustic oscillations of the
        source must be resolved around recombination.
    bg : dict
        Background quantities (tau0); read only when the upper end of
        `tau_range` is None.
    thermo : dict
        Thermodynamic quantities (tau_star, delta_tau_rec, r_s,
        tau_reion, delta_tau_reion).
    tau_range : (float, float or None)
        First and last node; None for the last means the present-day time.
    n_mesh : int
        Size of the time mesh on which the cumulative density is inverted.

    The weight is the sum of a recombination part (a narrow peak where the
    visibility function lives, and a wider one that follows the acoustic
    pattern of the sources), a reionization part, and a smooth late-time
    lensing and integrated-Sachs-Wolfe part.
    """
    tau_lo, tau_hi = tau_range
    if tau_hi is None:
        tau_hi = bg['tau0']

    tau = np.linspace(tau_lo, tau_hi, n_mesh)
    tau_star = thermo['tau_star']
    width_rec = thermo['delta_tau_rec']

    # Recombination: a narrow peak on the visibility function, and a wider one
    # on the acoustic pattern of the sources (its amplitude grows with k_top).
    peak_rec = _gaussian_bump(tau, tau_star, width_rec)
    peak_acoustic = _gaussian_bump(tau, tau_star, thermo['r_s'])
    rec_term = peak_rec / width_rec ** 2
    acoustic_term = peak_acoustic * (k_top / np.sqrt(3.0)) ** 2
    weight = rec_term + acoustic_term

    # Reionization: one more bump, centred on the reionization time.
    peak_reion = _gaussian_bump(tau, thermo['tau_reion'], thermo['delta_tau_reion'])
    weight = weight + 0.3 * peak_reion / thermo['delta_tau_reion'] ** 2

    # Late-time lensing / integrated-Sachs-Wolfe kernel in comoving distance
    # chi = tau_hi - tau; it peaks near half the distance to last scattering.
    chi = tau_hi - tau
    chi_ls = tau_hi - tau_star
    numerator = chi * np.maximum(chi_ls - chi, 0.0)
    denominator = chi_ls * chi + 1e-30
    lens = np.where(chi > 1.0, numerator / denominator, 0.0)
    lens_norm = np.max(lens) + 1e-30
    weight = weight + 0.1 * np.max(weight) * lens / lens_norm

    density = _cube_root_density(weight, 0.005)
    nodes = _invert_cumulative(density, tau, tau[1] - tau[0], n_nodes)
    nodes[0] = tau_lo
    nodes[-1] = tau_hi
    return nodes


#: Smallest multipole this grid may start at. C_ell is evaluated from the quadrupole on this
#: path (the spline target is ``arange(2, ell_max+1)``), so an explicit axis
#: starts at ell >= 2.
ELLMIN_COMPUTE = 2


def validate_explicit_ells(ells, ell_max):
    """Validate a caller-supplied multipole axis and return it as an owned int64 copy.

    Raises ``ValueError`` with the reason. Requirements:

    * strictly increasing integers — the LOS knots are spline abscissae, and a repeated or
      out-of-order knot makes the cubic spline in ``assembly.py`` ill-posed;
    * every value >= ``ELLMIN_COMPUTE`` (2);
    * at least 4 knots — a cubic spline needs them;
    * ``max(ells) >= ell_max`` — so that the spline does not extrapolate past its last knot.
    """
    a = np.asarray(ells)
    if a.ndim != 1:
        raise ValueError(
            f"explicit ell axis must be 1-D, got shape {a.shape}")
    if a.size < 4:
        raise ValueError(
            f"explicit ell axis has {a.size} knot(s); C_ell is cubic-splined from these knots "
            f"(assembly.py), which needs at least 4")
    if not np.all(np.isfinite(np.asarray(a, dtype=float))):
        raise ValueError("explicit ell axis contains an invalid value")
    f = np.asarray(a, dtype=float)
    if not np.all(f == np.rint(f)):
        raise ValueError("explicit ell axis must be integer multipoles")
    out = np.rint(f).astype(np.int64)
    if not np.all(np.diff(out) > 0):
        bad = int(np.argmin(np.diff(out)))
        raise ValueError(
            f"explicit ell axis must be STRICTLY INCREASING (spline abscissae); it is not at "
            f"position {bad}: {int(out[bad])} then {int(out[bad + 1])}")
    if int(out[0]) < ELLMIN_COMPUTE:
        raise ValueError(
            f"explicit ell axis starts at ell={int(out[0])}; this solver evaluates C_ell from "
            f"ell={ELLMIN_COMPUTE} (the spline target is arange(2, ell_max+1)). An axis "
            f"that includes the monopole/dipole must have them removed by the caller")
    if int(out[-1]) < int(ell_max):
        raise ValueError(
            f"explicit ell axis stops at ell={int(out[-1])} below ell_max={int(ell_max)}, so "
            f"C_ell in ({int(out[-1])}, {int(ell_max)}] would be EXTRAPOLATED off the end of the "
            f"spline. Every shipped scheme reaches ell_max; pass ell_max={int(out[-1])} or extend the axis")
    return out


_SEG_NAME = __import__("re").compile(r"seg_(\d+)_(\d+)_(\d+)(?:_h(\d+)s(\d+))?")


def seg_knots(ell_max, a, b, c, head=None, s_head=None, top=2500):
    """Segmented line-of-sight multipole knots.

    Spacing a on [2, 100), b on [100, 500), c on [500, t] with t = min(ell_max, top), plus t itself. With head = H, every
    l from 2 to H - 1 and spacing s_head on [H, 100) replace the spacing a below 100. Without head this is
    'seg_A_B_C' (seg_6_12_20 = 152 knots at l 2500). The head places a knot at every low l, which resolves the EE
    reionization bump:
    seg_6_12_20 with head 30, s_head 3 has 187 knots, seg_6_12_16 with them 212. Knots above `top` are the caller's.
    """
    t = min(int(ell_max), int(top))
    if head is None:
        lo = np.arange(2, 100, a)
    else:
        lo = np.concatenate([np.arange(2, int(head)), np.arange(int(head), 100, s_head)])
    e = np.unique(np.concatenate([lo, np.arange(100, 500, b), np.arange(500, t + 1, c), [t]]))
    return e[e <= t].astype(np.int64)


def nyquist_step(chi_max, fraction=0.92):
    """The fine-k step [1/Mpc] that keeps the k integrals of the C_l alias-free for every distance up to chi_max.

    The transfer function of a multipole, Theta_l(k) = int dchi S(k, chi) j_l(k chi), oscillates in k with angular
    frequencies up to about chi (the Bessel function's own phase, k chi), so Theta_l^2 reaches 2 (chi + r_s + the
    visibility width) in the frequency of k. A trapezoid sum on nodes of spacing h reproduces the integral up to the
    spectrum of the integrand at 2 pi / h and its multiples (Poisson summation), so it is exact to the level of the
    envelope's tail once 2 pi / h lies beyond that band: h < pi / (chi + r_s + width). The fraction 0.92 keeps
    2 pi / h about 8 % above 2 chi, a margin of several hundred Mpc beyond the sound horizon and the visibility width."""
    return float(fraction) * np.pi / float(chi_max)


def kfine_trapezoid(k_min, k_max, step, k_turn=0.01, n_nodes=None):
    """Nodes and weights of an alias-free fine-k quadrature: a trapezoid rule uniform in u = k + k_turn ln k.

    Above k ~ k_turn the nodes are uniform in k with spacing about `step` (the trapezoid then integrates the
    oscillation of Theta_l^2 in k, period pi / chi, to its mean: see nyquist_step); below it the spacing goes over
    to step / k_turn in ln k, where the low multipoles' integrands are smooth in ln k. u is smooth and monotonic
    (du/dk = 1 + k_turn / k), so the map adds no kink. The step is shrunk slightly so that the nodes end exactly at
    k_min and k_max. Returns (k, w): ascending nodes and the trapezoid weights in ln k, such that
    sum_i w_i f(k_i) approximates int f dln k (the end weights are halved). n_nodes (default None) fixes the node count
    instead (the step follows; e.g. a multiple of the line of sight's fine-k chunk, which pads the last chunk otherwise)."""
    k_min, k_max, step, k_turn = float(k_min), float(k_max), float(step), float(k_turn)
    if not (0.0 < k_min < k_max and step > 0.0 and k_turn > 0.0):
        raise AssertionError((k_min, k_max, step, k_turn))
    u = lambda k: k + k_turn * np.log(k)
    u0, u1 = u(k_min), u(k_max)
    n = int(np.ceil((u1 - u0) / step)) if n_nodes is None else int(n_nodes) - 1
    if not (n >= 2):
        raise AssertionError(n)
    u_span = u1 - u0
    du = u_span / n
    ut = u0 + du * np.arange(n + 1)
    lo, hi = np.full(n + 1, np.log(k_min)), np.full(n + 1, np.log(k_max))
    for _ in range(80):                                  # u is increasing: bisection in ln k to the last bit
        mid = 0.5 * (lo + hi)
        up = u(np.exp(mid)) < ut
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    k = np.exp(0.5 * (lo + hi))
    k[0], k[-1] = k_min, k_max
    c = np.full(n + 1, 1.0)
    c[0] = c[-1] = 0.5
    return k, c * du / (k + k_turn)                      # dln k / du = 1 / (k + k_turn)


def kfine_from_rule(rule, chi_max, k_min, k_max):
    """(k, w) of the fine-k rule string RULE (e2e_kernel's E2E_KFINE_RULE): 'trapu:STEP[:K_TURN[:K_MAX]]'.
    STEP is the node spacing in 1/Mpc, or 'nyqF': F * pi / chi_max (nyquist_step; chi_max = the largest distance of
    the chi grid, an upper bound on every last-scattering distance of the box), or 'nN': exactly N nodes (a multiple
    of the fine-k chunk wastes no padded work; the implied F is chi_max * step / pi, see kfine_nyquist_fraction). K_TURN defaults to 0.01 /Mpc; K_MAX
    to k_max (the last ODE node), a smaller value cuts the quadrature below it (the interpolation from the ODE nodes
    covers any k up to k_max)."""
    parts = str(rule).split(":")
    if parts[0] != "trapu" or not 2 <= len(parts) <= 4:
        raise ValueError(f"fine-k rule {rule!r}: expected 'trapu:STEP[:K_TURN[:K_MAX]]'")
    n_nodes = None
    if parts[1].startswith("nyq"):
        step = nyquist_step(chi_max, float(parts[1][3:]))
    elif parts[1].startswith("n"):
        n_nodes, step = int(parts[1][1:]), 1.0
    else:
        step = float(parts[1])
    k_turn = float(parts[2]) if len(parts) > 2 and parts[2] else 0.01
    k_hi = float(parts[3]) if len(parts) > 3 and parts[3] else float(k_max)
    if not float(k_min) < k_hi <= float(k_max) * (1.0 + 1e-12):
        raise ValueError(f"fine-k rule {rule!r}: K_MAX {k_hi} outside ({k_min}, {k_max}]")
    return kfine_trapezoid(k_min, min(k_hi, float(k_max)), step, k_turn, n_nodes=n_nodes)


def kfine_nyquist_fraction(k, chi_max):
    """The largest local node spacing in k of the grid K, in units of pi / chi_max (below 1: alias-free by the criterion
    of nyquist_step)."""
    return float(np.max(np.diff(np.asarray(k)))) * float(chi_max) / np.pi


def build_ells_compute(ell_max, scheme="ours"):
    """Sparse multipole 'knot' grid for the LOS transfer integral.

    C_ell is cubic-splined from these knots to all integer ell, so the knot density trades LOS cost
    (linear in the count) against spline accuracy.  ellmin is fixed at 2.

    scheme='ours'  : segmented grid (Delta=1 below 100, 2 to 500, 4 above)
                     -> 799 knots at ell_max=2500.  The default of this function (compute_cls itself defaults to 'mid').
    scheme='mid'   : intermediate density (every l below 30, Delta=2 to 100, 4 to 500, 8 above)
                     -> 414 knots at ell_max=2500, about half the knots of 'ours' and so about half the LOS cost.

    ``scheme`` may also be an EXPLICIT multipole array (list / tuple / ndarray), validated by
    ``validate_explicit_ells`` and returned as an owned int64 copy; ``ell_sampling`` enters
    ``compute_cls`` at one site, and everything downstream follows that array. The Bessel tables are
    cached under a key that is the ell tuple itself, and the knot-to-every-integer-ell spline picks its
    method from the mean knot spacing (``_interp_cl_to_all_ell``). ``ellmin`` is 2 and
    ``max(ells) >= ell_max`` is required.
    """
    if not isinstance(scheme, str):
        # An explicit array is handled before the named schemes.
        return validate_explicit_ells(scheme, ell_max)
    _seg = _SEG_NAME.fullmatch(scheme)
    if _seg is not None:
        # The segmented names of the GPU route, so compute_cls takes the same knot set
        # by name: seg_A_B_C[_hHsS] via seg_knots up to 2500, then 'mid''s knots above 2500 (spacing 8 to ell_max).
        a, b, c = (int(x) for x in _seg.groups()[:3])
        head, s_head = (None, None) if _seg.group(4) is None else (int(_seg.group(4)), int(_seg.group(5)))
        e = seg_knots(ell_max, a, b, c, head=head, s_head=s_head)
        if ell_max > 2500:
            hi = np.asarray(build_ells_compute(ell_max, "mid"))
            e = np.concatenate([e, hi[hi > 2500]])
        return e.astype(np.int64)
    if scheme == "ours":
        ells = np.unique(np.concatenate([
            np.arange(2, 100, 1),
            np.arange(100, 500, 2),
            np.arange(500, 1000, 4),
            np.arange(1000, ell_max + 1, 4),
            np.array([ell_max]),
        ]))
        return ells[ells <= ell_max]
    if scheme == "mid":
        ells = np.unique(np.concatenate([
            np.arange(2, 30, 1),         # every l below 30
            np.arange(2, 100, 2),
            np.arange(100, 500, 4),
            np.arange(500, ell_max + 1, 8),
            np.array([ell_max]),
        ]))
        return ells[ells <= ell_max]
    if scheme == "mid2":
        # ~296 knots: the LOS-minimal scheme (step 12 above 500).
        ells = np.unique(np.concatenate([
            np.arange(2, 100, 2),
            np.arange(100, 500, 5),
            np.arange(500, ell_max + 1, 12),
            np.array([ell_max]),
        ]))
        return ells[ells <= ell_max]
    raise ValueError(
        f"ell_sampling/scheme must be one of 'ours', 'mid', 'mid2', a 'seg_A_B_C' name, or an explicit "
        f"array of multipoles, got {scheme!r}")
