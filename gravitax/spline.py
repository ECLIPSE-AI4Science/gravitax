"""Cubic and linear interpolating splines in JAX.

References: C. de Boor, *A Practical Guide to Splines* (2001), and R. L. Burden and J. D. Faires, *Numerical Analysis* (9th edition, 2011); cyclic reduction after Hockney (1965) and Hockney and Jesshope (1981).

Public names
------------
``CubicSpline``           natural cubic spline on arbitrary strictly ascending knots.
``UniformCubicSpline``    the same spline, with an O(1) interval lookup for uniformly spaced knots.
``UniformLinearSpline``   piecewise-linear interpolation on uniformly spaced knots.
``LogTauUniformSpline``   a positive quantity interpolated as ln(value) against u = ln(tau).
``tree_stack``            stack same-sized splines into one batched spline, for ``jax.vmap``.

Module switches (read when a spline is built or evaluated; under ``jax.jit`` the value seen at trace
time is compiled in):
``_SEARCH``      ``method=`` passed to ``jnp.searchsorted`` ('scan' or 'scan_unrolled'), or 'near_uniform': no search, the
                 interval from the knot spacing plus 5 comparisons (``_near_uniform_searchsorted``), the same index as
                 searchsorted ONLY for knots that are uniform to well under one spacing; meant for the scoped use of
                 ``search_method`` (the reionization quadrature's ln rho_nu spline, thermodynamics._REION_LOOPFREE).
``_UNIFORM_S``   how ``UniformCubicSpline`` gets its second derivatives ('tridiagonal' or 'toeplitz').
``_TRIDIAG``     how the tridiagonal system is solved: 'lax' (default, ``jax.lax.linalg.tridiagonal_solve``) or 'pcr'
                 (parallel cyclic reduction in array operations, opt-in): it solves the whole batch in array
                 operations, which suits ``jax.vmap`` over splines with different knots on GPU.

Mathematics
-----------
Knots x_0 < ... < x_{n-1}, values y_i, spacings h_i = x_{i+1} - x_i, second derivatives S_i = s''(x_i).

Piece i (x_i <= x <= x_{i+1}), with t = (x - x_i)/h_i, A = 1 - t, B = t:

    s(x)  = A y_i + B y_{i+1} + ((A^3 - A) S_i + (B^3 - B) S_{i+1}) h_i^2 / 6.

This is the cubic whose second derivative is linear between S_i and S_{i+1} (since d^2/dx^2 of
(A^3 - A) h^2/6 is A, and of (B^3 - B) h^2/6 is B) and which takes the values y_i, y_{i+1} at the ends
(A^3 - A and B^3 - B vanish at t = 0 and t = 1). With dA/dx = -1/h and dB/dx = 1/h,

    s'(x) = (y_{i+1} - y_i)/h_i + ((3B^2 - 1) S_{i+1} - (3A^2 - 1) S_i) h_i / 6.

Continuity of s' at an interior knot x_i (left limit from piece i-1 at B = 1, right limit from piece i
at A = 1) gives, for i = 1..n-2,

    h_{i-1} S_{i-1} + 2 (h_{i-1} + h_i) S_i + h_i S_{i+1} = 6 ((y_{i+1} - y_i)/h_i - (y_i - y_{i-1})/h_{i-1}),

and the natural end conditions are S_0 = S_{n-1} = 0. The matrix is symmetric, tridiagonal and strictly
diagonally dominant, so the system has a unique solution. It is solved with
``jax.lax.linalg.tridiagonal_solve``, which has derivative rules.

Integral of piece i from x_i to x (substitute dx = h dt; the antiderivatives of A^3 - A and B^3 - B in t
that vanish at t = 0 are -t^2 (2 - t)^2 / 4 and t^2 (t^2 - 2) / 4):

    int_{x_i}^{x} s = h_i [ y_i t (1 - t/2) + y_{i+1} t^2/2
                            + (h_i^2/24) ( -S_i t^2 (2 - t)^2 + S_{i+1} t^2 (t^2 - 2) ) ].

At t = 1 this is the whole-piece integral h_i (y_i + y_{i+1})/2 - h_i^3 (S_i + S_{i+1})/24.

Uniform knots, spacing dx: dividing row i by dx gives the constant system

    S_{i-1} + 4 S_i + S_{i+1} = (6/dx^2)(y_{i+1} - 2 y_i + y_{i-1}),   i = 1..m,  m = n - 2,  S_0 = S_{m+1} = 0.

Write it as T u = f with T = tridiag(1, 4, 1) of size m. On the infinite lattice the Green's function of
u_{j-1} + 4 u_j + u_{j+1} = delta_{j,l} is G(j, l) = c r^|j-l|, where r = sqrt(3) - 2 is the root of
r^2 + 4 r + 1 = 0 with |r| < 1 (so r^k solves the homogeneous recurrence) and c = 1/(4 + 2r) = 1/(2 sqrt 3)
fixes the jump at j = l. The finite system imposes u_0 = u_{m+1} = 0. Reflecting the source at both
ends (method of images) gives the exact inverse as an absolutely convergent series,

    (T^{-1})_{jl} = c sum_k [ r^|j - l + 2k(m+1)| - r^|j + l + 2k(m+1)| ],   1 <= j, l <= m,

and keeping one image per end,

    (T^{-1})_{jl} = c [ r^|j-l| - r^(j+l) - r^(2(m+1) - j - l) ] + O(|r|^(m+1)).

For m > 120 the dropped terms are below 1e-69. The direct term is a convolution, truncated at |k| <= 30
taps (|r|^30 = 7e-18 < 1e-17); the two image terms are rank-one corrections c r^(p+1) r^(q+1) between the
first 31 entries (p, q = distance from the left end, 0-based) and likewise for the last 31. All steps
are elementwise array operations: no loop over knots.
"""

import contextlib
import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

__all__ = [
    "CubicSpline",
    "UniformCubicSpline",
    "UniformLinearSpline",
    "LogTauUniformSpline",
    "tree_stack",
]

# ---------------------------------------------------------------------------------------------------
# Module-level switches
# ---------------------------------------------------------------------------------------------------
_SEARCH = "scan"  # method= for jnp.searchsorted; 'scan_unrolled' gives identical indices; 'near_uniform' (uniform knots only)


@contextlib.contextmanager
def search_method(method):
    """_SEARCH = method while the block traces (evaluations traced inside it compile with it); restored after."""
    global _SEARCH
    old, _SEARCH = _SEARCH, method
    try:
        yield
    finally:
        _SEARCH = old


def _near_uniform_searchsorted(xp, x, side="left", r=2):
    """jnp.searchsorted(xp, x, side) without a loop for knots xp uniform to well under one spacing w: guess
    g = floor((x - xp[0]) / w), then count the knots of indices g - r + 1 .. g + r + 1 that lie below x (side 'left': xp < x;
    'right': xp <= x). Exact (the same index as searchsorted) while every knot is within (r - 1) w of its uniform position."""
    n = xp.shape[0]
    w = (xp[n - 1] - xp[0]) / (n - 1)
    g = jnp.clip(jnp.floor((x - xp[0]) / w), -1.0, float(n)).astype(jnp.int32)
    start = jnp.clip(g - r + 1, 0, n)
    j = start[..., None] + jnp.arange(2 * r + 1, dtype=jnp.int32)
    v = xp[jnp.minimum(j, n - 1)]
    below = (v < x[..., None]) if side == "left" else (v <= x[..., None])
    return start + jnp.sum((j < n) & below, axis=-1, dtype=jnp.int32)
_UNIFORM_S = "tridiagonal"  # 'tridiagonal' (default) or 'toeplitz' (used only when n - 2 > 120)
_TRIDIAG = "lax"  # 'lax' (default) or 'pcr' (parallel cyclic reduction, see _pcr_tridiagonal_solve)

# Constants of the inverse of tridiag(1, 4, 1) (see the module docstring).
_TOEPLITZ_MIN_INTERIOR = 120  # 'toeplitz' applies only when n - 2 exceeds this
_TOEPLITZ_R = math.sqrt(3.0) - 2.0
_TOEPLITZ_C = 1.0 / (2.0 * math.sqrt(3.0))
_TOEPLITZ_TAPS = 30  # kernel taps on each side of the centre: |r|^30 < 1e-17
_TOEPLITZ_EDGE = 31  # entries touched by each end (image) correction
_TOEPLITZ_KERNEL = _TOEPLITZ_C * _TOEPLITZ_R ** np.abs(np.arange(-_TOEPLITZ_TAPS, _TOEPLITZ_TAPS + 1))
_TOEPLITZ_EDGE_VEC = _TOEPLITZ_R ** np.arange(1, _TOEPLITZ_EDGE + 1)  # r^(p+1), integer powers


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------
def _f64(a):
    return jnp.asarray(a, dtype=jnp.float64)


def _gather(arr, idx):
    # idx is always clipped to a valid range before this is called.
    return arr.at[idx].get(mode="promise_in_bounds")


def _prepare_knots(x, y):
    x = _f64(x)
    y = _f64(y)
    if x.ndim != 1:
        raise ValueError(f"knots must be 1-D, got shape {x.shape}")
    if x.shape[0] < 2:
        raise ValueError(f"need at least 2 knots, got {x.shape[0]}")
    if y.shape != x.shape:
        raise ValueError(f"values shape {y.shape} must equal knots shape {x.shape}")
    return x, y


def _shift(a, s, fill):
    """a shifted by s rows along axis 0 (s > 0: row j takes row j - s; s < 0: row j takes row j - s), the rows that
    fall outside filled with ``fill``."""
    pad = jnp.full((abs(s),) + a.shape[1:], fill, dtype=a.dtype)
    return jnp.concatenate([pad, a[:-s]], axis=0) if s > 0 else jnp.concatenate([a[-s:], pad], axis=0)


def _pcr_tridiagonal_solve(dl, d, du, rhs):
    """Solve the tridiagonal system (dl[j] x[j-1] + d[j] x[j] + du[j] x[j+1] = rhs[j], dl[0] = du[m-1] = 0) by parallel
    cyclic reduction (standard numerical analysis: cyclic reduction, Hockney 1965; its parallel form, Hockney
    and Jesshope 1981). Step s = 1, 2, 4, ... eliminates the couplings at distance s from every row at once:

        alpha_j = -dl_j / d_{j-s},  gamma_j = -du_j / d_{j+s},
        dl_j <- alpha_j dl_{j-s},   du_j <- gamma_j du_{j+s},
        d_j  <- d_j + alpha_j du_{j-s} + gamma_j dl_{j+s},
        rhs_j <- rhs_j + alpha_j rhs_{j-s} + gamma_j rhs_{j+s},

    with the identity row (dl = du = rhs = 0, d = 1) outside 0..m-1. After ceil(log2 m) steps every row is decoupled and
    x_j = rhs_j / d_j. Every step is elementwise array work: no loop over rows, and under ``jax.vmap`` one set of array
    operations for the whole batch. For the strictly diagonally dominant spline matrix no pivoting is needed. rhs (m, k)."""
    a, b, c, f = dl, d, du, rhs
    m = b.shape[0]
    s = 1
    while s < m:
        a_m, b_m, c_m, f_m = _shift(a, s, 0.0), _shift(b, s, 1.0), _shift(c, s, 0.0), _shift(f, s, 0.0)
        a_p, b_p, c_p, f_p = _shift(a, -s, 0.0), _shift(b, -s, 1.0), _shift(c, -s, 0.0), _shift(f, -s, 0.0)
        alpha, gamma = -a / b_m, -c / b_p
        a, c, b, f = (alpha * a_m, gamma * c_p, b + alpha * c_m + gamma * a_p,
                      f + alpha[:, None] * f_m + gamma[:, None] * f_p)
        s *= 2
    return f / b[:, None]


def _natural_second_derivatives(x, Y):
    """Second derivatives at the knots of the natural cubic splines through the columns of Y.

    x: (n,) knots; Y: (n, k) values, one spline per column. Returns S: (n, k), with S[0] = S[n-1] = 0.
    All k right-hand sides go through one ``tridiagonal_solve`` call.
    """
    n = x.shape[0]
    k = Y.shape[1]
    if n <= 2:
        return jnp.zeros((n, k), dtype=jnp.float64)
    h = x[1:] - x[:-1]  # (n-1,)
    slopes = (Y[1:] - Y[:-1]) / h[:, None]  # (n-1, k)
    rhs = 6.0 * (slopes[1:] - slopes[:-1])  # (n-2, k): rows i = 1..n-2
    zero = jnp.zeros((1,), dtype=jnp.float64)
    off = h[1:-1]  # coupling h_i between interior unknowns i and i+1
    dl = jnp.concatenate([zero, off])  # dl[j] = A[j, j-1], dl[0] = 0
    du = jnp.concatenate([off, zero])  # du[j] = A[j, j+1], du[m-1] = 0
    d = 2.0 * (h[:-1] + h[1:])
    # The solver (_TRIDIAG; the GPU settings choose 'pcr' through GX_TRIDIAG). Parallel cyclic reduction does not pivot, so it needs a
    # diagonally dominant matrix. Row j of the natural-spline matrix has diagonal 2 (h_i + h_(i+1)) and off-diagonals h_i and h_(i+1):
    # |d| - |dl| - |du| = h_i + h_(i+1) = |d| / 2, a dominance margin of 1/2 in every row, for any knot spacing (the first and last
    # rows have one off-diagonal and a larger margin). Each reduction step keeps the matrix diagonally dominant, so the solve needs no
    # pivot and its error stays at round-off (on the derivative route's solves: smallest margin 0.5, largest relative residual 1.3e-15).
    if _TRIDIAG == "lax":
        s_int = jax.lax.linalg.tridiagonal_solve(dl, d, du, rhs)
    elif _TRIDIAG == "pcr":
        s_int = _pcr_tridiagonal_solve(dl, d, du, rhs)
    else:
        raise ValueError(f"_TRIDIAG must be 'lax' or 'pcr', got {_TRIDIAG!r}")
    pad = jnp.zeros((1, k), dtype=jnp.float64)
    return jnp.concatenate([pad, s_int, pad], axis=0)


def _toeplitz_second_derivatives(Y, dx):
    """Uniform-knot second derivatives from the exact inverse of tridiag(1, 4, 1) (needs n - 2 > 120).

    Y: (n, k) values; dx: the exact uniform spacing (x[-1] - x[0]) / (n - 1). Returns S: (n, k).
    """
    n, k = Y.shape
    m = n - 2
    f = (6.0 / (dx * dx)) * (Y[2:] - 2.0 * Y[1:-1] + Y[:-2])  # (m, k)
    # Direct term: truncated convolution with c r^|k|, f taken as zero outside 0..m-1.
    taps = _TOEPLITZ_TAPS
    fp = jnp.pad(f, ((taps, taps), (0, 0)))
    u = jnp.zeros_like(f)
    order = np.argsort(-np.abs(np.arange(-taps, taps + 1)), kind="stable")  # smallest weights first
    for j in order:
        shift = int(j) - taps
        u = u + _TOEPLITZ_KERNEL[j] * fp[taps + shift : taps + shift + m]
    # Image terms: -c r^(p+1) r^(q+1) f_q, p, q = distance from the nearer end (0-based).
    e = _TOEPLITZ_EDGE
    v = jnp.asarray(_TOEPLITZ_EDGE_VEC)
    left = jnp.outer(v, v @ f[:e])  # (e, k), rows p = 0..e-1 from the left end
    right = jnp.outer(v, v @ f[::-1][:e])  # (e, k), rows p = 0..e-1 from the right end
    u = u.at[:e].add(-_TOEPLITZ_C * left)
    u = u.at[m - e :].add(-_TOEPLITZ_C * right[::-1])
    pad = jnp.zeros((1, k), dtype=jnp.float64)
    return jnp.concatenate([pad, u, pad], axis=0)


def _cumulative_integrals(x, y, S):
    """Integral of the spline from x[0] to each knot: length n, first entry 0."""
    h = x[1:] - x[:-1]
    pieces = 0.5 * h * (y[:-1] + y[1:]) - h * h * h * (S[:-1] + S[1:]) / 24.0
    return jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(pieces)])


def _uniform_interval(x_new, x0, dx, n):
    return jnp.clip(jnp.floor((x_new - x0) / dx).astype(jnp.int32), 0, n - 2)


def _bitwise_equal(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ---------------------------------------------------------------------------------------------------
# Natural cubic spline on arbitrary knots
# ---------------------------------------------------------------------------------------------------
@register_pytree_node_class
class CubicSpline:
    """Natural cubic spline through (x[i], y[i]); x strictly ascending, n >= 2.

    Out-of-range queries are extrapolated with the first or last cubic piece.
    """

    def __init__(self, x, y):
        x, y = _prepare_knots(x, y)
        S = self._second_derivatives(x, y[:, None])[:, 0]
        self._assign(x, y, S)

    # -- construction --------------------------------------------------------------------------------
    @classmethod
    def _second_derivatives(cls, x, Y):
        return _natural_second_derivatives(x, Y)

    def _assign(self, x, y, S):
        self._x = x
        self._y = y
        self._S = S
        self._I_cum = _cumulative_integrals(x, y, S)
        self._n = int(x.shape[0])

    @classmethod
    def shared_knots(cls, x, ys):
        """One spline per array in ``ys``, all on the knots ``x``, from a single tridiagonal solve."""
        x = _f64(x)
        ys = [_f64(y) for y in ys]
        if len(ys) == 0:
            return []
        if x.ndim != 1 or x.shape[0] <= 2:
            return [cls(x, y) for y in ys]
        for y in ys:
            _prepare_knots(x, y)
        S = cls._second_derivatives(x, jnp.stack(ys, axis=1))
        out = []
        for j, y in enumerate(ys):
            spline = object.__new__(cls)
            spline._assign(x, y, S[:, j])
            out.append(spline)
        return out

    # -- evaluation ----------------------------------------------------------------------------------
    def _interval(self, x_new):
        if _SEARCH == "near_uniform":
            i = _near_uniform_searchsorted(self._x, jnp.asarray(x_new), side="left")
        else:
            i = jnp.searchsorted(self._x, x_new, side="left", method=_SEARCH)
        return jnp.clip(i - 1, 0, self._n - 2)

    def _piece(self, x_new):
        idx = self._interval(x_new)
        x_lo = _gather(self._x, idx)
        x_hi = _gather(self._x, idx + 1)
        width = x_hi - x_lo
        offset = x_new - x_lo
        frac = offset / width
        y_lo, y_hi = _gather(self._y, idx), _gather(self._y, idx + 1)
        s_lo, s_hi = _gather(self._S, idx), _gather(self._S, idx + 1)
        return idx, width, frac, y_lo, y_hi, s_lo, s_hi

    def evaluate(self, x_new):
        """Spline value; scalar or array input, same shape out."""
        x_new = _f64(x_new)
        _, h, t, y0, y1, s0, s1 = self._piece(x_new)
        A = 1.0 - t
        B = t
        return A * y0 + B * y1 + ((A**3 - A) * s0 + (B**3 - B) * s1) * (h * h) / 6.0

    def derivative(self, x_new):
        """First derivative dy/dx of the piece containing x_new."""
        x_new = _f64(x_new)
        _, h, t, y0, y1, s0, s1 = self._piece(x_new)
        A = 1.0 - t
        B = t
        return (y1 - y0) / h + ((3.0 * B * B - 1.0) * s1 - (3.0 * A * A - 1.0) * s0) * h / 6.0

    def integral(self, x_new):
        """Definite integral from x[0] to x_new; input promoted with jnp.atleast_1d."""
        x_new = jnp.atleast_1d(_f64(x_new))
        idx, h, t, y0, y1, s0, s1 = self._piece(x_new)
        t2 = t * t
        partial = h * (
            y0 * t * (1.0 - 0.5 * t)
            + y1 * 0.5 * t2
            + (h * h / 24.0) * (-s0 * t2 * (2.0 - t) ** 2 + s1 * t2 * (t2 - 2.0))
        )
        return _gather(self._I_cum, idx) + partial

    # -- PyTree --------------------------------------------------------------------------------------
    def tree_flatten(self):
        return (self._x, self._y, self._S, self._I_cum), {"n": self._n}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._x, obj._y, obj._S, obj._I_cum = children
        obj._n = aux["n"]
        return obj

    # -- equality and hash by content ----------------------------------------------------------------
    def __eq__(self, other):
        if not isinstance(other, CubicSpline):
            return NotImplemented
        return (
            self._n == other._n
            and tuple(np.shape(self._x)) == tuple(np.shape(other._x))
            and _bitwise_equal(self._x, other._x)
            and _bitwise_equal(self._y, other._y)
        )

    def __hash__(self):
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(np.asarray(self._x)).tobytes())
        digest.update(np.ascontiguousarray(np.asarray(self._y)).tobytes())
        digest.update(int(self._n).to_bytes(8, "little", signed=False))
        return int.from_bytes(digest.digest()[:8], "big", signed=True)

    def __repr__(self):
        return f"{type(self).__name__}(n={self._n})"


# ---------------------------------------------------------------------------------------------------
# Natural cubic spline on uniformly spaced knots
# ---------------------------------------------------------------------------------------------------
@register_pytree_node_class
class UniformCubicSpline(CubicSpline):
    """CubicSpline whose knots are uniformly spaced: interval lookup by floor((x - x0)/dx)."""

    @classmethod
    def _second_derivatives(cls, x, Y):
        mode = _UNIFORM_S
        if mode not in ("tridiagonal", "toeplitz"):
            raise ValueError(f"_UNIFORM_S must be 'tridiagonal' or 'toeplitz', got {mode!r}")
        n = x.shape[0]
        if mode == "toeplitz" and n - 2 > _TOEPLITZ_MIN_INTERIOR:
            dx = (x[-1] - x[0]) / (n - 1)
            return _toeplitz_second_derivatives(Y, dx)
        return _natural_second_derivatives(x, Y)

    def _assign(self, x, y, S):
        super()._assign(x, y, S)
        self._x0 = x[0]
        self._dx = (x[-1] - x[0]) / (self._n - 1)

    def _interval(self, x_new):
        x0, dx, n_knots = self._x0, self._dx, self._n
        return _uniform_interval(x_new, x0, dx, n_knots)

    def tree_flatten(self):
        return (self._x, self._y, self._S, self._I_cum, self._x0, self._dx), {"n": self._n}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._x, obj._y, obj._S, obj._I_cum, obj._x0, obj._dx = children
        obj._n = aux["n"]
        return obj


# ---------------------------------------------------------------------------------------------------
# Linear interpolation on uniformly spaced knots
# ---------------------------------------------------------------------------------------------------
@register_pytree_node_class
class UniformLinearSpline:
    """Piecewise-linear interpolation on uniform knots; end pieces extrapolate."""

    def __init__(self, x, y):
        x, y = _prepare_knots(x, y)
        n = int(x.shape[0])
        self._y = y
        self._x0 = x[0]
        self._dx = (x[-1] - x[0]) / (n - 1)
        self._n = n

    def _interval(self, x_new):
        x0, dx, n_knots = self._x0, self._dx, self._n
        return _uniform_interval(x_new, x0, dx, n_knots)

    def evaluate(self, x_new):
        x_new = _f64(x_new)
        idx = self._interval(x_new)
        x_lo = self._x0 + idx * self._dx
        t = (x_new - x_lo) / self._dx
        y0 = _gather(self._y, idx)
        y1 = _gather(self._y, idx + 1)
        return y0 + t * (y1 - y0)

    def derivative(self, x_new):
        x_new = _f64(x_new)
        idx = self._interval(x_new)
        return (_gather(self._y, idx + 1) - _gather(self._y, idx)) / self._dx

    def tree_flatten(self):
        return (self._y, self._x0, self._dx), {"n": self._n}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._y, obj._x0, obj._dx = children
        obj._n = aux["n"]
        return obj

    def __repr__(self):
        return f"{type(self).__name__}(n={self._n})"


# ---------------------------------------------------------------------------------------------------
# Positive quantity interpolated in (ln tau, ln value)
# ---------------------------------------------------------------------------------------------------
@register_pytree_node_class
class LogTauUniformSpline:
    """value(tau) = exp(s(ln tau)), with s a UniformCubicSpline in u = ln tau through ln(value)."""

    def __init__(self, uspline):
        self._u = uspline

    def evaluate(self, tau):
        tau = _f64(tau)
        return jnp.exp(self._u.evaluate(jnp.log(tau)))

    def derivative(self, tau):
        """d value / d tau = exp(s(u)) s'(u) / tau, u = ln tau."""
        tau = _f64(tau)
        u = jnp.log(tau)
        return jnp.exp(self._u.evaluate(u)) * self._u.derivative(u) / tau

    def tree_flatten(self):
        return (self._u,), {}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj._u,) = children
        return obj

    def __repr__(self):
        return f"{type(self).__name__}({self._u!r})"


# ---------------------------------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------------------------------
def tree_stack(splines):
    """Stack same-sized splines into one with a leading batch axis on every array leaf."""
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *splines)
