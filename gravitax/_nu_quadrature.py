"""Momentum quadrature for massive neutrinos.


``neutrino_momentum_bins(nqmax)`` returns nodes q_i (comoving momentum in units of k_B T_nu0 / c) and weights
w_i such that, for smooth g,

    sum_i w_i g(q_i)  ~  (1/F) int_0^inf q^3 f0(q) g(q) dq,   f0(q) = 1/(e^q + 1),   F = 7 pi^4 / 120.

F is the Fermi-Dirac integral int_0^inf q^3/(e^q + 1) dq = (1 - 2^-3) Gamma(4) zeta(4) = (7/8)(6)(pi^4/90).

The nodes and raw weights r_i are published values. The r_i weight the
kernel K(q) = (1/4)(-q^3 f0 dlnf0/dlnq), with dlnf0/dlnq = q d ln f0/dq = -q/(1 + e^-q). Integrating by
parts, int_0^inf K dq = -(1/4) int q^4 f0'(q) dq = int q^3 f0 dq = F, which is why sum_i r_i ~ F. Since
q^3 f0 g = K * g / (-(1/4) dlnf0/dlnq), the weights for q^3 f0 / F are

    w_i = r_i / (-(1/4) dlnf0/dlnq (q_i)) / F.

Gauss-Laguerre rule for the massive-neutrino momentum integral, nqmax = 15 or 25. Gauss-Laguerre quadrature for
int_0^inf e^-q h(q) dq: the nodes x_i are the eigenvalues of the symmetric tridiagonal Jacobi matrix of the Laguerre
polynomials (diagonal 2i + 1, off-diagonal i, i = 1..n-1) and the weights W_i the squared first components of its
normalised eigenvectors (Golub and Welsch 1969). Since q^3 f0 = e^-q q^3 / (1 + e^-q), the weights for q^3 f0 / F are
W_i x_i^3 / (1 + e^-x_i) / F, rescaled so that sum_i w_i (-(1/4) dlnf0/dlnq)(x_i) = 1 exactly, the massless limit
of the moment sums.

Origin of the values. The nodes and weights are fixed double-precision literals: the published 3/4/5-node nodes
and raw weights converted with a correctly rounded exponential; the 15- and 25-node Gauss-Laguerre rules computed
once (Golub-Welsch, numpy) and stored, so the generated kernels are identical on every platform. dlnf0/dlnq at the
nodes is stored the same way (correctly rounded exponential). The functions that compute these values,
_reference_weights_computed and _laguerre_rule_computed, are kept to regenerate and check them;
nothing evaluates them at run time.
"""

import math
import operator

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["neutrino_momentum_bins", "momentum_bins_py"]

_F = 7.0 * math.pi**4 / 120.0  # int_0^inf q^3 / (e^q + 1) dq = 5.682196976983475

# The published nodes q_i and raw kernel weights r_i.
_NODES = {
    3: (0.913201, 3.37517, 7.79184),
    4: (0.7, 2.62814, 5.90428, 12.0),
    5: (0.583165, 2.0, 4.0, 7.26582, 13.0),
}
_RAW_WEIGHTS = {
    3: (0.0687359, 3.31435, 2.29911),
    4: (0.0200251, 1.84539, 3.52736, 0.289427),
    5: (0.0081201, 0.689407, 2.8063, 2.05156, 0.12681),
}


# Node counts of the converged-reference rule (Gauss-Laguerre, see the module docstring).
_LAGUERRE_COUNTS = (15, 25)

# ---- Stored literals (module docstring, "Origin of the values") -------------------------------------------------------
# Weights w_i = r_i / (-(1/4) dlnf0/dlnq(q_i)) / F of the 3/4/5-node rules, dlnf0/dlnq = -q / (1 + e^-q) at every rule's
# nodes, and the 15- and 25-node Gauss-Laguerre nodes and normalised weights.
_WEIGHTS = {
    3: (0.07424595492265794, 0.7149178198492006, 0.20779868625923412),
    4: (
        0.030138514067557253, 0.5299858824467688, 0.42170580487915044,
        0.01697868972590004,
    ),
    5: (
        0.015272743889458974, 0.2754948815680875, 0.5029215264780437,
        0.19890549110502412, 0.006866806957077977,
    ),
}

_DLNF0_DLNQ = {
    3: (-0.6517102217690142, -3.2635175527957307, -7.788622581582067),
    4: (
        -0.46773144051771626, -2.4511369016216507, -5.88821844129163,
        -11.999926269904773,
    ),
    5: (
        -0.3742725836357634, -1.7615941559557646, -3.928055160151634,
        -7.260744537489071, -12.999970615784127,
    ),
    15: (
        -0.04882891515126998, -0.30583363457228324, -0.9375735403744465,
        -2.0573857866815644, -3.5762945074975963, -5.401550448738175,
        -7.562000602089377, -10.119821175156936, -13.130256428801362,
        -16.654406734211424, -20.776478879748964, -25.623894226538095,
        -31.40751916975322, -38.53068330648599, -48.026085572685794,
    ),
    25: (
        -0.02915603028953906, -0.1716922687608565, -0.49754899634757216,
        -1.0915786947873136, -1.982004698097702, -3.113221548380534,
        -4.426157097856318, -5.9133488210285705, -7.5960974493094415,
        -9.496036110853378, -11.628911368466312, -14.007946420862062,
        -16.647124616479786, -19.562897949041762, -22.775241983908867,
        -26.308772390870182, -30.194291163313775, -34.471097571921995,
        -39.190608803937415, -44.42234933616203, -50.264574993833556,
        -56.864967173940144, -64.46667061595416, -73.53423479210014,
        -85.26015556249598,
    ),
}

_LAGUERRE_NODES = {
    15: (
        0.09330781201728329, 0.49269174030188795, 1.2155954120709518,
        2.269949526203742, 3.66762272175144, 5.425336627413554,
        7.565916226613064, 10.120228568019114, 13.130282482175726,
        16.654407708329945, 20.776478899448765, 25.623894226728783,
        31.407519169753936, 38.53068330648599, 48.026085572685794,
    ),
    25: (
        0.0567047754527055, 0.29901089858699026, 0.7359095554350176,
        1.3691831160351913, 2.201326053721466, 3.235675803558032,
        4.476496615073828, 5.929083762700441, 7.5998993099567445,
        9.496749220932434, 11.629014911778754, 14.007957976545073,
        16.64712559728879, 19.562898011469063, 22.77524198683505,
        26.30877239096889, 30.1942911633161, 34.47109757192203,
        39.190608803937415, 44.42234933616203, 50.264574993833556,
        56.864967173940144, 64.46667061595416, 73.53423479210014,
        85.26015556249598,
    ),
}

_LAGUERRE_WEIGHTS = {
    15: (
        1.6327548136477205e-05, 0.004471080005157562, 0.06413106360821881,
        0.23586723647246358, 0.3403976127507694, 0.23962161371970192,
        0.09236391859058124, 0.020369988727901377, 0.0025735502408267903,
        0.00018099152756987876, 6.672306929026951e-06, 1.1612221783820848e-07,
        7.941447163077167e-10, 1.492976305988992e-12, 3.1203025885078277e-16,
    ),
    25: (
        2.269009079073892e-06, 0.0006798252144186268, 0.012148059154527203,
        0.06706217584730742, 0.17443603221665446, 0.2564890519127027,
        0.23890596969077207, 0.1519123552799414, 0.06888156520146735,
        0.02278250411319731, 0.005553404453059345, 0.0010002556202865522,
        0.00013271706640249236, 1.2867692535675845e-05, 8.997709112342895e-07,
        4.453234572392031e-08, 1.5206836057252579e-09, 3.46199795105314e-11,
        5.016847803938094e-13, 4.341542658227206e-15, 2.0483306664711097e-17,
        4.591791157060563e-20, 3.901096436651588e-23, 8.179429442481025e-27,
        1.435232814894645e-31,
    ),
}


def _reference_weights_computed(n, digits=50):
    """(weights, dlnf0/dlnq) of the n-node published rule, from _NODES and _RAW_WEIGHTS with the exponential evaluated
    in extended precision (`digits` digits) and rounded to double; every other operation in double precision, in the order
    -q / (1 + e^-q), then r / (-0.25 dlnf0/dlnq) / F. Regenerates _WEIGHTS[n] and _DLNF0_DLNQ[n] (needs an extended-precision library)."""
    import mpmath as mp
    with mp.workdps(digits):
        e = [float(mp.exp(-mp.mpf(q))) for q in _NODES[n]]
    dlf = tuple(-q / (1.0 + ei) for q, ei in zip(_NODES[n], e))
    w = tuple(r / (-0.25 * d) / _F for r, d in zip(_RAW_WEIGHTS[n], dlf))
    return w, dlf


def _laguerre_rule_computed(n):
    """(nodes, weights) of the n-node converged-reference rule computed by Golub-Welsch with numpy, as tuples of Python
    floats. Values are stored as fixed literals in _LAGUERRE_NODES / _LAGUERRE_WEIGHTS."""
    i = np.arange(n, dtype=np.float64)
    jacobi = np.diag(2.0 * i + 1.0) + np.diag(i[1:], 1) + np.diag(i[1:], -1)
    x, vec = np.linalg.eigh(jacobi)
    w = vec[0] ** 2 * x**3 / (1.0 + np.exp(-x)) / _F
    w = w / np.sum(w * 0.25 * x / (1.0 + np.exp(-x)))
    return tuple(x.tolist()), tuple(w.tolist())


def _laguerre_rule(n):
    """(nodes, weights) of the n-node converged-reference rule: the stored literals."""
    return _LAGUERRE_NODES[n], _LAGUERRE_WEIGHTS[n]


def _check_nqmax(nqmax):
    allowed = ", ".join(str(k) for k in sorted(_NODES) + list(_LAGUERRE_COUNTS))
    try:
        if isinstance(nqmax, bool):
            raise TypeError
        key = operator.index(nqmax)
    except TypeError:
        raise ValueError(f"nqmax must be one of {allowed} (a Python int, static under jax.jit); got {nqmax!r}") from None
    if key not in _NODES and key not in _LAGUERRE_COUNTS:
        raise ValueError(f"nqmax must be one of {allowed}; got {nqmax!r}")
    return key


def momentum_bins_py(nqmax=3):
    """(q, w, dlnf0/dlnq) of the momentum quadrature as tuples of Python floats (the stored literals), so that a traced
    graph holds them as constants. Same nqmax as neutrino_momentum_bins."""
    key = _check_nqmax(nqmax)
    if key in _LAGUERRE_COUNTS:
        return _LAGUERRE_NODES[key], _LAGUERRE_WEIGHTS[key], _DLNF0_DLNQ[key]
    return tuple(float(x) for x in _NODES[key]), _WEIGHTS[key], _DLNF0_DLNQ[key]


def neutrino_momentum_bins(nqmax=3):
    """Nodes and weights of the massive-neutrino momentum quadrature.

    nqmax: number of nodes, a Python int in {3, 4, 5} (the published nodes) or {15, 25} (the converged-reference
    Gauss-Laguerre rule), static under ``jax.jit``.
    Returns ``(q, w)``, float64 arrays of length nqmax: the stored literals (module docstring), identical eagerly,
    under jit and on every platform.
    """
    q, w, _ = momentum_bins_py(nqmax)
    with jax.ensure_compile_time_eval():
        return jnp.asarray(q, dtype=jnp.float64), jnp.asarray(w, dtype=jnp.float64)
