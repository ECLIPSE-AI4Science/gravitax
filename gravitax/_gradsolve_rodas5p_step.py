# ----------------------------------------------------------------------------------------------
# Source : gradsolve (ECLIPSE-AI4Science/gradsolve),
#          file gradsolve/solvers/rodas5p_step.py, for the jac= / solve_w= hooks and the public
#          rodas5p_stages_and_error.
# Adapted from gradsolve; MIT licence.
# Tableau: Rodas5P (Steinebach, 2023). The coefficient values are those published by the author with
#          the method in its reference implementation (Steinebach, 2023, p. 12).
#
# MIT License
#
# Copyright (c) 2026 Alessio Spurio Mancini
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Single Rodas5P step + tableau — the method core of the stiff high-order solver.

Implements the Steinebach (2023) Rodas5P Rosenbrock-Wanner order-5(4) pair. The tableau is
stored in a/C form and converted at import to the alpha/Gamma form the driver uses.
The step uses an in-step Jacobian by automatic differentiation and dt==0 identity padding.

Optional hooks, all through :func:`rodas5p_stages_and_error`: ``jac=`` (a Jacobian
function ``J(t, y, p)`` or a matrix, replacing the in-step df/dy), ``solve_w=`` (the
linear solver of W = I - gamma*dt*J). The default solver factors W once per step
(jax.scipy.linalg.lu_factor) and reuses the factors in the 8 stage solves (lu_solve), wrapped
in lax.custom_linear_solve exactly as jnp.linalg.solve is: values and derivatives equal
those of a per-stage jnp.linalg.solve; W is factored once per step.

Reference: G. Steinebach, BIT Numer. Math. 63:27 (2023), doi:10.1007/s10543-023-00967-x.
Stored-form convention: a = alpha*Gamma^-1, C = diag(Gamma^-1) - Gamma^-1, b = m^T Gamma^-1,
btilde = (m-mhat)^T Gamma^-1.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from typing import NamedTuple, Optional


class StepResult(NamedTuple):
    """One trial step's outputs."""
    y_next: object            # (dim,) propagated solution, equal to advance(...)
    y_err: object             # (dim,) embedded error estimate (already dt-scaled)
    fsal: Optional[object]    # trailing-stage derivative to reuse as next k1, or None

# ============================ TABLEAU (stored a/C form) ==============================
# Rodas5P, 8 stages (Steinebach 2023).
# The C matrix is stored 8x7 in the source (strictly lower, trailing all-zero column dropped);
# it is padded to 8x8. b = (last row of A)[:7] + [1]; btilde = e8 (stiffly-accurate structure).
_S = 8
RODAS5P_GAMMA_DIAG = 0.21193756319429014
_A_STORED = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [3.0, 0, 0, 0, 0, 0, 0, 0],
    [2.849394379747939, 0.45842242204463923, 0, 0, 0, 0, 0, 0],
    [-6.954028509809101, 2.489845061869568, -10.358996098473584, 0, 0, 0, 0, 0],
    [2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641, 0, 0, 0, 0],
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 0, 0, 0],
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1, 0, 0],
    [-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946, 1, 1, 0],
], dtype=np.float64)
_C7 = np.array([   # stored 8x7 strictly-lower C (trailing zero column dropped)
    [0, 0, 0, 0, 0, 0, 0],
    [-14.155112264123755, 0, 0, 0, 0, 0, 0],
    [-17.97296035885952, -2.859693295451294, 0, 0, 0, 0, 0],
    [147.12150275711716, -1.41221402718213, 71.68940251302358, 0, 0, 0, 0],
    [165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306, 0, 0, 0],
    [24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471, 0, 0],
    [30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662, 0],
    [37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627],
], dtype=np.float64)
_C_STORED = np.zeros((_S, _S))
_C_STORED[:, :7] = _C7
_B_STORED = np.concatenate([_A_STORED[7, :7], [1.0]])          # b = last A row + 1
_BTILDE_STORED = np.eye(_S)[7]                                  # btilde = e8
RODAS5P_C = np.array([0.0, 0.6358126895828704, 0.4095798393397535, 0.9769306725060716,
                      0.4288403609558664, 1.0, 1.0, 1.0], dtype=np.float64)      # abscissae
RODAS5P_D = np.array([0.21193756319429014, -0.42387512638858027, -0.3384627126235924,
                      1.8046452872882734, 2.325825639765069, 0.0, 0.0, 0.0], dtype=np.float64)  # df/dt
# ==================================================================================


def _convert_stored_to_alpha_gamma():
    """a/C (stored) -> alpha/Gamma/m/mhat (driver). Gamma^-1 = (1/gamma)I - C ; Gamma = inv ;
    alpha = a@Gamma ; m = b@Gamma ; mhat = m - btilde@Gamma. Run once at import."""
    g = RODAS5P_GAMMA_DIAG
    ginv = np.eye(_S) / g - _C_STORED
    Gam = np.linalg.inv(ginv)                 # lower triangular, diagonal gamma
    Alpha = _A_STORED @ Gam                   # strictly lower
    M = _B_STORED @ Gam
    Mhat = M - _BTILDE_STORED @ Gam
    return Alpha, Gam, M, Mhat


RODAS5P_ALPHA, RODAS5P_GAMMA, RODAS5P_M, RODAS5P_MHAT = _convert_stored_to_alpha_gamma()
_N_STAGES = _S
_GAMMA_ROWSUM = RODAS5P_GAMMA.sum(axis=1)     # gamma_i (incl. the diagonal gamma) == RODAS5P_D

# ==================== DENSE-OUTPUT TABLEAU (stored H form) ============================
# Rodas5P's continuous-extension weights H form a 3x8 array in the same stored convention
# as A/C. Three dense vectors D_r = sum_i H[r,i] * u_i are formed from the a/C-form stage
# vectors u_i and interpolated as
#     y(Theta) = (1-Theta)*y0 + Theta*(y1 + (1-Theta)*(D1 + Theta*(D2 + Theta*D3)))
# This driver produces alpha/Gamma increments k_i with u = Gamma @ k,
# so the conversion for these increments is hd = H @ Gamma.
_H_STORED = np.array([
    [25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204,
     0.524948541321073, 1.1241088310450404, 0.4272876194431874, -0.17202221070155493],
    [-9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796,
     20.176138334709044, 15.98066361424651, -6.789040303419874, -6.710236069923372],
    [11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643,
     -52.072871366152654, -59.78993625266729, -0.15582684282751913, 4.883087185713722],
], dtype=np.float64)
# ======================================================================================

#: Dense weights in this driver's k_i convention, (3, 8). Row sums are zero by the extension's own
#: consistency condition.
RODAS5P_HD = _H_STORED @ RODAS5P_GAMMA


def rodas5p_dense_weights(theta):
    """b_i(theta) for y(t0 + theta*dt) = y0 + sum_i b_i(theta) * k_i.

    Quartic in theta. The theta*(1-theta) factorization is required, not cosmetic: it makes
    ``b_i(1) == m_i`` hold bitwise. Order 4 continuous extension on the order-5 step.

    ``th == 1.0`` returns ``y_r`` exactly.
    """
    th = jnp.asarray(theta)
    inner = RODAS5P_HD[0] + th * (RODAS5P_HD[1] + th * RODAS5P_HD[2])
    return th * RODAS5P_M + th * (1.0 - th) * inner


def _default_solve_w(W):
    """The default solver of W x = b: ONE LU factorization of W per step
    (``jax.scipy.linalg.lu_factor``), reused by every stage solve (``lu_solve``), each wrapped
    in ``lax.custom_linear_solve`` exactly as ``jnp.linalg.solve`` wraps its own factorization:
    the factors are taken of ``stop_gradient(W)``, the matvec is the same HIGHEST-precision
    dot_general. So values AND derivatives
    equal those of a per-stage ``jnp.linalg.solve(W, b)``. Returns ``solve(b) -> x``."""
    lu_piv = jax.scipy.linalg.lu_factor(jax.lax.stop_gradient(W))

    def matvec(x):
        return jax.lax.dot_general(W, x, (((W.ndim - 1,), (x.ndim - 1,)), ((), ())),
                                   precision=jax.lax.Precision.HIGHEST)

    def solve(b):
        return jax.lax.custom_linear_solve(
            matvec, b,
            solve=lambda _, x: jax.scipy.linalg.lu_solve(lu_piv, x, trans=0),
            transpose_solve=lambda _, x: jax.scipy.linalg.lu_solve(lu_piv, x, trans=1))
    return solve


def _jacobian(f, t, y, p, jac):
    """df/dy: in-step automatic differentiation (default), ``jac(t, y, p)`` (a callable), or ``jac`` (a matrix)."""
    D = y.shape[-1]
    if jac is None:
        return jax.jacfwd(f, argnums=1)(t, y, p)
    J = jac(t, y, p) if callable(jac) else jac
    J = jnp.asarray(J, dtype=y.dtype)
    if J.shape != (D, D):
        raise ValueError(f"jac must give a ({D}, {D}) Jacobian df/dy, got shape {J.shape}")
    return J


def _rodas5p_stages(f, t, y, dt, p, jac=None, solve_w=None):
    """Evaluate the s ROW stages; df/dy (AD by default, or ``jac``) + AD df/dt; W solved by
    ``solve_w(W)`` (default :func:`_default_solve_w`). Returns list k[0..s-1]."""
    D = y.shape[-1]
    eye = jnp.eye(D, dtype=y.dtype)
    g = jnp.asarray(RODAS5P_GAMMA_DIAG, dtype=y.dtype)
    J = _jacobian(f, t, y, p, jac)
    f_t = jax.jacfwd(f, argnums=0)(t, y, p)
    # The padded rows are masked so that dt == 0 is an identity in value and gradient.
    nz = dt != 0
    J = jnp.where(nz, J, jnp.zeros_like(J))
    f_t = jnp.where(nz, f_t, jnp.zeros_like(f_t))
    W = eye - dt * g * J
    solve = (_default_solve_w if solve_w is None else solve_w)(W)
    k = [None] * _N_STAGES
    for i in range(_N_STAGES):
        y_arg = y
        accum = jnp.zeros_like(y)
        for j in range(i):
            y_arg = y_arg + float(RODAS5P_ALPHA[i, j]) * k[j]
            accum = accum + float(RODAS5P_GAMMA[i, j]) * k[j]
        t_arg = t + float(RODAS5P_C[i]) * dt
        rhs = dt * f(t_arg, y_arg, p) + dt * (J @ accum) + (dt * dt * float(_GAMMA_ROWSUM[i])) * f_t
        k[i] = solve(rhs)
    return k


def rodas5p_advance(f, t, y, dt, p):
    """One Rodas5P step (value-only). dt==0 is an exact identity in value and gradient."""
    k = _rodas5p_stages(f, t, y, dt, p)
    out = y
    for i in range(_N_STAGES):
        out = out + float(RODAS5P_M[i]) * k[i]
    return out


def rodas5p_trial_step(f, t, y, dt, p, k1=None):
    """One Rodas5P trial step -> StepResult(y_next, sum((m_i-mhat_i)k_i), fsal=None). y_next
    equal to rodas5p_advance. k1 ignored (Rosenbrock is not FSAL)."""
    del k1
    k = _rodas5p_stages(f, t, y, dt, p)
    y_next = y
    y_err = jnp.zeros_like(y)
    for i in range(_N_STAGES):
        y_next = y_next + float(RODAS5P_M[i]) * k[i]
        y_err = y_err + float(RODAS5P_M[i] - RODAS5P_MHAT[i]) * k[i]
    return StepResult(y_next=y_next, y_err=y_err, fsal=None)


def rodas5p_dense_eval(coeffs, theta):
    """Evaluate the continuous extension from the 5-vector bundle produced by
    :func:`rodas5p_stages_and_dense`, in Horner form:

        y(t0 + theta*dt) = (1-th)*y_l + th*(y_r + (1-th)*(D1 + th*(D2 + th*D3)))

    Algebraically identical to ``y_l + sum_i b_i(theta) k_i`` with the
    :func:`rodas5p_dense_weights` weights -- the two agree -- but it needs about 5
    vector operations per requested time.

    ``theta`` broadcasts against the (dim,) bundle vectors, so a (k, 1) column evaluates all
    k requested times of a step at once.

    Endpoints are exact, not merely accurate: th == 1.0 makes (1-th) exactly 0.0 and returns
    ``y_r`` -- the step output itself; th == 0.0 likewise returns ``y_l``.    """
    y_l, y_r, d1, d2, d3 = coeffs
    th = jnp.asarray(theta)
    om = 1.0 - th
    return om * y_l + th * (y_r + om * (d1 + th * (d2 + th * d3)))


def rodas5p_stages_and_dense(f, t, y, dt, p):
    """One Rodas5P step plus its continuous-extension coefficients.

    Returns ``(y_next, coeffs)`` with ``coeffs = (y_left, y_right, D1, D2, D3)`` -- the
    5-vector Horner bundle, where ``D_r = sum_i hd[r, i] * k_i`` are the dense vectors in
    this driver's alpha/Gamma increment convention. Feed the bundle to :func:`rodas5p_dense_eval`.

    ``y_next`` equals :func:`rodas5p_advance` (same weights, same accumulation
    order).
    """
    k = _rodas5p_stages(f, t, y, dt, p)
    y_next = y
    for i in range(_N_STAGES):
        y_next = y_next + float(RODAS5P_M[i]) * k[i]
    dense = []
    for r in range(3):
        acc = jnp.zeros_like(y)
        for i in range(_N_STAGES):
            acc = acc + float(RODAS5P_HD[r, i]) * k[i]
        dense.append(acc)
    return y_next, (y, y_next, dense[0], dense[1], dense[2])


def rodas5p_stages_and_error(f, t, y, dt, p, *, jac=None, solve_w=None):
    """One Rodas5P step from ONE stage evaluation: ``(y_next, y_err, coeffs)``.

    ``y_next`` and ``y_err`` are those of :func:`rodas5p_trial_step` and ``coeffs`` the
    5-vector dense bundle ``(y_left, y_right, D1, D2, D3)`` of :func:`rodas5p_stages_and_dense`
    (feed it to :func:`rodas5p_dense_eval`), all with the same weights in the same accumulation
    order, so with the default hooks each output is equal to the corresponding function's.

    Hooks (keyword only; None = the default behaviour):

    ``jac``: df/dy, either a callable ``jac(t, y, p) -> (D, D)`` or a ``(D, D)`` matrix, used in
    place of the in-step automatic-differentiation Jacobian. The time derivative df/dt stays
    an automatic derivative in t (one pass of f in the scalar t). The dt == 0
    masking applies to it as to the AD Jacobian. A supplied Jacobian equal to the automatic one gives a
    bitwise-equal step. Derivatives of the step with respect to y or p then flow through ``jac``
    (it must be differentiable for the step to be differentiable; a constant matrix contributes
    no derivative of J).

    ``solve_w``: ``solve_w(W) -> solve``, where ``W = I - gamma*dt*J`` (dense, ``(D, D)``) and
    ``solve(b)`` returns ``x`` with ``W x = b``. It is called once per step and its ``solve`` 8
    times (one per stage), so a factorization done in ``solve_w`` is shared by the 8 stages.
    Default: :func:`_default_solve_w` (one ``jax.scipy.linalg.lu_factor``, 8 ``lu_solve``).
    """
    k = _rodas5p_stages(f, t, y, dt, p, jac=jac, solve_w=solve_w)
    y_next = y
    y_err = jnp.zeros_like(y)
    for i in range(_N_STAGES):
        y_next = y_next + float(RODAS5P_M[i]) * k[i]
        y_err = y_err + float(RODAS5P_M[i] - RODAS5P_MHAT[i]) * k[i]
    dense = []
    for r in range(3):
        acc = jnp.zeros_like(y)
        for i in range(_N_STAGES):
            acc = acc + float(RODAS5P_HD[r, i]) * k[i]
        dense.append(acc)
    return y_next, y_err, (y, y_next, dense[0], dense[1], dense[2])

