"""Rodas5P (Steinebach 2023) as ODE solvers for GRAVITAX's own adaptive loop.

Every Rosenbrock path (C_l, P(k), joint; one mode and shared-step batches) runs the classes below.
The method core is gradsolve's pure-JAX Rodas5P step (``gradsolve.solvers.rodas5p_step``). The solver
classes below implement the ODE-solver library's public ``AbstractAdaptiveSolver`` /
``AbstractLocalInterpolation`` interface. They take one trial step; the library's
``diffeqsolve`` loop, the ``PIDController`` and ``SaveAt`` stay in charge of the adaptive
stepping, the per-mode tolerances and the save times.

Classes
-------
``Rodas5P``          one mode (state ``(nvar,)``).
``Rodas5PBatched``   a batch of modes with one shared step size (state ``(B, nvar)``,
                     ``args = (f_scalar, p_batch)``).
``Rodas5PHermite``   ``Rodas5P`` with a cubic Hermite interpolant at save
                     times, instead of Rodas5P's own order-4 continuous extension (two extra
                     right-hand-side calls per step).

What the step does (gradsolve's ``rodas5p_stages_and_error``, unchanged): Jacobian ``df/dy`` and
``df/dt`` at the start of the step, ``W = I - gamma*dt*J`` factorised once, 8 stage solves, solution
``y + sum m_i k_i``, embedded error ``sum (m_i - mhat_i) k_i``, and three dense vectors for the
continuous extension. gradsolve's two hooks are exposed as optional solver
fields, all off by default (then the step is gradsolve's default: automatic-differentiation Jacobian, dense LU):

``jac_seed``, ``jac_colors``, ``jac_mask``  the coloured sparse Jacobian of ``gravitax/sparse_jac.py``
                     (``get_sparse_jacobian_config``): ``df/dy`` from one Jacobian-vector product per colour,
                     ``J[i, j] = (df . seed[colors[j]])_i`` where ``mask[i, j]`` is 1, passed as ``jac=``.
``block_config``     ``gravitax/block_solver.py``'s Schur-complement factorisation of ``W`` (the
                     hierarchy's tridiagonal blocks), passed as ``solve_w=``.
``lu_fp32``          factorise ``W`` in float32 and solve in float32, the state staying float64
                     (``lu_precision='fp32'``), passed as ``solve_w=``.
"""
from __future__ import annotations

from typing import Callable, ClassVar

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

from gradsolve.solvers.rodas5p_step import lu_solve_w, rodas5p_dense_eval, rodas5p_stages_and_error

__all__ = ['Rodas5P', 'Rodas5PBatched', 'Rodas5PHermite', 'Rodas5PInterpolation',
           'rodas5p_step_with_dense', 'coloured_jacobian', 'solve_w_fp32', 'solve_w_block']


def rodas5p_step_with_dense(f, t, y, dt, p, jac=None, solve_w=None):
    """One Rodas5P step from ONE evaluation of the stages: ``(y_next, y_err, coeffs)``.

    gradsolve's public ``rodas5p_stages_and_error``; ``coeffs = (y, y_next, D1, D2, D3)`` is the
    Horner bundle ``rodas5p_dense_eval`` takes. ``jac`` and ``solve_w`` are gradsolve's hooks (None = its
    defaults: automatic-differentiation Jacobian, one dense LU factorisation per step).
    """
    return rodas5p_stages_and_error(f, t, y, dt, p, jac=jac, solve_w=lu_solve_w if solve_w is None else solve_w)


def coloured_jacobian(fy, y, seed, colors, mask):
    """df/dy of ``fy(y)`` from its sparsity pattern: one Jacobian-vector product per colour (``seed`` (n_colours, D) holds, for each
    colour, the sum of the unit vectors of its columns), then column j of J is read from the product of j's
    colour and kept on the pattern (``mask`` (D, D), 1 where J may be non-zero). Columns of one colour share no
    row, so each kept entry is exactly the entry of the dense Jacobian."""
    products = jax.vmap(lambda s: jax.jvp(fy, (y,), (s,))[1])(seed)      # (n_colours, D): row c = J @ seed_c
    return jnp.transpose(products[colors]) * mask                        # (D, D): [i, j] = (J @ seed_colour(j))_i


def solve_w_fp32(W):
    """``solve_w`` factory: W factorised and solved in float32, right-hand side and solution in the state's
    dtype. As gradsolve's default solver it wraps the solve in ``lax.custom_linear_solve`` with the full-precision
    matvec, so the derivatives are those of the linear solve (computed with the same
    float32 factors)."""
    lu_piv = jax.scipy.linalg.lu_factor(jax.lax.stop_gradient(W).astype(jnp.float32))

    def _lu(x, trans):
        return jax.scipy.linalg.lu_solve(lu_piv, x.astype(jnp.float32), trans=trans).astype(x.dtype)

    def matvec(x):
        return jax.lax.dot_general(W, x, (((W.ndim - 1,), (x.ndim - 1,)), ((), ())),
                                   precision=jax.lax.Precision.HIGHEST)

    def solve(b):
        return jax.lax.custom_linear_solve(matvec, b, solve=lambda _, x: _lu(x, 0),
                                           transpose_solve=lambda _, x: _lu(x, 1))
    return solve


def solve_w_block(block_config):
    """``solve_w`` factory on ``gravitax/block_solver.py``: W's Schur-complement factorisation over the
    hierarchy's tridiagonal blocks (``block_factorize``), reused by the 8 stage solves (``block_solve``).
    Derivatives flow through the factorisation itself."""
    from gravitax.block_solver import block_factorize, block_solve

    def factory(W):
        fact = block_factorize(W, block_config)
        return lambda b: block_solve(fact, b, cfg=block_config)
    return factory


def _unit_position(t0, t, t1):
    """(t - t0) / (t1 - t0), 0 with zero gradient when t0 == t1 (a zero-length step)."""
    same = t0 == t1
    return jnp.where(same, 0.0, t - t0) / jnp.where(same, 1.0, t1 - t0)


class Rodas5PInterpolation(diffrax.AbstractLocalInterpolation):
    """Rodas5P's order-4 continuous extension on one step [t0, t1].

    ``y(t0 + theta*dt) = (1-theta) y_l + theta (y_r + (1-theta)(D1 + theta (D2 + theta D3)))``,
    evaluated by gradsolve's ``rodas5p_dense_eval``. The fields broadcast, so a batched state
    ``(B, nvar)`` with one shared step works unchanged. Exact at both ends.
    """
    t0: object
    t1: object
    y_l: object
    y_r: object
    d1: object
    d2: object
    d3: object

    def evaluate(self, t0, t1=None, left=True):
        del left
        if t1 is not None:
            return self.evaluate(t1) - self.evaluate(t0)
        theta = _unit_position(self.t0, t0, self.t1)
        return rodas5p_dense_eval((self.y_l, self.y_r, self.d1, self.d2, self.d3), theta)


class Rodas5P(diffrax.AbstractAdaptiveSolver):
    """Rodas5P, order 5 with an embedded order-4 error estimate, for one mode.

    ``diffeqsolve(ODETerm(rhs), Rodas5P(), ..., stepsize_controller=PIDController(...))``
    with ``rhs(t, y, args) -> dy``. Use it with any step-size controller and ``SaveAt``;
    it is differentiable. ``y_error`` is the embedded error vector; the controller applies its own norm and
    tolerances to it.
    """
    term_structure: ClassVar = diffrax.AbstractTerm
    interpolation_cls: ClassVar[Callable[..., diffrax.AbstractLocalInterpolation]] = Rodas5PInterpolation
    # gradsolve's hooks (module docstring); all None / False = gradsolve's defaults.
    jac_seed: object = None
    jac_colors: object = None
    jac_mask: object = None
    block_config: object = None
    lu_fp32: bool = eqx.field(static=True, default=False)

    def _hooks(self, f):
        """(jac, solve_w) for gradsolve's step, ``f(t, y, p)`` the one-mode right-hand side."""
        jac = None
        if self.jac_seed is not None:
            seed, colors, mask = self.jac_seed, self.jac_colors, self.jac_mask
            jac = lambda t, y, p: coloured_jacobian(lambda yy: f(t, yy, p), y, seed, colors, mask)  # noqa: E731
        if self.lu_fp32 and self.block_config is not None:
            raise ValueError("Rodas5P: lu_fp32 and block_config are exclusive")
        solve_w = solve_w_fp32 if self.lu_fp32 else (
            solve_w_block(self.block_config) if self.block_config is not None else lu_solve_w)
        return jac, solve_w

    def order(self, terms):
        return 5

    def error_order(self, terms):
        return 4

    def strong_order(self, terms):
        return None

    def init(self, terms, t0, t1, y0, args):
        return None

    def _one_step(self, terms, t0, y0, dt, args):
        f = lambda t, y, a: terms.vf(t, y, a)  # noqa: E731
        jac, solve_w = self._hooks(f)
        return rodas5p_step_with_dense(f, t0, y0, dt, args, jac=jac, solve_w=solve_w)

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump
        dt = terms.contr(t0, t1)
        y1, y_err, (y_l, y_r, d1, d2, d3) = self._one_step(terms, t0, y0, dt, args)
        dense_info = dict(y_l=y_l, y_r=y_r, d1=d1, d2=d2, d3=d3)
        return y1, y_err, dense_info, None, diffrax.RESULTS.successful

    def func(self, terms, t0, y0, args):
        return terms.vf(t0, y0, args)


class Rodas5PBatched(Rodas5P):
    """Rodas5P on a batch of modes advanced with ONE shared step size.

    State ``y0`` has shape ``(B, nvar)``. ``args = (f_scalar, p_batch)``: ``f_scalar(t, y, p)`` is
    the single-mode right-hand side and ``p_batch`` its per-mode parameter (the wavenumber), leading
    axis ``B``. The Rodas5P step is vmapped over the batch at the shared ``(t0, dt)``; the error is
    ``(B, nvar)`` and the controller's norm reduces it (default: max over modes of the per-mode
    RMS over the fluid variables). The step does not call the term's vector field: it vmaps the one-mode
    step over the batch. The term's vector field (``solvers._batched_vector_field``: ``f_scalar`` vmapped
    over the modes with the same ``args``) is what the solver library calls outside the step (``func``, shape checks).
    """

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump
        f_scalar, p_batch = args
        dt = terms.contr(t0, t1)
        jac, solve_w = self._hooks(f_scalar)
        one = lambda y, p: rodas5p_step_with_dense(f_scalar, t0, y, dt, p, jac=jac, solve_w=solve_w)  # noqa: E731
        y1, y_err, (y_l, y_r, d1, d2, d3) = jax.vmap(one)(y0, p_batch)
        dense_info = dict(y_l=y_l, y_r=y_r, d1=d1, d2=d2, d3=d3)
        return y1, y_err, dense_info, None, diffrax.RESULTS.successful


class Rodas5PHermite(Rodas5P):
    """``Rodas5P`` saved through the cubic Hermite interpolant.

    Same steps, same error, same accepted mesh as ``Rodas5P``; only the values between nodes
    differ: the library's ``ThirdOrderHermitePolynomialInterpolation`` on ``y0, y1, dt f(t0, y0),
    dt f(t1, y1)``. Two extra right-hand-side calls per step.
    """
    interpolation_cls: ClassVar[Callable[..., diffrax.AbstractLocalInterpolation]] = (
        diffrax.ThirdOrderHermitePolynomialInterpolation)

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump
        dt = terms.contr(t0, t1)
        y1, y_err, _ = self._one_step(terms, t0, y0, dt, args)
        k0 = dt * terms.vf(t0, y0, args)
        k1 = dt * terms.vf(t0 + dt, y1, args)
        dense_info = dict(y0=y0, y1=y1, k0=k0, k1=k1)
        return y1, y_err, dense_info, None, diffrax.RESULTS.successful
