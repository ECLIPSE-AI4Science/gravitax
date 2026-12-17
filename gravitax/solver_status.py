"""Status of an ODE solve: one code per mode (or per row of a batch).

0 complete; 1 max_steps reached; 2 step size too small; 3 any other solver failure. A solve with a status other than 0
returns NaN in place of its arrays. No host callback is compiled by these helpers (a program with one is not written
to JAX's persistent compilation cache); the public functions read the status after the compiled call (_check_status).
"""
import contextlib

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

try:                                   # equinox's module that resolves on_error="default" when an error check is traced
    import equinox._errors as _eqx_errors
except ImportError:                    # pragma: no cover
    _eqx_errors = None

_STATUS_MESSAGES = {
    1: "The solver reached max_steps before the end of the integration; increase max_steps.",
    2: "The solver step size became too small before the end of the integration.",
    3: "The solver failed before the end of the integration.",
}


def _diffrax_status(result):
    """Status code (int32, 0 to 3) of a diffrax solution's ``result``."""
    R = diffrax.RESULTS
    return jnp.where(result == R.successful, 0,
                     jnp.where(result == R.max_steps_reached, 1,
                               jnp.where(result == R.dt_min_reached, 2, 3))).astype(jnp.int32)


def _mask_failed(x, status):
    """x, or NaN where status != 0 (status broadcasts against x). Identical to x where status == 0."""
    return jnp.where(status == 0, x, jnp.nan)


def _with_status(out, status, return_status):
    """The tuple out, followed by status when return_status."""
    return (*out, status) if return_status else out


def _check_status(status, k=None):
    """Host check of a status array: raises RuntimeError naming the first failure code present (1, then 2, then 3).
    With k (the wavenumbers, same shape as status) the message ends with the first failing mode."""
    st = np.asarray(status)
    for code in (1, 2, 3):
        bad = st == code
        if np.any(bad):
            msg = _STATUS_MESSAGES[code]
            if k is not None:
                kk = np.asarray(k)
                if kk.shape == st.shape and st.ndim == 1:
                    msg += f" (first failing mode: k = {float(kk[np.argmax(bad)]):.4g} Mpc^-1)"
            raise RuntimeError(msg)


def _solve_lane(sol):
    """(solution with ys masked to NaN on failure, status) of a diffrax solution made with throw=False."""
    status = _diffrax_status(sol.result)
    return eqx.tree_at(lambda s: s.ys, sol, _mask_failed(sol.ys, status)), status


def _worst_status(status):
    """The worst (largest) status over modes as a float64 scalar: the 'solver_status' value of an output dict. A float,
    so that jax.jacfwd of the whole dict works."""
    return jnp.max(jnp.asarray(status)).astype(jnp.float64)


def _raise_if_failed(status, k=None, tracing=False):
    """Raise (_check_status) when status is a concrete array. Does nothing under a jax transformation: tracing is True
    (the caller's inputs are traced) or status is a tracer; the NaN stands and 'solver_status' says why."""
    if tracing or isinstance(status, jax.core.Tracer):
        return
    _check_status(status, k)


@contextlib.contextmanager
def _equinox_checks_nan():
    """Trace-time scope for GRAVITAX's own diffrax solves. diffrax.diffeqsolve checks its inputs (saveat.ts, dt0) with
    equinox error_if whatever throw is; under equinox's default those checks compile a host callback, and JAX does not
    write a program with a host callback to its persistent compilation cache. Inside this scope the checks compile as
    NaN instead. The scope covers only the tracing of GRAVITAX's solves: the user's own equinox code, before and after,
    keeps the user's setting (EQX_ON_ERROR or equinox's default). GRAVITAX's inputs to these checks are valid by
    construction; the failures that matter come back through the solve's status (throw=False)."""
    if _eqx_errors is None or not hasattr(_eqx_errors, "EQX_ON_ERROR"):
        yield
        return
    old = _eqx_errors.EQX_ON_ERROR
    _eqx_errors.EQX_ON_ERROR = "nan"
    try:
        yield
    finally:
        _eqx_errors.EQX_ON_ERROR = old


def diffeqsolve(*args, **kwargs):
    """diffrax.diffeqsolve, traced inside _equinox_checks_nan. Every diffrax solve of the package goes through here."""
    with _equinox_checks_nan():
        return diffrax.diffeqsolve(*args, **kwargs)
