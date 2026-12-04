"""Time limit of the step-size guard.

Each route fixes the time [Mpc] up to which the guard term enters the error norm of a step; None means the guard acts at all times.
The forward route uses 1000 Mpc. An explicit option always overrides the route.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

PSI_GUARD_TMAX = 1000.0
PSI_TMAX_BY_ROUTE = {"forward": PSI_GUARD_TMAX, "plain": None, "gradient": None}
ROUTE_ENV = "GRAVITAX_PSI_ROUTE"        # the process's route when no route() context is open; unset = 'forward'


class _RouteDefault:
    """Sentinel for 'the current route's psi-guard limit' in keyword defaults."""

    def __repr__(self):
        return "ROUTE_DEFAULT"


ROUTE_DEFAULT = _RouteDefault()
_STACK: list = []


def _check(name):
    if name not in PSI_TMAX_BY_ROUTE:
        raise ValueError(f"unknown psi route {name!r}; known: {sorted(PSI_TMAX_BY_ROUTE)}")
    return name


def current_route():
    """The innermost open route(), else the environment's GRAVITAX_PSI_ROUTE, else 'forward'."""
    if _STACK:
        return _STACK[-1]
    return _check(os.environ.get(ROUTE_ENV) or "forward")


@contextmanager
def route(name):
    """Run a block on route `name` ('forward' | 'plain' | 'gradient')."""
    _STACK.append(_check(name))
    try:
        yield name
    finally:
        _STACK.pop()


def default_psi_tmax(name=None):
    """The psi-guard time limit [Mpc] of route `name` (default: the current route); None = the guard at all times."""
    return PSI_TMAX_BY_ROUTE[_check(name) if name is not None else current_route()]


def resolve(psi_tmax, name=None):
    """psi_tmax itself, or the route's limit when it is ROUTE_DEFAULT."""
    return default_psi_tmax(name) if psi_tmax is ROUTE_DEFAULT else (None if psi_tmax is None else float(psi_tmax))