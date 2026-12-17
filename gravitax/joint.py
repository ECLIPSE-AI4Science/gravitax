"""compute_cls_and_pk: the CMB spectra and the linear matter power spectrum of one cosmology.

The C_ell are those of compute_cls and P(k) is that of compute_pk, each solved with its own perturbation settings; this
function sets their grids and outputs from one set of options."""
from __future__ import annotations

import numpy as np

import jax


_SUPPORTED_LMAX = (25, 50)
_SUPPORTED_SOLVERS = ('rodas5p', 'kvaerno5')


def _validate_joint_kwargs(lmax_joint, solver, kmax_joint, kmax_pk):
    if lmax_joint not in _SUPPORTED_LMAX:
        raise ValueError(
            f"lmax_joint={lmax_joint!r}; supported values are "
            f"{set(_SUPPORTED_LMAX)}.")
    if solver not in _SUPPORTED_SOLVERS:
        raise ValueError(
            f"solver={solver!r}; joint API supports {_SUPPORTED_SOLVERS}.")
    if kmax_pk is not None and kmax_pk > kmax_joint:
        raise ValueError(
            f"kmax_pk={kmax_pk!r} > kmax_joint={kmax_joint!r}; "
            f"P(k) output range cannot exceed the joint solve range.")


def compute_cls_and_pk(
    bg, thermo, params,
    *,
    lmax_joint: int = 25,
    solver: str = 'rodas5p',
    nk_joint: int = 600,
    k_min_joint: float = 1e-5,
    kmax_joint: float = 10.0,
    z_arr=None,
    kmax_pk=None,
    nk_pk_out=None,
    N_k_fine=None,
    N_tau=None,
    los_method: str = 'trapezoid',
    lens_method: str = 'limber_hybrid',
    bessel_dx: float = 0.1,
    rtol=None,
    atol=None,
    max_steps=None,
):
    """The CMB spectra and the linear P(k) of one cosmology.

    The C_ell are compute_cls(bg, thermo, params, N_k_fine=N_k_fine, N_tau=N_tau, lens_method=lens_method,
    bessel_dx=bessel_dx, solver=solver) (N_k_fine and N_tau None: compute_cls's defaults) and P(k) is compute_pk(bg, thermo, params, z_arr=z_arr, k_arr=k, solver=solver)
    on the nk_joint wavenumbers k log-spaced from k_min_joint to kmax_joint. Under jax.jacfwd
    the C_ell grids are those compute_cls places at the cosmology's value (their nodes carry no tangent).

    rtol, atol: None (default) keeps each function's own tolerances; given, both solves use them uniformly over k.
    max_steps: None (default) keeps each function's own step cap; given, it applies to both solves.
    lmax_joint and nk_pk_out are accepted for compatibility (lmax_joint must be 25 or 50); the multipole truncations
    are compute_cls's and compute_pk's. kmax_pk may not exceed kmax_joint.

    Returns
    -------
    (cls_dict, pk_dict)
        compute_cls's and compute_pk's return values. Each has the key ``'solver_status'`` of its function: called
        directly, a failed ODE solve raises RuntimeError; under jax.jit, jax.vmap or a derivative transform the NaN stands
        and ``'solver_status'`` says why.
    """
    from gravitax.assembly import compute_cls
    from gravitax.power_spectrum import compute_pk
    from gravitax.solvers import resolve_solver_alias
    solver = resolve_solver_alias(solver)
    _validate_joint_kwargs(lmax_joint, solver, kmax_joint, kmax_pk)

    if (params.get('dark_energy_model', 'fluid') != 'fluid'
            or float(params.get('w0', -1.0)) != -1.0
            or float(params.get('wa', 0.0)) != 0.0):
        raise NotImplementedError(
            "This configuration is not available in this release.")
    if float(params.get('omk', 0.0)) != 0.0:
        raise NotImplementedError(
            "This configuration is not available in this release.")
    if los_method != 'trapezoid':
        raise NotImplementedError(
            "This configuration is not available in this release.")

    cls_kw = dict(lens_method=lens_method, bessel_dx=bessel_dx, solver=solver)
    if N_k_fine is not None:
        cls_kw.update(N_k_fine=N_k_fine)
    if N_tau is not None:
        cls_kw.update(N_tau=N_tau)
    pk_kw = dict(solver=solver)
    if max_steps is not None:
        cls_kw.update(max_steps=max_steps)
        pk_kw.update(max_steps=max_steps)
    if rtol is not None or atol is not None:
        cls_kw.update(per_k_tol=None, rtol=1e-5 if rtol is None else rtol, atol=1e-8 if atol is None else atol)
        pk_kw.update(rtol=rtol, atol=atol)

    cls = compute_cls(bg, thermo, params, **cls_kw)
    k = np.logspace(np.log10(k_min_joint), np.log10(kmax_joint), nk_joint)
    pk = compute_pk(bg, thermo, params, z_arr=[0.0] if z_arr is None else z_arr, k_arr=k, **pk_kw)
    for name, arr in (('Dl_TT', cls['Dl_TT']), ('P_k', pk['P_k']), ('sigma_8', pk['sigma_8'])):
        if not isinstance(arr, jax.core.Tracer) and not bool(np.all(np.isfinite(np.asarray(arr)))):
            raise ValueError(f'compute_cls_and_pk returned an invalid {name}.')
    return cls, pk