"""Tests for compute_cls_and_pk: parity of P(k) with compute_pk, finiteness, derivatives
derivatives and argument validation.

Uses the ``fiducial_params`` fixture from conftest.py
(tests/conftest.py).
"""
import numpy as np
import pytest

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax import compute_cls, compute_pk


def _planck18_setup(fiducial_params):
    background = compute_background(fiducial_params)
    return (fiducial_params, background,
            compute_thermodynamics(background, fiducial_params))


def test_compute_cls_and_pk_matched_knobs_pk_parity(fiducial_params):
    """P(k) at matched knobs agrees with standalone compute_pk to rtol=2e-3.

    compute_pk is called with drop_polarization=False so both use the full NVAR=80
    hierarchy.
    """
    from gravitax import compute_cls_and_pk

    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    # ell_max is irrelevant to P(k) parity; shrink the C_ℓ grid.
    params = {**params, 'ell_max': 300}

    # Small grid: the parity claim doesn't depend on
    # the C_ℓ grid. nk_test=30 over [1e-4, 10] log-spaced gives ~22
    # modes at k<=0.5, above the joint pipeline's 16-mode C_ell coverage minimum.
    nk_test = 30

    # Standalone P(k) at MATCHED grid AND matched hierarchy (drop_polarization=False
    # => full NVAR=80, same as the joint) so the comparison isolates tau_start.
    pk_solo = compute_pk(bkg, thermo_hist, params, kmax=10.0, nk=nk_test,
                         lmax_pk=25, solver='kvaerno5', drop_polarization=False)

    # Joint at MATCHING knobs (same nk + k range + solver).
    cls_joint, pk_joint = compute_cls_and_pk(
        bkg, thermo_hist, params,
        lmax_joint=25,
        nk_joint=nk_test, k_min_joint=1e-4, kmax_joint=10.0,
        solver='kvaerno5',
        N_k_fine=200, N_tau=200, bessel_dx=0.1,  # minimal grid
    )

    np.testing.assert_allclose(np.asarray(pk_joint['P_k']),
                               np.asarray(pk_solo['P_k']),
                               rtol=2e-3, atol=0.0,
                               err_msg="joint P(k) differs from standalone P(k)")
    np.testing.assert_allclose(np.asarray(pk_joint['sigma_8']),
                               np.asarray(pk_solo['sigma_8']),
                               rtol=2e-3, atol=0.0,
                               err_msg="joint sigma_8 differs from standalone sigma_8")


def test_compute_cls_and_pk_all_outputs_finite(fiducial_params):
    """All joint outputs are finite at high k.

    kmax_joint=10 includes the top-k P(k) modes (k~6.7, 10).
    """
    from gravitax import compute_cls_and_pk

    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    # ell_max does not affect the P(k) modes (the ODE solve over k), so the C_ℓ
    # grid is small (small ell_max + coarse bessel_dx => a tiny Bessel
    # table).
    params = {**params, 'ell_max': 300}
    cls_j, pk_j = compute_cls_and_pk(
        bkg, thermo_hist, params, lmax_joint=25,
        nk_joint=30, k_min_joint=1e-4, kmax_joint=10.0, solver='kvaerno5',
        N_k_fine=200, N_tau=200, bessel_dx=0.1,
    )
    for name, arr in [*cls_j.items(), *pk_j.items()]:
        a = np.asarray(arr)
        if a.dtype.kind != 'f':  # skip int index arrays (e.g. 'ells')
            continue
        bad = int(np.sum(~np.isfinite(a)))
        assert bad == 0, f"joint output {name!r}: {bad} entries failed the check"


def test_compute_cls_and_pk_rodas5_outputs_finite(fiducial_params):
    """All joint outputs are finite with the DEFAULT solver rodas5.

    rodas5 is compute_cls_and_pk's default solver; the per-k tolerance is
    solver-agnostic (both rodas5 and kvaerno5 run high-k P(k) at rtol=1e-4).
    Complements the kvaerno5 finiteness test above.
    """
    from gravitax import compute_cls_and_pk

    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    params = {**params, 'ell_max': 300}
    cls_j, pk_j = compute_cls_and_pk(
        bkg, thermo_hist, params, lmax_joint=25,
        nk_joint=30, k_min_joint=1e-4, kmax_joint=10.0, solver='rodas5p',
        N_k_fine=200, N_tau=200, bessel_dx=0.1,
    )
    for name, arr in [*cls_j.items(), *pk_j.items()]:
        a = np.asarray(arr)
        if a.dtype.kind != 'f':
            continue
        assert int(np.sum(~np.isfinite(a))) == 0, f"joint output {name!r} failed the check"


def test_compute_cls_and_pk_derivative_amplitude_finite(fiducial_params):
    """The derivative with respect to an AMPLITUDE param (A_s) is finite AND correct.

    A_s enters only the primordial normalisation (bg/thermo stay concrete), so
    P_k ∝ A_s and sigma_8 ∝ sqrt(A_s) ⇒ d(sigma_8)/d(As_scale)|_1 = 0.5·sigma_8.
    (Gradients with respect to cosmological parameters are tested below.)
    """
    import jax
    from gravitax import compute_cls_and_pk

    params0, bg0, thermo0 = _planck18_setup(fiducial_params)
    base = {**params0, 'ell_max': 300}

    def sig8(as_scale):
        p = {**base, 'A_s': base['A_s'] * as_scale}
        _, pk = compute_cls_and_pk(bg0, thermo0, p, lmax_joint=25, nk_joint=30,
            k_min_joint=1e-4, kmax_joint=10.0, solver='rodas5p',
            N_k_fine=200, N_tau=200, bessel_dx=0.1)
        return pk['sigma_8'][0]

    val = float(sig8(1.0))
    J = float(jax.jacfwd(sig8)(1.0))
    assert np.isfinite(J) and J != 0.0, f"amplitude derivative check failed: {J}"
    np.testing.assert_allclose(J, 0.5 * val, rtol=1e-3,
                               err_msg="d(sigma_8)/d(As-scale) != 0.5*sigma_8")


def test_compute_cls_and_pk_derivative_cosmology_matches_fd(fiducial_params):
    """The derivative of sigma_8 with respect to omega_c_h2 matches central finite-difference.

    The P(k) save time tau_pk is scattered TRACED into the solver's saveat (joint.py),
    so the ODE solver captures the d(tau0)/d(param) structure-growth term, as in
    standalone compute_pk.
    """
    import jax
    from gravitax import compute_cls_and_pk

    params0, _bg, _th = _planck18_setup(fiducial_params)
    base = {**params0, 'ell_max': 300}

    def sig8(occ_scale):
        p = {**base, 'omega_c_h2': base['omega_c_h2'] * occ_scale}
        bkg = compute_background(p)
        th = compute_thermodynamics(bkg, p)
        _, pk = compute_cls_and_pk(bkg, th, p, lmax_joint=25, nk_joint=30,
            k_min_joint=1e-4, kmax_joint=10.0, solver='rodas5p',
            N_k_fine=200, N_tau=200, bessel_dx=0.1)
        return pk['sigma_8'][0]

    J = float(jax.jacfwd(sig8)(1.0))
    eps = 3e-3
    fd = (float(sig8(1.0 + eps)) - float(sig8(1.0 - eps))) / (2 * eps)
    np.testing.assert_allclose(J, fd, rtol=2e-2,
                               err_msg="joint cosmology derivative differs from FD")


@pytest.mark.slow
def test_compute_cls_and_pk_derivative_cls_cosmology_matches_fd(fiducial_params):
    """The derivative of sum Dl_TT with respect to omega_c_h2 matches central FD at N_tau=1000."""
    import jax
    from gravitax import compute_cls_and_pk

    params0, _bg, _th = _planck18_setup(fiducial_params)
    base = {**params0, 'ell_max': 300}

    def cls_loss(occ_scale):
        p = {**base, 'omega_c_h2': base['omega_c_h2'] * occ_scale}
        bkg = compute_background(p)
        th = compute_thermodynamics(bkg, p)
        cls, _ = compute_cls_and_pk(bkg, th, p, lmax_joint=25, nk_joint=30,
            k_min_joint=1e-4, kmax_joint=10.0, solver='rodas5p',
            N_k_fine=200, N_tau=1000, bessel_dx=0.1)
        return jax.numpy.sum(cls['Dl_TT'])

    J = float(jax.jacfwd(cls_loss)(1.0))
    eps = 3e-3
    fd = (float(cls_loss(1.0 + eps)) - float(cls_loss(1.0 - eps))) / (2 * eps)
    atol = 1e-2 * abs(fd)
    np.testing.assert_allclose(J, fd, rtol=6e-2, atol=atol,
                               err_msg="joint C_ℓ (sum Dl_TT) cosmology derivative differs from FD")


# (The joint forward result is guarded by the parity test above: joint P(k) vs
#  compute_pk, rtol=2e-3, relative.)


def test_compute_cls_and_pk_rejects_unsupported_lmax_joint(fiducial_params):
    from gravitax import compute_cls_and_pk
    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    with pytest.raises(ValueError, match=r"lmax_joint.*\{25, 50\}"):
        compute_cls_and_pk(bkg, thermo_hist, params, lmax_joint=37)


def test_compute_cls_and_pk_rejects_kmax_pk_above_kmax_joint(fiducial_params):
    from gravitax import compute_cls_and_pk
    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    with pytest.raises(ValueError, match=r"kmax_pk.*kmax_joint"):
        compute_cls_and_pk(bkg, thermo_hist, params,
                           kmax_joint=10.0, kmax_pk=15.0)


def test_compute_cls_and_pk_rejects_unsupported_solver(fiducial_params):
    from gravitax import compute_cls_and_pk
    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    with pytest.raises(ValueError, match=r"solver.*rodas5.*kvaerno5"):
        compute_cls_and_pk(bkg, thermo_hist, params, solver='ap_imex')


def test_compute_cls_and_pk_nan_guard_raises_on_tiny_max_steps(fiducial_params):
    """A small max_steps raises a ValueError."""
    from gravitax import compute_cls_and_pk
    params, bkg, thermo_hist = _planck18_setup(fiducial_params)
    params = {**params, 'ell_max': 300}
    with pytest.raises(ValueError, match="invalid"):
        compute_cls_and_pk(
            bkg, thermo_hist, params, lmax_joint=25,
            nk_joint=30, k_min_joint=1e-4, kmax_joint=10.0, solver='kvaerno5',
            N_k_fine=200, N_tau=200, bessel_dx=0.1, max_steps=2000)
