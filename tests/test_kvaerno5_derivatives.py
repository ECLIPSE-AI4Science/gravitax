"""The derivative of compute_cls(solver='kvaerno5') matches finite differences."""
import os

import numpy as np
import pytest
import jax
import jax.numpy as jnp
import diffrax

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics, solve_recombination_history
from gravitax.assembly import compute_cls
from gravitax.grids import place_k_nodes, place_tau_nodes

_SENTINEL_REF = os.path.join(os.path.dirname(__file__), 'fixtures',
                             'kvaerno5_forward_ref.npz')

PARAM_NAMES = ['omega_b_h2', 'omega_c_h2', 'h', 'n_s', 'A_s', 'tau_reion']
THETA0 = jnp.array([0.02237, 0.1200, 0.6736, 0.9649, 2.1e-9, 0.0544])
FD_EPS = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-3])
FIXED = {'N_eff': 3.044, 'mnu': 0.0, 'T_cmb': 2.7255, 'Y_He': 0.245, 'n_run': 0.0, 'ell_max': 2500,
         'k_pivot': 0.05}


def _make_params(theta):
    return {'omega_b_h2': theta[0], 'omega_c_h2': theta[1], 'h': theta[2],
            'n_s': theta[3], 'A_s': theta[4], 'tau_reion': theta[5], **FIXED}


def _scaffold(N_k_ode, N_k_fine, N_tau):
    pc = {k: (float(v) if isinstance(v, (jnp.ndarray, float)) else v)
          for k, v in _make_params(THETA0).items()}
    bkg = compute_background(pc)
    recomb_data = solve_recombination_history(bkg, pc)
    thermo_hist = compute_thermodynamics(bkg, pc)
    z_re = float(thermo_hist['z_reion'])
    k_nodes = place_k_nodes(purpose="acoustic", n_nodes=N_k_ode, bg=bkg, thermo=thermo_hist, params=pc)
    k_fine = place_k_nodes(
            purpose="envelope",
            n_nodes=N_k_fine,
            bg=bkg,
            thermo=thermo_hist,
            params=pc,
            k_range=(k_nodes[0], k_nodes[-1]))
    tau_out = place_tau_nodes(
            n_nodes=N_tau,
            k_top=k_nodes[-1],
            bg=bkg,
            thermo=thermo_hist,
            tau_range=(1.0, bkg['tau0'] - 1))
    bessel_xmax = float(k_fine[-1]) * (float(bkg['tau0']) - float(tau_out[0])) + 2.0
    return dict(recomb_data=recomb_data, z_re=z_re, k_arr=k_nodes, k_fine=k_fine,
                tau_out=tau_out, bessel_xmax=bessel_xmax)


def _loss(scaf):
    def loss(theta):
        p = _make_params(theta)
        bkg = compute_background(p)
        th = compute_thermodynamics(bkg, p, recomb_data=scaf['recomb_data'],
                                    z_re_fixed=scaf['z_re'])
        res = compute_cls(bkg, th, p, k_interp='cubic', k_arr=scaf['k_arr'], k_fine=scaf['k_fine'],
                          tau_out=scaf['tau_out'], bessel_xmax=scaf['bessel_xmax'],
                          solver='kvaerno5', adjoint=diffrax.ForwardMode())
        return jnp.sum(res['Dl_TT'])
    return loss


def test_kvaerno5_derivative_nonzero():
    """The derivative of compute_cls(solver='kvaerno5') is nonzero."""
    jac = np.asarray(jax.jacfwd(_loss(_scaffold(15, 120, 60)))(THETA0))
    assert np.all(np.isfinite(jac)), f"unexpected derivative: {jac}"
    assert np.any(jac != 0.0), "the derivative is zero"


@pytest.mark.slow
def test_kvaerno5_forward_matches_reference():
    """The kvaerno5 forward value matches the stored reference at this exact config to rtol 1e-6 (about 3x the spread between
    CPUs / JAX versions of this adaptive solve at rtol 1e-4: 5.6e-8 TT, 3.0e-7 EE between two machines).
    """
    ref = np.load(_SENTINEL_REF)
    N_k_ode, N_k_fine, N_tau, rtol, atol = (int(ref['cfg'][0]), int(ref['cfg'][1]),
                                            int(ref['cfg'][2]), float(ref['cfg'][3]),
                                            float(ref['cfg'][4]))
    scaf = _scaffold(N_k_ode, N_k_fine, N_tau)
    pc = {k: (float(v) if isinstance(v, (jnp.ndarray, float)) else v)
          for k, v in _make_params(THETA0).items()}
    bkg = compute_background(pc)
    thermo_hist = compute_thermodynamics(bkg, pc, recomb_data=scaf['recomb_data'],
                                    z_re_fixed=scaf['z_re'])
    # every knob written out (the 1.1 defaults): the pin moves only when the computation does, not with a default.
    # Pin regenerated on the 1.1 tree: the earlier pin was 10.8 % (TT) / 13.5 % (EE) away from public
    # 1.0.1 already; 1.0.1 -> 1.1 changes this computation by 7.2e-7 / 3.3e-6, all from bessel_dx 0.01 -> 0.1 (with it set back,
    # 1.1 equals 1.0.1 to 4.4e-16; k_fine_mode, chunk_size and max_steps have no effect with these explicit grids). Public 1.0.1
    # against the June pin: TT 10.8 %, EE 13.5 %, TE 6.9 % of its maximum.
    res = compute_cls(bkg, thermo_hist, pc, k_interp='cubic', k_arr=scaf['k_arr'], k_fine=scaf['k_fine'],
                      tau_out=scaf['tau_out'], bessel_xmax=scaf['bessel_xmax'],
                      solver='kvaerno5', rtol=rtol, atol=atol, ell_sampling='mid', k_fine_mode='trapu', bessel_dx=0.1)
    for spec in ('Dl_TT', 'Dl_EE', 'Dl_TE'):
        np.testing.assert_allclose(
            np.asarray(res[spec]), ref[spec], rtol=1e-6,
            atol=(1e-6 * float(np.max(np.abs(ref[spec]))) if spec == 'Dl_TE' else 0),   # TE crosses zero: against its maximum
            err_msg=f'{spec}: kvaerno5 forward differs from the stored reference',
        )


@pytest.mark.slow
def test_kvaerno5_derivative_fd_match():
    """The derivative agrees with central finite differences."""
    scaf = _scaffold(64, 800, 300)
    loss = _loss(scaf)
    ad = np.asarray(jax.jacfwd(loss)(THETA0))
    th0 = np.asarray(THETA0)
    fd = np.zeros(6)
    for ip in range(6):
        eps = FD_EPS[ip] * abs(th0[ip])
        tp = th0.copy(); tp[ip] += eps
        tm = th0.copy(); tm[ip] -= eps
        fd[ip] = (float(loss(jnp.asarray(tp))) - float(loss(jnp.asarray(tm)))) / (2 * eps)
    relerr = np.abs(ad - fd) / (np.abs(fd) + 1e-300)
    assert np.all(np.isfinite(ad)), f"unexpected AD result: {ad}"
    assert np.all(ad != 0.0), f"AD has a zero entry: {ad}"
    well = {'omega_c_h2': 1, 'h': 2, 'n_s': 3, 'A_s': 4, 'tau_reion': 5}
    for name, i in well.items():
        assert relerr[i] < 0.02, f"{name}: AD-FD relerr {relerr[i]:.3e} >= 2%"
