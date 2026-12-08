"""HMcode-2020 tables on a GPU device: the jitted table with the default row evaluation, 1, 13 and 73 redshifts, with and without
baryonic feedback, is finite and agrees with the same call on the CPU; its forward-mode derivative in omega_c h^2 (13 and 73 redshifts) too; the nonlinear step of compute_pk(nonlinear='hmcode2020') does the
same; and the nonlinear-lensing R table of the e2e route evaluates on the GPU. Skipped when JAX sees no GPU."""
import numpy as np
import pytest
import jax

jax.config.update("jax_enable_x64", True)

from gravitax import hmcode2020 as H20  # noqa: E402


def _gpu():
    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return None


GPU = _gpu()
need_gpu = pytest.mark.skipif(GPU is None, reason="no GPU visible to JAX")
K = np.geomspace(2e-4, 100.0, 172)                                   # 1/Mpc, covers [1e-3, 1e2] h/Mpc
PARAMS = dict(h=0.6766, omega_b_h2=0.02242, omega_c_h2=0.11933, n_s=0.9665, A_s=2.1e-9, T_cmb=2.7255)


def _plin(z):
    return np.tile((2e4 * K ** -1.5 / (1.0 + (K / 0.02) ** 2))[None, :], (z.size, 1)) * (1.0 + 0.1 * z[:, None]) ** -2


def _table(device, z, feedback):
    with jax.default_device(device):
        f = jax.jit(lambda: H20.hmcode2020_table(K, z, _plin(z), PARAMS, feedback=feedback, logT_AGN=7.8))
        return np.asarray(f())


@need_gpu
@pytest.mark.parametrize("z", [np.array([0.5]), np.linspace(0.0, 3.0, 13), np.linspace(0.0, 3.6, 73)])
@pytest.mark.parametrize("feedback", [False, True])
def test_hmcode2020_table_on_gpu_matches_cpu(z, feedback):
    gpu = _table(GPU, z, feedback)
    cpu = _table(jax.devices("cpu")[0], z, feedback)
    assert np.all(np.isfinite(gpu))
    np.testing.assert_allclose(gpu, cpu, rtol=1e-9, atol=0.0)


def _jac(device, z):
    def f(wc):
        return H20.hmcode2020_table(K, z, _plin(z), dict(PARAMS, omega_c_h2=wc), feedback=True, logT_AGN=7.8)
    with jax.default_device(device):
        return np.asarray(jax.jit(jax.jacfwd(f))(PARAMS["omega_c_h2"]))


@need_gpu
@pytest.mark.parametrize("nz", [13, 73])
def test_hmcode2020_jacfwd_on_gpu_matches_cpu(nz):
    z = np.linspace(0.0, 3.6, nz)
    gpu, cpu = _jac(GPU, z), _jac(jax.devices("cpu")[0], z)
    assert np.all(np.isfinite(gpu))
    np.testing.assert_allclose(gpu, cpu, rtol=1e-8, atol=1e-12 * float(np.max(np.abs(cpu))))


@need_gpu
@pytest.mark.parametrize("z", [np.array([0.0]), np.array([0.0, 1.0, 2.5])])
def test_compute_pk_nonlinear_step_on_gpu_matches_cpu(z):
    from gravitax.power_spectrum import _nonlinear_arr          # the call compute_pk(nonlinear='hmcode2020') makes after the linear solve
    P = _plin(z)

    def run(device):
        with jax.default_device(device):
            return np.asarray(jax.jit(lambda: _nonlinear_arr("hmcode2020", K, P, z, dict(PARAMS), 0.97 * P))())
    gpu, cpu = run(GPU), run(jax.devices("cpu")[0])
    assert np.all(np.isfinite(gpu))
    np.testing.assert_allclose(gpu, cpu, rtol=1e-9, atol=0.0)


@need_gpu
def test_nonlinear_lensing_table_on_gpu():
    from gravitax import kernel_spec as KS, nonlinear_lensing as NLM
    k_pk = np.asarray(KS.pk_k_nodes())
    nl = NLM.NonlinearLensing(NLM.load_model("hmcode2020", environ={}), k_pk, KS.PK_PANELS, np.geomspace(1e-4, 0.7, 180), k_pk[-40:],
                              z_max=30.0, taper_width=1.0, dz_hi=1.0)
    a = np.geomspace(1.0 / 1101.0, 1.0, 300)
    d = 3e4 * (k_pk[:, None] ** 2) / (1.0 + (k_pk[:, None] / 0.02) ** 2) * a[None, :]
    prm = dict(PARAMS, logT_AGN=7.8, N_eff=3.044)
    with jax.default_device(GPU):
        lnR, P_lin = jax.jit(nl.table)(d, a, prm)
    assert np.all(np.isfinite(np.asarray(lnR))) and np.all(np.isfinite(np.asarray(P_lin)))
