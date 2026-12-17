"""Example 04 — Hamiltonian Monte Carlo on a small CMB likelihood with NumPyro's NUTS sampler.

NUTS needs jax.grad of the log-likelihood. GRAVITAX differentiates in forward mode (jax.jacfwd);
gravitax.grad_via_jacfwd turns a function of the parameters into one that jax.grad accepts, with the
gradient built from one jax.jacfwd Jacobian of that function. The cost of a gradient therefore grows with
the number of parameters that enter the Einstein-Boltzmann equations, not with the number of nuisance
parameters of the likelihood.

The likelihood: the unlensed TT spectrum at l = 30-300 of mock data made at a fiducial cosmology, with
cosmic-variance errors. Two parameters are sampled, omega_c h^2 and ln(10^10 A_s); the others are fixed.
The spectra are computed on reduced grids fixed at the fiducial cosmology (80 ODE wavenumbers up to
k = 0.06 / Mpc, enough for l <= 300). The reduced grid keeps this demo short. The gradient is exact for the spectra
computed on this grid. For analysis, use the default grids. The default run uses 50 warm-up and 100 sampling
steps of NUTS, about 800 gradient evaluations.

    pip install numpyro
    python examples/04_hmc_numpyro.py
"""
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value

import gravitax
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.grids import place_k_nodes, place_tau_nodes

ELLS = np.arange(30, 301)
FIXED = {"omega_b_h2": 0.02237, "h": 0.6736, "n_s": 0.9649, "tau_reion": 0.0544, "N_eff": 3.044,
         "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05, "ell_max": 400, "mnu": 0.0, "n_run": 0.0}
FIDUCIAL = {"omega_c_h2": 0.1200, "ln10As": float(np.log(21.0))}     # A_s = 2.1e-9

# Reduced grids, held fixed at the fiducial cosmology: ODE wavenumbers, fine wavenumbers of the line-of-sight integral,
# output times, and the spacing of the tabulated spherical Bessel functions.
N_K_ODE, N_K_FINE, N_TAU, BESSEL_DX, K_MIN, K_MAX = 80, 256, 256, 0.1, 1e-4, 0.06


def make_params(omega_c_h2, ln10As):
    return dict(FIXED, omega_c_h2=omega_c_h2, A_s=jnp.exp(ln10As) * 1e-10)


def build_grids():
    """The output time grid, the fine wavenumber grid and the range of the Bessel tables at the fiducial cosmology,
    and its reionization redshift (held fixed, since tau_reion is not sampled)."""
    p0 = {k: float(v) for k, v in make_params(FIDUCIAL["omega_c_h2"], FIDUCIAL["ln10As"]).items()}
    bg0 = compute_background(p0)
    th0 = compute_thermodynamics(bg0, p0)
    k_fine = place_k_nodes(purpose="envelope", n_nodes=N_K_FINE, bg=bg0, thermo=th0, params=p0, k_range=(K_MIN, K_MAX))
    tau_out = place_tau_nodes(n_nodes=N_TAU, k_top=K_MAX, bg=bg0, thermo=th0, tau_range=(1.0, bg0["tau0"] - 1))
    bessel_xmax = float(k_fine[-1]) * (float(bg0["tau0"]) - float(tau_out[0])) + 2.0
    grids = dict(k_arr=np.geomspace(K_MIN, K_MAX, N_K_ODE), k_interp="cubic", k_fine=k_fine, tau_out=tau_out,
                 bessel_xmax=bessel_xmax, bessel_dx=BESSEL_DX)
    return grids, float(th0["z_reion"])


def make_spectrum(wrap=True):
    """theta = (omega_c h^2, ln(10^10 A_s)) -> unlensed D_l^TT at ELLS, wrapped for jax.grad (wrap=False: the bare
    function, which jax.jacfwd differentiates and jax.grad does not)."""
    grids, z_re = build_grids()

    def tt(theta):
        p = make_params(theta[0], theta[1])
        bg = compute_background(params=p)
        th = compute_thermodynamics(bg, p, z_re_fixed=z_re)
        return compute_cls(bg, th, p, **grids)["Dl_TT"][ELLS - 2]
    return gravitax.grad_via_jacfwd(tt) if wrap else tt


def model(tt, data, sigma):
    omega_c_h2 = numpyro.sample("omega_c_h2", dist.Uniform(0.10, 0.14))
    ln10As = numpyro.sample("ln10As", dist.Uniform(2.9, 3.2))
    numpyro.sample("tt", dist.Normal(tt(jnp.stack([omega_c_h2, ln10As])), sigma), obs=data)


def run(num_warmup=50, num_samples=100, max_tree_depth=3, seed=0):
    """NUTS on the mock likelihood; returns the samples (dict of arrays) and the MCMC object."""
    tt = make_spectrum()
    data = tt(jnp.array([FIDUCIAL["omega_c_h2"], FIDUCIAL["ln10As"]]))
    sigma = data * jnp.sqrt(2.0 / (2.0 * ELLS + 1.0))                  # cosmic variance, one multipole each
    kernel = NUTS(model, max_tree_depth=max_tree_depth, dense_mass=True, init_strategy=init_to_value(values=FIDUCIAL))
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), tt, data, sigma)
    return mcmc.get_samples(), mcmc


def main():
    t0 = time.perf_counter()
    samples, mcmc = run()
    print(f"NUTS finished in {time.perf_counter() - t0:.0f} s")
    mcmc.print_summary()
    for name, value in FIDUCIAL.items():
        s = np.asarray(samples[name])
        print(f"{name}: {s.mean():.5f} +- {s.std():.5f} (fiducial {value:.5f})")


if __name__ == "__main__":
    main()
