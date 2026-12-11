# GRAVITAX

<p>
  <a href="https://pypi.org/project/gravitax/"><img alt="PyPI" src="https://img.shields.io/pypi/v/gravitax?color=181717&cacheSeconds=3600"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-181717"></a>
  <a href="https://eclipse-ai4science.github.io/gravitax/"><img alt="Documentation" src="https://img.shields.io/badge/docs-online-181717"></a>
</p>

**A differentiable Einstein-Boltzmann code in JAX.**

GRAVITAX solves the linear Einstein-Boltzmann equations for flat cosmologies with massive neutrinos. It
returns the lensed CMB spectra (TT, EE, TE, BB), the lensing-potential spectrum, and the linear and
nonlinear matter power spectra with sigma_8. Every output has exact derivatives with respect to the
cosmological parameters. Modified gravity enters through the functions mu(a, k) and Sigma(a, k). A GPU
route computes the lensed spectra of a whole batch of cosmologies in one call, with or without their
derivatives, and the linear matter power spectrum with its derivatives. On GPUs, GRAVITAX solves the Einstein-Boltzmann equations and their derivatives with
[gradsolve](https://github.com/ECLIPSE-AI4Science/gradsolve). Typical uses are gradient-based inference, Fisher
forecasts and emulator training.

## Installation

```bash
pip install gravitax
```

GRAVITAX needs Python 3.11 or newer. The GPU route needs the `gpu` extra:

```bash
pip install "gravitax[gpu]"
```

It requires Linux, an NVIDIA GPU, CUDA 12 with `nvcc` on `PATH`, and a host C++ compiler. The extra installs
`jax[cuda12]` and [gradsolve](https://github.com/ECLIPSE-AI4Science/gradsolve), which provides the CUDA kernels.

## Quick start on a CPU

```python
from gravitax import set_params, get_results, compute_pk
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import PK_PERFORMANCE_RECOMB_SPLIT

pars = set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, As=2.1e-9, ns=0.9649, tau=0.0544,
                  lmax=2500, lens_potential_accuracy=1)       # lens_potential_accuracy > 0 turns lensing on
results = get_results(pars)
spectra = results.get_cmb_power_spectra()                     # D_l in muK^2, columns TT, EE, BB, TE
lensed = spectra["lensed_scalar"]                             # shape (lmax + 1, 4)
phi_phi = spectra["lens_potential"][:, 0]                     # [L(L+1)]^2 C_L^phiphi / 2pi

p = pars.to_cosmo_params()                                    # the same cosmology as a dictionary
bg = compute_background(p)
thermo_pk = compute_thermodynamics(bg, p, recomb_split=PK_PERFORMANCE_RECOMB_SPLIT)
pk = compute_pk(bg, thermo_pk, p, precision="performance")    # linear P(k, z), by default at z = 0
pk["k"], pk["P_k"][0], pk["sigma_8"][0]                       # k [1/Mpc], P(k) [Mpc^3], sigma_8
```

The first call compiles the solver. Later calls reuse it. `compute_pk` runs here with `precision="performance"`, a
faster configuration of its solve, which takes the thermodynamics built with `recomb_split=PK_PERFORMANCE_RECOMB_SPLIT`.
The package is quiet by default: `gravitax.set_verbose(True)`
(or `GRAVITAX_VERBOSE=1`) prints progress messages and the output of the GPU kernel builds. The CPU functions take
their numerical settings as keyword arguments; `gravitax.presets` bundles them into presets (see the
[documentation](https://eclipse-ai4science.github.io/gravitax/settings.html)).

### Nonlinear matter power spectrum

`compute_pk` applies a nonlinear model to the linear spectrum when asked: HMcode (`nonlinear="hmcode2020"` or
`"hmcode2016"`) or HALOFIT (`nonlinear="halofit"`: Takahashi et al. 2012 with the Bird et al. 2012 massive-neutrino
correction). HMcode needs the linear spectrum up to k = 100 h/Mpc, hence the larger `kmax` (in 1/Mpc):

```python
pk_nl = compute_pk(bg, thermo_pk, p, kmax=70.0, nonlinear="hmcode2020", precision="performance")
pk_nl["P_nl"][0]                                              # HMcode-2020 P(k) at z = 0 [Mpc^3]
```

## Modified gravity

Departures from general relativity follow the (mu, Sigma) parametrisation: mu(a, k) modifies the Poisson
equation for Psi, and Sigma(a, k) the equation for the lensing potential Phi + Psi. Both are specified as
amplitudes of mu - 1 and Sigma - 1 on bins in ln a and ln k:

```python
import numpy as np
from gravitax import compute_cls

mg = {"lna_edges": [np.log(1 / 4), np.log(1 / 2), 0.5],     # z = 3 to 1, then z = 1 to today (last edge past a = 1)
      "lnk_edges": np.log([1e-4, 0.03, 10.0]),               # two scale bins, k in 1/Mpc
      "mu_pix": [[0.1, 0.3], [0.2, -0.1]],                    # mu - 1, one row per time bin, one column per scale bin
      "Sigma_pix": [[-0.05, 0.15], [0.1, 0.05]]}              # Sigma - 1
q = {**p, "modified_gravity": mg}
bg_mg = compute_background(q)
cls_mg = compute_cls(bg_mg, compute_thermodynamics(bg_mg, q), q, bessel_dx=0.1)   # unlensed Dl_TT, Dl_EE, Dl_TE, Dl_pp
```

Derivatives with respect to the bin amplitudes are available in the same way as for the cosmological parameters.

## Quick start on a GPU

`gpu_spectra` takes a batch of cosmologies as arrays and returns the lensed spectra for all of them. It runs at a
named setting (ODE tolerance, grids, output range), `setting="default"` unless you pass another;
`gravitax.gpu_api.available_settings()` lists them and the [settings page](https://eclipse-ai4science.github.io/gravitax/settings.html)
describes them.

```python
from gravitax import gpu_spectra

params = {"omega_b_h2": [0.02237, 0.02240], "omega_c_h2": [0.1200, 0.1195], "h": [0.6736, 0.6740],
          "n_s": [0.9649, 0.9650], "A_s": [2.10e-9, 2.11e-9], "tau_reion": [0.0544, 0.0550]}
out = gpu_spectra(params)                  # a batch of two cosmologies
out["ell"]                                 # 2 ... 2500
out["tt"], out["ee"], out["te"], out["pp"] # lensed D_l [muK^2] and lensing potential, shape (2, n_ell)
out["status"]                             # per-cosmology status
```

`gpu_derivatives` returns the same spectra and their exact derivatives. It runs at its own setting, so call it in a
Python process of its own.

```python
from gravitax import gpu_derivatives

out = gpu_derivatives(params)
out["d_tt"]                                # shape (2, 5, n_ell): dD_l^TT along out["directions"]
out["directions"]                          # ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")
```

Here `logA` is ln(10^10 A_s). The keys `d_ee`, `d_te`, `d_pp` and `d_bb` hold the other spectra.

`gpu_pk_derivatives` returns the linear matter power spectrum at z = 0 with its derivatives along the same directions.
It runs at its own setting, so call it in a Python process of its own.

```python
from gravitax import gpu_pk_derivatives

pk = gpu_pk_derivatives(params)
pk["k"], pk["pk"]                          # k [1/Mpc] (400 values, 1e-4 to 1) and P(k) [Mpc^3], shape (2, 400)
pk["d_pk"]                                 # shape (2, 5, 400): dP(k) along pk["directions"]
```

## Derivatives

On the GPU, `gpu_derivatives` returns the CMB spectra together with their exact
derivatives, and `gpu_pk_derivatives` the linear matter power spectrum with its exact derivatives (see above). On the CPU,
`compute_pk` and `compute_cls_and_pk` can be differentiated directly with JAX (`jax.jacfwd`, `jax.jvp`): for example, the
derivative of sigma_8 with respect to omega_c h^2, continuing from the quick start:

```python
import jax

def sigma8_of(omch2):
    q = {**p, "omega_c_h2": omch2}
    bg = compute_background(q)
    thermo_pk = compute_thermodynamics(bg, q, recomb_split=PK_PERFORMANCE_RECOMB_SPLIT)
    return compute_pk(bg, thermo_pk, q, precision="performance")["sigma_8"][0]

dsigma8_domch2 = jax.jacfwd(sigma8_of)(0.1200)
```

`compute_cls` is differentiated with its default options on grids fixed at a reference cosmology: the output time grid,
the fine wavenumber
grid and the range of the Bessel tables are computed once and passed as the keywords `tau_out`, `k_fine` and
`bessel_xmax` (see the API reference). [`examples/03_differentiable_gradient.py`](examples/03_differentiable_gradient.py)
shows the steps and checks the derivative against finite differences.

## Documentation and tutorial

- [Documentation](https://eclipse-ai4science.github.io/gravitax/): installation, quickstart, settings, API reference.
- [`examples/getting_started.ipynb`](examples/getting_started.ipynb): lensed CMB spectra on a CPU, then a batch of
  spectra with their exact derivatives on a GPU and a Fisher forecast.
- [`examples/matter_power_spectrum.ipynb`](examples/matter_power_spectrum.ipynb): the linear matter power spectrum with
  its exact derivatives on a GPU, and the HALOFIT nonlinear spectrum.
- [`examples/`](examples/): short scripts for the CMB spectra, P(k) with sigma_8, and a gradient by automatic differentiation.

## Citation

If you use GRAVITAX, please cite:

- A. Spurio Mancini, *GRAVITAX: testing gravity with a differentiable Boltzmann code*, [arXiv:2612.06208](https://arxiv.org/abs/2612.06208).
- [gradsolve](https://github.com/ECLIPSE-AI4Science/gradsolve): A. Spurio Mancini, *GRADSOLVE: fast exact gradients for ODE ensembles on GPUs*, [arXiv:2609.02876](https://arxiv.org/abs/2609.02876).

GRAVITAX builds on the equations, conventions and methods of CAMB and CLASS; please cite:

- A. Lewis, A. Challinor and A. Lasenby, ApJ 538, 473 (2000), [astro-ph/9911177](https://arxiv.org/abs/astro-ph/9911177)
- A. Lewis, JCAP 10 (2026) 013, [arXiv:2607.14854](https://arxiv.org/abs/2607.14854)
- J. Lesgourgues, [arXiv:1104.2932](https://arxiv.org/abs/1104.2932)
- D. Blas, J. Lesgourgues and T. Tram, JCAP 07 (2011) 034, [arXiv:1104.2933](https://arxiv.org/abs/1104.2933)

If you use the nonlinear matter power spectrum, please cite HMcode:

- A. J. Mead et al., MNRAS 454, 1958 (2015), [arXiv:1505.07833](https://arxiv.org/abs/1505.07833)
- A. J. Mead et al., MNRAS 459, 1468 (2016), [arXiv:1602.02154](https://arxiv.org/abs/1602.02154)
- A. J. Mead et al., MNRAS 502, 1401 (2021), [arXiv:2009.01858](https://arxiv.org/abs/2009.01858)

or HALOFIT:

- R. E. Smith et al., MNRAS 341, 1311 (2003), [astro-ph/0207664](https://arxiv.org/abs/astro-ph/0207664)
- R. Takahashi et al., ApJ 761, 152 (2012), [arXiv:1208.2701](https://arxiv.org/abs/1208.2701)
- S. Bird, M. Viel and M. G. Haehnelt, MNRAS 420, 2551 (2012), [arXiv:1109.4416](https://arxiv.org/abs/1109.4416)

If you use mu and Sigma, please also cite the MGCAMB papers, whose parametrisation and conventions GRAVITAX follows:

- G.-B. Zhao et al., PRD 79, 083513 (2009), [arXiv:0809.3791](https://arxiv.org/abs/0809.3791)
- A. Hojjati, L. Pogosian and G.-B. Zhao, JCAP 08 (2011) 005, [arXiv:1106.4543](https://arxiv.org/abs/1106.4543)
- A. Zucca et al., JCAP 05 (2019) 001, [arXiv:1901.05956](https://arxiv.org/abs/1901.05956)
- Z. Wang et al., JCAP 08 (2023) 038, [arXiv:2305.05667](https://arxiv.org/abs/2305.05667)

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
