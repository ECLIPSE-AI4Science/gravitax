# GRAVITAX

GRAVITAX is a JAX package that solves the coupled Einstein–Boltzmann equations
for cosmological perturbations and returns the observables of linear theory.
It computes the unlensed and lensed CMB angular power spectra (TT, EE, TE, BB),
the lensing potential spectrum C_L^φφ, the linear matter power spectrum P(k, z)
and σ₈, for flat ΛCDM with massive neutrinos. The GPU route returns exact derivatives with respect to the
cosmological parameters; on the CPU, the functions of the JAX route are differentiated with JAX (see the
[API reference](api.md)).

The package has two routes. The JAX route (`set_params`, `get_results`,
`compute_cls`, `compute_pk`) runs one cosmology at a time on a CPU or a GPU.
The GPU route (`gpu_spectra`, `gpu_derivatives`, `gpu_pk_derivatives`) computes the
lensed spectra of a whole batch of cosmologies on one GPU, with or without their
exact derivatives, and the linear matter power spectrum with its derivatives, at named settings. Both serve gradient-based inference, emulator
training with exact Jacobians and Fisher forecasts.

## Pages

| Page | What is there |
|---|---|
| [Installation](installation.md) | `pip install gravitax`, the GPU extra and what the GPU route needs |
| [Quickstart](quickstart.md) | Three short examples: JAX route, batched spectra, spectra with derivatives |
| [Tutorials](tutorials.md) | Two notebooks: CMB spectra with derivatives and a Fisher forecast; the matter power spectrum with derivatives and HALOFIT |
| [Settings](settings.md) | The named settings of the GPU route, the parameter box they are built for, settings for derivatives |
| [API reference](api.md) | The public functions and classes |
| [Citation](citation.md) | How to cite GRAVITAX |
| [Examples](https://github.com/ECLIPSE-AI4Science/gravitax/tree/main/examples) | Runnable scripts for the CMB spectra, P(k) and σ₈, and exact gradients |
| [README](https://github.com/ECLIPSE-AI4Science/gravitax#readme) | One-page overview of the package |
| [Changelog](https://github.com/ECLIPSE-AI4Science/gravitax/blob/main/CHANGELOG.md) | Release history |
| [License](https://github.com/ECLIPSE-AI4Science/gravitax/blob/main/LICENSE) | MIT |
