# Changelog

## 1.0.0

First public release.

GRAVITAX is a differentiable Einstein-Boltzmann code written in JAX, with a high-level interface (`set_params`, `get_results`) and the entry points `compute_cls`, `compute_lensed_cls`, `compute_pk` and `compute_cls_and_pk`.

- **Observables.** Unlensed and lensed CMB temperature and polarisation spectra (TT, EE, TE, BB), the lensing potential spectrum, the linear matter power spectrum P(k, z) with sigma_8, and the nonlinear matter power spectrum from HMcode (`compute_pk(..., nonlinear="hmcode2020")`) or HALOFIT (`nonlinear="halofit"`).
- **Physics.** LCDM, massive neutrinos, dark energy with a CPL equation of state, mu-Sigma modified gravity, RECFAST recombination, reionization, and curved-sky lensing.
- **Derivatives.** Exact derivatives of the observables with respect to the cosmological parameters.
- **GPU route.** `gpu_spectra` / `GPUSpectra` (batched lensed CMB spectra) and `gpu_derivatives` / `GPUDerivatives` (the same spectra with their derivatives along omega_b h^2, omega_c h^2, h, ln 10^10 A_s and n_s) and `gpu_pk_derivatives` / `GPUPkDerivatives` (the linear matter power spectrum at z = 0 with its derivatives along the same directions), at named settings (`default`, `balanced`, `analysis`, `accurate`) that ship as package data.
- **Messages.** Quiet by default; `set_verbose(True)` or `GRAVITAX_VERBOSE=1` shows progress messages and the GPU kernel build output.
- **Documentation and examples.** Documentation, a tutorial notebook and scripts under `examples/`.
