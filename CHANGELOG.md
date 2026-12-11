# Changelog

## 1.0.2

- `get_results` tabulates the spherical Bessel functions on a coarser grid in x (`bessel_dx=0.1`), which lowers its
  memory use.
- `examples/03_differentiable_gradient.py` computes the grids that `compute_cls` integrates on (the output time grid, the
  fine wavenumber grid and the range of the Bessel tables) once at the fiducial cosmology, passes them as keywords with a
  Bessel-table spacing `bessel_dx=0.1`, and leaves the ODE wavenumbers to `compute_cls`.
- The documentation states how each CPU function is differentiated with JAX: `compute_pk`, `compute_cls_and_pk` and
  `compute_lensed_cls` directly, `compute_cls` on grids fixed at a reference cosmology through the keywords `tau_out`,
  `k_fine` and `bessel_xmax`.
- The documented signature of `set_params` no longer lists `r`, `nt` and `pivot_tensor`.
- The README and the quickstart state that `gpu_derivatives`, like `gpu_pk_derivatives`, runs in a Python process of its
  own.
- The code blocks of the documentation that call `compute_cls` pass `bessel_dx=0.1`, and the API reference describes the
  keyword.
- `examples/README.md` states that examples 01 and 02 need matplotlib.
- The documentation's `compute_pk` examples use `precision='performance'`; `api.md` describes the keyword.
- Apart from `get_results`, the package code is that of 1.0.1, and so are its results.

## 1.0.1

- `gpu_spectra`, `gpu_derivatives` and `gpu_pk_derivatives` accept only the settings they run (`gpu_spectra`: `default`,
  `balanced`, `analysis`, `accurate_cmb`; `gpu_derivatives`: `default_derivatives`, `default_derivatives_b1`,
  `default_derivatives_b512`; `gpu_pk_derivatives`: `default_pk_derivatives`). Any other name raises an error.
  `gravitax.gpu_api.available_settings()` returns the settings of `gpu_spectra`. In 1.0.0, `gpu_spectra` also accepted the
  names of the massive-neutrino, derivative and matter-power-spectrum settings and ran them with massless neutrinos.
- HMcode-2020 (`compute_pk(..., nonlinear="hmcode2020")` and `hmcode2020_table`) evaluates the redshifts in batches of
  8 by default (`z_batch=None`), each batch in one vectorised call; results agree with 1.0.0 to round-off.
- `get_results` computes the unlensed spectra 1000 multipoles beyond `lmax` before lensing and returns every spectrum up
  to `lmax`. The `compute_lensed_cls` documentation states the same margin for the low-level route. In 1.0.0,
  `get_results` lensed with the unlensed spectra only up to `lmax`.
- The first GPU call clears environment variables with the prefix `PRE_`, as it does for the other prefixes of the
  settings.

## 1.0.0

First public release.

GRAVITAX is a differentiable Einstein-Boltzmann code written in JAX, with a high-level interface (`set_params`, `get_results`) and the entry points `compute_cls`, `compute_lensed_cls`, `compute_pk` and `compute_cls_and_pk`.

- **Observables.** Unlensed and lensed CMB temperature and polarisation spectra (TT, EE, TE, BB), the lensing potential spectrum, the linear matter power spectrum P(k, z) with sigma_8, and the nonlinear matter power spectrum from HMcode (`compute_pk(..., nonlinear="hmcode2020")`) or HALOFIT (`nonlinear="halofit"`).
- **Physics.** LCDM, massive neutrinos, dark energy with a CPL equation of state, mu-Sigma modified gravity, RECFAST recombination, reionization, and curved-sky lensing.
- **Derivatives.** Exact derivatives of the observables with respect to the cosmological parameters.
- **GPU route.** `gpu_spectra` / `GPUSpectra` (batched lensed CMB spectra) and `gpu_derivatives` / `GPUDerivatives` (the same spectra with their derivatives along omega_b h^2, omega_c h^2, h, ln 10^10 A_s and n_s) and `gpu_pk_derivatives` / `GPUPkDerivatives` (the linear matter power spectrum at z = 0 with its derivatives along the same directions), at named settings (`default`, `balanced`, `analysis`, `accurate`) that ship as package data.
- **Messages.** Quiet by default; `set_verbose(True)` or `GRAVITAX_VERBOSE=1` shows progress messages and the GPU kernel build output.
- **Documentation and examples.** Documentation, a tutorial notebook and scripts under `examples/`.
