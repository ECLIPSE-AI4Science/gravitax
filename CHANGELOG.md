# Changelog

## 1.1.0

- Settings page: a section on the precision of the spectra (the line-of-sight kernel in float32 for the spectra settings, float64 for the derivative settings), with the `default` setting's errors on an H200 and an RTX 5090, and with the kernel in float64.
- The `'analysis'` setting runs the post stage in chunks of 128 cosmologies, which lowers the peak GPU memory at batches above 128. Batches of up to 128 cosmologies are computed exactly as before.
- `gpu_derivatives` takes two more settings, `'balanced_derivatives'` and `'balanced_derivatives_b512'` (batches of 512): the paper's balanced derivative configuration (the distance grid and kernel options of `balanced`, tolerance factor 0.1), with 1.1's default opacity, background quadrature and phiphi spline, and the fine-k quadrature of the default derivative settings. The batch-size check allows `'balanced_derivatives'` at most 128 cosmologies per call and `'balanced_derivatives_b512'` at most 512.
- GPU functions (`gpu_spectra`, `gpu_derivatives`, `gpu_pk_derivatives` and their classes) check the batch size before a call: when it is larger than the batch validated for the setting, or estimated not to fit in JAX's memory pool on the GPU, they raise `ValueError` naming the largest batch that fits. `GRAVITAX_MEMORY_CHECK=0` skips the check.
- GPU functions: building the line-of-sight tables of the `'balanced'` and `'accurate'` settings needs less GPU memory (the selection of the table blocks works through the multipole rows a slice at a time). Results are unchanged, bit for bit.
- The `'balanced'` and `'accurate'` settings run the post stage in chunks of 128 cosmologies (was 256), which lowers the peak GPU memory at large batches. The spectra change at round-off level (below 1e-6 of their maximum).
- Installation: a section on repeatable results on a GPU (XLA's autotuning choices are kept in the compilation cache folder; how to get results that do not depend on that folder).
- GPU functions: `BOLTZMANN_BESSEL_BUILD=device` builds the spherical Bessel tables on the GPU instead of with SciPy on the CPU (opt-in; the default is unchanged): no tables are written to disk and the first run in a new environment is faster. The results agree with the default build to round-off. See Installation.
- Settings and options that are not supported now always raise `NotImplementedError` (or `ValueError` for inconsistent input files) with the message "This configuration is not available in this release.", also when Python runs with `-O`.
- The `'accurate'` and `'balanced'` settings solve the perturbations of the shorter modes, late in time, with a reduced system once the free-streaming radiation no longer affects the spectra; the spectra change by less than one twentieth of each setting's accuracy. `'default'` and `'accurate_cmb'` are unchanged.
- New setting `'accurate'` for `gpu_spectra` and `GPUSpectra`: lensed CMB spectra to l = 2500 in the same parameter box as `'default'` and `'balanced'`, more accurate than `'balanced'`. `'accurate_cmb'` (spectra to l = 5000) is unchanged.
- `gpu_spectra(..., device=True)` and `GPUSpectra(...)(..., device=True)` return the spectra as JAX arrays on the GPU, without the copy to the host. The default is unchanged.
- `gpu_derivatives(..., device=True)` and `GPUDerivatives(...)(..., device=True)` return the spectra and their derivatives as JAX arrays on the GPU, without the copy to the host. The default is unchanged.
- `gpu_spectra` computes the spectra with massive neutrinos: add the key `mnu` (the sum of the neutrino masses in eV, from
  0 to 0.3 eV) to `params`, at the settings `'default'`, `'balanced'` or `'accurate_cmb'`. `num_massive_nu=1` (the
  default) has one massive state, `num_massive_nu=3` three degenerate states; N_eff is 3.044 in total.
- GPU route (`gpu_spectra`, `gpu_derivatives` and their classes): a setting's JAX memory variable (`XLA_PYTHON_CLIENT_MEM_FRACTION`) is set only where your environment leaves it unset, and takes effect when the route makes the first JAX computation of the process. The route sets no other memory variable, so JAX's own defaults apply unless you set them. If JAX has already started, the route warns once.
- Derivative settings (`default_derivatives` and its `_b1`, `_b512` versions): the spline tables' tridiagonal systems are solved by parallel cyclic reduction, as in the forward settings. Values are unchanged; derivatives change at round-off level.
- `gpu_spectra`: less host work per call (the parameters move to the GPU in one transfer; the output checks run on the GPU). Results are unchanged.
- The GPU route needs gradsolve 0.6.1 or later, below 0.8.
- GPU functions: the spherical Bessel tables are saved to the disk cache after they are built, so later processes load them instead of building them again. They take several gigabytes; see Installation for where they are kept and how to move them.
- `default_derivatives_b1` setting: the last part of the pre stage runs on the GPU for every batch size, as in the other derivative settings at larger batches (values change at round-off level).
- Removed an unused variable from the accurate_cmb settings files.
- Removed an unused variable from the derivative settings files.
- `gravitax.gpu_function` with `gpu_derivatives` under `jax.jit`: the fixed inputs (such as `tau_reion`) may be arguments of the jitted function, so one compilation serves all their values. A derivative with respect to a fixed input raises an error, as before.
- `gravitax.gpu_function` with `gpu_derivatives`: `jax.grad` and `jax.vjp` combine the derivatives of the source functions
  with one reverse pass through the line-of-sight integral and the lensing step, instead of contracting the Jacobian of the
  spectra.
- `gravitax.grad_via_jacfwd` and `gravitax.gpu_function` make the CPU and GPU functions usable with `jax.grad`: the gradient is
  built from one forward-mode Jacobian (`jax.jacfwd`, or the Jacobian the GPU functions return), so its cost grows with the
  parameters that enter the Einstein-Boltzmann equations. A bare `jax.grad` through `compute_cls` still raises. New example
  `examples/04_hmc_numpyro.py`: NumPyro's NUTS sampler on a small CMB likelihood. `compute_cls(adjoint=...)` accepts
  `diffrax.ForwardMode()` only.
- An ODE solve that stops before the end of the integration (`max_steps` reached, or a step size too small) raises an error when the function is called directly. Under `jax.jit`, `jax.vmap` or the derivative transforms, and in `compute_cls_batch` and `compute_pk_batched`, the affected spectra are NaN and the new key `'solver_status'` of the output says why (0.0 complete, 1.0 `max_steps` reached, 2.0 step size too small, 3.0 other failure). The package no longer sets `EQX_ON_ERROR`. On the CPU, `compute_cls` applies `max_steps` as given (default now 262144); `gpu_max_steps` caps it on a GPU.
- interpax >= 0.3.16 (was >= 0.3.12).
- **CPU route.** `compute_cls`, `compute_pk`, `compute_cls_and_pk` and the tensor modes integrate each wavenumber with
  the adaptive Rodas5P solver of gradsolve, which becomes a dependency (gradsolve >= 0.6.0). The default preset is now
  `'default'` (Rodas5P with per-k tolerances); `'kvaerno5_per_k'`, the default of version 1.0.0, stays available, also as
  `compute_cls(..., solver='kvaerno5')`. Results of the default change within its accuracy.
- `compute_cls`, `compute_cls_batch` and `compute_cls_and_pk`: the spherical-Bessel tables use a grid spacing of 0.1
  (`bessel_dx`, previously 0.01); the cubic Hermite lookup keeps the spectra unchanged to well below their accuracy,
  and the tables take a tenth of the memory.
- `chunk_size` (`compute_cls`, `set_params`) defaults to `None`: the solver's own choice.
- `compute_pk` defaults: the photon polarisation hierarchy is integrated (`drop_polarization=False`), the multipole
  truncation is `lmax_pk=50`, and the radiation-streaming and ultra-relativistic-fluid approximations are off. The linear
  P(k) moves closer to the reference codes at the scale of the baryon acoustic oscillations and at k > 1 Mpc^-1.
- `compute_pk`: the default tolerances of the Rodas5P solve are rtol 1e-6 / atol 1e-10 (previously 1e-4 / 1e-8), so that
  `jax.jacfwd` of P(k) stays within about 1e-4 of the converged derivative at every k.
- `compute_pk` accepts `parallel_mode='map'` (the wavenumbers one after the other), the default for Rodas5P on a CPU.
- `compute_cls` defaults: the C_ell integral over k uses the alias-free trapezoid rule of `grids.kfine_trapezoid`
  (`k_fine_mode='trapu'`, `N_k_fine=3000`) and `N_tau=2800`. The derivatives of the C_ell then stay within about 1e-3 of their
  converged values at every multipole, and the spectra above l = 1500 move closer to the converged values.
  `k_fine_mode='envelope'` selects the previous rule. `compute_cls` also accepts `k_fine_weights`, quadrature weights in ln k
  for a `k_fine` given by the caller.
- Presets: `'reference'` solves the perturbations on 400 Chebyshev wavenumbers at tight per-k tolerances (`REFERENCE_PER_K_TOL`), with the
  alias-free fine-k rule on 6000 nodes and 2800 time nodes; its spectra move by up to 5e-4 at l > 1500 and 2e-4 below, and
  it runs in a few minutes on a CPU. `'floor_fast'` and `'kvaerno5'` use the alias-free rule on their 4000 nodes and 2800 time nodes;
  `'forecast'` is `'default'` with 6000 fine-k nodes and its 187 multipole knots. `'kvaerno5_per_k'` keeps the grids of version 1.0.0.
- The Limber lensing potential integrates from the exact wavenumber cut, continuously in the cosmological parameters, and
  samples the Weyl source on 4000 envelope nodes whatever fine-k rule the line of sight uses.
- The Weyl source at that cut is interpolated in time along the last wavenumber node of its table, which equals the
  two-dimensional interpolation there to round-off. On a GPU, the first call in a new compilation cache folder needs less memory.
- `compute_cls_and_pk` returns `compute_cls`'s C_ell and `compute_pk`'s P(k), each solved with its own settings, with the
  grid and output options of this function; `N_k_fine`, `N_tau`, `rtol`, `atol` and `max_steps` default to each
  function's own.
- The environment variables `BOLTZMANN_AP_IMEX_N_STEPS`, `BOLTZMANN_AP_IMEX_GRID`, `PRE_REC_SOLVE` and `PRE_REC_TANGENT` are no
  longer read. The step count of `solver='ap_imex'` is the `n_ap_steps` argument (default 50000).
- `compute_cls_and_pk`: every wavenumber starts inside the background and thermodynamics tables (the start time is
  floored at their first knot, as in `compute_pk`), so the modes above k ~ 2 Mpc^-1 also solve at tolerances tighter
  than the defaults.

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