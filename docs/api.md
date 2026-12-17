# API reference

This page documents the public functions and classes of GRAVITAX: the JAX
route (`set_params`, `get_results`, `compute_cls`, `compute_lensed_cls`,
`compute_pk`, `compute_cls_and_pk`) and the GPU route (`gpu_spectra`,
`GPUSpectra`, `gpu_derivatives`, `GPUDerivatives`), and the two wrappers that make them usable with `jax.grad`
(`grad_via_jacfwd`, `gpu_function`). For installation see
[Installation](installation.md); for examples see the [Quickstart](quickstart.md).

```python
import gravitax
```

Importing `gravitax` enables `jax_enable_x64`. All spectra are in the
D_ℓ convention, D_ℓ = ℓ(ℓ+1) C_ℓ / 2π, in μK², and the lensing potential is
[L(L+1)]² C_L^φφ / 2π.

## JAX route

The functions in this section run one cosmology at a time on a CPU or a GPU and
are differentiable.

```{py:function} gravitax.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, tau=0.0544, ns=0.9649, As=2.1e-9, mnu=0.0, nnu=3.044, YHe=0.245, TCMB=2.7255, lmax=2500, pivot_scalar=0.05, nrun=0.0, omk=0.0, neutrino_hierarchy='degenerate', num_massive_neutrinos=1, lens_potential_accuracy=0, rtol=1e-6, atol=1e-10, n_devices=None, chunk_size=None, r=0.0, nt=None, pivot_tensor=0.05, w=-1.0, wa=0.0, cs2_fld=1.0, dark_energy_model='fluid', deltazrei=0.5, helium_redshift=3.5, helium_delta_redshift=0.4, reion_exponent=1.5, nonlinear=False, cosmomc_theta=None, zrei=None)
Build the parameter container for one cosmology.

The cosmological parameters are the Hubble constant `H0` in km/s/Mpc, the
physical densities `ombh2` and `omch2`, the optical depth `tau`, the spectral
index `ns` and amplitude `As` of the primordial spectrum at `pivot_scalar`, the
sum of the neutrino masses `mnu` in eV, the effective number of neutrino species
`nnu`, the helium fraction `YHe` and the CMB temperature `TCMB` in K.
`lmax` is the largest multipole. A value of `lens_potential_accuracy` above zero
turns on the lensed spectra. Instead of `H0` you can pass `cosmomc_theta`, the
acoustic-scale parameter θ_s (about 0.0104); `H0` is then solved from it in a
differentiable way. The remaining keyword arguments (equation of state of dark energy,
reionization and others) have default values for flat ΛCDM.

:returns: a `BoltzmannParams` object. Pass it to `get_results`.
```

```{py:function} gravitax.get_results(pars)
Solve the background, the recombination history and the perturbations for the
cosmology in `pars` and return a `BoltzmannResults` object.

`results.get_cmb_power_spectra(CMB_unit='muK', spectra=None)` returns a
dictionary with the keys `'unlensed_scalar'`, `'lensed_scalar'`, `'total'`
(equal to `'lensed_scalar'`) and `'lens_potential'`. Each spectrum is an array of
shape `(lmax+1, 4)` with columns `[TT, EE, BB, TE]`. In `'unlensed_scalar'` the
BB column is zero. `'lens_potential'` holds the lensing potential spectrum in its
first column. The lensed arrays equal the unlensed ones unless
`lens_potential_accuracy` is above zero. With lensing on, the unlensed spectra are computed to
`lmax + 1000` and every returned spectrum stops at `lmax`.

:param pars: the object returned by `set_params`.
:returns: a `BoltzmannResults` object.
```

```{py:function} gravitax.compute_cls(bg, thermo, params, **options)
Unlensed CMB spectra from the background, the thermodynamics and the
parameters, as dictionaries from `gravitax.background.compute_background` and
`gravitax.thermodynamics.compute_thermodynamics`.

Called with no options, `compute_cls` integrates each wavenumber with the Rosenbrock method Rodas5P (the adaptive
solver of gradsolve) and per-k tolerances: the preset `'default'`. `solver='kvaerno5'` selects the Kvaerno5 solver
with its own per-k tolerances (the preset `'kvaerno5_per_k'`). The preset `'reference'` (alias `'high'`) is selected
with `compute_cls(bg, thermo, params, **resolve_precision('reference'))`, with `resolve_precision` from
`gravitax.presets`. `parallel_mode` sets how the wavenumbers are distributed (`'chunked'`, the default, `'vmap'` or
`'sequential'`); derivatives are taken with `'chunked'` or `'vmap'`.

:param bg: background dictionary.
:param thermo: thermodynamics dictionary.
:param params: cosmological parameters, from `BoltzmannParams.to_cosmo_params()`.
:returns: a dictionary with the multipoles `'ells'` (starting at 2), the spectra `'Dl_TT'`, `'Dl_EE'`, `'Dl_TE'` and `'Dl_pp'`, and `'solver_status'`.

`'solver_status'` is a float64 scalar, the worst status over the ODE solves of the call: 0.0 complete, 1.0 `max_steps` reached, 2.0 step size too small, 3.0 any other solver failure. The spectra of a solve that did not complete are NaN. Called directly, `compute_cls` raises `RuntimeError` in that case, with the first failing wavenumber in the message. Called under `jax.jit`, `jax.vmap` or a derivative transform, it does not raise: the spectra are NaN and `'solver_status'` says why. `compute_cls_batch` never raises: its `'solver_status'` has shape `(B,)`, one value per cosmology.
```

```{py:function} gravitax.compute_lensed_cls(ells, dl_tt, dl_ee, dl_te, dl_pp, lmax=None, ntheta=None, dl_bb=0.0, tables=None)
Lensed CMB spectra from the unlensed ones, by curved-sky correlation-function
lensing with Wigner d-functions.

:param ells: multipoles, from 2.
:param dl_tt: unlensed D_ℓ^TT in μK².
:param dl_ee: unlensed D_ℓ^EE in μK².
:param dl_te: unlensed D_ℓ^TE in μK².
:param dl_pp: lensing potential [L(L+1)]² C_L^φφ / 2π.
:param lmax: largest multipole. The default `None` uses the full input range.
:param ntheta: number of Gauss–Legendre points. The default `None` chooses it from `lmax`.
:param dl_bb: unlensed D_ℓ^BB.
:param tables: precomputed lensing tables.
:returns: a dictionary with `'Dl_TT_lensed'`, `'Dl_EE_lensed'`, `'Dl_BB_lensed'` and `'Dl_TE_lensed'`.

The lensed spectra near the largest multipole need unlensed power above it: for lensed spectra up to
ℓ_max, pass unlensed spectra up to ℓ_max + 1000 and keep the output up to ℓ_max. `get_results` does this.
```

```{py:function} gravitax.compute_pk(bg, thermo, params, z_arr=None, kmax=10.0, nk=500, k_arr=None, solver=None, nonlinear=False, **options)
Linear matter power spectrum P(k, z), from a separate perturbation solve,
differentiable.

:param bg: background dictionary.
:param thermo: thermodynamics dictionary.
:param params: cosmological parameters.
:param z_arr: redshifts. The default is `[0.0]`.
:param kmax: largest wavenumber in Mpc⁻¹.
:param nk: number of logarithmically spaced wavenumbers.
:param nonlinear: `False` (default), `'hmcode2020'`, `'hmcode2016'` or `'halofit'` (alias `'takahashi'`; Takahashi et al. 2012 with the Bird et al. 2012 massive-neutrino correction): the nonlinear model; its spectrum is returned under `'P_nl'` (shape `(nz, nk)`, Mpc³).
:returns: a dictionary with `'k'` (Mpc⁻¹), `'z'`, `'P_k'` (shape `(nz, nk)`, Mpc³; the CDM plus baryon spectrum, equal to `'P_cb'`), `'P_m'` (total matter, including the massive-neutrino perturbation), the transfer functions `'T_cdm'`, `'T_b'` and `'T_total'`, `'sigma_8'` of shape `(nz,)`, and `'solver_status'`.

`'solver_status'` has the values and the behaviour described for `compute_cls`: a float64 scalar, 0.0 complete, 1.0 `max_steps` reached, 2.0 step size too small, 3.0 any other solver failure; the perturbations of a solve that did not complete are NaN; a direct call raises `RuntimeError`, a call under `jax.jit`, `jax.vmap` or a derivative transform does not. `compute_pk_batched` never raises: its `'solver_status'` has shape `(B,)`.
```

```{py:function} gravitax.compute_cls_and_pk(bg, thermo, params, *, lmax_joint=25, solver='rodas5p', nk_joint=600, z_arr=None, kmax_pk=None, **options)
The CMB spectra and the matter power spectrum from one shared perturbation
solve, which costs less than two separate solves.

:returns: the pair `(cls_dict, pk_dict)`, with the same contents as the return values of `compute_cls` and `compute_pk`. Both dictionaries have `'solver_status'`, with the values and the behaviour described for `compute_cls`.
```

## GPU route

The GPU route computes the lensed spectra of a batch of cosmologies on one
NVIDIA GPU, at a named setting (see [Settings](settings.md)). The parameters
`params` of the four objects below are a dictionary of arrays with the keys
`omega_b_h2`, `omega_c_h2`, `h`, `n_s`, `A_s` and `tau_reion`, or a list of such
dictionaries, or an array of shape `(B, 6)` in that order.
```{py:function} gravitax.gpu_spectra(params, setting='default', unlensed=False, num_massive_nu=1)
Lensed TT, EE, TE (and BB) spectra and the lensing potential spectrum for a
batch of cosmologies at the named setting. The first call of a process builds
the shared tables and compiles the kernel for its batch size. Later calls with a
batch size already seen reuse them.

Use `setting='analysis'` for a wide prior range.

With massive neutrinos, `params` (a dictionary of arrays or a list of dictionaries) also has the key `mnu`, the sum of
the neutrino masses in eV, from 0 to 0.3 eV. The settings `'default'`, `'balanced'` and `'accurate_cmb'` take it;
`'accurate'` and `'analysis'` do not.

:param params: the cosmologies, as described above.
:param setting: `'default'`, `'balanced'`, `'accurate'`, `'analysis'` or `'accurate_cmb'`. `'accurate'`: lensed spectra to l = 2500. `'accurate_cmb'`: spectra to l = 5000.
:param unlensed: if `True`, also return the unlensed spectra.
:param device: if `True`, the spectra are returned as JAX arrays on the GPU, without a copy to the host; `'ell'`, `'setting'` and `'status'` are NumPy arrays as before (without `mnu`).
:param num_massive_nu: with `mnu` in `params`: `1` (one massive state and two massless ones, the default) or `3` (three degenerate states). N_eff is 3.044 in total.
:returns: a dictionary with `'ell'` (from 2 to the largest multipole of the setting, 2500 for `'default'`), `'tt'`, `'ee'`, `'te'`, `'bb'` and `'pp'` of shape `(B, n_ell)`, `'status'` (0 for every cosmology computed as requested) and `'setting'`; with `mnu`, also `'num_massive_nu'`. With `unlensed=True` it adds `'tt_unlensed'`, `'ee_unlensed'` and `'te_unlensed'`.
```

```{py:class} gravitax.GPUSpectra(setting='default', donor=None)
The same computation as `gpu_spectra`, with the built tables kept in an object
that you hold. Build it once per process and call it with batches of any size:
`GPUSpectra(setting)(params, unlensed=False)` returns the dictionary of
`gpu_spectra`.

:param setting: name of the setting.
:param donor: the cosmology (a dictionary with the six keys above) whose background sets the shared tables of the batch. The default is the *Planck* 2018 means.
```

```{py:function} gravitax.gpu_derivatives(params, setting='default_derivatives', return_all=False, device=False)
The spectra of `gpu_spectra` together with their exact derivatives, for a batch
of cosmologies on one GPU, at a derivative setting. The first call of a process
builds and compiles the kernels.

:param params: the cosmologies, as described above.
:param setting: `'default_derivatives'`, `'default_derivatives_b1'`, `'default_derivatives_b512'`, `'balanced_derivatives'` or `'balanced_derivatives_b512'`.
:param return_all: if `True`, also return every spectrum and Jacobian array of the route under the key `'all'`.
:param device: if `True`, the spectra and their derivatives are returned as JAX arrays on the GPU, without a copy to the host; `'ell'`, `'directions'`, `'setting'` and `'status'` are as before.
:returns: a dictionary with `'ell'` (2 to 2500), `'tt'`, `'ee'`, `'te'`, `'bb'`, `'pp'` of shape `(B, n_ell)`; the derivatives `'d_tt'`, `'d_ee'`, `'d_te'`, `'d_pp'` and `'d_bb'` of shape `(B, 5, n_ell)`; `'directions'`, the names of the five parameters they are taken with respect to: `("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")`, where `logA = ln(1e10 A_s)`; `'setting'`.
```

```{py:class} gravitax.GPUDerivatives(setting='default_derivatives', donor=None, kernel_device='gpu', tol_factor=None)
The same computation as `gpu_derivatives`, with the built tables and kernels
kept in an object. Call it with batches of any size:
`GPUDerivatives(setting)(params, return_all=False, device=False)`.

:param setting: one of the three derivative settings.
:param donor: the cosmology whose background sets the shared tables. The default is the *Planck* 2018 means.
:param kernel_device: `'gpu'` (the default), or `'cpu'` to run the kernels on CPU cores.
:param tol_factor: factor on the ODE kernel tolerance. `None` uses the value of the setting.
```

```{py:function} gravitax.set_verbose(on=True)
Show progress messages of the CPU functions and the output of the GPU kernel
builds (`True`), or not (`False`, the default); `None` follows the environment
variable `GRAVITAX_VERBOSE`.
```

```{py:function} gravitax.gpu_pk_derivatives(params, setting='default_pk_derivatives')
The linear matter power spectrum at z = 0 and its exact derivatives, for a batch
of cosmologies on one GPU. The first call of a process builds and compiles the
kernels. It runs at its own setting, so call it in a Python process of its own.

:param params: the cosmologies, as described above.
:param setting: `'default_pk_derivatives'`.
:returns: a dictionary with `'k'` (400 wavenumbers from 1e-4 to 1 Mpc⁻¹, logarithmically spaced), `'z'` (`[0.0]`), `'pk'` (the linear CDM plus baryon spectrum, shape `(B, 400)`, Mpc³), `'d_pk'` (its derivatives, shape `(B, 5, 400)`), `'directions'` (`("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")`), `'status'` and `'setting'`.
```

```{py:class} gravitax.GPUPkDerivatives(setting='default_pk_derivatives', kernel_device='gpu')
The same computation as `gpu_pk_derivatives`, with the built kernels kept in an
object. Call it with batches of any size: `GPUPkDerivatives(setting)(params)`.
```

## Gradients with `jax.grad`

GRAVITAX computes derivatives in forward mode, with `jax.jacfwd`. A bare `jax.grad` through `compute_cls` raises an
error. To use `jax.grad`, for example in a Hamiltonian Monte Carlo sampler, wrap the function of the parameters with
`grad_via_jacfwd` (CPU functions) or `gpu_function` (GPU functions). The wrapped function returns the same values, and
its gradient is built from forward-mode derivatives of the Einstein-Boltzmann solution. The cost of a gradient therefore
grows with the number of parameters that enter the Einstein-Boltzmann equations, not with the number of nuisance
parameters of the likelihood.
`examples/04_hmc_numpyro.py` runs NumPyro's NUTS sampler on a small CMB likelihood in this way.

````{py:function} gravitax.grad_via_jacfwd(fn, batched=False, jac=None)
Return a function with the values of `fn` whose gradient (`jax.grad`, `jax.vjp`) is computed from the Jacobian
`jax.jacfwd(fn)`. The wrapped function works under `jax.jit` and `jax.vmap`.

```python
import jax
import gravitax

spectra = gravitax.grad_via_jacfwd(my_spectra)        # my_spectra(theta) -> spectra, differentiable with jax.jacfwd
grad = jax.grad(lambda theta: log_likelihood(spectra(theta)))(theta)
```

:param fn: a function of one argument that `jax.jacfwd` can differentiate. Input and output are pytrees of floating-point arrays.
:param batched: `True` when every input leaf has a leading batch axis and the samples of the batch are independent; the Jacobian is then built from one Jacobian-vector product per input component for the whole batch.
:param jac: for a function that `jax.jacfwd` cannot trace: `jac(x)` returns the value and the Jacobian as one array of shape `(m, n)` (`(B, m, n)` when batched), with the input and output leaves flattened and concatenated in `jax.tree_util` order.
:returns: the wrapped function. Differentiating it in forward mode, or twice, raises an error; differentiate `fn` itself for that.
````

````{py:function} gravitax.gpu_function(route, outputs)
Return `f(theta, **fixed)`, the outputs of a GPU function as a function of the parameters in `theta`, with a gradient
(`jax.grad`, `jax.vjp`). For `gpu_derivatives` the gradient combines the derivatives of the source functions with one
reverse pass through the line-of-sight integral and the lensing step; for `gpu_pk_derivatives` it is computed from the
Jacobian that the function returns. Each value and each gradient costs one call of the GPU function. `f` runs outside
`jax.jit` and `jax.vmap`, and a `jax.vjp` pullback of `f` can be called once.

```python
import jax
import gravitax

spectra = gravitax.gpu_function(gravitax.gpu_derivatives, ("tt", "ee", "te"))
theta = {"omega_b_h2": ob, "omega_c_h2": oc, "h": h, "A_s": a_s, "n_s": ns}     # arrays of shape (B,)
grad = jax.grad(lambda th: log_likelihood(spectra(th, tau_reion=tau)))(theta)
```

:param route: `gpu_derivatives` or `gpu_pk_derivatives`, or an instance of their classes.
:param outputs: the keys returned, for example `("tt", "ee", "te", "bb", "pp")` or `("pk",)`.
:returns: `f(theta, **fixed)`. `theta` is a dictionary of arrays of shape `(B,)` for the differentiated parameters, among `omega_b_h2`, `omega_c_h2`, `h`, `A_s` and `n_s`; `fixed` holds the other inputs as arrays of shape `(B,)` (`tau_reion`, whose derivative the GPU functions do not compute). With `gpu_derivatives`, `f` also works under `jax.jit`, and the `fixed` inputs may then be arguments of the jitted function: one compilation serves all their values. A jitted function that instead closes over a `fixed` input compiles again for each new value of it, so pass such inputs as arguments. Asking for a derivative with respect to a `fixed` input, or mapping `jax.vmap` over one, raises an error. `f` returns a dictionary of arrays of shape `(B, n)`.
````
