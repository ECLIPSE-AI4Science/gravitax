# API reference

This page documents the public functions and classes of GRAVITAX: the JAX
route (`set_params`, `get_results`, `compute_cls`, `compute_lensed_cls`,
`compute_pk`, `compute_cls_and_pk`) and the GPU route (`gpu_spectra`,
`GPUSpectra`, `gpu_derivatives`, `GPUDerivatives`). For installation see
[Installation](installation.md); for examples see the [Quickstart](quickstart.md).

```python
import gravitax
```

Importing `gravitax` enables `jax_enable_x64`. All spectra are in the
D_ℓ convention, D_ℓ = ℓ(ℓ+1) C_ℓ / 2π, in μK², and the lensing potential is
[L(L+1)]² C_L^φφ / 2π.

## JAX route

The functions in this section run one cosmology at a time on a CPU or a GPU.
`compute_pk`, `compute_cls_and_pk` and `compute_lensed_cls` can be differentiated with
`jax.jacfwd` and `jax.jvp`. `compute_cls` is differentiated on grids fixed at a reference
cosmology, passed as the keywords `tau_out`, `k_fine` and `bessel_xmax` (see `compute_cls`
below). `set_params` and `get_results` evaluate one cosmology; for derivatives, use the
functions below them.

```{py:function} gravitax.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, tau=0.0544, ns=0.9649, As=2.1e-9, mnu=0.0, nnu=3.044, YHe=0.245, TCMB=2.7255, lmax=2500, pivot_scalar=0.05, nrun=0.0, omk=0.0, neutrino_hierarchy='degenerate', num_massive_neutrinos=1, lens_potential_accuracy=0, rtol=1e-6, atol=1e-10, n_devices=None, chunk_size=64, w=-1.0, wa=0.0, cs2_fld=1.0, dark_energy_model='fluid', deltazrei=0.5, helium_redshift=3.5, helium_delta_redshift=0.4, reion_exponent=1.5, nonlinear=False, cosmomc_theta=None, zrei=None)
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

Called with no options, `compute_cls` uses the Kvaerno5 solver with per-k
tolerances. The preset `'reference'` (alias `'high'`) is selected with
`compute_cls(bg, thermo, params, **resolve_precision('reference'))`, with
`resolve_precision` from `gravitax.presets`. `solver='rodas5p'` selects the
Rosenbrock solver directly.

:param bg: background dictionary.
:param thermo: thermodynamics dictionary.
:param params: cosmological parameters, from `BoltzmannParams.to_cosmo_params()`.
:param tau_out: the output time grid of the perturbation solve, in Mpc. The default `None` places it from the cosmology.
:param k_fine: the fine wavenumber grid of the line-of-sight integral, in Mpc⁻¹. The default `None` places it from the cosmology.
:param bessel_xmax: the largest argument of the spherical-Bessel tables. The default `None` sets it from the cosmology.
:param bessel_dx: the spacing in x of the spherical-Bessel tables. The default is 0.01; `get_results` and the examples use 0.1, which lowers the memory use.
:returns: a dictionary with the multipoles `'ells'` (starting at 2) and the spectra `'Dl_TT'`, `'Dl_EE'`, `'Dl_TE'` and `'Dl_pp'`.

To differentiate `compute_cls` with `jax.jacfwd` or `jax.jvp`, call it with its default options, compute `tau_out`
(`gravitax.grids.place_tau_nodes`),
`k_fine` (`gravitax.grids.place_k_nodes` with `purpose='envelope'` over the wavenumbers 1e-5 to 0.5 Mpc⁻¹) and
`bessel_xmax` (`k_fine[-1]` times the conformal time from the first output time to today, `tau0 - tau_out[0]`, plus 2)
once at a reference cosmology, and pass them as keywords; build the thermodynamics with `z_re_fixed` at the reference value.
`examples/03_differentiable_gradient.py` shows the steps.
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

```{py:function} gravitax.compute_pk(bg, thermo, params, z_arr=None, kmax=10.0, nk=500, k_arr=None, solver=None, nonlinear=False, precision=None, **options)
Linear matter power spectrum P(k, z), from a separate perturbation solve,
differentiable.

:param bg: background dictionary.
:param thermo: thermodynamics dictionary.
:param params: cosmological parameters.
:param z_arr: redshifts. The default is `[0.0]`.
:param kmax: largest wavenumber in Mpc⁻¹.
:param nk: number of logarithmically spaced wavenumbers.
:param precision: None (default) or 'performance', a faster configuration of the solve; with 'performance', build the thermodynamics with recomb_split=gravitax.power_spectrum.PK_PERFORMANCE_RECOMB_SPLIT.
:param nonlinear: `False` (default), `'hmcode2020'`, `'hmcode2016'` or `'halofit'` (alias `'takahashi'`; Takahashi et al. 2012 with the Bird et al. 2012 massive-neutrino correction): the nonlinear model; its spectrum is returned under `'P_nl'` (shape `(nz, nk)`, Mpc³).
:returns: a dictionary with `'k'` (Mpc⁻¹), `'z'`, `'P_k'` (shape `(nz, nk)`, Mpc³; the CDM plus baryon spectrum, equal to `'P_cb'`), `'P_m'` (total matter, including the massive-neutrino perturbation), the transfer functions `'T_cdm'`, `'T_b'` and `'T_total'`, and `'sigma_8'` of shape `(nz,)`.
```

```{py:function} gravitax.compute_cls_and_pk(bg, thermo, params, *, lmax_joint=25, solver='rodas5p', nk_joint=600, z_arr=None, kmax_pk=None, **options)
The CMB spectra and the matter power spectrum from one shared perturbation
solve, which costs less than two separate solves.

:returns: the pair `(cls_dict, pk_dict)`, with the same contents as the return values of `compute_cls` and `compute_pk`.
```

## GPU route

The GPU route computes the lensed spectra of a batch of cosmologies on one
NVIDIA GPU, at a named setting (see [Settings](settings.md)). The parameters
`params` of the four objects below are a dictionary of arrays with the keys
`omega_b_h2`, `omega_c_h2`, `h`, `n_s`, `A_s` and `tau_reion`, or a list of such
dictionaries, or an array of shape `(B, 6)` in that order.
```{py:function} gravitax.gpu_spectra(params, setting='default', unlensed=False)
Lensed TT, EE, TE (and BB) spectra and the lensing potential spectrum for a
batch of cosmologies at the named setting. The first call of a process builds
the shared tables and compiles the kernel for its batch size. Later calls with a
batch size already seen reuse them.

Use `setting='analysis'` for a wide prior range.

:param params: the cosmologies, as described above.
:param setting: `'default'`, `'balanced'`, `'analysis'` or `'accurate_cmb'`.
:param unlensed: if `True`, also return the unlensed spectra.
:returns: a dictionary with `'ell'` (from 2 to the largest multipole of the setting, 2500 for `'default'`), `'tt'`, `'ee'`, `'te'`, `'bb'` and `'pp'` of shape `(B, n_ell)`, and `'setting'`. With `unlensed=True` it adds `'tt_unlensed'`, `'ee_unlensed'` and `'te_unlensed'`.
```

```{py:class} gravitax.GPUSpectra(setting='default', donor=None)
The same computation as `gpu_spectra`, with the built tables kept in an object
that you hold. Build it once per process and call it with batches of any size:
`GPUSpectra(setting)(params, unlensed=False)` returns the dictionary of
`gpu_spectra`.

:param setting: name of the setting.
:param donor: the cosmology (a dictionary with the six keys above) whose background sets the shared tables of the batch. The default is the *Planck* 2018 means.
```

```{py:function} gravitax.gpu_derivatives(params, setting='default_derivatives', return_all=False)
The spectra of `gpu_spectra` together with their exact derivatives, for a batch
of cosmologies on one GPU, at a derivative setting. The first call of a process
builds and compiles the kernels.

:param params: the cosmologies, as described above.
:param setting: `'default_derivatives'`, `'default_derivatives_b1'` or `'default_derivatives_b512'`.
:param return_all: if `True`, also return every spectrum and Jacobian array of the route under the key `'all'`.
:returns: a dictionary with `'ell'` (2 to 2500), `'tt'`, `'ee'`, `'te'`, `'bb'`, `'pp'` of shape `(B, n_ell)`; the derivatives `'d_tt'`, `'d_ee'`, `'d_te'`, `'d_pp'` and `'d_bb'` of shape `(B, 5, n_ell)`; `'directions'`, the names of the five parameters they are taken with respect to: `("omega_b_h2", "omega_c_h2", "h", "logA", "n_s")`, where `logA = ln(1e10 A_s)`; `'setting'`.
```

```{py:class} gravitax.GPUDerivatives(setting='default_derivatives', donor=None, kernel_device='gpu', tol_factor=None)
The same computation as `gpu_derivatives`, with the built tables and kernels
kept in an object. Call it with batches of any size:
`GPUDerivatives(setting)(params, return_all=False)`.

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
