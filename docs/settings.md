# Settings

The settings are those of the GRAVITAX paper (see [Citation](citation.md)).

`gpu_spectra` and `gpu_derivatives` take a `setting` argument. A setting is a
named choice of ODE tolerance, wavenumber and distance grids, and output range.
The settings ship with the package. The function `available_settings` in
`gravitax.gpu_api` returns the names that `setting=` accepts.

```python
from gravitax.gpu_api import available_settings

print(available_settings())
```

A setting is chosen once per Python process.

## Settings for spectra

| Setting | What it is for |
|---|---|
| `default` | The default of `gpu_spectra`. The fastest setting, for the parameter box below. |
| `balanced` | The same box with ODE tolerance factor 1. |
| `analysis` | Grids over the wide parameter ranges listed below, for ranges wider than the box. |
| `accurate` (`accurate_cmb`) | The most accurate setting: CMB spectra to ℓ = 5000, over the wide ranges listed below. |

## Settings for derivatives

`gpu_derivatives` uses one of three settings. All three are for the parameter box below.

| Setting | What it is for |
|---|---|
| `default_derivatives` | The default of `gpu_derivatives`. Any batch size. |
| `default_derivatives_b1` | The build for a batch of one cosmology. |
| `default_derivatives_b512` | The build for batches of 512 cosmologies. |

The derivatives are taken with respect to ω_b, ω_c, h, ln(10¹⁰ A_s) and n_s.
τ_reio is an input of the spectra. The accurate setting covers C_L^φφ to high L.

`gpu_pk_derivatives` uses `default_pk_derivatives`: the linear matter power spectrum at z = 0 and its
derivatives along the same five directions, for massless neutrinos.

## Further named settings

The package also ships settings for massive neutrinos (`default_massive`,
`default_massive_derivatives`, `balanced_massive`, `accurate_massive_cmb`,
`accurate_massive_pk`), for the linear matter power spectrum (`default_pk_small`,
`default_pk_large`, `default_pk_derivatives`, `accurate_pk_grad`) and further
variants of the settings above. `available_settings()` lists every name.

## Range of validity

**`default` and `balanced`** are built for the region allowed by current data:
the ±2σ box around the *Planck* 2018 means (TT,TE,EE+lowE+lensing,
arXiv:1807.06209).

| Parameter | Range |
|---|---|
| ω_b | [0.02207, 0.02267] |
| ω_c | [0.1176, 0.1224] |
| h | [0.6628, 0.6844] |
| n_s | [0.9565, 0.9733] |
| A_s | [2.04, 2.16] × 10⁻⁹ |
| τ_reio | [0.0398, 0.0690] |

The box has flat geometry, N_eff = 3.044 massless neutrinos (one massive state
of 0.06 eV for the massive-neutrino settings), T_CMB = 2.7255 K and Y_He = 0.245.
For wider ranges, use `setting="analysis"`.

**`analysis` and `accurate`** are for wider ranges. Their grids cover the ranges:
ω_b ∈ [0.01875, 0.02625], ω_c ∈ [0.05, 0.255],
h ∈ [0.64, 0.82], n_s ∈ [0.84, 1.1], ln(10¹⁰ A_s) ∈ [1.61, 3.91] and
τ_reio ~ N(0.0544, 0.0073).

## CPU presets

The CPU functions (`compute_cls`, `compute_pk` and the functions built on them) take their numerical settings as
keyword arguments. For `compute_cls`, `gravitax.presets` bundles them into presets. `compute_cls` has no `precision`
keyword: splat a preset into the call with `resolve_precision`.

- **`kvaerno5_per_k`**: the Kvaerno5 solver with per-k tolerances. `compute_cls()` with no options runs exactly this
  preset. Use it for most work.
- **`reference`** (alias **`high`**): the accuracy reference, the Rosenbrock solver Rodas5P on dense grids.

The remaining presets are described in the docstring of `gravitax.presets`.

```python
from gravitax.presets import resolve_precision
from gravitax.assembly import compute_cls
out = compute_cls(bg, thermo, params, **resolve_precision('kvaerno5'))      # uniform tolerance
out = compute_cls(bg, thermo, params)                                        # the preset 'kvaerno5_per_k'
out = compute_cls(bg, thermo, params, **resolve_precision('reference'))     # accuracy reference
```

These presets are separate from the named settings of the GPU route above.
