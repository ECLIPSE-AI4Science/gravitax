# Settings

The settings are those of the GRAVITAX paper (see [Citation](citation.md)).

`gpu_spectra`, `gpu_derivatives` and `gpu_pk_derivatives` take a `setting` argument. A
setting is a named choice of ODE tolerance, wavenumber and distance grids, and output range.
Each function accepts only the settings listed for it below; any other name raises an error.
The function `available_settings` in `gravitax.gpu_api` returns the names that
`gpu_spectra` accepts.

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
| `accurate_cmb` | The most accurate setting: CMB spectra to ℓ = 5000, over the wide ranges listed below. |

With massive neutrinos (`mnu` in `params`), `default`, `balanced` and `accurate_cmb` run with their
massive-neutrino versions, for the same parameter ranges and the sum of the neutrino masses from 0 to 0.3 eV.
Their accuracy is checked against reference spectra over that mass range for ℓ ≤ 2000, and up to ℓ = 5000
(`accurate_cmb`) at 0.06 eV. With one massive state towards the top of that range, choose `balanced` or `accurate_cmb`
when the lensing potential spectrum matters most. `accurate` and `analysis` do not take `mnu`.

### Precision of the spectra

The spectra settings run the line-of-sight kernel in single precision (float32); the derivative settings run in double
precision (float64). The table gives the error of the `default` setting's lensed spectra on 16 cosmologies of the parameter
box below, against high-precision CLASS reference spectra (plain RECFAST): for each cosmology the largest error over
30 ≤ ℓ ≤ 1999 (TE relative to (C_ℓ^TT C_ℓ^EE)^1/2), then the largest and, in brackets, the median over the 16 cosmologies,
in per cent. The last row runs the same setting with the kernel in float64, for comparison.

| GPU, kernel precision | TT | EE | TE | φφ |
|---|---|---|---|---|
| H200, float32 (as shipped) | 0.167 (0.131) | 0.264 (0.200) | 0.0969 (0.0817) | 0.0654 (0.0604) |
| RTX 5090, float32 | 0.186 (0.138) | 0.255 (0.197) | 0.0961 (0.0818) | 0.0642 (0.0608) |
| H200, float64 kernel | 0.149 (0.135) | 0.209 (0.198) | 0.0932 (0.0792) | 0.0619 (0.0586) |


## Settings for derivatives

`gpu_derivatives` uses one of five settings. All five are for the parameter box below.

For derivatives of the spectra, use `gpu_derivatives` with one of these settings. The settings for spectra above are chosen for the spectra, not for their derivatives.

| Setting | What it is for |
|---|---|
| `default_derivatives` | The default of `gpu_derivatives`. Any batch size. |
| `default_derivatives_b1` | The build for a batch of one cosmology. |
| `default_derivatives_b512` | The build for batches of 512 cosmologies. |
| `balanced_derivatives` | The derivatives at the distance grid and kernel options of `balanced`, with the fine-k quadrature of the default derivative settings (tolerance factor 0.1). It is the paper's balanced derivative configuration with 1.1's default opacity, background quadrature and phiphi spline, and the fine-k quadrature of the default derivative settings. Any batch size. |
| `balanced_derivatives_b512` | The same for batches of 512 cosmologies. JAX's memory fraction is 0.75, as in the other settings. |

The batch-size check allows `balanced_derivatives` at most 128 cosmologies per call, the largest batch validated for it. For larger batches use `balanced_derivatives_b512`, validated up to 512 cosmologies per call.

The derivatives are taken with respect to ω_b, ω_c, h, ln(10¹⁰ A_s) and n_s.
τ_reio is an input of the spectra. The accurate setting covers C_L^φφ to high L.

`gpu_pk_derivatives` uses `default_pk_derivatives`: the linear matter power spectrum at z = 0 and its
derivatives along the same five directions, for massless neutrinos.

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

The box has flat geometry, N_eff = 3.044 massless neutrinos (with `mnu`: one massive state, or three degenerate
ones, and N_eff = 3.044 in total), T_CMB = 2.7255 K and Y_He = 0.245.
For wider ranges, use `setting="analysis"`.

**`analysis` and `accurate_cmb`** are for wider ranges. Their grids cover the ranges:
ω_b ∈ [0.01875, 0.02625], ω_c ∈ [0.05, 0.255],
h ∈ [0.64, 0.82], n_s ∈ [0.84, 1.1], ln(10¹⁰ A_s) ∈ [1.61, 3.91] and
τ_reio ~ N(0.0544, 0.0073).

## CPU presets

The CPU functions (`compute_cls`, `compute_pk` and the functions built on them) take their numerical settings as
keyword arguments. For `compute_cls`, `gravitax.presets` bundles them into presets. `compute_cls` has no `precision`
keyword: splat a preset into the call with `resolve_precision`.

- **`default`**: the Rosenbrock solver Rodas5P with per-k tolerances. `compute_cls()` with no options runs exactly this
  preset. Use it for most work.
- **`kvaerno5_per_k`**: the Kvaerno5 solver with per-k tolerances on the same grids (the default of version 1.0.0).
- **`reference`** (alias **`high`**): the accuracy reference, the Rosenbrock solver Rodas5P on dense grids.

The remaining presets are described in the docstring of `gravitax.presets`.

```python
from gravitax.presets import resolve_precision
from gravitax.assembly import compute_cls
out = compute_cls(bg, thermo, params, **resolve_precision('kvaerno5'))      # uniform tolerance
out = compute_cls(bg, thermo, params)                                        # the preset 'default'
out = compute_cls(bg, thermo, params, **resolve_precision('kvaerno5_per_k')) # the default of version 1.0.0
out = compute_cls(bg, thermo, params, **resolve_precision('reference'))     # accuracy reference
```

These presets are separate from the named settings of the GPU route above.
