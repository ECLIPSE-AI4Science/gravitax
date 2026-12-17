# highl5000 preset: CMB spectra and their derivatives to l = 5000

This folder holds an opt-in setting of the GPU route that extends the CMB spectra and their exact derivatives from
l = 2500 to l = 5000. Two variants exist:
linear lensing (`highl5000.env`) and nonlinear lensing with HMcode-2020 (`highl5000_nl.env`). With `E2E_HIGHL`
unset, nothing in the package changes.

## Use

```bash
export PRESET_DIR=<repo>/gravitax/data/reference_preset;   source $PRESET_DIR/preset.env
export HIGHL_DIR=<repo>/gravitax/data/highl5000_preset; source $HIGHL_DIR/highl5000.env     # or highl5000_nl.env
```

A gradient driver applies the setting itself when `E2E_HIGHL=1`. A
driver of your own imports `gravitax.gpu.e2e_kernel`, then calls `gravitax.gpu.highl.apply(out_dir)` before it
builds statics, the pre stage, the kernel or the post, and scales the per-node C_l tolerances by the returned
`tol_factor`. `gravitax.gpu_spectra` applies its own tolerance (`GX_TOL_FACTOR` or the preset's tolerance factor), not
`E2E_HIGHL_TOL_FACTOR`, except with massive neutrinos, where it applies `E2E_HIGHL_TOL_FACTOR` as this driver rule does.

## What the setting changes

| Setting | Value | Why |
|---|---|---|
| `E2E_HIGHL_ELL_MAX` | 5000 | output multipoles; knots as the preset to 2500, then every 8 |
| `E2E_HIGHL_SPLINE` | cubic2 | C2 knot spline to every l |
| `E2E_HIGHL_KEXT` | 5.0 | k reach of the Limber phi-phi tail |
| `E2E_KTOP`, `E2E_KTOP_N` | 0.7, 32 | a fifth Chebyshev k panel [0.5, 0.7] (31 new nodes; the 149 preset nodes unchanged); the new nodes take the k = 0.5 node's tolerances |
| `E2E_KFINE_FILE` | kf_p4_k07.npy | fine-k grid continued to 0.7 with at least 4 points per period of the l = k chi_star oscillation |
| `E2E_CHI_FILE` | chi_E2.npy | line-of-sight distances twice as dense on chi 3-10 Gpc (the reionization window) |
| `E2E_LENS_HEADROOM` | 3000 | unlensed spectra to l = 8000 under the lensing of l <= 5000 |
| `E2E_PP_WEYL` | pk | Weyl source above k = 0.5 from the P(k) problem through the Poisson equation, to k = 30 /Mpc |
| `E2E_PP_WEYL_TOL` | 1/300 | the Weyl rows' tolerance factor on the P(k) rule (default 1/3); see the accuracy section |
| `E2E_PP_WEYL_LBATCH` | 64 | splits the phi-phi Weyl sum into 64-multipole batches |
| `E2E_HIGHL_TOL_FACTOR` | 0.001 | C_l tolerance factor (the preset's is 0.1) |
| `E2E_PP_NONLIN` (nl only) | hmcode2020, taper to zero over z 29-30 | nonlinear correction of the lensing potential |

`kf_p4_k07.npy` and `chi_E2.npy` regenerate bitwise from the base preset with the two scripts here
(commands in `preset.json`).

## Accuracy

Spectra. At l = 5000 the CMB spectra agree with a high-precision reference to better than 0.2 % (TT, EE, TE relative to sqrt(TT EE)
and phi-phi), with the Weyl source and the Limber switch at L = 40.

Derivatives. Derivatives agree with central finite differences of the same route to better than 0.2 % in every 500-l band
to l = 5000, for the CMB spectra (TT, EE, TE, unlensed and lensed) and C_L^phi-phi, with linear and with nonlinear lensing (HMcode-2020).
The Weyl rows use their own tolerance factor (1/300 on the P(k) rule).

## Scope

The accuracy figures above refer to the settings in this folder as listed. `gpu_settings/settings/accurate_massive_cmb.env`
also sets `E2E_HIGHL` (with its own neutrino setting and tolerance factor).

## Files

`highl5000.env`, `highl5000_nl.env` (settings), `kf_p4_k07.npy`, `chi_E2.npy` (grids), `make_kfine_l5000.py`,
`make_chi_reion.py` (their generators), `preset.json` (sha256 of each file and the tolerance factors).
