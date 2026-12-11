# Examples

Quick-start scripts for GRAVITAX, a differentiable Einstein-Boltzmann code. Each is
self-contained and runnable from the repo root after `pip install -e .`; examples 01 and 02 also need matplotlib
(`pip install matplotlib`) for their plots:

```bash
python examples/01_cmb_power_spectra.py
python examples/02_matter_power_and_sigma8.py
python examples/03_differentiable_gradient.py
```

| script | shows |
|---|---|
| `01_cmb_power_spectra.py` | High-level API: unlensed + lensed TT/EE/TE/BB via `set_params`/`get_results` |
| `02_matter_power_and_sigma8.py` | `compute_pk` + `sigma8` (matter power spectrum, σ₈) |
| `03_differentiable_gradient.py` | ∂C_ℓ/∂θ by automatic differentiation on fixed grids, checked against finite differences |

## Notebooks

| notebook | shows |
|---|---|
| `getting_started.ipynb` | Lensed CMB spectra on a CPU; a batch of spectra with their exact derivatives on a GPU (`gpu_derivatives`); a Fisher forecast |
| `matter_power_spectrum.ipynb` | The linear matter power spectrum with its exact derivatives on a GPU (`gpu_pk_derivatives`); the HALOFIT nonlinear spectrum |

The GPU sections need an NVIDIA GPU and `pip install "gravitax[gpu]"`. Each notebook runs in its own Python process.

## Numerical settings

The CPU functions take their numerical settings as keyword arguments; `gravitax.presets` bundles them into presets
(see the [documentation](https://eclipse-ai4science.github.io/gravitax/settings.html)).
