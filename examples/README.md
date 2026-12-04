# Examples

Quick-start scripts for GRAVITAX, a differentiable Einstein-Boltzmann code. Each is
self-contained and runnable from the repo root after `pip install -e .`:

```bash
python examples/01_cmb_power_spectra.py
python examples/02_matter_power_and_sigma8.py
python examples/03_differentiable_gradient.py
```

| script | shows |
|---|---|
| `01_cmb_power_spectra.py` | High-level API: unlensed + lensed TT/EE/TE/BB via `set_params`/`get_results` |
| `02_matter_power_and_sigma8.py` | `compute_pk` + `sigma8` (matter power spectrum, σ₈) |
| `03_differentiable_gradient.py` | exact ∂C_ℓ/∂θ by automatic differentiation, checked against finite differences |

## Numerical settings

The CPU functions take their numerical settings as keyword arguments; `gravitax.presets` bundles them into presets
(see the [documentation](https://eclipse-ai4science.github.io/gravitax/settings.html)).
