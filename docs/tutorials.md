# Tutorials

Two Jupyter notebooks in the repository's `examples/` folder walk through the package. Run each in its own Python process.

| Notebook | What it shows |
|---|---|
| [getting_started.ipynb](https://github.com/ECLIPSE-AI4Science/gravitax/blob/main/examples/getting_started.ipynb) | The lensed CMB spectra of one cosmology with `get_results`; the lensed spectra of a batch of cosmologies with their exact derivatives from `gpu_derivatives`; a Fisher forecast from those derivatives. |
| [matter_power_spectrum.ipynb](https://github.com/ECLIPSE-AI4Science/gravitax/blob/main/examples/matter_power_spectrum.ipynb) | The linear matter power spectrum of a batch of cosmologies with its exact derivatives from `gpu_pk_derivatives`; the HALOFIT nonlinear spectrum. |

`getting_started.ipynb` needs about 17 GB of memory, and its GPU part an NVIDIA GPU with about 24 GB.
`matter_power_spectrum.ipynb` needs an NVIDIA GPU and about 3 GB of memory. The GPU parts need
`pip install "gravitax[gpu]"`.
