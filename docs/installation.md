# Installation

GRAVITAX needs Python 3.11 or newer.

## CPU, or GPU through JAX

```bash
pip install gravitax
```

This installs the solver and its runtime dependencies. The JAX route (`set_params`,
`get_results`, `compute_cls`, `compute_pk` and the related functions) runs on a CPU
or, with a GPU build of `jax`, on a GPU.

## GPU route

```bash
pip install "gravitax[gpu]"
```

The `gpu` extra adds `jax[cuda12]` and `gradsolve >= 0.5.0`. The GPU route
(`gpu_spectra`, `GPUSpectra`, `gpu_derivatives`, `GPUDerivatives`) needs:

- Linux and one NVIDIA GPU;
- CUDA 12, with the compiler `nvcc` on `PATH`;
- a host C++ compiler.

The `gradsolve` kernels are compiled on first use and cached. The first call compiles the kernels and builds the tables; later calls reuse them.

## From a source checkout

```bash
git clone https://github.com/ECLIPSE-AI4Science/gravitax
cd gravitax
python -m venv .venv && source .venv/bin/activate
pip install -e .            # the solver and its runtime dependencies
pip install -e ".[gpu]"     # plus the GPU route
pip install -e ".[test]"    # plus pytest

python -m pytest tests/ -n 8 -q   # the test suite
```

## Build this documentation

```bash
pip install -r docs/requirements.txt
sphinx-build -W --keep-going -b html docs docs/_build/html
```
