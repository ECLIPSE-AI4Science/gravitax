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

The `gpu` extra adds `jax[cuda12]` and `gradsolve >= 0.6.1, < 0.8`. The GPU route
(`gpu_spectra`, `GPUSpectra`, `gpu_derivatives`, `GPUDerivatives`) needs:

- Linux and one NVIDIA GPU;
- CUDA 12, with the compiler `nvcc` on `PATH`;
- a host C++ compiler.

The `gradsolve` kernels are compiled on first use and cached. The first call compiles the kernels and builds the tables; later calls reuse them.

The GPU functions also save the spherical Bessel tables they build to a disk cache, so that later processes load them instead of building them again. The tables are kept in `~/.cache/gravitax/bessel` by default; their size depends on the setting: about 2.3 GB for the spectra settings to l = 2500, 4.6 GB for the derivative settings and 41 GB for `'accurate_cmb'`. Tables larger than 8 GB (those of `'accurate_cmb'`) are kept in memory only and not saved, with a notice, unless you set `BOLTZMANN_BESSEL_CACHE_WRITE=1`. Set `BOLTZMANN_BESSEL_CACHE_DIR` to keep them elsewhere, for example on a larger disk or a directory shared by your jobs, or `BOLTZMANN_BESSEL_CACHE_WRITE=0` to not save any. A cache directory that cannot be written is skipped with a notice. The tables are built with one thread per CPU core the process may use (its CPU affinity, so limits set by `taskset`, cgroups or a batch scheduler apply); set `BOLTZMANN_BESSEL_BUILD_WORKERS` to choose the number of threads. The same directory keeps, in `quadrature/`, the Gauss-Legendre nodes of the lensing step (a few hundred kilobytes), under the same two variables. To build the Bessel tables on the GPU instead, set `BOLTZMANN_BESSEL_BUILD=device`: nothing is written to disk and the first run in a new environment is faster; the results agree with the default build to round-off.

With `GRAVITAX_EXPORT_CACHE=1` the derivative functions keep the programs they trace in `~/.cache/gravitax/export` (a few megabytes), so that a new process does not trace them again; a program is traced again whenever gravitax, jax, the device, the JAX configuration, the setting or the inputs change. This helps when JAX's persistent compilation cache is turned off; it is off by default. `GRAVITAX_EXPORT_CACHE_DIR` keeps the programs elsewhere.

## Repeatable results on a GPU

On a GPU, XLA chooses some kernel configurations by timing them (autotuning). GRAVITAX turns on JAX's persistent compilation
cache, kept in `~/.cache/boltzmann_jax` by default (`BOLTZMANN_CACHE_DIR` keeps it elsewhere), and XLA stores its choices in
that folder too. Different choices round differently, so results computed with different cache folders, or on different
machines, can differ: the derivatives at the level of a few times 1e-5 relative, the spectra much less. For results that do
not depend on the cache folder or on earlier runs, turn autotuning off before Python starts and use a cache folder kept for
this setting only (XLA also reads the choices that earlier runs with autotuning on stored in a folder); repeated runs then
agree to round-off:

```bash
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_autotune_level=0"
export BOLTZMANN_CACHE_DIR="$HOME/.cache/boltzmann_jax_repeatable"   # a folder used only with this setting
```

A new folder costs, on the first run, one compilation of the programs and a few small tables, a few megabytes on disk. The
spherical Bessel tables, the source tables and the compiled GPU kernels are kept in their own folders, so they are not built
again and do not change the results. With autotuning off, `JAX_ENABLE_COMPILATION_CACHE=false` can replace the separate folder: no compilation
cache is used, and every process compiles its programs again. With autotuning on, turning the cache off does not make results
repeat, since every process then autotunes again.

For runs that are also bit-for-bit identical from one run to the next on the same machine, add deterministic mode to the
autotuning flag:

```bash
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"
```

With both flags, repeated runs of the derivative functions on the same machine gave bit-for-bit identical results in our
checks. Deterministic mode can make some programs slower.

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
