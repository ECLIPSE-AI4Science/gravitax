"""gravitax - Differentiable Boltzmann solver in JAX.

Computes CMB angular power spectra (TT, EE, TE, BB), lensing potential,
matter power spectrum P(k), and sigma_8 for spatially flat cosmologies: LCDM, optionally
with massive neutrinos (degenerate hierarchy only) and w0/wa fluid dark energy. Non-zero omk is
rejected by compute_cls and compute_pk (NotImplementedError).
Full autodiff support via JAX.

High-level API
--------------------------------
set_params / get_results : parameter creation and pipeline execution.
BoltzmannParams          : Parameter container.
BoltzmannResults         : Results container.

Low-level API
-------------
compute_cls        : Unlensed CMB power spectra from background + thermodynamics.
compute_lensed_cls : Apply lensing to unlensed spectra.
compute_pk         : Linear matter power spectrum P(k, z).
compute_pk_batched : P(k, z) for a BATCH of cosmologies in one launch (jit(vmap)).
sigma8             : RMS matter fluctuation amplitude.

Gradients
---------
grad_via_jacfwd    : makes a function of the parameters usable with jax.grad (the gradient from its jax.jacfwd Jacobian).
gpu_function       : the same for the GPU functions, from the Jacobian they return.

Submodules
----------
gravitax.background      : Friedmann equation, H(a), eta(a), neutrino background.
gravitax.thermodynamics  : RECFAST recombination, reionization, visibility.
gravitax.parallel        : pmap CPU parallelism utilities.
"""

__version__ = "1.1.0"

import os as _os

import jax

jax.config.update("jax_enable_x64", True)

# Persistent JIT compilation cache: avoids recompiling on subsequent runs.
#
# The default `jax_persistent_cache_min_compile_time_secs = 1.0` filters out sub-second
# primitive compiles; we lower it to 0 so every artifact is persisted. Combined with the
# setting above, this lets the cache hold the ODE solver compiles as well.
_cache_dir = _os.environ.get(
    "BOLTZMANN_CACHE_DIR",
    _os.path.join(_os.path.expanduser("~"), ".cache", "boltzmann_jax"),
)
try:
    _os.makedirs(_cache_dir, exist_ok=True)
except OSError as _err:
    import tempfile as _tempfile
    import warnings as _warnings

    _tmp_cache = _os.path.join(_tempfile.gettempdir(), f"boltzmann_jax_{_os.getuid()}")
    _warnings.warn(f"gravitax: JAX cache dir {_cache_dir!r} unusable ({_err}); using {_tmp_cache!r}. "
                   "Set BOLTZMANN_CACHE_DIR to choose another.", RuntimeWarning, stacklevel=2)
    _cache_dir = _tmp_cache
    _os.makedirs(_cache_dir, exist_ok=True)
jax.config.update("jax_compilation_cache_dir", _cache_dir)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

from gravitax.params import CosmologicalParams, default_params
from gravitax.assembly import compute_cls, compute_cls_batch
from gravitax.api import BoltzmannParams, BoltzmannResults, get_results, set_params
from gravitax.power_spectrum import compute_pk, compute_pk_batched, sigma8
from gravitax.joint import compute_cls_and_pk
from gravitax.lensing import compute_lensed_cls
from gravitax.los_integration import precompute_bessel_tables
from gravitax.gpu_api import GPUSpectra, gpu_spectra
from gravitax.gpu_api_grad import GPUDerivatives, gpu_derivatives
from gravitax.gpu_api_pk import GPUPkDerivatives, gpu_pk_derivatives
from gravitax._verbose import set_verbose
from gravitax.reverse import grad_via_jacfwd, gpu_function

__all__ = [
    # GPU route at the named settings (gravitax.gpu_api; needs a CUDA card and gradsolve)
    "gpu_spectra",
    "GPUSpectra",
    "gpu_derivatives",
    "GPUDerivatives",
    "gpu_pk_derivatives",
    "GPUPkDerivatives",
    # Messages (quiet by default)
    "set_verbose",
    # jax.grad through the forward-mode Jacobian (gravitax.reverse)
    "grad_via_jacfwd",
    "gpu_function",
    # High-level API
    "set_params",
    "get_results",
    "BoltzmannParams",
    "BoltzmannResults",
    # Parameters
    "CosmologicalParams",
    "default_params",
    # Low-level pipeline
    "compute_cls",
    "compute_cls_and_pk",
    "compute_cls_batch",
    "compute_pk",
    "compute_pk_batched",
    "sigma8",
    "compute_lensed_cls",
    # Caches / helpers
    "precompute_bessel_tables",
]
