"""Utility functions: quadrature, helpers.

Gauss-Legendre quadrature nodes precomputed once, as numpy arrays: importing gravitax makes no JAX array, so the JAX
backend starts at the first computation, after the GPU route (gravitax.gpu_api) has set its memory variables.
"""

import threading

import numpy as np
import jax.numpy as jnp

# Gauss-Legendre quadrature nodes and weights (precomputed once)
_gl_nodes_np, _gl_weights_np = np.polynomial.legendre.leggauss(128)
GL_NODES_128 = _gl_nodes_np            # numpy float64 (for host code); traced code takes gl128()'s JAX arrays
GL_WEIGHTS_128 = _gl_weights_np
_JNP_CONST = {}
_JNP_LOCK = threading.Lock()


def jax_constant(name, value):
    """value (numpy) as a JAX float64 array on the default backend's first device, made once on first use (not at import, so
    importing gravitax starts no JAX backend) and not committed to that device. Traced code takes these arrays as jit constants
    passed in, as when they were made at import; a numpy literal instead lets XLA fold the arithmetic around it, which moves
    results by about 1e-13."""
    arr = _JNP_CONST.get(name)
    if arr is None:
        import jax
        with _JNP_LOCK:
            arr = _JNP_CONST.get(name)
            if arr is None:
                # ensure_compile_time_eval: a concrete array even when the first use is inside a jit trace (else the cache
                # would keep a tracer); default_device: on the default backend's first device, not committed
                with jax.ensure_compile_time_eval(), jax.default_device(jax.local_devices(backend=jax.default_backend())[0]):
                    arr = _JNP_CONST[name] = jnp.array(value, dtype=jnp.float64)
    return arr


def gl128():
    """(nodes, weights) of the 128-point Gauss-Legendre rule on [-1, 1] as JAX arrays (jax_constant)."""
    return jax_constant("gl128_x", _gl_nodes_np), jax_constant("gl128_w", _gl_weights_np)

# Also keep numpy versions for concrete (non-traced) computations
GL_NODES_128_NP = _gl_nodes_np
GL_WEIGHTS_128_NP = _gl_weights_np


LEGGAUSS_CACHE_MIN_N = 512        # below this the rule is computed in milliseconds; above, numpy's eigenvalue solve takes seconds
_LEGGAUSS = {}


def _leggauss_cache_file(n):
    """The cache file of the n-point rule for this numpy and this Python environment (the eigenvalue solve's last bits depend on
    the linear algebra library, so each environment keeps its own copy): <Bessel cache root>/quadrature/leggauss_<n>_<key>.npy."""
    import hashlib
    import os
    import platform
    import sys
    from pathlib import Path
    root = os.environ.get("BOLTZMANN_BESSEL_CACHE_DIR") or os.path.expanduser("~/.cache/gravitax/bessel")
    key = hashlib.sha256(f"{np.__version__}|{platform.machine()}|{sys.prefix}".encode()).hexdigest()[:12]
    return Path(root) / "quadrature" / f"leggauss_{int(n)}_{key}.npy"


def leggauss_cached(n):
    """np.polynomial.legendre.leggauss(n): the same nodes and weights (bit for bit), kept in memory and, for n >=
    LEGGAUSS_CACHE_MIN_N, in a small file beside the Bessel tables so that later processes skip the eigenvalue solve
    (BOLTZMANN_BESSEL_CACHE_DIR moves it, BOLTZMANN_BESSEL_CACHE_WRITE=0 turns the write off). Returns copies."""
    n = int(n)
    if n not in _LEGGAUSS:
        xw = None
        f = _leggauss_cache_file(n) if n >= LEGGAUSS_CACHE_MIN_N else None
        if f is not None and f.is_file():
            try:
                a = np.load(f, allow_pickle=False)
                if (a.shape == (2, n) and a.dtype == np.float64 and np.all(np.isfinite(a)) and np.all(np.diff(a[0]) > 0)
                        and np.all(np.abs(a[0]) < 1.0) and np.all(a[1] > 0.0)):
                    xw = (a[0].copy(), a[1].copy())
            except Exception:  # noqa: BLE001  (an unreadable or partial file: computed again below)
                xw = None
        if xw is None:
            xw = np.polynomial.legendre.leggauss(n)
            import os
            if f is not None and os.environ.get("BOLTZMANN_BESSEL_CACHE_WRITE", "1") != "0":
                import tempfile
                try:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    fd, tmp = tempfile.mkstemp(prefix=f".{f.stem}.", suffix=".tmp", dir=str(f.parent))
                    with os.fdopen(fd, "wb") as fh:
                        np.save(fh, np.stack(xw))
                    os.chmod(tmp, 0o644)
                    os.replace(tmp, f)                           # atomic: a reader sees no file or a whole one
                except OSError:
                    try:
                        os.unlink(tmp)
                    except (OSError, UnboundLocalError):
                        pass
        _LEGGAUSS[n] = xw
    x, w = _LEGGAUSS[n]
    return x.copy(), w.copy()


def gauss_legendre_quad(f, a_lo, a_hi, nodes=None, weights=None):
    """Fixed-order Gauss-Legendre quadrature of f over [a_lo, a_hi].

    Fully JAX-traceable: uses jnp.dot. nodes / weights default to the 128-point rule (gl128()).
    """
    if nodes is None or weights is None:
        n128, w128 = gl128()
        nodes = n128 if nodes is None else nodes
        weights = w128 if weights is None else weights
    mid = 0.5 * (a_hi + a_lo)
    half = 0.5 * (a_hi - a_lo)
    t = mid + half * nodes
    return half * jnp.dot(weights, f(t))
