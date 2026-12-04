"""pmap-based CPU parallelism for k-mode evolution.

Distributes k-modes across virtual CPU devices using jax.pmap.
Each device runs jax.lax.map over its chunk of k-modes.

Usage::

    # Must set XLA_FLAGS before importing JAX:
    from gravitax.parallel import configure_devices
    configure_devices(n=8)  # call before any jax import

    # Or set manually:
    # os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=8'
"""

import os

import jax
import jax.numpy as jnp


def configure_devices(n=8):
    """Set XLA_FLAGS to expose n virtual CPU devices.

    Call before JAX is initialized.
    """
    flag = f'--xla_force_host_platform_device_count={n}'
    existing = os.environ.get('XLA_FLAGS', '')
    if 'xla_force_host_platform_device_count' in existing:
        return  # already configured
    if existing:
        os.environ['XLA_FLAGS'] = f'{existing} {flag}'
    else:
        os.environ['XLA_FLAGS'] = flag


def _chunked_map_parallel(fn, xs, chunk_size):
    """vmap fn over chunks of xs, lax.map over chunks.

    Used inside pmap_over_k for per-device chunked vmap.
    """
    n = xs.shape[0]
    remainder = n % chunk_size
    if remainder > 0:
        pad_size = chunk_size - remainder
        xs = jnp.concatenate([xs, jnp.broadcast_to(xs[-1:], (pad_size,) + xs.shape[1:])])
    n_chunks = xs.shape[0] // chunk_size
    chunks = xs.reshape((n_chunks, chunk_size) + xs.shape[1:])
    results = jax.lax.map(lambda chunk: jax.vmap(fn)(chunk), chunks)
    return jax.tree.map(lambda r: r.reshape((-1,) + r.shape[2:])[:n], results)


def pmap_over_k(solve_fn, k_arr, n_devices=None, chunk_size=None):
    """Distribute k-modes across devices using pmap.

    Within each device, uses chunked vmap (if chunk_size > 1) for SIMD
    parallelism, or lax.map for sequential processing.

    Parameters
    ----------
    solve_fn : callable
        Function mapping a single k (scalar) to source arrays.
        Must return a tuple of arrays, each with shape (ntau,).
    k_arr : jax array, shape (N_k,)
        Array of k-modes to evolve.
    n_devices : int or None
        Number of devices to distribute across.
        If None, uses jax.local_device_count().
    chunk_size : int or None
        If > 1, use chunked vmap within each device (vmap over
        chunk_size modes, lax.map over chunks). If None or 1,
        use pure lax.map (sequential, lowest memory).

    Returns
    -------
    Tuple of arrays, each with shape (N_k, ntau).
    """
    if n_devices is None:
        n_devices = jax.local_device_count()

    actual_devices = jax.local_device_count()
    if n_devices > actual_devices:
        raise RuntimeError(
            f"Requested n_devices={n_devices} but only {actual_devices} JAX devices available. "
            f"Set XLA_FLAGS='--xla_force_host_platform_device_count={n_devices}' "
            f"BEFORE importing JAX (e.g. in the shell environment, not in Python)."
        )

    n_k = k_arr.shape[0]
    # Pad to multiple of n_devices
    remainder = n_k % n_devices
    if remainder != 0:
        pad_size = n_devices - remainder
        k_arr_padded = jnp.concatenate([k_arr, jnp.full(pad_size, k_arr[-1])])
    else:
        pad_size = 0
        k_arr_padded = k_arr

    n_total = k_arr_padded.shape[0]
    k_per_device = n_total // n_devices

    # Reshape: (n_devices, k_per_device)
    k_chunks = k_arr_padded.reshape(n_devices, k_per_device)

    # pmap: each device runs chunked vmap or lax.map over its modes
    if chunk_size is not None and chunk_size > 1:
        @jax.pmap
        def _solve_chunk(k_chunk):
            return _chunked_map_parallel(solve_fn, k_chunk, chunk_size)
    else:
        @jax.pmap
        def _solve_chunk(k_chunk):
            return jax.lax.map(solve_fn, k_chunk)

    results = _solve_chunk(k_chunks)

    # results is a tuple of arrays, each (n_devices, k_per_device, ntau)
    # Reshape back to (n_total, ntau) and trim padding
    def _reshape_and_trim(arr):
        flat = arr.reshape(n_total, *arr.shape[2:])
        return flat[:n_k]

    if isinstance(results, tuple):
        return tuple(_reshape_and_trim(r) for r in results)
    else:
        return _reshape_and_trim(results)
