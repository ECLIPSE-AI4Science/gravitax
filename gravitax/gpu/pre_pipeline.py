"""Software pipeline of the forward pre stage with the host recombination (opt-in; E2E_PRE_PIPELINE=n).

The pre stage with E2E_REC_DEVICE=cpu is a host step (recombination kernel on GRADSOLVE_CPU_THREADS threads) followed by a transfer of its saves and a card step; the three run one after the other.
pipelined_pre splits the batch into n chunks of cosmologies and runs chunk i + 1's host step in a worker thread (JAX and the kernel's FFI release the GIL) while the main thread transfers and runs the card step of
chunk i; the chunks' outputs are concatenated along the cosmology axis. Every step is per cosmology (vmap, one kernel thread per cosmology), so the arithmetic is that of the unchunked pre stage.
host_step(th_chunk) -> (rp, saves) (any device; status checked inside), pre_dev(th_chunk, chi, rp_card, saves_card) -> the pre dict.
"""
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp

_EX = []


def _executor():
    if not _EX:
        _EX.append(ThreadPoolExecutor(1, thread_name_prefix="pre_host"))
    return _EX[0]


def chunk_bounds(B, n):
    """n (or B, if smaller) chunks of B as equal as possible, the larger ones first: [(lo, hi), ...]."""
    n = max(1, min(int(n), int(B)))
    base, rem = divmod(int(B), n)
    out, lo = [], 0
    for i in range(n):
        hi = lo + base + (1 if i < rem else 0)
        out.append((lo, hi)); lo = hi
    return out


def pipelined_pre(th, chi, n, host_step, pre_dev, put_card):
    B = int(next(iter(th.values())).shape[0])
    bounds = chunk_bounds(B, n)
    ths = [{k: v[lo:hi] for k, v in th.items()} for lo, hi in bounds]
    ex = _executor()
    fut = ex.submit(host_step, ths[0])
    outs = []
    for i in range(len(bounds)):
        rp, saves = fut.result()                                   # reports the host step's status
        if i + 1 < len(bounds):
            fut = ex.submit(host_step, ths[i + 1])                 # the next chunk's host step overlaps this chunk's transfer and card step
        outs.append(pre_dev(ths[i], chi, put_card(rp), put_card(saves)))
    n_chunks = len(outs)
    if n_chunks == 1:
        return outs[0]
    return jax.tree_util.tree_map(lambda *x: jnp.concatenate(x, axis=0), *outs)