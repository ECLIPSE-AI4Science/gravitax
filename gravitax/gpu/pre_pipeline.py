"""The worker thread and the chunking of E2E_CALL_PIPELINE (gravitax/gpu/e2e_kernel.py call_pipelined): the forward call of a
batch in chunks, chunk i + 1's host recombination in a worker thread while the main thread runs chunk i on the accelerator.
"""
from concurrent.futures import ThreadPoolExecutor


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

