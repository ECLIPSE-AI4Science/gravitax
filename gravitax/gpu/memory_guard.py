"""Batch-size check of the GPU route.

Before a call of the GPU route allocates its arrays, the batch size B is compared with the largest batch that fits in JAX's
memory pool on this device. The memory a call needs inside the pool is modelled per setting as a + c w(B) + d B bytes:
d B covers the arrays that grow with the whole batch (source functions, the pre stage's inputs, the kernel's buffers); w(B) is
the number of cosmologies the post stage holds at once (the call's sub-batch s(B) = B / n when the setting splits calls of
B >= BMIN into n parts, else B; at most the setting's post chunk); a covers the tables. The coefficients were fitted on one
GPU from the first call of fresh processes in new cache folders, at three batch sizes per setting; the table
(gravitax/data/gpu_settings/memory_fit.json) records the commit, the date and the device of that measurement. An entry without
c and the post-stage shape uses a + b B. A call is allowed when a + (1 + margin) (c w(B) + d B) <= bytes_limit (the size of the
pool): the margin covers the part that grows with the batch, the tables are measured directly. Otherwise it raises ValueError,
naming the largest batch that fits.
Validated batches: each entry carries the batches that ran CLEAN (no allocator failure, no out-of-memory
error) in the first call of a fresh process on the measuring GPU, with their measured in-pool peaks (clean_points), and bmax_validated, the
largest of them. On a GPU whose pool is bytes_limit, the check allows at most the largest clean batch whose measured peak is <= bytes_limit
(on the measuring GPU that is bmax_validated); if no clean batch fits the pool, the setting is refused on that GPU. The allowed batch is the
smaller of that and the model's largest batch, so the check never allows a batch beyond one measured clean within the same memory.

GRAVITAX_MEMORY_CHECK=0 skips the check, for example on a GPU or with memory settings where the estimate does not hold.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

CHECK_ENV = "GRAVITAX_MEMORY_CHECK"
GIB = 2 ** 30
TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "gpu_settings" / "memory_fit.json"


@lru_cache(maxsize=1)
def table() -> dict:
    """The fitted table: {"measured": {...}, "margin": m, "settings": {key: {"a": bytes, "b": bytes per cosmology, ...}}}."""
    with open(TABLE_PATH) as f:
        return json.load(f)


def enabled() -> bool:
    """False when GRAVITAX_MEMORY_CHECK is 0, false, no or off."""
    return os.environ.get(CHECK_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def bytes_limit():
    """The size of JAX's memory pool on the first device (bytes), or None when it is not known (no GPU, or no memory
    statistics)."""
    try:
        import jax
        dev = jax.devices()[0]
        if dev.platform != "gpu":
            return None
        value = (dev.memory_stats() or {}).get("bytes_limit")
        return int(value) if value else None
    except Exception:  # noqa: BLE001  (no backend, or a backend without memory statistics: no check)
        return None


NO_LIMIT = 10 ** 9           # largest_batch when the estimate does not grow with B


def _coef(e: dict):
    """(a, c, d, n, bmin, chunk) of a table entry; negative fitted slopes count as zero (the estimate stays an upper bound)."""
    sh = e.get("shape") or {}
    d = float(e["d"] if "d" in e else e["b"])
    return (max(float(e["a"]), 0.0), max(float(e.get("c", 0.0)), 0.0), max(d, 0.0), int(sh.get("n", 1)), int(sh.get("bmin", 0)),
            int(sh.get("chunk", 0)))


def post_width(n: int, bmin: int, chunk: int, B: int) -> float:
    """w(B): the cosmologies the post stage holds at once (the sub-batch B / n for B >= bmin when n > 1, else B; at most
    chunk when chunk > 0)."""
    s = B / n if (n > 1 and B >= bmin) else float(B)
    return min(float(chunk), s) if chunk > 0 else s


def need_bytes(key: str, B: int, margin: float | None = None) -> float:
    """The estimate the check compares with bytes_limit: a + (1 + margin) (c w(B) + d B) (bytes, inside JAX's pool)."""
    t = table()
    a, c, d, n, bmin, chunk = _coef(t["settings"][key])
    m = float(t["margin"] if margin is None else margin)
    return a + (1.0 + m) * (c * post_width(n, bmin, chunk, int(B)) + d * int(B))


def _first_over(key: str, limit: float, lo: int, hi: int, margin) -> int | None:
    """The smallest B in [lo, hi] with need_bytes > limit, need_bytes being non-decreasing there; None when there is none."""
    if lo > hi or need_bytes(key, hi, margin) <= limit:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if need_bytes(key, mid, margin) > limit:
            hi = mid
        else:
            lo = mid + 1
    return lo


def validated_max(key: str, limit: int) -> int | None:
    """The largest batch validated within a pool of limit bytes: the largest clean batch whose measured peak is <= limit (0 if none);
    bmax_validated when the entry has no clean_points; None when it has neither."""
    e = table()["settings"][key]
    pts = e.get("clean_points")
    if pts:
        return max([int(b) for b, p in pts if int(p) <= int(limit)], default=0)
    return bmax_validated(key)


def bmax_validated(key: str) -> int | None:
    """The largest batch validated for the setting (the table's bmax_validated), or None when the entry has none."""
    v = table()["settings"][key].get("bmax_validated")
    return int(v) if v else None


def largest_batch(key: str, limit: int, margin: float | None = None) -> int:
    """min(the largest B such that every batch of 1 to B cosmologies has need_bytes(key, .) <= limit, bmax_validated(key)); 0 when
    not even one cosmology fits; NO_LIMIT when the estimate does not grow beyond the limit and no validated maximum is set."""
    b = _model_largest(key, limit, margin)
    cap = validated_max(key, limit)
    return min(b, cap) if cap is not None else b


def _model_largest(key: str, limit: int, margin: float | None = None) -> int:
    """The largest B such that every batch of 1 to B cosmologies has need_bytes(key, .) <= limit (0 when not even one
    cosmology fits; NO_LIMIT when the estimate does not grow beyond the limit)."""
    a, c, d, n, bmin, chunk = _coef(table()["settings"][key])
    if a > float(limit):
        return 0
    if d <= 0 and (c <= 0 or chunk > 0) and need_bytes(key, NO_LIMIT, margin) <= limit:
        return NO_LIMIT
    # need_bytes is non-decreasing in B on [1, bmin - 1] (sub-batch B) and on [bmin, ...] (sub-batch B / n)
    parts = [(1, bmin - 1), (bmin, NO_LIMIT)] if n > 1 and bmin > 1 else [(1, NO_LIMIT)]
    for lo, hi in parts:
        f = _first_over(key, float(limit), lo, hi, margin)
        if f is not None:
            return f - 1
    return NO_LIMIT


def check(key: str, B: int, name: str, caller: str) -> None:
    """Raise ValueError when a call at batch size B is estimated not to fit in JAX's memory pool. key: the setting's entry in
    the table; name: how the error names the setting; caller: the public function, for the message."""
    if not enabled():
        return
    limit = bytes_limit()
    if limit is None:
        return
    cap = validated_max(key, limit)
    need = need_bytes(key, B)
    if need <= limit:
        if cap is None or int(B) <= cap:
            return
        if cap >= 1:
            raise ValueError(
                f"{caller}: a batch of {int(B)} cosmologies at the {name} setting is larger than the largest batch validated for this "
                f"setting, which is {cap}: split the batch into batches of at most {cap} cosmologies. Set {CHECK_ENV}=0 to skip this check.")
        raise ValueError(
            f"{caller}: no batch of the {name} setting has been validated within a GPU memory pool of this size ({limit / GIB:.0f} GiB): "
            f"Not even one cosmology fits. Use a GPU with more memory, or set {CHECK_ENV}=0 to skip this check.")
    bmax = largest_batch(key, limit)
    fit = (f"The largest batch that fits is {bmax}: split the batch into batches of at most {bmax} cosmologies, "
           if bmax >= 1 else "Not even one cosmology fits: ")
    raise ValueError(
        f"{caller}: a batch of {int(B)} cosmologies at the {name} setting needs about {need / GIB:.0f} GiB of GPU memory, more "
        f"than JAX's memory pool on this GPU holds ({limit / GIB:.0f} GiB). {fit}"
        f"or use a GPU with more memory, or a larger memory fraction for JAX (XLA_PYTHON_CLIENT_MEM_FRACTION). The estimate "
        f"was measured on one GPU model; set {CHECK_ENV}=0 to skip this check.")
