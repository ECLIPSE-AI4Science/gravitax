"""Disk cache for source functions from the Boltzmann ODE solve.

Purpose
-------
The ODE stage (ODE solver + lax.map graph) can be skipped on later runs by caching the sources. The sources are a deterministic function of
(cosmology, place_k_nodes, place_tau_nodes, solver_config), so we can cache them to
disk and skip the whole stage on subsequent iterations.

The cache is for repeated runs with fixed sources. Any change to cosmology, grids, or solver
invalidates the cache (metadata mismatch).

Usage
-----
    from gravitax.source_cache import make_cache_key, load_sources, save_sources

    key = make_cache_key(cosmology, grid_config, solver_config)
    sources = load_sources(cache_dir, key, expected_meta)
    if sources is None:
        sources = compute_from_ode(...)
        save_sources(cache_dir, key, sources, k_arr, tau_out, meta)

Or thread `source_cache_path` through `compute_cls()` — cache hit skips
the bucketed ODE solve and jumps straight to LOS assembly.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np


CACHE_VERSION = 1  # bump if serialization format changes
_CACHE_FIELDS = ("sources_j0", "sources_j1", "sources_j2", "sources_E", "sources_weyl")


def _canonical_json(obj: Any) -> str:
    """Deterministic JSON for dicts with float values (rounded to avoid
    floating-point hash noise)."""
    def _round(x):
        if isinstance(x, float):
            # 12 sig figs is well under ODE tolerance; stable across runs
            return float(f"{x:.12g}")
        if isinstance(x, dict):
            return {k: _round(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_round(v) for v in x]
        return x
    return json.dumps(_round(obj), sort_keys=True, separators=(",", ":"))


def make_cache_key(cosmology: dict, grid_config: dict, solver_config: dict) -> str:
    """Deterministic hash of (cosmology, grid, solver) — same inputs
    produce the same key across runs."""
    payload = {
        "version": CACHE_VERSION,
        "cosmology": cosmology,
        "grid": grid_config,
        "solver": solver_config,
    }
    h = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return h[:16]  # 16 hex chars is plenty unique, short filenames


def _cache_path(cache_dir: str, key: str) -> Path:
    return Path(cache_dir) / f"sources_{key}.npz"


def load_sources(
    cache_dir: str,
    key: str,
    expected_cosmology: dict,
    expected_grid: dict,
    expected_solver: dict,
) -> Optional[tuple]:
    """Return (sources_tuple, k_arr, tau_out) if the cache file exists AND
    its metadata matches the expected inputs. Otherwise return None.

    The metadata is checked against the expected inputs.
    """
    path = _cache_path(cache_dir, key)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            if meta.get("version") != CACHE_VERSION:
                return None
            if meta.get("cosmology") != _json_roundtrip(expected_cosmology):
                return None
            if meta.get("grid") != _json_roundtrip(expected_grid):
                return None
            if meta.get("solver") != _json_roundtrip(expected_solver):
                return None
            sources = tuple(np.asarray(f[k]) for k in _CACHE_FIELDS)
            k_arr = np.asarray(f["k_arr"])
            tau_out = np.asarray(f["tau_out"])
    except (KeyError, ValueError, OSError, json.JSONDecodeError):
        return None
    return sources, k_arr, tau_out


def _json_roundtrip(obj: dict) -> dict:
    """Round-trip through canonical_json → dict to match what's stored."""
    return json.loads(_canonical_json(obj))


def save_sources(
    cache_dir: str,
    key: str,
    sources: tuple,
    k_arr: np.ndarray,
    tau_out: np.ndarray,
    cosmology: dict,
    grid_config: dict,
    solver_config: dict,
) -> Path:
    """Serialize (sources, k_arr, tau_out, metadata) to the cache.

    `sources` must be a 5-tuple: (sources_j0, sources_j1, sources_j2,
    sources_E, sources_weyl), each of shape (nk, ntau).
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, key)
    meta = {
        "version": CACHE_VERSION,
        "cosmology": _json_roundtrip(cosmology),
        "grid": _json_roundtrip(grid_config),
        "solver": _json_roundtrip(solver_config),
    }
    payload = {
        _CACHE_FIELDS[i]: np.asarray(sources[i]) for i in range(5)
    }
    payload["k_arr"] = np.asarray(k_arr)
    payload["tau_out"] = np.asarray(tau_out)
    payload["meta"] = np.array(json.dumps(meta))  # stored as unicode, no pickle
    np.savez(path, **payload)
    return path


def default_cache_dir() -> str:
    """The default cache folder: $GRAVITAX_SOURCE_CACHE_DIR if set, else ~/.cache/gravitax/sources."""
    env = os.environ.get("GRAVITAX_SOURCE_CACHE_DIR")
    return env if env else str(Path.home() / ".cache" / "gravitax" / "sources")
