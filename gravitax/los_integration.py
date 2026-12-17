"""Helpers for the line-of-sight convolution.

Builds (and caches) tables of the spherical Bessel functions of order ell
and ell+1, sampled on an evenly spaced x grid, together with the interpolation
routines that read those tables back during the line-of-sight integral.
"""

import os
import hashlib
import fcntl
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import special
import jax.numpy as jnp


_jl_memo = {}

#: Where the table of the most recent `_tabulate_jl` call came from
#: (``'built'`` / ``'disk'`` / ``'disk_superset'`` / ``'memory'``). Written by `_tabulate_jl`, read by
#: `compute_cls_e2e.prebuild_static_args`.
LAST_BESSEL_BUILD = {}

#: Upper x limits are rounded up to a multiple of this width, so priors that differ slightly
#: still land on one shared table.
JL_XMAX_ROUNDING = 250.0

#: Table abscissae at or below this are treated as the origin, where the spherical Bessel
#: prefactor and the derivative rows are set to zero instead of being evaluated.
_ORIGIN_CUTOFF = 1e-30
BESSEL_TABLE_VERSION = '1'

#: Threads used for the uniform-table build. Override with
#: ``BOLTZMANN_BESSEL_BUILD_WORKERS``; 1 forces a serial loop.
BESSEL_BUILD_WORKERS_ENV = 'BOLTZMANN_BESSEL_BUILD_WORKERS'

#: Default cap: None = every core this process may run on (its affinity set). The build is one ``scipy.special.jv`` call per
#: unique ell over a shared read-only x-grid; jv releases the GIL, so it scales about linearly with the number of threads.
#: Each row is the same call whatever the thread count: the table is bitwise
#: the same. Set an integer here (or BOLTZMANN_BESSEL_BUILD_WORKERS) to bound the threads.
BESSEL_BUILD_WORKERS_MAX = None


from gravitax._verbose import vprint as _vprint  # noqa: E402


def _bucketed_x_max(x_max, dx):
    """Upper end of the x range a table is built for: x_max rounded up to the cache bucket width,
    but never closer than one grid step to x_max itself."""
    n_buckets = np.ceil(x_max / JL_XMAX_ROUNDING)
    return max(n_buckets * JL_XMAX_ROUNDING, x_max + dx)


def _first_row_index(ell, dx):
    """Index of the first x sample at which j_ell is evaluated; below it the row is left at zero
    (j_ell is negligible there). Starts about 4 ell^(1/3) short of the turning point x ~ ell."""
    turn_offset = 4.0 * ell ** (1.0 / 3.0)
    x_lo = max(0.0, ell - turn_offset)
    return max(0, int(x_lo / dx) - 1)


def _bessel_build_workers():
    """How many threads the uniform-table build may use.

    Each unique ell is computed by an independent ``scipy.special.jv`` call on a read-only x-grid and
    written to its own row, so the build can run in threads and the result does not depend on the
    scheduling.

    The build is host work that a GPU never touches; a table saved to the disk cache by a previous
    process is loaded instead of rebuilt.
    """
    raw = os.environ.get(BESSEL_BUILD_WORKERS_ENV)
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            print(f"  [bessel] WARNING: {BESSEL_BUILD_WORKERS_ENV}={raw!r} is not an integer; "
                  f"using the default.")
    try:
        usable = len(os.sched_getaffinity(0))        # the cores this process may run on (taskset, cgroups, job schedulers)
    except (AttributeError, OSError):
        usable = os.cpu_count() or 1                 # macOS and others: no affinity call
    cap = usable if BESSEL_BUILD_WORKERS_MAX is None else min(int(BESSEL_BUILD_WORKERS_MAX), usable)
    return max(1, cap)


def _map_rows(fn, items, workers):
    """``[fn(i) for i in items]``, on a thread pool when one is asked for.

    Results come back in input order in both branches, so the dict built from them has the same
    insertion order as the serial loop it replaces.
    """
    if workers <= 1 or len(items) < 2:
        return [fn(i) for i in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


#: Set to '0'/'false' to make the pre-build host-memory check print a message instead of raising MemoryError.
BESSEL_RAM_PREFLIGHT_ENV = 'BOLTZMANN_BESSEL_RAM_PREFLIGHT'


def bessel_table_cost(ells_compute, x_max, dx, dtype=None):
    """Sizes of the table `_tabulate_jl(ells_compute, x_max, dx)` builds, computed WITHOUT building it.

    Pure arithmetic over the same expressions the builder uses.

    * ``n_x`` from the same bucketing as the builder (`JL_XMAX_ROUNDING`),
    * ``jv_evaluations`` by summing ``n_x - i_start(ell)`` over exactly the rows the builder
      computes (both loops, including the derivative loop's else-branch),
    * ``peak_build_ram_gb`` (host memory, in GB, during the build) from the 4 output tables and the
      two row dicts the builder holds; `_bessel_ram_preflight` compares it with the physical memory.
    """
    ells = np.asarray(ells_compute)
    dx = float(dx)
    itemsize = np.dtype(dtype if dtype is not None else np.float64).itemsize
    x_top = float(_bucketed_x_max(x_max, dx))
    n_samples = 2 + int(np.ceil(x_top / dx))
    n_rows_out = int(len(ells))

    l_unique = np.unique(np.concatenate([ells, ells + 1]))
    present = set(int(v) for v in l_unique)
    ev_rows = sum(n_samples - _first_row_index(int(v), dx) for v in l_unique)
    # The derivative pass evaluates the j_{ell+1} row separately when ell+1 is not among the
    # unique multipoles, which is the case for every sparse high-ell knot.
    ev_deriv = sum(n_samples - _first_row_index(int(v) + 1, dx)
                   for v in l_unique if int(v) + 1 not in present)

    table_bytes = 4 * n_rows_out * n_samples * itemsize
    # Building always happens in double precision (the output tables and the row dictionaries);
    # a narrower dtype is only a cast at the very end. The peak is therefore a double-precision
    # peak whatever `dtype` says, while `table_gb` (what stays resident) follows `dtype`.
    build_table_bytes = 4 * n_rows_out * n_samples * 8
    scratch_bytes = 2 * len(l_unique) * n_samples * 8      # j_unique and djl_unique, double precision
    workers = _bessel_build_workers()
    return {
        'n_ells': n_rows_out, 'n_x': n_samples, 'x_max_cache': x_top, 'dx': dx,
        'table_gb': table_bytes / 1e9,
        'peak_build_ram_gb': (build_table_bytes + scratch_bytes) / 1e9,
        'jv_rows': int(len(l_unique)) + int(sum(1 for v in l_unique
                                                if int(v) + 1 not in present)),
        'jv_evaluations': int(ev_rows + ev_deriv),
        'build_workers': workers,
    }


def _host_ram_gb():
    """(total, available) host RAM in GB. `available` is None when it cannot be determined."""
    try:
        total = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9
    except (ValueError, OSError, AttributeError):
        total = None
    available = None
    try:
        import psutil
        available = psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    return total, available


def _bessel_ram_preflight(cost):
    """Raise MemoryError before building when the peak build size exceeds the physical host memory
    (unless the check is switched off through `BESSEL_RAM_PREFLIGHT_ENV`)."""
    total, available = _host_ram_gb()
    need = cost['peak_build_ram_gb']
    _vprint("  [bessel] building tables")
    if total is None or need <= total:
        return
    msg = "The Bessel uniform-table build does not fit in host memory; lower ell_max or the Bessel x range."
    if os.environ.get(BESSEL_RAM_PREFLIGHT_ENV, '1').lower() in ('0', 'false', 'no'):
        _vprint(f"  [bessel] memory check disabled ({BESSEL_RAM_PREFLIGHT_ENV}): {msg}")
        return
    raise MemoryError(msg)


def _bessel_disk_cache_dir():
    """Resolve the on-disk Bessel-cache root.

    Default ``~/.cache/gravitax/bessel/``. Override with the
    ``BOLTZMANN_BESSEL_CACHE_DIR`` env var (useful for tests, or to
    place the cache on another disk).
    """
    root = os.environ.get('BOLTZMANN_BESSEL_CACHE_DIR')
    if root is None:
        root = os.path.expanduser('~/.cache/gravitax/bessel')
    return Path(root)


def _bessel_cache_key(ells, x_max_bucketed, dx):
    """Deterministic 16-hex-char content hash used as the on-disk filename."""
    payload = repr((
        BESSEL_TABLE_VERSION,
        tuple(int(e) for e in ells),
        float(x_max_bucketed),
        float(dx),
    ))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _bessel_tables_consistent(packed, n_rows=None, n_x=None):
    """True when an 8-tuple read from disk is whole: four tables of one shape (rows, n_x) matching its own n_x, finite scalars,
    and, when given, the expected row count and sample count. A partial or corrupt file fails this and counts as missing."""
    try:
        x0, inv_dx, nx, jl, jl1, djl, djl1, dx = packed
        shp = jl.shape
        if len(shp) != 2 or any(a.shape != shp for a in (jl1, djl, djl1)) or shp[1] != int(nx):
            return False
        if not (np.isfinite(x0) and np.isfinite(inv_dx) and np.isfinite(dx)):
            return False
        return (n_rows is None or shp[0] == int(n_rows)) and (n_x is None or shp[1] == int(n_x))
    except Exception:  # noqa: BLE001
        return False


def _bessel_disk_load(cache_key, n_rows=None, n_x=None):
    """Return the 8-tuple from disk, or ``None`` if missing, unreadable, partial or inconsistent (_bessel_tables_consistent)."""
    path = _bessel_disk_cache_dir() / f'{cache_key}.npz'
    if not path.exists():
        return None
    # mmap_mode=None (default) reads arrays fully into RAM.
    try:
        with np.load(path) as f:
            packed = (
                float(f['x0']),
                float(f['inv_dx']),
                int(f['n_x']),
                f['jl_tab'],
                f['jl1_tab'],
                f['djl_tab'],
                f['djl1_tab'],
                float(f['dx']),
            )
    except Exception as e:  # noqa: BLE001  (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile: a partial file)
        print(f"  [_bessel_disk_load] WARNING: failed to load cache at "
              f"{path}: {type(e).__name__}: {e}")
        return None
    if not _bessel_tables_consistent(packed, n_rows, n_x):
        print(f"  [_bessel_disk_load] WARNING: inconsistent table at {path}; treated as missing")
        return None
    return packed


def _bessel_file_valid(path, n_rows=None):
    """Cheap check (array headers only, memory-mapped) that a cache file is a whole, consistent table."""
    try:
        with np.load(path, mmap_mode='r') as f:
            packed = (float(f['x0']), float(f['inv_dx']), int(f['n_x']), f['jl_tab'], f['jl1_tab'], f['djl_tab'], f['djl1_tab'],
                      float(f['dx']))
            return _bessel_tables_consistent(packed, n_rows)
    except Exception:  # noqa: BLE001
        return False


def _bessel_disk_save(cache_key, result, ells_compute=None, overwrite=False):
    """Atomic write of an 8-tuple result to ``<cache_dir>/<cache_key>.npz``.

    The table goes to a temporary file unique to this writer in the same directory and is moved onto the final name with
    os.replace, which is atomic on one file system: a reader sees either no file or a whole one, even with several processes (HMC
    chains, MPI ranks) writing at once. (No fsync: a file damaged by a crash fails the consistency check and counts as missing.)
    A file lock, where the file system supports one, serialises concurrent writers. overwrite=False keeps an existing file;
    overwrite='if_invalid' keeps it when it is a whole, consistent table (written meanwhile by another process) and replaces it
    otherwise; overwrite=True always replaces it. Files get mode 0644. Returns True when it wrote, False when it kept a file.
    Raises OSError when the directory cannot be written (the caller decides).

    If ``ells_compute`` is provided, it is stored in the npz so that the
    superset lookup (``_bessel_disk_load_superset``) can use this file
    for queries at smaller ``x_max_cache``. Files saved
    without ``ells_compute`` serve exact-match lookup only.
    """
    cache_dir = _bessel_disk_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_dir / f'{cache_key}.npz'
    lock_path = cache_dir / f'{cache_key}.lock'
    x0, inv_dx, n_x, jl, jl1, djl, djl1, dx = result
    save_kwargs = dict(
        x0=x0, inv_dx=inv_dx, n_x=n_x,
        jl_tab=jl, jl1_tab=jl1, djl_tab=djl, djl1_tab=djl1,
        dx=dx,
    )
    if ells_compute is not None:
        save_kwargs['ells_compute'] = np.asarray(ells_compute, dtype=np.int64)
    with open(lock_path, 'w') as fl:
        try:
            fcntl.flock(fl.fileno(), fcntl.LOCK_EX)
        except OSError:
            pass                      # no lock on this file system: the unique temp file and os.replace still keep it whole
        if final.exists() and (not overwrite or (overwrite == 'if_invalid' and _bessel_file_valid(final, jl.shape[0]))):
            return False              # kept: a file already there (overwrite='if_invalid': a valid one, e.g. written by another process)
        fd, tmp = tempfile.mkstemp(prefix=f'.{cache_key}.', suffix='.tmp', dir=str(cache_dir))
        try:
            # An open file handle, so np.savez does not append `.npz` to the temporary name.
            with os.fdopen(fd, 'wb') as fh:
                np.savez(fh, **save_kwargs)
            os.chmod(tmp, 0o644)       # mkstemp creates 0600; a cache directory may be shared
            os.replace(tmp, final)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass
    return True


def _bessel_disk_load_superset(ells_compute, x_max_cache, dx):
    """Scan the disk cache for a superset file matching ``(ells, dx)``.

    Returns the smallest cached file whose stored ``x_max_cache_file >=
    x_max_cache`` (live), or ``None`` if no such file exists. Only files
    that carry an ``ells_compute`` array are considered (saved by the
    public ``precompute_bessel_tables`` helper).

    The returned 8-tuple corresponds to the **superset** table; downstream
    interpolators read ``n_x`` and ``x0`` from the tuple and naturally
    use the oversized grid without further changes.
    """
    cache_dir = _bessel_disk_cache_dir()
    if not cache_dir.exists():
        return None

    target_ells = tuple(int(e) for e in ells_compute)
    target_dx = float(dx)
    best_path = None
    best_x_max = None

    for path in cache_dir.glob('*.npz'):
        try:
            with np.load(path, mmap_mode='r') as f:
                if 'ells_compute' not in f.files:
                    continue
                file_ells = tuple(int(e) for e in f['ells_compute'])
                if file_ells != target_ells:
                    continue
                file_dx = float(f['dx'])
                if abs(file_dx - target_dx) > 1e-12:
                    continue
                file_n_x = int(f['n_x'])
                # Reconstruct x_max_cache stored at save time. The table holds
                # n_x = ceil(x_max_cache / dx) + 2 points, so the largest x
                # value represented is (n_x - 1) * dx.
                file_x_max_cache = (file_n_x - 2) * file_dx
                if file_x_max_cache < x_max_cache:
                    continue
                if best_x_max is None or file_x_max_cache < best_x_max:
                    best_path = path
                    best_x_max = file_x_max_cache
        except Exception:  # noqa: BLE001  (a partial or corrupt file is skipped)
            continue

    if best_path is None:
        return None
    try:
        with np.load(best_path, mmap_mode='r') as f:
            packed = (
                float(f['x0']),
                float(f['inv_dx']),
                int(f['n_x']),
                f['jl_tab'],
                f['jl1_tab'],
                f['djl_tab'],
                f['djl1_tab'],
                float(f['dx']),
            )
    except Exception:  # noqa: BLE001  (a file replaced or truncated since the scan)
        return None
    return packed if _bessel_tables_consistent(packed, len(target_ells)) else None


def _tabulate_jl(ells_compute, x_max, dx, dtype=None):
    """Tabulate the spherical Bessel functions of order ell and ell+1 on an evenly spaced x grid, for the line-of-sight integral.

    The values come from scipy.special.jv, which stays accurate at high ell. A finished table is
    remembered in a per-process dictionary and, when it was seeded earlier, also read from
    ``~/.cache/gravitax/bessel/<hash>.npz`` so other processes can reuse it. This routine only
    reads the disk cache and never writes to it; ``precompute_bessel_tables(..., save=True)``
    is what creates the files.

    Parameters
    ----------
    ells_compute : array
        Multipole values to compute Bessel functions for.
    x_max : float
        Maximum x value for the table.
    dx : float
        Grid spacing.
    dtype : numpy dtype, optional
        Storage dtype for the 4 returned table arrays. Default ``np.float64``.
        Pass ``np.float32`` for a single-precision table. Disk cache always stores fp64 (high precision);
        the dtype cast happens after load. Caching: separate in-memory cache
        entries per dtype to avoid mixing fp32/fp64 results in the same process.

    Returns
    -------
    x0 : float
        Starting x value of the table.
    inv_dx : float
        Inverse of the grid spacing (1/dx).
    n_x : int
        Number of grid points.
    jl_tab : array (nell, n_x)
        j_l(x) values on the uniform grid.
    jl1_tab : array (nell, n_x)
        j_{l+1}(x) values on the uniform grid.
    """
    if dtype is None:
        dtype = np.float64
    dtype = np.dtype(dtype)
    x_top = _bucketed_x_max(x_max, dx)
    # The in-process key carries the dtype so that single and double precision tables never mix.
    mem_key = (tuple(ells_compute.astype(int)), round(x_top, 2), dx, str(dtype))
    _t_entry = time.perf_counter()

    def _record(source):
        """Record in `LAST_BESSEL_BUILD` where the table came from, its sizes and the measured time."""
        LAST_BESSEL_BUILD.clear()
        LAST_BESSEL_BUILD.update(bessel_table_cost(ells_compute, x_max, dx, dtype=dtype))
        LAST_BESSEL_BUILD.update({'source': source,
                                  'measured_build_s': time.perf_counter() - _t_entry})

    if mem_key in _jl_memo:
        _record('memory')
        return _jl_memo[mem_key]

    # Convert the four tables of an 8-tuple to the requested dtype. Fields 0-2 (x0, inv_dx, n_x)
    # and the last one (dx) are scalars and pass through untouched; positions 3 to 6 are arrays.
    def _cast_tables_to_dtype(packed):
        if dtype == np.float64:
            return packed  # nothing to convert
        x0, inv_dx, n_x, jl, jl1, djl, djl1, dx_out = packed
        return (x0, inv_dx, n_x,
                jl.astype(dtype, copy=False),
                jl1.astype(dtype, copy=False),
                djl.astype(dtype, copy=False),
                djl1.astype(dtype, copy=False),
                dx_out)

    # Disk lookup first. Files always hold double precision, so a narrower dtype is applied after
    # loading. Nothing is written from here; only precompute_bessel_tables creates files.
    _disk_key = _bessel_cache_key(ells_compute, x_top, dx)
    _loaded = _bessel_disk_load(_disk_key, n_rows=len(ells_compute), n_x=2 + int(np.ceil(x_top / dx)))
    if _loaded is not None:
        _loaded = _cast_tables_to_dtype(_loaded)
        _jl_memo[mem_key] = _loaded
        _record('disk')
        _vprint(f"Bessel tables loaded from disk: {_disk_key} "
              f"in {LAST_BESSEL_BUILD['measured_build_s']:.1f} s"
              + (f" (cast to {dtype})" if dtype != np.float64 else ""))
        return _loaded

    # Look for a stored table over the same multipoles and spacing that reaches
    # further in x. One file seeded at the widest bucket then serves every narrower request.
    _loaded = _bessel_disk_load_superset(ells_compute, x_top, dx)
    if _loaded is not None:
        _loaded = _cast_tables_to_dtype(_loaded)
        _jl_memo[mem_key] = _loaded
        _record('disk_superset')
        _vprint(f"Bessel tables loaded from disk (superset, n_x={_loaded[2]}) "
              f"in {LAST_BESSEL_BUILD['measured_build_s']:.1f} s"
              + (f" (cast to {dtype})" if dtype != np.float64 else ""))
        return _loaded

    # Nothing cached: check the host RAM (`_bessel_ram_preflight`).
    _cost = bessel_table_cost(ells_compute, x_max, dx, dtype=np.float64)
    _bessel_ram_preflight(_cost)

    n_samples = 2 + int(np.ceil(x_top / dx))
    x_last = dx * (n_samples - 1)
    x_grid = np.linspace(0.0, x_last, n_samples)
    off_origin = x_grid > _ORIGIN_CUTOFF
    sph_pref = np.zeros(n_samples)
    sph_pref[off_origin] = np.sqrt(np.pi / (2.0 * x_grid[off_origin]))

    n_rows = len(ells_compute)
    l_unique = np.unique(np.concatenate([ells_compute, ells_compute + 1]))
    jv_rows = {}
    _workers = _cost['build_workers']
    t_start = time.perf_counter()
    _vprint(f"Building Bessel tables... ({n_rows} ells x {n_samples} x-samples, "
          f"{len(l_unique)} jv rows, {_workers} thread(s))")

    def _jl_row(ell):
        """Row of j_ell(x) over the whole grid for one multipole; samples before the start index stay zero."""
        nu = ell + 0.5
        start = _first_row_index(ell, dx)
        row = np.zeros(n_samples)
        row[start:] = sph_pref[start:] * special.jv(nu, x_grid[start:])
        if start == 0:
            row[0] = 1.0 if ell == 0 else 0.0
        return int(ell), row

    for _k, _v in _map_rows(_jl_row, list(l_unique), _workers):
        jv_rows[_k] = _v

    # Derivative rows use j_ell'(x) = ell/x * j_ell(x) - j_{ell+1}(x).
    # If ell+1 is not in the table, its row is evaluated separately.
    # Rows are independent and share nothing writable, so the pass is threaded the same way.
    dj_rows = {}

    def _dj_row(ell):
        cur = jv_rows[int(ell)]
        if int(ell + 1) in jv_rows:
            nxt = jv_rows[int(ell + 1)]
        else:
            nu = ell + 1.5
            start = _first_row_index(ell + 1, dx)
            nxt = np.zeros(n_samples)
            nxt[start:] = sph_pref[start:] * special.jv(nu, x_grid[start:])
            if start == 0:
                nxt[0] = 0.0
        d_row = np.zeros(n_samples)
        d_row[off_origin] = ell / x_grid[off_origin] * cur[off_origin] - nxt[off_origin]
        return int(ell), d_row

    for _k, _v in _map_rows(_dj_row, list(l_unique), _workers):
        dj_rows[_k] = _v

    tab_j, tab_j1, tab_dj, tab_dj1 = (np.empty((n_rows, n_samples)) for _ in range(4))

    for row_no, ell in enumerate(ells_compute):
        tab_j[row_no, :] = jv_rows[int(ell)]
        tab_j1[row_no, :] = jv_rows[int(ell + 1)]
        tab_dj[row_no, :] = dj_rows[int(ell)]
        tab_dj1[row_no, :] = dj_rows[int(ell + 1)]

    t_end = time.perf_counter()
    _elapsed = t_end - t_start
    LAST_BESSEL_BUILD.clear()
    LAST_BESSEL_BUILD.update(_cost)
    LAST_BESSEL_BUILD.update({'measured_build_s': _elapsed, 'source': 'built'})
    _vprint(f"Bessel tables built in {_elapsed:.1f} s "
          f"({_cost['jv_evaluations']/1e6:.0f} M jv evaluations, {_workers} thread(s), "
          f"{_cost['jv_evaluations']/max(_elapsed, 1e-9)/1e6:.3f} M eval/s aggregate)")

    # The build is always double precision; a narrower dtype is applied once, here at the end.
    packed = (x_grid[0], 1.0 / dx, n_samples, tab_j, tab_j1, tab_dj, tab_dj1, dx)
    packed = _cast_tables_to_dtype(packed)
    _jl_memo[mem_key] = packed
    return packed


#: Set to '0' / 'false' to stop the GPU routes from writing the tables they build to the disk cache (tabulate_jl_cached).
BESSEL_CACHE_WRITE_ENV = 'BOLTZMANN_BESSEL_CACHE_WRITE'
#: Tables larger than this (bytes) are kept in memory only unless BOLTZMANN_BESSEL_CACHE_WRITE=1 is set: the 'accurate_cmb' table is
#: about 41 GB, too much to write into a home directory unasked; the derivative (4.6 GB) and forward (2.3 GB) tables stay below it.
BESSEL_CACHE_WRITE_CAP = 8e9
LAST_BESSEL_SAVE = {}
_SAVE_NOTICE = []
_CAP_NOTICE = []


def tabulate_jl_cached(ells_compute, x_max, dx, dtype=None):
    """_tabulate_jl, and after a build (no valid file on disk) the double-precision table is written to the disk cache, so that the
    next process loads it instead of rebuilding (the GPU routes: several tens of seconds of scipy per process otherwise).

    The write is atomic (_bessel_disk_save). A file that failed to load (partial or corrupt) is replaced. A directory that cannot be
    written (read-only home, cluster nodes) leaves the table in memory, prints one notice per process and does not raise.
    BOLTZMANN_BESSEL_CACHE_WRITE=0 turns the write off; BOLTZMANN_BESSEL_CACHE_DIR moves the cache. A table larger than
    BESSEL_CACHE_WRITE_CAP (8 GB) is kept in memory only, with one notice, unless BOLTZMANN_BESSEL_CACHE_WRITE=1 is set.
    A directory without room for the tables (checked before writing) is treated the same way. LAST_BESSEL_SAVE records what
    happened: written / exists (a valid file appeared meanwhile) / no space / unwritable / disabled / skipped (not a build, or not
    double precision). Sizes: about 4.6 GB for the derivative route's table, 2.3 GB for the forward route's.
    """
    out = _tabulate_jl(ells_compute, x_max, dx, dtype=dtype)
    LAST_BESSEL_SAVE.clear()
    if LAST_BESSEL_BUILD.get('source') != 'built' or not (dtype is None or np.dtype(dtype) == np.float64):
        LAST_BESSEL_SAVE['status'] = 'skipped'
        return out
    write = os.environ.get(BESSEL_CACHE_WRITE_ENV, '').strip().lower()
    if write in ('0', 'false', 'no'):
        LAST_BESSEL_SAVE['status'] = 'disabled'
        return out
    key = _bessel_cache_key(ells_compute, _bucketed_x_max(x_max, dx), dx)
    path = _bessel_disk_cache_dir() / f'{key}.npz'
    need = sum(int(np.asarray(a).nbytes) for a in out[3:7])
    if need > BESSEL_CACHE_WRITE_CAP and write not in ('1', 'true', 'yes'):
        LAST_BESSEL_SAVE.update(status='over cap', path=str(path), bytes_needed=need, cap=BESSEL_CACHE_WRITE_CAP)
        if not _CAP_NOTICE:
            _CAP_NOTICE.append(1)
            print(f"  [gravitax] the spherical Bessel tables of this setting ({need / 1e9:.1f} GB) are kept in memory and not saved, "
                  f"since they are larger than {BESSEL_CACHE_WRITE_CAP / 1e9:.0f} GB; set BOLTZMANN_BESSEL_CACHE_WRITE=1 to save them "
                  f"(BOLTZMANN_BESSEL_CACHE_DIR chooses where), so that later processes load them instead of building them again.")
        return out
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(path.parent).free
        if free < 1.05 * need:
            LAST_BESSEL_SAVE.update(status='no space', path=str(path), bytes_needed=need, bytes_free=free)
            if not _SAVE_NOTICE:
                _SAVE_NOTICE.append(1)
                print(f"  [bessel] not enough space in {path.parent} for the tables ({need / 2**30:.1f} GiB); they are kept in memory and "
                      f"built again by the next process. Set BOLTZMANN_BESSEL_CACHE_DIR to a directory with room for them.")
            return out
        wrote = _bessel_disk_save(key, out, ells_compute=np.asarray(ells_compute), overwrite='if_invalid')
        LAST_BESSEL_SAVE.update(status='written' if wrote else 'exists', path=str(path), bytes=path.stat().st_size)
        if wrote:
            print(f"  [gravitax] saved the spherical Bessel tables ({path.stat().st_size / 1e9:.1f} GB) to {path.parent}, so later "
                  f"processes load them; set BOLTZMANN_BESSEL_CACHE_DIR to keep them elsewhere, or BOLTZMANN_BESSEL_CACHE_WRITE=0 "
                  f"to not save them.")
    except OSError as e:
        LAST_BESSEL_SAVE.update(status='unwritable', path=str(path), error=f"{type(e).__name__}: {e}")
        if not _SAVE_NOTICE:
            _SAVE_NOTICE.append(1)
            print(f"  [bessel] the tables could not be saved to {path.parent} ({type(e).__name__}); they are kept in memory and "
                  f"built again by the next process. Set BOLTZMANN_BESSEL_CACHE_DIR to a writable directory to keep them.")
    return out


def precompute_bessel_tables(ells_compute, x_max, dx, *, save=True, dtype=None):
    """Build spherical-Bessel tables and (optionally) save to the disk cache.

    Call once before a long-running job; later processes load the cached table from
    ``~/.cache/gravitax/bessel/<hash>.npz``.

    Parameters
    ----------
    ells_compute : ndarray of int
        Multipole grid (same construction compute_cls uses internally for
        the matching ``ell_max``).
    x_max : float
        Maximum x = k_fine[-1] * chi_max. Size to bound the prior range;
        the cache key buckets to ``JL_XMAX_ROUNDING`` (250)-wide steps
        internally so two priors within the same bucket share a cache file.
    dx : float
        Grid spacing. Use 0.01 for parity with the compute_cls default.
    save : bool, default True
        If True, atomically write the build to the disk cache under a
        file lock. Set to False for in-memory-only builds. Note
        that the disk cache always stores fp64 regardless of the ``dtype``
        kwarg; only the returned in-memory arrays are cast.
    dtype : numpy dtype, optional
        Storage dtype for the returned table arrays. Default ``np.float64``.
        Pass ``np.float32`` for a single-precision table.

    Returns
    -------
    tuple
        ``(x0, inv_dx, n_x, jl_tab, jl1_tab, djl_tab, djl1_tab, dx)`` —
        the same 8-tuple shape compute_cls's internal builder returns.
        Pass as ``compute_cls(bessel_tables=...)`` for the in-memory
        option (bypasses both caches).
    """
    # Always build fp64 first — that's what we save to disk (high precision).
    result_fp64 = _tabulate_jl(ells_compute, x_max, dx)
    if save:
        file_key = _bessel_cache_key(ells_compute, _bucketed_x_max(x_max, dx), dx)
        _bessel_disk_save(file_key, result_fp64, ells_compute=ells_compute)
        _vprint(f"Bessel tables saved to disk: {file_key}")
    # Cast for return (in-memory view) if a non-default dtype was requested.
    if dtype is None or np.dtype(dtype) == np.float64:
        return result_fp64
    dt = np.dtype(dtype)
    x0, inv_dx, n_x, jl, jl1, djl, djl1, dx_out = result_fp64
    return (x0, inv_dx, n_x,
            jl.astype(dt, copy=False),
            jl1.astype(dt, copy=False),
            djl.astype(dt, copy=False),
            djl1.astype(dt, copy=False),
            dx_out)


def _uniform_lookup(pts, origin, inv_step, n_pts, table):
    """Piecewise-linear lookup in a table sampled on an evenly spaced grid.

    Accepts numpy as well as jax arrays, so the line-of-sight code can call it vectorised.

    Parameters
    ----------
    pts : array
        Locations to evaluate at.
    origin : float
        First grid abscissa.
    inv_step : float
        Reciprocal of the grid spacing.
    n_pts : int
        Number of samples in the table.
    table : array
        Table entries on the grid.

    Returns
    -------
    array
        Interpolated values at pts.
    """
    # Fractional position in units of the spacing, held inside the table; the left-hand
    # sample is the integer part, held one short of the end so that its neighbour exists.
    pos = jnp.clip((pts - origin) * inv_step, 0.0, n_pts - 1.0)
    left = jnp.minimum(jnp.floor(pos).astype(jnp.int64), n_pts - 2)
    w_right = pos - left
    return (1.0 - w_right) * table[left] + w_right * table[left + 1]


def _interp_uniform_table_hermite(x, x0, inv_dx, n_x, vals, dvals, dx):
    """Cubic Hermite lookup in an evenly spaced table that also stores derivatives.

    Using the stored slopes makes it more accurate than the linear lookup above.

    Parameters
    ----------
    x : array
        Locations to evaluate at.
    x0 : float
        First grid abscissa.
    inv_dx : float
        Reciprocal of the grid spacing.
    n_x : int
        Number of samples in the table.
    vals : array
        Table entries on the grid.
    dvals : array
        Derivative of the table entries on the grid.
    dx : float
        Grid spacing.

    Returns
    -------
    array
        Interpolated values at x.
    """
    rel = x - x0
    pos = rel * inv_dx
    cell = jnp.clip(jnp.floor(pos).astype(jnp.int64), 0, n_x - 2)
    t = jnp.clip(pos - cell, 0.0, 1.0)
    # the four cubic Hermite basis polynomials on the unit interval
    base00 = (1.0 + 2.0 * t) * (1.0 - t) ** 2
    base10 = t * (1.0 - t) ** 2
    base01 = t ** 2 * (3.0 - 2.0 * t)
    base11 = t ** 2 * (t - 1.0)
    out = base00 * vals[cell]
    out = out + base10 * dx * dvals[cell]
    out = out + base01 * vals[cell + 1]
    return out + base11 * dx * dvals[cell + 1]
