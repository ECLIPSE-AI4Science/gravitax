"""Tests for the Bessel-table on-disk cache (~/.cache/gravitax/bessel/)."""
import os
from pathlib import Path

import numpy as np
import pytest


def _drop_memory_tables():
    """Empty the in-process table cache so the next build reads the disk cache or builds the table."""
    from gravitax.los_integration import _jl_memo
    _jl_memo.clear()


def test_disk_cache_autoread(tmp_path, monkeypatch):
    """A pre-seeded .npz is auto-loaded by _tabulate_jl."""
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax.los_integration import (
        _tabulate_jl,
        _jl_memo,
        _bessel_cache_key,
        _bessel_disk_save,
        JL_XMAX_ROUNDING,
    )

    ells = np.array([2, 100, 500], dtype=int)
    dx = 0.01
    x_max = 100.0

    _drop_memory_tables()
    t1 = _tabulate_jl(ells, x_max, dx)

    n_bucket = np.ceil(x_max / JL_XMAX_ROUNDING)
    x_top = n_bucket * JL_XMAX_ROUNDING
    x_top = max(x_top, x_max + dx)
    key = _bessel_cache_key(ells, x_top, dx)
    _bessel_disk_save(key, t1)

    assert (tmp_path / f'{key}.npz').exists(), 'disk save did not produce the expected file'

    _drop_memory_tables()
    t2 = _tabulate_jl(ells, x_max, dx)

    assert t1[0] == t2[0]
    assert t1[1] == t2[1]
    assert t1[2] == t2[2]
    for a, b, name in zip(t1[3:7], t2[3:7], ['jl', 'jl1', 'djl', 'djl1']):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b),
                                      err_msg=f'{name} mismatch')
    assert t1[7] == t2[7]


def test_disk_cache_miss_falls_through_to_scipy_build(tmp_path, monkeypatch):
    """An empty cache dir is handled; the table is built with scipy."""
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax.los_integration import _tabulate_jl, _jl_memo
    _drop_memory_tables()

    ells = np.array([2, 10], dtype=int)
    t = _tabulate_jl(ells, x_max=50.0, dx=0.01)

    assert len(t) == 8
    assert t[3].shape[0] == len(ells)
    # No disk file should have been written (we never auto-write)
    assert not list(tmp_path.glob('*.npz')), \
        f'disk file unexpectedly written: {list(tmp_path.glob("*.npz"))}'


def test_precompute_bessel_tables_writes_disk(tmp_path, monkeypatch):
    """precompute_bessel_tables(save=True) writes the cache file."""
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax import precompute_bessel_tables  # public re-export
    from gravitax.los_integration import _jl_memo

    _drop_memory_tables()
    ells = np.array([2, 50, 100], dtype=int)
    t = precompute_bessel_tables(ells, x_max=80.0, dx=0.01, save=True)

    assert len(t) == 8
    files = list(tmp_path.glob('*.npz'))
    assert len(files) == 1, f'expected exactly one cache file, got {files}'


def test_precompute_bessel_tables_save_false_skips_disk(tmp_path, monkeypatch):
    """precompute_bessel_tables(save=False) returns the tuple but writes nothing."""
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax import precompute_bessel_tables
    from gravitax.los_integration import _jl_memo

    _drop_memory_tables()
    ells = np.array([2, 10], dtype=int)
    t = precompute_bessel_tables(ells, x_max=50.0, dx=0.01, save=False)

    assert len(t) == 8
    assert not list(tmp_path.glob('*.npz'))


def test_concurrent_write_safety(tmp_path, monkeypatch):
    """Two threads calling precompute_bessel_tables don't corrupt the disk file."""
    import threading

    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax import precompute_bessel_tables
    from gravitax.los_integration import _jl_memo

    ells = np.array([2, 10], dtype=int)
    results, errors = [], []

    def worker():
        try:
            _drop_memory_tables()
            results.append(precompute_bessel_tables(ells, x_max=50.0, dx=0.01, save=True))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    files = sorted(tmp_path.glob('*.npz'))
    assert len(files) == 1, f'expected one cache file, got {files}'
    for a, b in zip(results[0][3:7], results[1][3:7]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_disk_cache_loads_superset(tmp_path, monkeypatch):
    """A seed at a larger x_max bucket satisfies a query at a smaller bucket
    when same (ells, dx) and the file carries the ells_compute metadata.
    """
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax import precompute_bessel_tables
    from gravitax.los_integration import _tabulate_jl, _jl_memo

    ells = np.array([2, 50, 100], dtype=int)

    # Seed at x_max=300 → buckets to 500 (since ceil(300/250)*250 = 500).
    _drop_memory_tables()
    precompute_bessel_tables(ells, x_max=300.0, dx=0.01, save=True)
    files_before = sorted(tmp_path.glob('*.npz'))
    assert len(files_before) == 1, f'expected one seed file, got {files_before}'

    # Live query at x_max=200 → buckets to 250 (smaller than 500). The lookup
    # should find the 500-bucket file and return it without rebuilding.
    _drop_memory_tables()
    t = _tabulate_jl(ells, x_max=200.0, dx=0.01)

    # No NEW disk file written (we never auto-write).
    files_after = sorted(tmp_path.glob('*.npz'))
    assert files_after == files_before, (
        f'the lookup should not write; got {files_after}'
    )
    # The returned table is the SUPERSET (x_max_cache=500 ≈ 50000 grid points
    # at dx=0.01), bigger than the 200/0.01 ≈ 20000 a fresh build would have.
    assert t[2] > 30_000, (
        f'expected superset table (n_x > 30000), got n_x={t[2]}'
    )


def test_disk_cache_skips_undersized(tmp_path, monkeypatch):
    """A seed at a smaller x_max bucket must NOT be returned for a query at
    a larger bucket — the smaller table can't satisfy the larger range.
    """
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax import precompute_bessel_tables
    from gravitax.los_integration import _tabulate_jl, _jl_memo

    ells = np.array([2, 50, 100], dtype=int)

    # Seed at x_max=200 → buckets to 250.
    _drop_memory_tables()
    precompute_bessel_tables(ells, x_max=200.0, dx=0.01, save=True)

    # Live query at x_max=300 → buckets to 500. The 250-bucket file is
    # not a superset; the lookup should reject it and the call should
    # build with scipy.
    _drop_memory_tables()
    t = _tabulate_jl(ells, x_max=300.0, dx=0.01)
    # Returned n_x corresponds to 500-bucket (50000 grid points), not the
    # smaller 250-bucket seed (25000).
    assert 49_000 < t[2] < 51_000, (
        f'expected ~50000 grid points (500-bucket fresh build), got n_x={t[2]}'
    )


@pytest.mark.slow
def test_compute_cls_disk_cache_parity(tmp_path, monkeypatch):
    """compute_cls produces identical Dl_* whether the Bessel tables
    are built in-memory or auto-loaded from the disk cache.
    """
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))

    from gravitax.assembly import compute_cls
    from gravitax.background import compute_background
    from gravitax.thermodynamics import compute_thermodynamics
    from gravitax.los_integration import precompute_bessel_tables, _jl_memo

    params = {'h': 0.6736, 'omega_c_h2': 0.1200, 'omega_b_h2': 0.02237, 'tau_reion': 0.0544, 'n_s': 0.9649,
              'A_s': 2.1e-9, 'N_eff': 3.044, 'T_cmb': 2.7255, 'Y_He': 0.245, 'ell_max': 800, 'k_pivot': 0.05}
    bkg = compute_background(params)
    thermo_hist = compute_thermodynamics(bkg, params)
    grid = dict(N_k_ode=100, N_k_fine=500, N_tau=400)

    # Run 1: empty disk cache, builds via _tabulate_jl
    _drop_memory_tables()
    res_mem = compute_cls(
        bkg, thermo_hist, params, **grid,
        bucketing=False, lens_method='limber_hybrid',
        parallel_mode='sequential',
        bessel_xmax=4000.0, bessel_dx=0.01,
    )

    # Seed the disk via the public writer
    _drop_memory_tables()
    ells_compute = np.unique(np.concatenate([
        np.arange(2, 100, 1),
        np.arange(100, 500, 2),
        np.arange(500, 801, 4),
        [800],
    ]))
    ells_compute = ells_compute[ells_compute <= 800]
    precompute_bessel_tables(ells_compute, x_max=4000.0, dx=0.01, save=True)
    assert sorted(tmp_path.glob('*.npz')), 'no disk file written'

    # Run 2: clear in-memory dict so the next compute_cls auto-reads from disk
    _drop_memory_tables()
    res_disk = compute_cls(
        bkg, thermo_hist, params, **grid,
        bucketing=False, lens_method='limber_hybrid',
        parallel_mode='sequential',
        bessel_xmax=4000.0, bessel_dx=0.01,
    )

    for key in ('Dl_TT', 'Dl_EE', 'Dl_TE', 'Dl_pp'):
        a = np.asarray(res_mem[key])
        b = np.asarray(res_disk[key])
        rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-30)
        assert rel.max() < 1e-10, (
            f'{key}: in-memory vs disk-loaded max rel err = {rel.max():.2e}'
        )


# ══════════════════════════════════════════════════ Bessel table build: sizes, threading, disk save.
#
# The tests below pin the size function, the
# equality of the threaded and serial builds, and the reuse of a saved table.

def test_the_bessel_size_function_returns_the_reference_sizes():
    """`bessel_table_cost` returns the sizes of the Bessel build for the reference multipole set."""
    from gravitax.los_integration import bessel_table_cost
    import numpy as np

    from gravitax.grids import build_ells_compute
    ells = np.asarray(build_ells_compute(2500, 'ours'))
    cost = bessel_table_cost(ells, 7238.9481, 0.01)
    assert cost['n_ells'] == 799, cost['n_ells']
    assert 18.0 < cost['table_gb'] < 19.0, (
        f"the reference table is {cost['table_gb']:.2f} GB, outside the expected range")
    assert 1.1e9 < cost['jv_evaluations'] < 1.3e9, (
        f"the build is {cost['jv_evaluations'] / 1e6:.0f} M jv evaluations, outside the expected range")
    assert 30.0 < cost['peak_build_ram_gb'] < 42.0, (
        f"the peak build size {cost['peak_build_ram_gb']:.1f} GB is outside the expected range")


def test_the_threaded_bessel_build_is_byte_identical_to_the_serial_one():
    """BOLTZMANN_BESSEL_BUILD_WORKERS sets the thread count of the Bessel build.
    The thread count must not change any value.
    """
    import numpy as np
    from gravitax.los_integration import _tabulate_jl, _jl_memo

    ells = np.array([2, 37, 400, 1200], dtype=int)
    dx, x_max = 0.01, 60.0

    def build(workers, monkey_env):
        import os
        old = os.environ.get('BOLTZMANN_BESSEL_BUILD_WORKERS')
        os.environ['BOLTZMANN_BESSEL_BUILD_WORKERS'] = str(workers)
        _drop_memory_tables()
        try:
            return _tabulate_jl(ells, x_max, dx)
        finally:
            if old is None:
                os.environ.pop('BOLTZMANN_BESSEL_BUILD_WORKERS', None)
            else:
                os.environ['BOLTZMANN_BESSEL_BUILD_WORKERS'] = old

    serial = build(1, None)
    threaded = build(8, None)
    _drop_memory_tables()
    assert len(serial) == len(threaded)
    for i, (a, b) in enumerate(zip(serial, threaded)):
        assert np.array_equal(np.asarray(a), np.asarray(b)), (
            f'table {i} differs between a 1-thread and an 8-thread build; the output must not depend '
            f'on the thread count')


def test_saving_the_table_means_the_next_process_reads_it_instead_of_rebuilding(tmp_path,
                                                                                monkeypatch):
    """A saved table is read by the next process instead of rebuilding the table. The build
    record must also say which happened: `source='built'` or `source='disk'`.
    """
    import numpy as np
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    from gravitax.los_integration import (_tabulate_jl, _jl_memo, _bessel_cache_key,
                                           _bessel_disk_save, LAST_BESSEL_BUILD,
                                           JL_XMAX_ROUNDING)

    ells = np.array([2, 90, 700], dtype=int)
    dx, x_max = 0.01, 40.0
    _drop_memory_tables()
    first = _tabulate_jl(ells, x_max, dx)
    assert LAST_BESSEL_BUILD.get('source') == 'built', LAST_BESSEL_BUILD.get('source')

    xb = max(np.ceil(x_max / JL_XMAX_ROUNDING) * JL_XMAX_ROUNDING, x_max + dx)
    _bessel_disk_save(_bessel_cache_key(ells, xb, dx), first)

    _jl_memo.clear()                      # a fresh process: nothing in memory
    second = _tabulate_jl(ells, x_max, dx)
    assert LAST_BESSEL_BUILD.get('source') in ('disk', 'disk_superset'), (
        f"after a save and an in-memory clear the table was {LAST_BESSEL_BUILD.get('source')!r}, "
        f"not read from disk")
    for i, (a, b) in enumerate(zip(first, second)):
        assert np.array_equal(np.asarray(a), np.asarray(b)), (
            f'table {i} read back from disk differs from the one that was written')


# ---- tabulate_jl_cached: the GPU routes write the tables they build; atomic, corrupt = missing, unwritable = no crash ----
def _fields_equal(a, b):
    return (a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and a[7] == b[7]
            and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a[3:7], b[3:7])))


def test_tabulate_jl_cached_writes_and_reads_back_bitwise(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    from gravitax import los_integration as LI
    _drop_memory_tables()
    ells = np.array([2, 10, 40], dtype=int)
    t1 = LI.tabulate_jl_cached(ells, 60.0, 0.01)
    assert LI.LAST_BESSEL_BUILD['source'] == 'built' and LI.LAST_BESSEL_SAVE['status'] == 'written'
    assert 'saved the spherical Bessel tables' in capsys.readouterr().out and 'BOLTZMANN_BESSEL_CACHE_WRITE=0' in LI.__doc__ + str(
        LI.tabulate_jl_cached.__doc__)
    files = list(tmp_path.glob('*.npz'))
    assert len(files) == 1 and not list(tmp_path.glob('*.tmp')) and not list(tmp_path.glob('.*.tmp'))
    _drop_memory_tables()
    t2 = LI.tabulate_jl_cached(ells, 60.0, 0.01)
    assert LI.LAST_BESSEL_BUILD['source'] == 'disk' and LI.LAST_BESSEL_SAVE['status'] == 'skipped'
    assert _fields_equal(t1, t2)


@pytest.mark.parametrize("damage", ["garbage", "truncated"])
def test_partial_or_corrupt_file_counts_as_missing_and_is_replaced(tmp_path, monkeypatch, damage):
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    from gravitax import los_integration as LI
    _drop_memory_tables()
    ells = np.array([2, 10, 40], dtype=int)
    ref = LI.tabulate_jl_cached(ells, 60.0, 0.01)
    (path,) = tmp_path.glob('*.npz')
    raw = path.read_bytes()
    path.write_bytes(b'not a zip file' if damage == 'garbage' else raw[: len(raw) // 2])
    _drop_memory_tables()
    t = LI.tabulate_jl_cached(ells, 60.0, 0.01)
    assert LI.LAST_BESSEL_BUILD['source'] == 'built' and LI.LAST_BESSEL_SAVE['status'] == 'written'
    assert _fields_equal(t, ref)
    _drop_memory_tables()
    assert _fields_equal(LI.tabulate_jl_cached(ells, 60.0, 0.01), ref) and LI.LAST_BESSEL_BUILD['source'] == 'disk'


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root ignores directory permissions')
def test_unwritable_directory_falls_back_without_a_crash(tmp_path, monkeypatch, capsys):
    ro = tmp_path / 'ro'
    ro.mkdir()
    ro.chmod(0o555)
    try:
        monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(ro))
        from gravitax import los_integration as LI
        LI._SAVE_NOTICE.clear()
        _drop_memory_tables()
        ells = np.array([2, 10], dtype=int)
        t = LI.tabulate_jl_cached(ells, 50.0, 0.01)
        assert len(t) == 8 and LI.LAST_BESSEL_SAVE['status'] == 'unwritable'
        assert not list(ro.iterdir())
        assert 'could not be saved' in capsys.readouterr().out
        # a cache directory that cannot even be created
        monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(ro / 'sub'))
        _drop_memory_tables()
        LI.tabulate_jl_cached(ells, 50.0, 0.01)
        assert LI.LAST_BESSEL_SAVE['status'] == 'unwritable'
    finally:
        ro.chmod(0o755)


def test_write_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_WRITE', '0')
    from gravitax import los_integration as LI
    _drop_memory_tables()
    LI.tabulate_jl_cached(np.array([2, 10], dtype=int), 50.0, 0.01)
    assert LI.LAST_BESSEL_SAVE['status'] == 'disabled' and not list(tmp_path.glob('*.npz'))


_WRITER = """
import os, sys, time, numpy as np
from gravitax import los_integration as LI
t_go = float(sys.argv[1])
while time.time() < t_go:
    time.sleep(0.001)
t = LI.tabulate_jl_cached(np.array([2, 10, 40, 90], dtype=int), 120.0, 0.01)
np.savez(sys.argv[2], jl=np.asarray(t[3]), status=LI.LAST_BESSEL_SAVE.get('status'), source=LI.LAST_BESSEL_BUILD.get('source'))
"""


def test_two_processes_writing_at_once(tmp_path):
    import subprocess, sys, time
    cache = tmp_path / 'cache'
    env = dict(os.environ, BOLTZMANN_BESSEL_CACHE_DIR=str(cache), JAX_PLATFORMS='cpu',
               PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1])] + ([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH') else [])))
    go = time.time() + 6.0
    ps = [subprocess.Popen([sys.executable, '-c', _WRITER, repr(go), str(tmp_path / f'r{i}.npz')], env=env) for i in range(2)]
    assert all(p.wait(timeout=300) == 0 for p in ps)
    r = [np.load(tmp_path / f'r{i}.npz') for i in range(2)]
    assert np.array_equal(r[0]['jl'], r[1]['jl'])
    assert len(list(cache.glob('*.npz'))) == 1 and not list(cache.glob('.*.tmp'))
    assert sorted(str(x['status']) for x in r) in (['exists', 'written'], ['written', 'written'])
    (f,) = cache.glob('*.npz')
    assert (f.stat().st_mode & 0o777) == 0o644
    from gravitax import los_integration as LI
    _drop_memory_tables()
    os.environ['BOLTZMANN_BESSEL_CACHE_DIR'] = str(cache)
    try:
        t = LI._tabulate_jl(np.array([2, 10, 40, 90], dtype=int), 120.0, 0.01)
        assert LI.LAST_BESSEL_BUILD['source'] == 'disk' and np.array_equal(np.asarray(t[3]), r[0]['jl'])
    finally:
        del os.environ['BOLTZMANN_BESSEL_CACHE_DIR']


def test_kernel_statics_use_the_cached_tabulation():
    src = (Path(__file__).resolve().parents[1] / 'gravitax' / 'gpu' / 'e2e_kernel.py').read_text()
    assert 'tabulate_jl_cached(np.asarray(ells)' in src


def test_no_space_keeps_the_table_in_memory(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    from gravitax import los_integration as LI
    import collections
    monkeypatch.setattr(LI.shutil, 'disk_usage', lambda p: collections.namedtuple('U', 'total used free')(10, 10, 0))
    LI._SAVE_NOTICE.clear()
    _drop_memory_tables()
    t = LI.tabulate_jl_cached(np.array([2, 10], dtype=int), 50.0, 0.01)
    assert len(t) == 8 and LI.LAST_BESSEL_SAVE['status'] == 'no space' and not list(tmp_path.glob('*.npz'))
    assert 'not enough space' in capsys.readouterr().out


def test_a_valid_file_written_meanwhile_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    from gravitax import los_integration as LI
    _drop_memory_tables()
    ells = np.array([2, 10], dtype=int)
    t = LI._tabulate_jl(ells, 50.0, 0.01)
    key = LI._bessel_cache_key(ells, LI._bucketed_x_max(50.0, 0.01), 0.01)
    assert LI._bessel_disk_save(key, t, ells_compute=ells, overwrite='if_invalid') is True
    m = (tmp_path / f'{key}.npz').stat().st_mtime_ns
    assert LI._bessel_disk_save(key, t, ells_compute=ells, overwrite='if_invalid') is False
    assert (tmp_path / f'{key}.npz').stat().st_mtime_ns == m


def test_thread_count_follows_the_usable_cores_and_tables_are_bitwise(tmp_path, monkeypatch):
    """The build uses every core of the affinity set (no 32 cap); the table is the same bit for bit at any thread count."""
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path))
    from gravitax import los_integration as LI
    monkeypatch.delenv('BOLTZMANN_BESSEL_BUILD_WORKERS', raising=False)
    usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    assert LI._bessel_build_workers() == usable
    ells = np.arange(2, 300, 7)
    out = {}
    for w in ('1', '3', str(max(4, usable))):
        monkeypatch.setenv('BOLTZMANN_BESSEL_BUILD_WORKERS', w)
        _drop_memory_tables()
        out[w] = LI._tabulate_jl(ells, 200.0, 0.01)
    ref = out['1']
    assert all(_fields_equal(t, ref) for t in out.values())




# The size cap of the write: a table above BESSEL_CACHE_WRITE_CAP stays in memory unless BOLTZMANN_BESSEL_CACHE_WRITE=1; one below
# is written; the values never depend on the write.

def test_a_table_above_the_cap_is_kept_in_memory(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path / 'capped'))
    monkeypatch.delenv('BOLTZMANN_BESSEL_CACHE_WRITE', raising=False)
    from gravitax import los_integration as LI
    ells = np.array([2, 10, 40], dtype=int)
    _drop_memory_tables()
    ref = LI.tabulate_jl_cached(ells, 60.0, 0.01)                   # below the default cap: written
    assert LI.LAST_BESSEL_SAVE['status'] == 'written' and len(list((tmp_path / 'capped').glob('*.npz'))) == 1
    need = sum(int(np.asarray(a).nbytes) for a in ref[3:7])
    monkeypatch.setattr(LI, 'BESSEL_CACHE_WRITE_CAP', need - 1)       # the same table is now above the cap
    monkeypatch.setattr(LI, '_CAP_NOTICE', [])
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_DIR', str(tmp_path / 'over'))
    capsys.readouterr()
    _drop_memory_tables()
    t = LI.tabulate_jl_cached(ells, 60.0, 0.01)
    assert LI.LAST_BESSEL_BUILD['source'] == 'built' and LI.LAST_BESSEL_SAVE['status'] == 'over cap'
    assert not (tmp_path / 'over').exists() or not list((tmp_path / 'over').glob('*.npz'))
    out = capsys.readouterr().out
    assert 'kept in memory and not saved' in out and 'BOLTZMANN_BESSEL_CACHE_WRITE=1' in out
    assert _fields_equal(t, ref)
    _drop_memory_tables()
    LI.tabulate_jl_cached(ells, 60.0, 0.01)                         # one notice per process
    assert 'kept in memory' not in capsys.readouterr().out
    monkeypatch.setenv('BOLTZMANN_BESSEL_CACHE_WRITE', '1')         # explicit opt-in: written despite the cap
    _drop_memory_tables()
    t2 = LI.tabulate_jl_cached(ells, 60.0, 0.01)
    assert LI.LAST_BESSEL_SAVE['status'] == 'written' and len(list((tmp_path / 'over').glob('*.npz'))) == 1
    assert _fields_equal(t2, ref)
    _drop_memory_tables()
    assert _fields_equal(LI.tabulate_jl_cached(ells, 60.0, 0.01), ref) and LI.LAST_BESSEL_BUILD['source'] == 'disk'


def test_the_default_cap_keeps_the_route_tables_and_not_the_l5000_table():
    from gravitax import los_integration as LI
    assert 4.64e9 < LI.BESSEL_CACHE_WRITE_CAP < 41.2e9
