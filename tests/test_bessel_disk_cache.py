"""Tests for the Bessel-table on-disk cache (~/.cache/gravitax/bessel/)."""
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