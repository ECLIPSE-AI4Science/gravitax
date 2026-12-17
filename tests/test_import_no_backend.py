"""Importing gravitax makes no JAX array, so the JAX backend starts at the first computation, after the GPU route
(gravitax.gpu_api.apply_setting) has filled its memory variables. The route adds none of its own (XLA's defaults: BFC,
preallocated); the setting's apply, and the caller's own memory variables win over them. If JAX started before the route, the
route warns once when a variable it fills differs from the value JAX runs with, and never raises. Each case runs in a fresh process on the CPU."""
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_XLA = ("XLA_PYTHON_CLIENT_PREALLOCATE", "TF_GPU_ALLOCATOR", "XLA_PYTHON_CLIENT_MEM_FRACTION")
_ALLOC = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "TF_GPU_ALLOCATOR": "cuda_malloc_async"}


def _run(code, *args, extra=None):
    env = {k: v for k, v in os.environ.items() if k not in _XLA}
    env.update(JAX_PLATFORMS="cpu", PYTHONPATH=ROOT + os.pathsep + env.get("PYTHONPATH", ""), **(extra or {}))
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code), *map(str, args)], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_import_makes_no_jax_backend():
    out = _run("""
        import gravitax, gravitax.gpu_api as GA, gravitax.gpu_api_grad  # noqa: F401
        print("AFTER_IMPORT", GA._jax_backends_started())
        import jax.numpy as jnp
        jnp.ones(1).block_until_ready()
        print("AFTER_ARRAY", GA._jax_backends_started())
    """)
    assert "AFTER_IMPORT False" in out and "AFTER_ARRAY True" in out, out


_PROBE = """
    import os, pathlib, sys, warnings
    import gravitax.gpu_api as GA
    d = pathlib.Path(sys.argv[1]); (d / "probe.env").write_text('export XLA_PYTHON_CLIENT_MEM_FRACTION="' + sys.argv[2] + '"\\n')
    GA.SETTINGS_DIR = d
    if sys.argv[3] == "1":
        import jax.numpy as jnp
        jnp.ones(1).block_until_ready()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            GA.apply_setting("probe")
            print("APPLIED")
        except Exception as e:  # noqa: BLE001
            print("RAISED", e)
    msgs = [str(x.message) for x in w if "do not apply" in str(x.message)]
    print("WARNINGS", len(msgs), msgs)
    print("ENV", *(os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_PREALLOCATE", "TF_GPU_ALLOCATOR")))
"""


def test_before_jax_starts_the_route_fills_unset_variables(tmp_path):
    out = _run(_PROBE, tmp_path, "0.95", "0")
    assert "APPLIED" in out and "WARNINGS 0" in out and "ENV 0.95 None None" in out, out          # no allocator variable set


def test_users_own_fraction_wins_over_the_setting(tmp_path):
    out = _run(_PROBE, tmp_path, "0.95", "0", extra={"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"})
    assert "APPLIED" in out and "WARNINGS 0" in out and "ENV 0.9 None None" in out, out


def test_after_jax_started_a_differing_setting_value_warns_once(tmp_path):
    out = _run(_PROBE, tmp_path, "0.95", "1")
    assert "APPLIED" in out and "WARNINGS 1" in out and "XLA_PYTHON_CLIENT_MEM_FRACTION=0.95" in out, out


def test_after_jax_started_xla_default_values_do_not_warn(tmp_path):
    out = _run(_PROBE, tmp_path, "0.75", "1")                       # 0.75 is XLA's own default: nothing differs
    assert "APPLIED" in out and "WARNINGS 0" in out, out


def test_after_jax_started_user_values_no_error_no_warning(tmp_path):
    out = _run(_PROBE, tmp_path, "0.75", "1", extra=dict(_ALLOC, XLA_PYTHON_CLIENT_MEM_FRACTION="0.9"))
    assert "APPLIED" in out and "WARNINGS 0" in out and "ENV 0.9 false cuda_malloc_async" in out, out


def test_derivative_route_keeps_users_memory_variables():
    out = _run("""
        import os
        from gravitax import gpu_api_grad as GG
        e = GG.route_environment("default_derivatives", kernel_device="cpu")
        print("ROUTE", e.get("XLA_PYTHON_CLIENT_MEM_FRACTION"), e.get("XLA_PYTHON_CLIENT_PREALLOCATE"), e.get("TF_GPU_ALLOCATOR"))
    """, extra={"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"})
    # the setting's file says 0.75: the caller's 0.9 wins; the route adds no allocator variable, so the caller's own
    # XLA_PYTHON_CLIENT_PREALLOCATE stays in their environment as it is (gpu_derivatives sets only the keys of this dict)
    assert "ROUTE 0.9 None None" in out, out


def test_derivative_route_sets_no_allocator_variable():
    out = _run("""
        from gravitax import gpu_api_grad as GG
        e = GG.route_environment("default_derivatives", kernel_device="cpu")
        print("ROUTE", e.get("XLA_PYTHON_CLIENT_PREALLOCATE"), e.get("TF_GPU_ALLOCATOR"), e.get("XLA_PYTHON_CLIENT_ALLOCATOR"))
    """)
    assert "ROUTE None None None" in out, out
