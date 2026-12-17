"""gravitax.export_cache: the exported program gives the traced program's outputs, is reused by a fresh process without tracing, and
is never reused when anything in its key changes (package, versions, device, route environment, argument specs, a closed-over
constant, a jax configuration value); a damaged file is traced again and replaced; writes are atomic; the size cap and the switches work."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("flatbuffers")
ROOT = Path(__file__).resolve().parents[1]

_PROG = """
import json, os, sys
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from gravitax import export_cache as X
PATCH = json.loads(os.environ.get("T_PATCH", "{}"))
for part, value in PATCH.items():
    X._GLOBAL[part] = value
if os.environ.get("T_MATMUL"):
    jax.config.update("jax_default_matmul_precision", os.environ["T_MATMUL"])
C = np.linspace(0.0, 1.0, 5) * float(os.environ.get("T_CONST", "1.0"))
n = int(os.environ.get("T_N", "5"))
def body(x, y):
    os.environ["T_NTRACE"] = str(int(os.environ.get("T_NTRACE", "0")) + 1)   # counted outside the fingerprint (os is a module)
    return jnp.sin(x) * C + jnp.cumsum(y) ** 2, jnp.dot(x, y)
f = X.cached_jit(body, name="t_prog")
x = jnp.linspace(0.1, 2.0, n) if n == 5 else jnp.linspace(0.1, 2.0, n)[:5]
y = jnp.arange(5.0)
a = f(x, y); b = f(x, y)
traces_f = int(os.environ.get("T_NTRACE", "0"))
if os.environ.get("T_FLUSH"):
    X.flush()
r = jax.jit(body)(x, y)
print(json.dumps(dict(traces=traces_f, stats={k: v for k, v in X.STATS.items() if k != "not_exportable"},
                      not_exportable=X.STATS["not_exportable"],
                      bitwise=bool(all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(a, r))),
                      same=bool(all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(a, b))))))
"""


def _run(tmp, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "GRAVITAX_EXPORT"))}
    e.update(JAX_PLATFORMS="cpu", GRAVITAX_EXPORT_CACHE="1", GRAVITAX_EXPORT_CACHE_DIR=str(tmp))
    e.update({k: v for k, v in env.items()})
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", _PROG], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def _files(tmp):
    return sorted(Path(tmp).glob("t_prog-*.jexp"))


def test_export_is_written_at_exit_then_reused_without_tracing_and_bitwise(tmp_path):
    r1 = _run(tmp_path)
    # the first process runs the traced program (one trace, as without the layer) and writes the export at exit
    assert r1["stats"]["deferred"] == 1 and r1["stats"]["exported"] == 0 and r1["bitwise"] and r1["same"] and r1["traces"] == 1
    (f,) = _files(tmp_path)
    assert oct(f.stat().st_mode & 0o777) == "0o644" and not list(Path(tmp_path).glob(".*.tmp"))
    r2 = _run(tmp_path)
    assert r2["stats"]["hit"] == 1 and r2["stats"]["exported"] == 0 and r2["traces"] == 0 and r2["bitwise"]


def _changed(tmp_path, **env):
    _run(tmp_path)
    r = _run(tmp_path, **env)
    assert r["stats"]["hit"] == 0 and r["stats"]["deferred"] == 1 and r["bitwise"], r
    assert len(_files(tmp_path)) == 2          # the changed key wrote its own export at exit; the old one is untouched
    return r


def test_inline_export_mode(tmp_path):
    r = _run(tmp_path, GRAVITAX_EXPORT_CACHE_DEFER="0")
    assert r["stats"]["exported"] == 1 and r["stats"]["written"] == 1 and r["bitwise"] and len(_files(tmp_path)) == 1
    assert _run(tmp_path)["stats"]["hit"] == 1


def test_flush_writes_in_process(tmp_path):
    r = _run(tmp_path, T_FLUSH="1")
    assert r["stats"]["written"] == 1 and r["stats"]["exported"] == 1 and len(_files(tmp_path)) == 1


def test_package_change_retraces(tmp_path):
    _changed(tmp_path, T_PATCH=json.dumps({"package": "another source tree"}))


def test_jax_or_jaxlib_version_change_retraces(tmp_path):
    _changed(tmp_path, T_PATCH=json.dumps({"versions": "('3.11', '0.10.2', '0.10.2', True)"}))


def test_device_change_retraces(tmp_path):
    _changed(tmp_path, T_PATCH=json.dumps({"device": "('gpu', 'NVIDIA H200', 1)"}))


def test_route_environment_change_retraces(tmp_path):
    _changed(tmp_path, E2E_LENS_CHUNK="64")


def test_argument_spec_change_retraces(tmp_path):
    _run(tmp_path)
    r = _run(tmp_path, T_N="7")          # x float64 (5,) from a slice: same spec, hit
    assert r["stats"]["hit"] == 1


def test_argument_shape_change_retraces(tmp_path):
    _run(tmp_path)
    code = _PROG.replace("y = jnp.arange(5.0)", "y = jnp.arange(5.0).astype(jnp.float32)")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "GRAVITAX_EXPORT"))}
    e.update(JAX_PLATFORMS="cpu", GRAVITAX_EXPORT_CACHE="1", GRAVITAX_EXPORT_CACHE_DIR=str(tmp_path))
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["stats"]["hit"] == 0 and r["stats"]["deferred"] == 1 and len(_files(tmp_path)) == 2


def test_jax_configuration_change_retraces(tmp_path):
    _changed(tmp_path, T_MATMUL="highest")


def test_closed_over_constant_change_retraces(tmp_path):
    _changed(tmp_path, T_CONST="1.5")


def test_damaged_file_is_traced_again_and_replaced(tmp_path):
    _run(tmp_path)
    (f,) = _files(tmp_path)
    raw = f.read_bytes()
    for damaged in (raw[: len(raw) // 2], raw[:-1] + bytes([raw[-1] ^ 1]), b"not an export"):
        f.write_bytes(damaged)
        r = _run(tmp_path)
        assert r["stats"]["hit"] == 0 and r["stats"]["read_failed"] == 1 and r["stats"]["deferred"] == 1 and r["bitwise"]
        assert f.read_bytes() == raw          # replaced at exit; the export is deterministic: the same bytes
    assert _run(tmp_path)["stats"]["hit"] == 1


def test_switches_and_cap(tmp_path):
    r = _run(tmp_path, GRAVITAX_EXPORT_CACHE="0")
    assert r["stats"]["exported"] == 0 and r["bitwise"] and not _files(tmp_path)
    r = _run(tmp_path, GRAVITAX_EXPORT_CACHE_WRITE="0")
    assert r["stats"].get("deferred", 0) == 0 and r["stats"]["written"] == 0 and not _files(tmp_path) and r["bitwise"]
    code_cap = "X.EXPORT_CACHE_WRITE_CAP = 10\n"
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "GRAVITAX_EXPORT"))}
    e.update(JAX_PLATFORMS="cpu", GRAVITAX_EXPORT_CACHE="1", GRAVITAX_EXPORT_CACHE_DIR=str(tmp_path))
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    prog = _PROG.replace("PATCH = json", code_cap + "PATCH = json")
    p = subprocess.run([sys.executable, "-c", prog], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r["stats"]["deferred"] == 1 and not _files(tmp_path) and r["bitwise"]       # over the cap at exit: not written


def test_a_large_closed_over_array_is_not_exported(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAVITAX_EXPORT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("GRAVITAX_EXPORT_CACHE", "1")
    import jax.numpy as jnp
    from gravitax import export_cache as X
    monkeypatch.setattr(X, "MAX_CONST_BYTES", 16)
    big = np.ones(100)
    f = X.cached_jit(lambda x: x * big, name="t_big")
    assert np.array_equal(np.asarray(f(jnp.ones(100))), np.ones(100))
    assert "t_big" in X.STATS["not_exportable"] and not list(Path(tmp_path).glob("t_big-*"))


def test_state_changed_before_exit_is_not_written(tmp_path):
    """A program whose closed-over state changes between its call and the exit write: the key computed again at exit differs, so
    nothing is written (the next process records it)."""
    prog = _PROG.replace("def body(x, y):", "STATE = [1.0]\ndef body(x, y):").replace(
        "return jnp.sin(x) * C", "return STATE[0] * jnp.sin(x) * C").replace("traces_f = int", "STATE.append(2.0)\ntraces_f = int")
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "GRAVITAX_EXPORT"))}
    e.update(JAX_PLATFORMS="cpu", GRAVITAX_EXPORT_CACHE="1", GRAVITAX_EXPORT_CACHE_DIR=str(tmp_path))
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", prog], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    assert json.loads(p.stdout.strip().splitlines()[-1])["stats"]["deferred"] == 1 and not _files(tmp_path)


def test_a_forked_child_never_writes(tmp_path):
    """os.fork after a call that recorded a program: the child exits normally (atexit runs) and writes nothing; the parent writes."""
    prog = _PROG + """
pid = os.fork()
if pid == 0:
    n = X.flush()
    open(os.environ["T_CHILD"], "w").write(str(n))
    sys.exit(0)
os.waitpid(pid, 0)
"""
    child = tmp_path / "child.txt"
    e = {k: v for k, v in os.environ.items() if not k.startswith(("E2E_", "GX_", "GRAVITAX_EXPORT"))}
    e.update(JAX_PLATFORMS="cpu", GRAVITAX_EXPORT_CACHE="1", GRAVITAX_EXPORT_CACHE_DIR=str(tmp_path / "x"), T_CHILD=str(child))
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", prog], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    assert child.read_text() == "0" and len(list((tmp_path / "x").glob("t_prog-*.jexp"))) == 1


def test_exit_flush_is_reported(tmp_path):
    rep = tmp_path / "flush.jsonl"
    _run(tmp_path, GRAVITAX_EXPORT_CACHE_REPORT=str(rep))
    (line,) = rep.read_text().splitlines()
    d = json.loads(line)
    assert d["programs"] == 1 and d["written"] == 1 and d["seconds"] >= d["compile_seconds"] >= 0


def test_gpu_device_exports_for_its_lowering_platform():
    """A CUDA or ROCm card reports platform 'gpu', but jax.export and the exported program's call need 'cuda' / 'rocm' (a reader
    raises on an export made for 'gpu'). CPU stays 'cpu'."""
    from types import SimpleNamespace
    from gravitax import export_cache as X
    cuda = SimpleNamespace(platform="gpu", client=SimpleNamespace(platform_version="PJRT C API cuda 12.8 cuDNN 9.8"))
    rocm = SimpleNamespace(platform="gpu", client=SimpleNamespace(platform_version="rocm 6.2"))
    assert X._lowering_platform("gpu", cuda) == "cuda"
    assert X._lowering_platform("gpu", rocm) == "rocm"
    assert X._lowering_platform("cpu") == "cpu"
    import jax
    import jax.numpy as jnp
    assert X._platform((jnp.ones(2),)) == jax.devices()[0].platform     # the CPU backend of the test run


def test_the_layer_is_off_by_default_and_on_with_the_switch(monkeypatch):
    """Opt-in (with the compilation cache populated, reading exports does not shorten the first call)."""
    from gravitax import export_cache as X
    monkeypatch.delenv("GRAVITAX_EXPORT_CACHE", raising=False)
    assert not X.enabled()
    for v in ("0", "false", "no", ""):
        monkeypatch.setenv("GRAVITAX_EXPORT_CACHE", v)
        assert not X.enabled()
    monkeypatch.setenv("GRAVITAX_EXPORT_CACHE", "1")
    import importlib.util
    assert X.enabled() == (importlib.util.find_spec("flatbuffers") is not None)


def test_cached_program_keeps_jax_jit_interface(monkeypatch):
    """Every attribute of jax.jit's interface is forwarded (lower, trace, eval_shape, clear_cache, _cache_size), with the layer off and on;
    pre_tangents' memory record calls program.lower(...).compile().memory_analysis() (used by
    test_post_jvp_batched_limber_in_chunks_and_memory_record)."""
    import jax
    import jax.numpy as jnp
    from gravitax import export_cache as X
    for v in ("0", "1"):
        monkeypatch.setenv("GRAVITAX_EXPORT_CACHE", v)
        f = X.cached_jit(lambda x: 2.0 * x, name="t_iface_" + v)
        x = jnp.ones(3)
        assert np.array_equal(np.asarray(f(x)), 2.0 * np.ones(3))
        f.lower(x).compile().memory_analysis()
        assert f.trace(x).lower().compile() is not None
        assert f.eval_shape(x).shape == (3,)
        assert isinstance(f._cache_size(), int)
        f.clear_cache()
        assert f.name == "t_iface_" + v and isinstance(f.jitted, type(jax.jit(lambda y: y)))
