"""Traced programs kept on disk with jax.export, so that a new process skips the Python tracing and MLIR lowering of the GPU routes'
programs (the larger part of their first call when the compilation cache is warm).

cached_jit(fun, name=..., static_argnums=(), donate_argnums=()) behaves as jax.jit(fun, ...). On the first call with a new argument
signature it looks for an export of the program under a key; if there is none (or it cannot be read, or it fails its checks) it
exports the program (one trace and lowering, as jax.jit would do), writes it atomically, and runs it; later processes deserialize it and
run it without tracing fun. Every call of a process runs the exported program, so a process that wrote the file and one that read it
run the same program.

The key covers everything the traced program depends on, so that a stale export is never loaded:
- the gravitax package (every file under gravitax/: code and data), gradsolve's package when it is imported, the Python, jax and jaxlib
  versions, jax_enable_x64, and the device (platform, device kind, number of devices);
- every jax configuration value in force (default device, matmul precision, dtype promotion, x64, PRNG implementation, ...);
- the route environment: every variable with the prefixes the GPU routes read (E2E_, GX_, MNU_, PK_, CMB_, PRESET_, HIGHL_, PRE_), and
  the contents of the files they name;
- the program name, the static arguments and the argument specs (tree structure, shapes, dtypes, weak types);
- the values fun closes over or reads as globals, followed through nested functions, partials, methods and containers: arrays by
  their bytes, scalars and strings by value, code by its bytecode and constants. A closed-over array larger than MAX_CONST_BYTES, a
  value whose fingerprint would depend on the process (an object without a stable description), or a tracer makes the program
  not exportable: it then runs as a plain jax.jit, every process traces it.
- key_extra: anything else the caller passes (the routes pass the setting name and the donor cosmology).
Files: <GRAVITAX_EXPORT_CACHE_DIR, default ~/.cache/gravitax/export>/<name>-<key>.jexp: a header (magic, key, payload length,
sha256 of the payload) and jax.export's serialization. A file whose header, length, checksum or key does not match is ignored and
replaced. Writes are atomic (a unique temporary file, then os.replace); an export larger than EXPORT_CACHE_WRITE_CAP is kept in
memory only. The layer is OFF unless GRAVITAX_EXPORT_CACHE=1 (off: plain jax.jit everywhere; it helps when JAX's persistent
compilation cache is off); GRAVITAX_EXPORT_CACHE_WRITE=0 reads but never writes. STATS counts hits, exports, writes and the programs that could not be exported (with the reason)."""
import functools
import hashlib
import os
import sys
import tempfile
import threading
import types
from pathlib import Path

import numpy as np

EXPORT_CACHE_ENV = "GRAVITAX_EXPORT_CACHE"
EXPORT_CACHE_DIR_ENV = "GRAVITAX_EXPORT_CACHE_DIR"
EXPORT_CACHE_WRITE_ENV = "GRAVITAX_EXPORT_CACHE_WRITE"
EXPORT_CACHE_WRITE_CAP = 8e9
MAX_CONST_BYTES = 256 * 2 ** 20
ROUTE_PREFIXES = ("E2E_", "GX_", "MNU_", "PK_", "CMB_", "PRESET_", "HIGHL_", "PRE_")
_MAGIC = b"GRAVITAX-JAX-EXPORT-1\n"
STATS = dict(hit=0, exported=0, written=0, read_failed=0, not_exportable={}, write_failed=0, over_cap=0)
_LOCK = threading.RLock()
_MISSING = object()
_GLOBAL = {}


class NotExportable(Exception):
    pass


def enabled():
    """The layer is on only with GRAVITAX_EXPORT_CACHE=1 (opt-in: with JAX's persistent compilation cache populated, reading
    the exports does not shorten the first jitted call), and needs the flatbuffers package (jax.export's serialization)."""
    if os.environ.get(EXPORT_CACHE_ENV, "0").strip().lower() not in ("1", "true", "yes"):
        return False
    if "serializer" not in _GLOBAL:
        try:
            import flatbuffers  # noqa: F401
            _GLOBAL["serializer"] = True
        except ImportError:
            _GLOBAL["serializer"] = False
            STATS["not_exportable"]["*"] = "the flatbuffers package (jax.export's serialization) is not installed"
    return _GLOBAL["serializer"]


def cache_dir():
    return Path(os.environ.get(EXPORT_CACHE_DIR_ENV) or os.path.expanduser("~/.cache/gravitax/export"))


def _hash_tree(h, root):
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith((".pyc", ".pyo")):
            h.update(str(p.relative_to(root)).encode()); h.update(b"\0")
            h.update(hashlib.sha256(p.read_bytes()).digest())


def _package_hash():
    """sha256 of every file of the gravitax package (code and data) and of gradsolve's when it is imported."""
    h = hashlib.sha256()
    _hash_tree(h, Path(__file__).resolve().parent)
    gs = sys.modules.get("gradsolve")
    if gs is not None and getattr(gs, "__file__", None):
        _hash_tree(h, Path(gs.__file__).resolve().parent)
    return h.hexdigest()


def _versions():
    import jax
    import jaxlib
    return repr((sys.version, jax.__version__, jaxlib.__version__, bool(jax.config.jax_enable_x64)))


def _device():
    import jax
    d = jax.devices()
    return repr((d[0].platform, getattr(d[0], "device_kind", ""), len(d)))


def global_fingerprint():
    """sha256 of the packages, the versions and the device (each part computed once per process)."""
    with _LOCK:
        for part, f in (("package", _package_hash), ("versions", _versions), ("device", _device)):
            if part not in _GLOBAL:
                _GLOBAL[part] = f()
        return hashlib.sha256("\0".join(_GLOBAL[p] for p in ("package", "versions", "device")).encode()).hexdigest()


def jax_config_fingerprint():
    """sha256 of every jax configuration value in force in this thread (contexts included: jax.default_device inside gravitax's
    callbacks, jax.default_matmul_precision, ...). Values whose description would name a memory address count by their type."""
    import jax
    try:
        from jax._src import config as _C
        vals = {k: v.value for k, v in _C.config._value_holders.items()}
    except Exception:  # noqa: BLE001  (a jax without the holders: the global values)
        vals = dict(jax.config.values)
    h = hashlib.sha256()
    for k in sorted(vals):
        r = repr(vals[k])
        if " at 0x" in r or " object at " in r:
            r = type(vals[k]).__qualname__
        h.update(f"{k}={r}\0".encode())
    return h.hexdigest()


def route_environment_fingerprint(environ=None):
    """sha256 of the route variables and of the contents of the files they name."""
    env = os.environ if environ is None else environ
    h = hashlib.sha256()
    for k in sorted(k for k in env if k.startswith(ROUTE_PREFIXES)):
        v = env[k]
        h.update(f"{k}={v}\0".encode())
        if v and len(v) < 4096 and os.path.isfile(v):
            h.update(hashlib.sha256(Path(v).read_bytes()).digest())
    return h.hexdigest()


def _array_bytes(a):
    import jax
    if isinstance(a, jax.core.Tracer):
        raise NotExportable("a tracer is closed over")
    nb = int(np.prod(a.shape, dtype=np.int64)) * np.dtype(a.dtype).itemsize
    if nb > MAX_CONST_BYTES:
        raise NotExportable(f"a closed-over array of {nb / 2**20:.0f} MiB")
    x = np.ascontiguousarray(np.asarray(a))
    return repr((x.dtype.str, x.shape)).encode() + x.tobytes()


def _fp(obj, h, seen, depth=0, path=()):
    """Fold a stable description of obj into h (see the module docstring); NotExportable when there is none."""
    try:
        _fp1(obj, h, seen, depth, path)
    except NotExportable as e:
        if not getattr(e, "located", False):
            e.args = (f"{e.args[0]} (at {'.'.join(str(p) for p in path[-6:])})",)
            e.located = True
        raise


def _fp1(obj, h, seen, depth, path):
    import jax
    if depth > 60:
        raise NotExportable("the closure is nested too deeply")
    if obj is None or isinstance(obj, (bool, int, float, complex, str, bytes, np.dtype, type(Ellipsis))):
        h.update(f"{type(obj).__name__}:{obj!r}\0".encode()); return
    if isinstance(obj, (np.ndarray, np.generic, jax.Array)) or isinstance(obj, jax.core.Tracer):
        h.update(b"array:"); h.update(_array_bytes(obj)); return
    if isinstance(obj, types.ModuleType):
        h.update(f"module:{obj.__name__}\0".encode()); return
    if isinstance(obj, __import__("weakref").ReferenceType):
        h.update(b"weakref\0"); return
    if type(obj) is object:   # a sentinel (jax.vmap's axis_name default): no data, compared by identity only
        h.update(b"sentinel\0"); return
    if isinstance(obj, (types.MemberDescriptorType, types.GetSetDescriptorType, types.WrapperDescriptorType,
                        types.MethodWrapperType, types.MethodDescriptorType, types.BuiltinMethodType)):
        h.update(f"descriptor:{getattr(obj, '__qualname__', type(obj).__qualname__)}\0".encode()); return
    oid = id(obj)
    if oid in seen:
        h.update(f"seen:{seen[oid]}\0".encode()); return
    seen[oid] = len(seen)
    if isinstance(obj, (tuple, list, frozenset, set)):
        items = sorted(obj, key=repr) if isinstance(obj, (set, frozenset)) else obj
        h.update(f"{type(obj).__name__}[{len(obj)}]\0".encode())
        for i, x in enumerate(items):
            _fp(x, h, seen, depth + 1, path + (f"[{i}]",))
        return
    if isinstance(obj, (property, staticmethod, classmethod)):
        h.update(f"{type(obj).__name__}\0".encode())
        for part in ("fget", "fset", "fdel", "__func__"):
            if hasattr(obj, part):
                _fp(getattr(obj, part), h, seen, depth + 1, path + (part,))
        return
    if isinstance(obj, (dict, types.MappingProxyType)):
        h.update(f"dict[{len(obj)}]\0".encode())
        for k in sorted(obj, key=repr):
            _fp(k, h, seen, depth + 1, path); _fp(obj[k], h, seen, depth + 1, path + (f"[{k!r}]",))
        return
    if isinstance(obj, functools.partial):
        h.update(b"partial\0"); _fp(obj.func, h, seen, depth + 1, path + ("func",)); _fp(obj.args, h, seen, depth + 1, path + ("args",))
        _fp(obj.keywords, h, seen, depth + 1, path + ("keywords",)); return
    if isinstance(obj, types.MethodType):
        h.update(b"method\0"); _fp(obj.__func__, h, seen, depth + 1, path + ("__func__",)); _fp(obj.__self__, h, seen, depth + 1, path + ("__self__",)); return
    if hasattr(obj, "__wrapped__") and hasattr(obj, "lower") and hasattr(obj, "trace"):   # a jax.jit function: what it wraps
        h.update(b"jit\0"); _fp(obj.__wrapped__, h, seen, depth + 1, path + ("jit",)); return
    if type(obj).__name__ == "PyTreeDef":
        h.update(f"treedef:{obj}\0".encode()); return
    if isinstance(obj, types.FunctionType):
        h.update(f"function:{obj.__module__}.{obj.__qualname__}\0".encode())
        _code(obj.__code__, h)
        _fp(obj.__defaults__, h, seen, depth + 1, path + (obj.__qualname__, "defaults")); _fp(obj.__kwdefaults__, h, seen, depth + 1, path + (obj.__qualname__, "kwdefaults"))
        for cname, c in zip(obj.__code__.co_freevars, obj.__closure__ or ()):
            try:
                v = c.cell_contents
            except ValueError:
                v = None
            _fp(v, h, seen, depth + 1, path + (obj.__qualname__, cname))
        if _is_library(obj.__module__):
            return   # an installed library's function (jax.vmap's wrapper): its closure above carries ours; its code is keyed by the versions
        g = obj.__globals__
        names = sorted(_names(obj.__code__))
        mods = [g[n] for n in names if n in g and isinstance(g[n], types.ModuleType)
                and g[n].__name__.split(".")[0] in ("gravitax", "gradsolve")]
        for n in names:
            if n in g and not isinstance(g[n], types.ModuleType):
                h.update(f"global:{n}\0".encode()); _fp(g[n], h, seen, depth + 1, path + (obj.__qualname__, n))
            for m in mods:   # module attributes the code reads (E.K_NODES): their values, which a process may have set at run time
                v = getattr(m, n, _MISSING)
                if v is not _MISSING and not isinstance(v, (types.ModuleType, type)):
                    h.update(f"attr:{m.__name__}.{n}\0".encode()); _fp(v, h, seen, depth + 1, path + (f"{m.__name__}.{n}",))
        return
    if isinstance(obj, (types.BuiltinFunctionType, type)) or callable(obj) and hasattr(obj, "__qualname__") and not hasattr(obj, "__dict__"):
        h.update(f"named:{getattr(obj, '__module__', '')}.{getattr(obj, '__qualname__', repr(obj))}\0".encode()); return
    if hasattr(obj, "__dict__") or hasattr(obj, "__slots__"):
        h.update(f"object:{type(obj).__module__}.{type(obj).__qualname__}\0".encode())
        d = dict(getattr(obj, "__dict__", {}))
        for s in getattr(type(obj), "__slots__", ()):
            if hasattr(obj, s):
                d[s] = getattr(obj, s)
        _fp(d, h, seen, depth + 1, path + (type(obj).__qualname__,)); return
    raise NotExportable(f"no stable description of a {type(obj).__qualname__}")


def _is_library(modname):
    """True for an installed library's module (site-packages or the standard library), other than gravitax and gradsolve, whose
    code the package versions in the key already describe; False for gravitax, gradsolve and user code (scripts, notebooks)."""
    top = (modname or "").split(".")[0]
    if top in ("gravitax", "gradsolve"):
        return False
    if top in sys.builtin_module_names or top in getattr(sys, "stdlib_module_names", ()):
        return True
    m = sys.modules.get(top)
    f = getattr(m, "__file__", None) or ""
    return "site-packages" in f or "dist-packages" in f


def _code(co, h):
    h.update(co.co_code); h.update(repr(co.co_names).encode()); h.update(repr(co.co_varnames).encode())
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            _code(c, h)
        else:
            h.update(f"{type(c).__name__}:{c!r}\0".encode())


def _names(co):
    out = set(co.co_names)
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            out |= _names(c)
    return out


def _signature(args):
    import jax
    leaves, tree = jax.tree_util.tree_flatten(args)
    out = []
    for x in leaves:
        a = jax.api_util.shaped_abstractify(x)
        dev = next(iter(x.devices())).platform if isinstance(x, jax.Array) else ""
        out.append((tuple(a.shape), str(a.dtype), bool(a.weak_type), dev))
    return str(tree), tuple(out)


def _read(path, key):
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    try:
        if not raw.startswith(_MAGIC):
            return None
        head, payload = raw[len(_MAGIC):].split(b"\n", 1)
        k, n, digest = head.decode().split(" ")
        if k != key or int(n) != len(payload) or hashlib.sha256(payload).hexdigest() != digest:
            return None
        from jax import export as jex
        return jex.deserialize(bytearray(payload))
    except Exception:  # noqa: BLE001  (a partial or foreign file counts as missing)
        return None


def _write(path, key, payload):
    if os.environ.get(EXPORT_CACHE_WRITE_ENV, "1").strip().lower() in ("0", "false", "no"):
        return "disabled"
    if len(payload) > EXPORT_CACHE_WRITE_CAP:
        STATS["over_cap"] += 1
        return "over cap"
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "wb") as f:
            f.write(_MAGIC + f"{key} {len(payload)} {hashlib.sha256(payload).hexdigest()}\n".encode() + payload)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
        STATS["written"] += 1
        return "written"
    except OSError:
        STATS["write_failed"] += 1
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return "unwritable"


def _spec(x):
    import jax
    aval = jax.api_util.shaped_abstractify(x)
    return jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)


def _lowering_platform(name, device=None):
    """The platform name jax.export and the exported program's call use ('cuda' or 'rocm' for a GPU) from a device's platform name
    ('gpu' for both): exporting for 'gpu' makes every later call on that card raise ("exported for platforms ('gpu',) but it is used
    on ('cuda',)")."""
    name = str(name)
    if name != "gpu":
        return name
    version = ""
    try:
        if device is None:
            import jax
            device = jax.devices("gpu")[0]
        version = str(getattr(device.client, "platform_version", "")).lower()
    except Exception:  # noqa: BLE001  (no GPU client to ask: CUDA, the common case)
        version = ""
    return "rocm" if "rocm" in version else "cuda"


def _platform(args):
    """The lowering platform the program runs on: that of the first JAX array argument, else the default device in force (a
    jax.default_device context, as inside gravitax's callbacks), else the default backend."""
    import jax
    for x in jax.tree_util.tree_leaves(args):
        if isinstance(x, jax.Array):
            d = next(iter(x.devices()))
            return _lowering_platform(d.platform, d)
    d = jax.config.jax_default_device
    if d is not None:
        return _lowering_platform(d.platform, d) if hasattr(d, "platform") else _lowering_platform(str(d))
    return _lowering_platform(jax.default_backend())


def _export_specs(jitted, specs, static, plat):
    """jax.export of jitted at these argument specs (static arguments as values), for the given platform (that of the arguments,
    not the default device of the calling thread); custom calls of this process (Pallas, gradsolve) are allowed by name."""
    from jax import export as jex
    checks = []
    for _ in range(8):
        try:
            return jex.export(jitted, platforms=[plat], disabled_checks=checks)(*specs)
        except ValueError as e:
            s = str(e)
            if "custom call" not in s.lower() or "targets" not in s:
                raise
            import re
            names = re.findall(r"'([^']+)'", s.split("targets", 1)[1])
            new = [jex.DisabledSafetyCheck.custom_call(n) for n in names
                   if all(not (c.is_custom_call() == n) for c in checks)]
            if not new:
                raise
            checks += new
    raise NotExportable("custom calls could not be allowed")


EXPORT_CACHE_DEFER_ENV = "GRAVITAX_EXPORT_CACHE_DEFER"
# Compile each exported form once at exit, for JAX's compilation cache: off by default (GRAVITAX_EXPORT_CACHE_EXIT_COMPILE=1 turns it on).
# On the host CPU the exit flush is shorter without it, and the next process's first call is the same either way: the exported
# program finds the compiled entry of the traced one.
EXIT_COMPILE = os.environ.get("GRAVITAX_EXPORT_CACHE_EXIT_COMPILE", "0").strip().lower() in ("1", "true", "yes")
_PENDING = {}
_ATEXIT = []
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_PENDING.clear)   # a forked worker inherits no pending write


def _defer():
    return os.environ.get(EXPORT_CACHE_DEFER_ENV, "1").strip().lower() not in ("0", "false", "no")


def flush():
    """Export and write the programs this process traced without an export on disk (the deferred writes; run at interpreter exit).
    Each program is exported under the default device that was in force when it was first called; it is written only if its key,
    computed again now, is the key it was recorded under (else nothing is written: the next process records it again). With
    EXIT_COMPILE the exported form is also compiled once for JAX's compilation cache (off by default). Returns the number written."""
    import jax
    import time
    n, t0, t_compile = 0, time.perf_counter(), 0.0
    with _LOCK:
        items = [(k, p) for k, p in _PENDING.items() if p["pid"] == os.getpid()]   # a forked child never writes its parent's
        _PENDING.clear()
    for key, p in items:
        try:
            ctx = jax.default_device(p["default_device"]) if p["default_device"] is not None else _nullcontext()
            with ctx:
                if p["key_fn"]() != key:
                    STATS["deferred_skipped"] = STATS.get("deferred_skipped", 0) + 1
                    continue
                exp = _export_specs(p["jitted"], p["specs"], p["static"], p["platform"])
                STATS["exported"] += 1
                if _write(p["path"], key, bytes(exp.serialize())) == "written":
                    n += 1
            if p["device"] is not None and EXIT_COMPILE:
                tc = time.perf_counter()
                try:
                    with jax.default_device(p["device"]):
                        jax.jit(exp.call).lower(*p["dyn_specs"]).compile()
                except Exception:  # noqa: BLE001  (the cache entry is an optimisation only)
                    pass
                t_compile += time.perf_counter() - tc
        except Exception as e:  # noqa: BLE001  (an export that fails here is simply not written)
            STATS["not_exportable"][p["name"]] = f"{type(e).__name__}: {str(e)[:200]}"
    STATS["flush"] = dict(programs=len(items), written=n, seconds=round(time.perf_counter() - t0, 3), compile_seconds=round(t_compile, 3))
    rep = os.environ.get("GRAVITAX_EXPORT_CACHE_REPORT")
    if rep and items:
        try:
            import json
            with open(rep, "a") as f:
                f.write(json.dumps(dict(pid=os.getpid(), **STATS["flush"])) + "\n")
        except OSError:
            pass
    return n


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _first_device(dyn):
    import jax
    for x in jax.tree_util.tree_leaves(dyn):
        if isinstance(x, jax.Array):
            return next(iter(x.devices()))
    return None


class _CachedProgram:
    """What cached_jit returns: calling it runs the cached (or traced) program; every other attribute is jax.jit's (lower, trace,
    eval_shape, clear_cache, ...), forwarded to the underlying jitted function, so callers that use jax.jit's interface (pre_tangents'
    memory record calls lower(...).compile()) work with the layer on or off. .jitted and .name as before."""

    __slots__ = ("_call", "jitted", "name", "__wrapped__")

    def __init__(self, call, jitted, name):
        self._call, self.jitted, self.name, self.__wrapped__ = call, jitted, name, getattr(jitted, "__wrapped__", None)

    def __call__(self, *args):
        return self._call(*args)

    def __getattr__(self, attr):
        return getattr(object.__getattribute__(self, "jitted"), attr)

    def __repr__(self):
        return "<cached_jit %s>" % self.name


def cached_jit(fun, *, name, static_argnums=(), donate_argnums=(), key_extra=None):
    import jax
    static = tuple(static_argnums) if isinstance(static_argnums, (tuple, list)) else (static_argnums,)
    jitted = jax.jit(fun, static_argnums=static, donate_argnums=donate_argnums)
    progs = {}

    def call(*args):
        if not enabled() or any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(args)):
            return jitted(*args)
        dyn = tuple(a for i, a in enumerate(args) if i not in static)
        sig = (_signature(dyn), tuple(repr(args[i]) for i in static))
        prog = progs.get(sig)
        if prog is None:
            with _LOCK:
                prog = progs.get(sig)
                if prog is None:
                    prog = progs[sig] = _program(sig, args, dyn)
        return prog(*dyn)

    def _plain(static_vals):
        def run(*d):
            it = iter(d)
            return jitted(*(static_vals[i] if i in static_vals else next(it) for i in range(len(d) + len(static_vals))))
        return run

    def _fn_fp():
        h = hashlib.sha256(); _fp(fun, h, {}); _fp(key_extra, h, {})
        return h.hexdigest()

    def _key(sig, static_vals, plat):
        h = hashlib.sha256()
        for part in (global_fingerprint(), jax_config_fingerprint(), route_environment_fingerprint(), name, _fn_fp(), repr(sig), plat):
            h.update(part.encode()); h.update(b"\0")
        for i in sorted(static_vals):
            _fp(static_vals[i], h, {})
        return h.hexdigest()[:40]

    def _program(sig, args, dyn):
        static_vals = {i: args[i] for i in static}
        plat = _platform(dyn)
        try:
            key = _key(sig, static_vals, plat)
        except NotExportable as e:
            STATS["not_exportable"][name] = str(e)
            return _plain(static_vals)
        path = cache_dir() / f"{name}-{key}.jexp"
        exp = _read(path, key) if path.is_file() else None
        if exp is not None:
            STATS["hit"] += 1
            dyn_donate = tuple(j for j, i in enumerate(i for i in range(len(args)) if i not in static) if i in _as_tuple(donate_argnums))
            return jax.jit(exp.call, donate_argnums=dyn_donate)
        if path.is_file():
            STATS["read_failed"] += 1
        specs = [static_vals[i] if i in static_vals else jax.tree_util.tree_map(_spec, args[i]) for i in range(len(args))]
        if _defer():
            # this process runs the traced program (the same bits as the export, the layer-off path); the export is written at exit
            if os.environ.get(EXPORT_CACHE_WRITE_ENV, "1").strip().lower() not in ("0", "false", "no"):
                with _LOCK:
                    _PENDING[key] = dict(name=name, jitted=jitted, specs=specs, static=static, platform=plat, path=path, pid=os.getpid(),
                                         default_device=jax.config.jax_default_device, device=_first_device(dyn),
                                         dyn_specs=[s for i, s in enumerate(specs) if i not in static],
                                         key_fn=lambda: _key(sig, static_vals, _platform_from(plat)))
                    STATS["deferred"] = STATS.get("deferred", 0) + 1
                    if not _ATEXIT:
                        import atexit
                        atexit.register(flush); _ATEXIT.append(1)
            return _plain(static_vals)
        try:
            exp = _export_specs(jitted, specs, static, plat)
        except Exception as e:  # noqa: BLE001  (host callbacks and other programs jax.export does not take)
            STATS["not_exportable"][name] = f"{type(e).__name__}: {str(e)[:200]}"
            return _plain(static_vals)
        STATS["exported"] += 1
        _write(path, key, bytes(exp.serialize()))
        dyn_donate = tuple(j for j, i in enumerate(i for i in range(len(args)) if i not in static) if i in _as_tuple(donate_argnums))
        return jax.jit(exp.call, donate_argnums=dyn_donate)

    return _CachedProgram(call, jitted, name)


def _platform_from(plat):
    return plat


def _as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)
