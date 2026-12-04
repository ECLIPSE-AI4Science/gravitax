"""Messages of the package: quiet by default.

Progress messages of the CPU functions and the output of the GPU kernel builds appear only when asked for:

    gravitax.set_verbose(True)          # or GRAVITAX_VERBOSE=1 in the environment
"""
import contextlib
import functools
import importlib
import io
import os
import sys
import tempfile

_STATE = {"verbose": None}
# gradsolve functions that compile kernels: their output is shown only when verbose
_BUILDERS = (("gradsolve.cuda.cuda_rodas5p", ("build",)),
             ("gradsolve.cuda.onelaunch", ("build_onelaunch_tan", "build_onelaunch_tan3")),
             ("gradsolve.cuda.parlaunch", ("build_parallel", "build_chain")))


def set_verbose(on=True):
    """Show progress messages and the kernel build output (True) or not (False); None follows GRAVITAX_VERBOSE."""
    _STATE["verbose"] = None if on is None else bool(on)


def verbose():
    """True if messages are shown."""
    v = _STATE["verbose"]
    if v is None:
        v = os.environ.get("GRAVITAX_VERBOSE", "").strip().lower() not in ("", "0", "false", "no", "off")
    return v


def vprint(*args, **kwargs):
    """print, when verbose."""
    if verbose():
        print(*args, **kwargs)


def _flush():
    for s in (sys.stdout, sys.stderr):
        try:
            s.flush()
        except Exception:  # noqa: BLE001
            pass


@contextlib.contextmanager
def quiet_output():
    """Write what the block prints (Python streams and file descriptors 1 and 2) to a temporary file, unless verbose. If the
    block raises, the captured text is written to the standard error stream before the exception propagates."""
    if verbose():
        yield
        return
    _flush()
    saved = (os.dup(1), os.dup(2))
    buf = io.StringIO()
    ok = False
    with tempfile.TemporaryFile() as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            os.dup2(tmp.fileno(), 2)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                yield
            ok = True
        finally:
            _flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
            if not ok:
                tmp.seek(0)
                sys.stderr.write(tmp.read().decode(errors="replace") + buf.getvalue())


def quiet_kernel_builds():
    """Wrap gradsolve's kernel-building functions (_BUILDERS) in quiet_output, once per process. Call after the GPU route has
    put its engine on the path."""
    for modname, names in _BUILDERS:
        try:
            mod = sys.modules.get(modname) or importlib.import_module(modname)
        except Exception:  # noqa: BLE001
            continue
        for name in names:
            f = getattr(mod, name, None)
            if f is None or getattr(f, "_gravitax_quiet", False):
                continue

            def wrapped(*a, _f=f, **k):
                with quiet_output():
                    return _f(*a, **k)
            functools.update_wrapper(wrapped, f)
            wrapped._gravitax_quiet = True
            setattr(mod, name, wrapped)
