"""gravitax.utils.jax_constant: the Gauss-Legendre constants are concrete JAX arrays equal to numpy's, made once, also when the first
use is inside a jit trace."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_PROG = """
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from gravitax import utils as U
f = jax.jit(lambda a: U.gauss_legendre_quad(jnp.cos, 0.0, a))   # the first use of the constants is inside this trace
v1 = float(f(1.0))
x, w = U.gl128()
assert isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer)
assert np.array_equal(np.asarray(x), U.GL_NODES_128) and np.array_equal(np.asarray(w), U.GL_WEIGHTS_128)
v2 = float(U.gauss_legendre_quad(jnp.cos, 0.0, 1.0))             # eager, after the trace: no leaked tracer
assert abs(v1 - np.sin(1.0)) < 1e-14 and abs(v2 - np.sin(1.0)) < 1e-14 and U.gl128()[0] is x
print("OK")
"""


def test_constants_first_made_inside_a_trace():
    e = dict(os.environ, JAX_PLATFORMS="cpu")
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([e["PYTHONPATH"]] if e.get("PYTHONPATH") else []))
    p = subprocess.run([sys.executable, "-c", _PROG], env=e, capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-3000:]
