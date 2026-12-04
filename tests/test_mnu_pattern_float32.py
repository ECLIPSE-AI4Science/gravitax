"""The launch-window check under a float32 build: the float32 kernel compares times after the cast to float32, so a save a few float64
ulps beyond t1 is written (finite) and is inside the window the kernel sees. _pattern(f32=True) compares as the kernel does; f32 False (the default, every float64
build) is the float64 check. Saves clearly outside the window remain unwritten in both."""
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from gravitax.gpu import mnu_two_launch as M  # noqa: E402

T0, T1 = 0.1, 620.0
TS = np.array([[0.1, 100.0, T1, T1 * (1 + 3e-9), T1 * (1 + 1e-3), 1000.0]])      # the 4th: beyond t1 in float64, equal in float32
LIVE = np.ones_like(TS, bool)


def _args():
    t0, t1 = np.array([T0]), np.array([T1])
    return jnp.asarray(TS), jnp.asarray(t0), jnp.asarray(t1), jnp.asarray(LIVE)


def test_default_expected_window_is_the_float64_one():
    ts, t0, t1, live = _args()
    assert np.asarray(M._expected_nan(ts, t0, t1, live)).tolist() == [[False, False, False, True, True, True]]
    assert np.asarray(M._expected_nan(ts, t0, t1, live, False)).tolist() == np.asarray(M._expected_nan(ts, t0, t1, live)).tolist()


def test_float32_window_is_the_kernels():
    ts, t0, t1, live = _args()
    assert np.float32(TS[0, 3]) == np.float32(T1)
    assert np.asarray(M._expected_nan(ts, t0, t1, live, True)).tolist() == [[False, False, False, False, True, True]]


def test_pattern_float32_accepts_the_written_boundary_save_and_float64_still_flags_it():
    ts, t0, t1, live = _args()
    S = np.ones((1, 6, 5))
    S[0, 4:] = np.nan                                                       # the kernel wrote saves 0-3, masked for 4-5
    st = jnp.asarray([4])
    assert np.asarray(M._pattern(jnp.asarray(S), ts, t0, t1, live, st))[0] == 1                     # float64 check: a mismatch
    assert np.asarray(M._pattern(jnp.asarray(S), ts, t0, t1, live, st, f32=True)).tolist() == [0, 0, 0]
    S[0, 5] = 1.0                                                           # a clearly outside save written: still flagged in float32
    assert np.asarray(M._pattern(jnp.asarray(S), ts, t0, t1, live, st, f32=True))[0] == 1


def test_is_f32():
    from types import SimpleNamespace as N
    assert M._is_f32(N(precision="float32")) and not M._is_f32(N(precision="float64")) and not M._is_f32(N())
