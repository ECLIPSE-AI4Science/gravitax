"""E2E_PRE_PIPELINE (gravitax/gpu/pre_pipeline.py) and E2E_PRE_BG_DEVICE: on the CPU with the JAX segscan standing in for the host recombination kernel.
The chunked / pipelined pre must equal the unchunked pre to round-off (B 8 in 4 chunks of 2 and in 3 chunks of 3, 3, 2); the card-background host step likewise."""
import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax.gpu import e2e_kernel as E  # noqa: E402
from gravitax.gpu import pre_pipeline as PP  # noqa: E402
from gravitax import rec_kernel_spec as R  # noqa: E402

CPU = jax.devices("cpu")[0]
B = 8


def _theta():
    rows = [dict(omega_b_h2=0.0222 + 0.0001 * i, omega_c_h2=0.119 + 0.0007 * i, h=0.67 + 0.002 * i, n_s=0.96 + 0.001 * i, A_s=2.1e-9, tau_reion=0.054 + 0.001 * i) for i in range(B)]
    return {k: jnp.asarray([r[k] for r in rows], jnp.float64) for k in E.SAMPLED}


def _chi():
    import os
    # chi_box2s_N500.npy (500 saves, the +-2 sigma box at half density), a copy in tests/data
    return jnp.asarray(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "chi_box2s_N500.npy")))


def _params(t):
    p = dict(E.BASE); p.update(t)
    return R.rec_params(E.compute_background(p), p)


@jax.jit
def host_default(th):                                      # stand-in for rec_host: background + rec_params + y0 + the "kernel"
    rp = jax.vmap(_params)(th)
    return rp, jax.lax.map(lambda p: R.rec_segscan(p), rp)      # lax.map: one fixed per-cosmology program like the kernel's thread, so the stand-in does not depend on the batch shape


a_card = jax.jit(jax.vmap(lambda t: (lambda rp: (rp, R.rec_y0(rp)))(_params(t))))
kern = jax.jit(lambda rp, y0: jax.lax.map(lambda x: R.rec_segscan(x[0], y0=x[1]), (rp, y0)))


@jax.jit
def pre_dev(th, chi, rp, saves):
    rd = jax.vmap(R.rec_post)(saves, rp)
    return jax.vmap(E.pre_one, in_axes=(0, None, 0))(th, chi, rd)


def step_default(th_i):
    rp, saves = host_default(th_i)
    return rp, saves


def step_bg(th_i):                                         # E2E_PRE_BG_DEVICE=gpu's step: rp, y0 from the "card", kernel on the "host"
    rp, y0 = a_card(th_i)
    rp_h, y0_h = jax.device_put((rp, y0), CPU)
    return rp, kern(rp_h, y0_h)


put = lambda x: jax.device_put(x, CPU)  # noqa: E731


def _worst(a, b):
    w = 0.0
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape
        if x.dtype == bool:
            assert np.array_equal(x, y); continue
        w = max(w, float(np.max(np.abs(x - y)) / max(np.max(np.abs(x)), 1e-300)))
    return w


@pytest.fixture(scope="module")
def reference():
    th, chi = _theta(), _chi()
    rp, saves = step_default(th)
    return th, chi, pre_dev(th, chi, rp, saves)


def test_chunk_bounds():
    assert PP.chunk_bounds(8, 4) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert PP.chunk_bounds(8, 3) == [(0, 3), (3, 6), (6, 8)]
    assert PP.chunk_bounds(3, 8) == [(0, 1), (1, 2), (2, 3)] and PP.chunk_bounds(5, 1) == [(0, 5)]


@pytest.mark.parametrize("n", [4, 3])
def test_pipelined_equals_unchunked(reference, n):
    th, chi, ref = reference
    out = PP.pipelined_pre(th, chi, n, step_default, pre_dev, put)
    w = _worst(ref, out)
    print(f"n {n}: worst relative difference to the unchunked pre {w:.2e}")
    assert w < 1e-11, w


def test_card_background_step(reference):
    th, chi, ref = reference
    out = PP.pipelined_pre(th, chi, 1, step_bg, pre_dev, put)        # E2E_PRE_BG_DEVICE alone (one chunk)
    w1 = _worst(ref, out)
    out2 = PP.pipelined_pre(th, chi, 4, step_bg, pre_dev, put)       # both together
    w2 = _worst(ref, out2)
    print(f"card-background step: worst relative difference {w1:.2e} (1 chunk), {w2:.2e} (4 chunks)")
    assert w1 < 1e-11 and w2 < 1e-11


def test_host_error_propagates():
    th, chi = _theta(), _chi()

    def bad(th_i):
        if int(th_i["h"].shape[0]) == 2 and float(th_i["h"][0]) > 0.675:
            raise RuntimeError("kernel status != 0")
        return step_default(th_i)
    with pytest.raises(RuntimeError, match="status"):
        PP.pipelined_pre(th, chi, 4, bad, pre_dev, put)