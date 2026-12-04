"""GX_GRAD_PRE_REST=gpu (pre_tangents.kernel_tangents): stage (c) of the gradient route's pre-stage derivative on the device, (a) and (b) on the host.

JAX on the CPU (the CPU check): the "card" is the CPU device, so the two placements must give the same primal and tangents (here equal: one device,
one compiler) and the test checks that the opt-in path is TAKEN (post_rec_jvp is called with its inputs put on the rest device, REST_INFO) from the batch size
GX_GRAD_PRE_REST_BMIN and not below it. B = 2 and 3, stand-in recombination tangent (PRE_REC=jax, the default), E2E_PRE_DEVICE=cpu as the route's.
"""
import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax.gpu import e2e_kernel as E  # noqa: E402
from gravitax.gpu import pre_tangents as PT  # noqa: E402

ROWS = [dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9, tau_reion=0.0544),
        dict(omega_b_h2=0.0226, omega_c_h2=0.1180, h=0.6800, n_s=0.9700, A_s=2.05e-9, tau_reion=0.0600),
        dict(omega_b_h2=0.0220, omega_c_h2=0.1230, h=0.6650, n_s=0.9600, A_s=2.15e-9, tau_reion=0.0500)]


_REAL = PT.post_rec_jvp


def _theta(B):
    return {k: jnp.asarray([r[k] for r in ROWS[:B]], jnp.float64) for k in E.SAMPLED}


@pytest.fixture(scope="module")
def chi():
    import os
    # chi_box2s_N500.npy (500 saves, the +-2 sigma box at half density), a copy in tests/data
    return jnp.asarray(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "chi_box2s_N500.npy")))


def _run(monkeypatch, B, chi, rest, bmin):
    monkeypatch.setattr(E, "E2E_PRE_DEVICE", "cpu")
    monkeypatch.setattr(PT, "PRE_REST", rest)
    monkeypatch.setattr(PT, "PRE_REST_BMIN", bmin)
    PT.REST_INFO.clear()
    calls = []
    real = _REAL
    monkeypatch.setattr(PT, "post_rec_jvp", lambda *a: calls.append([getattr(x, "devices", lambda: None)() for x in jax.tree_util.tree_leaves(a)]) or real(*a))
    pr, kt = PT.kernel_tangents(_theta(B), chi)
    return pr, kt, dict(PT.REST_INFO), calls


def _same(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    worst = 0.0
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape
        if x.dtype == bool:
            assert np.array_equal(x, y)
            continue
        s = max(np.max(np.abs(x)), 1e-300)
        worst = max(worst, float(np.max(np.abs(x - y)) / s))
    return worst


@pytest.mark.parametrize("B", [2, 3])
def test_rest_on_the_card_equals_the_host_path(monkeypatch, chi, B):
    pr0, kt0, info0, calls0 = _run(monkeypatch, B, chi, None, 16)             # default path
    pr1, kt1, info1, calls1 = _run(monkeypatch, B, chi, "gpu", 2)             # opt-in, B >= BMIN
    assert info0 == {} and len(calls0) == 1
    assert info1["B"] == B and info1["rest_device"] is not None, info1       # the path was taken
    assert len(calls1) == 1
    w = max(_same(pr0, pr1), _same(kt0, kt1))
    print(f"B {B}: worst relative difference {w:.2e}")
    assert w < 1e-12, w


def test_below_bmin_is_todays_path(monkeypatch, chi):
    pr0, kt0, _, _ = _run(monkeypatch, 2, chi, None, 16)
    pr1, kt1, info, calls = _run(monkeypatch, 2, chi, "gpu", 3)               # B 2 < BMIN 3
    assert info["rest_device"] is None and info["bmin"] == 3
    assert _same(pr0, pr1) == 0.0 and _same(kt0, kt1) == 0.0


def test_needs_the_host_pre(monkeypatch, chi):
    monkeypatch.setattr(E, "E2E_PRE_DEVICE", "gpu")
    monkeypatch.setattr(PT, "PRE_REST", "gpu")
    with pytest.raises(ValueError, match="E2E_PRE_DEVICE=cpu"):
        PT.kernel_tangents(_theta(2), chi)


@pytest.fixture
def nt3(monkeypatch):
    """GX_GRAD_DIRS=nt3 (pre_tangents.DIRS is set to its first three entries before anything is traced): drop the cached traces of the 4-direction tests, and again afterwards."""
    monkeypatch.setattr(PT, "DIRS", tuple(PT.DIRS[:3]))
    jax.clear_caches()
    yield
    monkeypatch.undo()
    jax.clear_caches()


def test_nt3_rest_on_the_card_equals_the_host_path(monkeypatch, chi, nt3):
    pr0, kt0, info0, calls0 = _run(monkeypatch, 2, chi, None, 16)
    pr1, kt1, info1, calls1 = _run(monkeypatch, 2, chi, "gpu", 2)
    assert kt0["p_dot"].shape[0] == 3 and kt0["t_save_dot"].shape[0] == 3 and kt1["src_dot"].shape[0] == 3     # three Boltzmann directions
    assert info1["rest_device"] is not None and len(calls1) == 1
    assert max(_same(pr0, pr1), _same(kt0, kt1)) < 1e-12
