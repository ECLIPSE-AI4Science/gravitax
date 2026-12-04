"""Loop-free reionization step (thermodynamics._REION_LOOPFREE + _REION_ROOT='grid_newton'; e2e_kernel E2E_REION=fused).

1. The loop-free searches give the same index as jnp.searchsorted (bucket table on the canonical z grid; near-uniform guess on
   the ln rho_nu knots; the fixed window's precomputed indices).
2. The fused step equals the bisection within round-off (values and derivatives), B 1 and B 4 under vmap, including the
   switched-off branch (tau_reion < 1e-3) and a non-default tanh width.
3. The compiled step has no while loop with the switch, and has them without it.
4. Defaults are unchanged: module defaults and E2E_REION unset.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax import spline as SPL  # noqa: E402
from gravitax import thermodynamics as TH  # noqa: E402
from gravitax import rec_kernel_spec as R  # noqa: E402
from gravitax.background import tabulate_background  # noqa: E402
from gravitax.gpu import e2e_kernel as E  # noqa: E402

ROWS = [dict(omega_b_h2=0.02237, omega_c_h2=0.1200, h=0.6736, n_s=0.9649, A_s=2.1e-9, tau_reion=0.0544),
        dict(omega_b_h2=0.0226, omega_c_h2=0.1180, h=0.6800, n_s=0.9700, A_s=2.05e-9, tau_reion=0.0900),
        dict(omega_b_h2=0.0220, omega_c_h2=0.1230, h=0.6650, n_s=0.9600, A_s=2.15e-9, tau_reion=0.0200),
        dict(omega_b_h2=0.0224, omega_c_h2=0.1190, h=0.6700, n_s=0.9650, A_s=2.10e-9, tau_reion=0.0005)]   # reionization off


@pytest.fixture
def fused(monkeypatch):
    def on():
        monkeypatch.setattr(TH, "_REION_ROOT", "grid_newton")
        monkeypatch.setattr(TH, "_REION_LOOPFREE", True)
    return on


def _theta(rows):
    return {k: jnp.asarray([r[k] for r in rows], jnp.float64) for k in E.SAMPLED}


@pytest.fixture(scope="module")
def rd4():
    def one(t):
        p = dict(E.BASE); p.update(t); rp = R.rec_params(E.compute_background(p), p)
        return R.rec_post(R.rec_segscan(rp), rp)
    return jax.jit(jax.vmap(one))(_theta(ROWS))


def _thermo_fn(extra=None):
    """a fresh jit (traced with the module switches as they are now)."""
    def one(t, rd):
        p = dict(E.BASE); p.update(t); p.update(extra or {})
        o = E.compute_thermodynamics(E.compute_background(p), p, recomb_data=rd)
        return {k: o[k] for k in ("xe", "z_reion", "reion_optical_depth", "opacity", "visibility", "tau_optical")}
    return jax.jit(jax.vmap(one))


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(a))), 1e-300))


# --- 1. the searches ---------------------------------------------------------------------------------------------------
def _queries(xp):
    gen = np.random.default_rng(7)
    mid = 0.5 * (xp[1:] + xp[:-1])
    q = np.concatenate([xp, mid, np.nextafter(xp, -np.inf), np.nextafter(xp, np.inf),
                        gen.uniform(xp[0] - 1.0, xp[-1] + 1.0, 20000), [xp[0] - 1e6, xp[-1] + 1e6, -1e300, 1e300]])
    return q


def test_bucket_search_canonical_grid_exact():
    xp = TH._Z_CANON_UP
    assert xp.shape == (41261,) and np.all(np.diff(xp) > 0)
    q = _queries(xp)
    got = np.asarray(jax.jit(lambda x: TH._bucket_searchsorted_right(jnp.asarray(xp), x, TH._Z_CANON_TABLE))(q))
    ref = np.asarray(jax.jit(lambda x: jnp.searchsorted(jnp.asarray(xp), x, side="right"))(q))   # XLA's semantics (subnormals flush to 0)
    np.testing.assert_array_equal(got, ref)
    ok = np.abs(q) > 1e-300
    np.testing.assert_array_equal(got[ok], np.searchsorted(xp, q[ok], side="right"))


def test_near_uniform_search_logrhonu_knots_exact():
    bg = tabulate_background(dict(E.BASE))
    xp = bg["logrhonu_spline"]._x
    q = jnp.asarray(_queries(np.asarray(xp)))
    for side in ("left", "right"):
        got = jax.jit(lambda x: SPL._near_uniform_searchsorted(xp, x, side=side))(q)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.searchsorted(xp, q, side=side)))
    # and the spline value through the scoped switch is the same, bit for bit
    a = jnp.linspace(1.0 / 41.0, 1.0, 999)
    ref = bg["logrhonu_spline"].evaluate(jnp.log(a))
    with SPL.search_method("near_uniform"):
        new = bg["logrhonu_spline"].evaluate(jnp.log(a))
    assert SPL._SEARCH == "scan"
    np.testing.assert_array_equal(np.asarray(new), np.asarray(ref))


def test_window_indices_and_window_bitwise(monkeypatch):
    zc_up = TH._COARSE_Z[::-1]
    np.testing.assert_array_equal(TH._WIN_IDX, np.asarray(jnp.searchsorted(jnp.asarray(zc_up), jnp.asarray(TH._REION_WIN_NODES), side="right")))
    rng = np.random.default_rng(3)
    xe = jnp.asarray(np.cumsum(rng.uniform(0, 1, TH._COARSE_Z.shape[0]))[::-1] * 1e-5)
    T = jnp.asarray(rng.uniform(-2, 3e4, TH._COARSE_Z.shape[0]))
    f = lambda: jax.jit(lambda x, t: TH._reion_fixed_window(jnp.asarray(TH._COARSE_Z), x, t))(xe, T)
    ref = f()
    monkeypatch.setattr(TH, "_REION_LOOPFREE", True)
    new = f()
    for r, n in zip(ref, new):
        np.testing.assert_array_equal(np.asarray(n), np.asarray(r))


# --- 2. values and derivatives -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("extra", [None, dict(delta_zrei=0.7)])
def test_fused_equals_bisection(B, extra, rd4, fused):
    th = {k: v[:B] for k, v in _theta(ROWS).items()}
    rd = jax.tree_util.tree_map(lambda x: x[:B], rd4)
    ref = _thermo_fn(extra)(th, rd)
    fused()
    new = _thermo_fn(extra)(th, rd)
    for k in ref:
        assert _rel(ref[k], new[k]) <= 1e-12, (k, _rel(ref[k], new[k]))


def test_fused_forward_derivatives(rd4, fused):
    th = _theta(ROWS[:2]); rd = jax.tree_util.tree_map(lambda x: x[:2], rd4)
    dirs = {"tau_reion": jnp.ones(2), "omega_b_h2": jnp.full(2, 1e-3)}

    def tangents():
        f = _thermo_fn()
        out = {}
        for name, v in dirs.items():
            dth = {k: (v if k == name else jnp.zeros(2)) for k in th}
            out[name] = jax.jvp(lambda t: f(t, rd), (th,), (dth,))[1]
        return out
    ref = tangents()
    fused()
    new = tangents()
    for k in ("xe", "z_reion", "reion_optical_depth", "visibility"):
        scale = max(float(np.max(np.abs(np.asarray(ref[n][k])))) for n in dirs)   # d tau_reio / d omega_b is 0 by construction
        for name in dirs:
            d = float(np.max(np.abs(np.asarray(ref[name][k]) - np.asarray(new[name][k])))) / scale
            assert d <= 1e-10, (name, k, d)


# --- 3. structure ------------------------------------------------------------------------------------------------------
def _n_while(rd, background_only=False):
    def one(t, rd_):
        p = dict(E.BASE); p.update(t)
        bg = E.compute_background(p)
        if background_only:      # what x_e needs from the background (akthom, f_He, the H(z) of the quadrature)
            return bg["grhov"] + bg["akthom"] + bg["f_He"]
        return E.compute_thermodynamics(bg, p, recomb_data=rd_)["xe"]
    txt = jax.jit(jax.vmap(one)).lower(_theta(ROWS[:2]), jax.tree_util.tree_map(lambda x: x[:2], rd)).compile().as_text()
    return txt.count(" while(")


def test_loop_free_hlo(rd4, fused):
    n_bg = _n_while(rd4, background_only=True)    # the background's own lookup of rho_nu(a = 1) (background.py), not this step
    assert n_bg <= 1
    assert _n_while(rd4) >= n_bg + 3              # bisection + its nested searches
    fused()
    assert _n_while(rd4) == n_bg


# --- 4. defaults ----------------------------------------------------------------------------------------------------------
def test_module_defaults():
    assert TH._REION_ROOT == "bisect" and TH._REION_LOOPFREE is False and SPL._SEARCH == "scan"


@pytest.mark.parametrize("val,root,loopfree", [(None, "bisect", False), ("fused", "grid_newton", True)])
def test_env_knob(val, root, loopfree):
    env = {k: v for k, v in os.environ.items() if k != "E2E_REION"}
    if val:
        env["E2E_REION"] = val
    code = ("from gravitax.gpu import e2e_kernel as E; from gravitax import thermodynamics as TH; "
            "print(TH._REION_ROOT, TH._REION_LOOPFREE, 'E2E_REION' in E.LABEL)")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == [root, str(loopfree), str(bool(val))]

