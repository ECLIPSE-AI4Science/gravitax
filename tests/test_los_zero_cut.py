"""E2E_LOS_ZERO_CUT (los_gemm._ZERO_CUT): the line-of-sight projection with the exactly-zero kernel elements skipped equals the
full projection to round-off, on real Bessel tables, a chi grid in time order (far to near) and fine-k chunks that straddle the
multipoles' turning points."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)
from gravitax import los_gemm as LG
from gravitax.los_integration import _tabulate_jl, _interp_uniform_table_hermite as _h


def _setup(m=40):
    ells = np.array([2.0, 10.0, 50.0, 200.0, 400.0, 800.0, 1500.0])
    kf = np.geomspace(1e-4, 0.25, 403)
    chi = np.linspace(14000.0, 1.0, 301)                     # far to near, as the preset grids
    x0, inv_dx, n_x, jl, jl1, djl, djl1, dx = _tabulate_jl(ells, kf[-1] * chi[0] + 2.0, 0.01)
    t = [jnp.asarray(a) for a in (jl, jl1, djl, djl1)]
    ev = lambda x, il: (_h(x, x0, inv_dx, n_x, t[0][il], t[2][il], dx), _h(x, x0, inv_dx, n_x, t[1][il], t[3][il], dx))
    first = np.array([min(int(np.argmax(a[i] != 0)) if np.any(a[i] != 0) else a.shape[1] for a in (jl, jl1, djl, djl1))
                      for i in range(ells.size)])
    rng = np.random.default_rng(3)
    n_ode = 30
    s_nodes = jnp.asarray(rng.standard_normal((5, n_ode, chi.size)))
    Wk = jnp.asarray(rng.random((kf.size, n_ode)) / n_ode)
    w = jnp.asarray(np.abs(np.gradient(chi)))
    return dict(ells=jnp.asarray(ells), kf=jnp.asarray(kf), chi=jnp.asarray(chi), w=w, ev=ev, s=s_nodes, Wk=Wk, m=m,
                first=first, x0=float(x0), inv_dx=float(inv_dx))


@pytest.mark.parametrize("bands,groups", [(1, 1), (3, 2), (5, 8)])
def test_zero_cut_equals_full_projection(bands, groups):
    d = _setup()
    run = lambda: LG.los_transfer_chi_nodes(d["s"], d["Wk"], d["kf"], d["chi"], d["w"], d["ells"], d["ev"], k_chunk=d["m"])
    LG._ZERO_CUT = None
    full = [np.asarray(a) for a in run()]
    plan = LG.zero_cut_plan(d["kf"], d["chi"], d["ells"].shape[0], d["m"], d["first"], d["x0"], d["inv_dx"], bands, groups)
    kept = sum((c1 - c0) * (r1 - r0) * (t1 - t0) for c0, c1, g in plan["bands"] for r0, r1, t0, t1 in g)
    total = sum(c1 - c0 for c0, c1, _ in plan["bands"]) * d["ells"].shape[0] * d["chi"].shape[0]
    try:
        LG._ZERO_CUT = plan
        cut = [np.asarray(a) for a in run()]
    finally:
        LG._ZERO_CUT = None
    for a, b in zip(full, cut):
        scale = np.max(np.abs(a), axis=1, keepdims=True)
        assert np.max(np.abs(a - b) / np.where(scale > 0, scale, 1.0)) <= 1e-12
    if bands * groups > 1:
        assert kept < total          # something was cut


def test_zero_cut_plan_is_conservative():
    """Every element the plan drops is exactly zero in all four kernels."""
    d = _setup()
    plan = LG.zero_cut_plan(d["kf"], d["chi"], d["ells"].shape[0], d["m"], d["first"], d["x0"], d["inv_dx"], 4, 3)
    kf = np.asarray(d["kf"]); m = d["m"]
    kp = np.concatenate([kf, np.full((-kf.size) % m, kf[-1])]).reshape(-1, m)
    il = jnp.arange(d["ells"].shape[0])
    for c0, c1, groups in plan["bands"]:
        for c in range(c0, c1):
            K = np.stack([np.asarray(q) for q in LG._kernels(jnp.asarray(kp[c]), d["chi"], d["w"], d["ells"], il, d["ev"])])
            for r0, r1, t0, t1 in groups:
                drop = np.ones(d["chi"].shape[0], bool); drop[t0:t1] = False
                assert np.all(K[:, r0:r1][..., drop] == 0.0)
