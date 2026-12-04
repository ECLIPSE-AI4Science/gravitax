"""The rec='gpu' tangent route of mnu_e2e.MassiveSpectra (the recombination kernel's massive route with
tangents), pre stage only, on the CPU build: B = 2, three massive states, the five kernel directions.

  - the primal of pre_tangents is the forward pre (rec='gpu');
  - the recombination statuses and tangent statuses are 0;
  - tau_reion does not move the recombination kernel's inputs (the reason REC_KDIRS leaves it out).
P(k) problem: the C_l problem needs
e2e_kernel at the preset's settings.
"""
import numpy as np
import pytest

pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax.gpu import mnu_e2e as ME  # noqa: E402
from gravitax.gpu import mnu_two_launch as M  # noqa: E402

TH = dict(omega_b_h2=[0.02237, 0.0226], omega_c_h2=[0.1200, 0.118], h=[0.6736, 0.68], n_s=[0.9649, 0.97],
          A_s=[2.1e-9, 2.05e-9], tau_reion=[0.0544, 0.06], mnu=[0.06, 0.12])


class _StubDrv:
    def check(self):
        return {}


@pytest.fixture(scope="module")
def routes():
    mp = pytest.MonkeyPatch()
    real = ME._driver
    mp.setattr(ME, "_driver", lambda lane, opts, k, dev, tangents=0: _StubDrv() if tangents else real(lane, opts, k, dev))
    th = {k: jnp.asarray(v, jnp.float64) for k, v in TH.items()}
    ms_g = ME.MassiveSpectra(3, lanes=("pk",), device="cpu", rec="gpu", pre_device="cpu")
    ms_s = ME.MassiveSpectra(3, lanes=("pk",), device="cpu", rec="segscan", pre_device="cpu")
    fwd = ms_g.pre(th)
    pg, tg = ms_g.pre_tangents(th, ME.KDIRS)
    yield dict(th=th, ms_g=ms_g, ms_s=ms_s, fwd=fwd, pg=pg, tg=tg)
    mp.undo()


def test_primal_bitwise_forward(routes):
    f, p = routes["fwd"]["pk"], routes["pg"]["pk"]
    assert set(f) == set(p)
    bad = [k for k in f if not np.array_equal(np.asarray(f[k]), np.asarray(p[k]))]
    assert not bad, bad


def test_statuses(routes):
    pg = routes["pg"]
    assert np.all(np.asarray(pg["rec_status"]) == 0)
    assert np.asarray(pg["rec_tstatus"]).shape == (4, 2)
    assert np.all(np.asarray(pg["rec_tstatus"]) == 0)
    assert routes["ms_g"].check["tangents"]["builds"][",".join(ME.KDIRS)]["rec_tangent"]["rec_dirs"] == list(ME.REC_KDIRS)


def test_segscan_route_tangents_refused(routes):
    with pytest.raises(ValueError, match="not available in this release"):
        routes["ms_s"].pre_tangents(routes["th"], ME.KDIRS)


def test_tangents_finite_and_nonzero(routes):
    g = routes["tg"]["pk"]
    for c in (1, 2, 3):                                        # opacity, visibility, exp(-kappa) at the saves
        a = np.asarray(g["src"][..., c])
        assert np.all(np.isfinite(a))
        for j, d in enumerate(ME.KDIRS):
            assert np.max(np.abs(a[j])) > 0, (c, d)


def test_pre_chunk(routes):
    """pre_tangents(pre_chunk=2) at B = 4 (rec='gpu'): bitwise the two B = 2 calls concatenated (rec_tstatus along axis 1),
    and within 1e-9 of one B = 4 call."""
    ms = routes["ms_g"]
    th4 = {k: jnp.asarray(v + [v[0] * 1.001, v[1] * 0.999], jnp.float64) for k, v in TH.items()}
    p1, t1 = ms.pre_tangents(th4, ME.KDIRS, pre_chunk=0)
    p2, t2 = ms.pre_tangents(th4, ME.KDIRS, pre_chunk=2)
    h = [ms.pre_tangents({k: v[lo:lo + 2] for k, v in th4.items()}, ME.KDIRS) for lo in (0, 2)]
    assert jax.tree_util.tree_structure((p1, t1)) == jax.tree_util.tree_structure((p2, t2))
    for key in [k for k in p2 if p2[k] is not None]:
        ax = 1 if key == "rec_tstatus" else 0
        cat = jax.tree_util.tree_map(lambda a, b: np.concatenate([a, b], axis=ax), h[0][0][key], h[1][0][key])
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
                   zip(jax.tree_util.tree_leaves(p2[key]), jax.tree_util.tree_leaves(cat))), key
    cat = jax.tree_util.tree_map(lambda a, b: np.concatenate([a, b], axis=1), h[0][1]["pk"], h[1][1]["pk"])
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in
               zip(jax.tree_util.tree_leaves(t2["pk"]), jax.tree_util.tree_leaves(cat)))
    for a, b in zip(jax.tree_util.tree_leaves((p1, t1)), jax.tree_util.tree_leaves((p2, t2))):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype == bool or not np.issubdtype(a.dtype, np.floating):
            assert np.array_equal(a, b)
        else:
            assert np.max(np.abs(a - b)) <= 1e-9 * (np.max(np.abs(a)) or 1.0)
    assert np.asarray(p2["rec_tstatus"]).shape == (4, 4)


def test_tau_reion_does_not_move_recombination(routes):
    from gravitax import rec_kernel_spec as R
    from gravitax.background import compute_background
    base = routes["ms_g"].base

    def rin(x, th1):
        t = dict(th1, tau_reion=x)
        p = dict(base)
        p.update(t)
        rp, tab = R.rec_params_mnu(compute_background(p), p)
        return rp, R.rec_y0(rp), tab
    z = jax.vmap(lambda th1: jax.jvp(lambda x: rin(x, th1), (th1["tau_reion"],), (1.0,))[1])(routes["th"])
    assert all(float(np.max(np.abs(np.asarray(q)))) == 0.0 for q in z)
