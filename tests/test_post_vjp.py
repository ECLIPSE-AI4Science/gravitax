"""Reverse mode of the derivative route's post (gravitax/gpu/post_vjp.py): dot tests against the forward derivatives on the
tiny grids of test_los_batched_jvp.py (unlensed post) and on a small lensing table (lensing step)."""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from tests.test_los_batched_jvp import N_DIR, _build_e2e  # noqa: E402


@pytest.fixture(scope="module")
def e2e():
    import gravitax.gpu.e2e_kernel as E
    saved = (E.LENSED, E.PP_LIMBER)
    try:
        yield _build_e2e("linear")
    finally:
        E.LENSED, E.PP_LIMBER = saved


def _dot(a, b):
    return float(jnp.sum(a * b)), float(jnp.sum(jnp.abs(a * b)))


def test_unlensed_vjp_dot_every_direction(e2e):
    """<gU, dU_d> = <S_bar, dS_d> + sum of <bar, dot> over t_save, tau0, tau_star, A_s, n_s, for each of the 5 directions
    (3 with source tangents, 2 primordial)."""
    from gravitax.gpu.post_vjp import make_unlensed_vjp
    pr, tg, n_t = e2e["pr"], e2e["tg"], e2e["n_t"]
    gU = jnp.asarray(np.random.default_rng(11).standard_normal(e2e["U"].shape))
    vjp = make_unlensed_vjp(e2e["st"], e2e["PJB"])
    Sb, bars = vjp(pr["S"], pr["t"], pr["tau0"], pr["ts"], pr["A"], pr["n"], pr["live"], pr["T"], None, gU, *e2e["stat"])
    assert Sb.shape == pr["S"].shape and bool(jnp.all(jnp.isfinite(Sb)))
    for d in range(N_DIR):
        lhs, scale = _dot(gU, e2e["Ud"][d])
        terms = [_dot(bars["t_save"], tg["td"][d]), _dot(bars["tau0"], tg["tau0d"][d]), _dot(bars["tau_star"], tg["tsd"][d]),
                 _dot(bars["A_s"], tg["Ad"][d]), _dot(bars["n_s"], tg["nd"][d])]
        if d < n_t:
            terms.append(_dot(Sb, tg["Sd"][d]))
        rhs = sum(t[0] for t in terms)
        assert abs(lhs - rhs) <= 1e-12 * scale, (d, lhs, rhs, scale)


def test_lens_vjp_dot():
    import gravitax.gpu.e2e_kernel as E
    from gravitax.gpu.post_vjp import make_lens_vjp
    from gravitax.lensing import lensing_tables
    lmax = 300
    ell = np.arange(2.0, lmax + 1)
    st = dict(ells_all=jnp.asarray(ell), lens=lensing_tables(lmax, E.LENS_NTHETA))
    gen = np.random.default_rng(3)
    shape = lambda a, l0: a * (1.0 + 0.1 * gen.standard_normal(ell.shape[0])) / (1.0 + (ell / l0) ** 2)   # noqa: E731
    U = jnp.asarray(np.stack([shape(5000.0, 200.0), shape(30.0, 400.0), shape(100.0, 300.0), shape(1e-7, 60.0)])[None])
    gL = jnp.asarray(gen.standard_normal(U.shape))
    dU = jnp.asarray(gen.standard_normal(U.shape)) * jnp.abs(U)
    one = E.make_lens(st).one
    f = lambda u: jnp.stack(one(u[0], u[1], u[2], u[3], st["ells_all"], st["lens"]))   # noqa: E731
    _, dL = jax.jvp(f, (U[0],), (dU[0],))
    Ub = make_lens_vjp(st)(U, gL)
    lhs, scale = _dot(gL[0], dL)
    rhs, _ = _dot(Ub[0], dU[0])
    assert abs(lhs - rhs) <= 1e-12 * scale, (lhs, rhs, scale)


def test_unlensed_forward_backward_equal_vjp(e2e):
    """make_unlensed_vjp's forward (value + stored transfer functions) and backward: U equal to the batched jvp's primal,
    the bars equal to the recomputing vjp's."""
    from gravitax.gpu.post_vjp import make_unlensed_vjp
    pr = e2e["pr"]
    gU = jnp.asarray(np.random.default_rng(11).standard_normal(e2e["U"].shape))
    vjp = make_unlensed_vjp(e2e["st"], e2e["PJB"])
    args = (pr["S"], pr["t"], pr["tau0"], pr["ts"], pr["A"], pr["n"], pr["live"], pr["T"], None)
    Sb0, b0 = vjp(*args, gU, *e2e["stat"])
    U, res = vjp.forward(*args, *e2e["stat"])
    assert float(jnp.max(jnp.abs(U - e2e["U"]))) <= 1e-12 * float(jnp.max(jnp.abs(e2e["U"])))
    Sb1, b1 = vjp.backward(res, gU)
    assert float(jnp.max(jnp.abs(Sb1 - Sb0))) <= 1e-13 * float(jnp.max(jnp.abs(Sb0)))
    for k in b0:
        assert float(jnp.max(jnp.abs(b1[k] - b0[k]))) <= 1e-13 * float(jnp.max(jnp.abs(b0[k]))), k
