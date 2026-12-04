"""Kernel inputs: every cosmology's packed tables sit on that cosmology's OWN ln-tau knots.

build_kernel_inputs stores one knot array U[c] per cosmology and pack_tab writes its u0/du into that
cosmology's tab, because each cosmology's Y/S live on knots ending at its own tau0 (which differs between
cosmologies). This test evaluates the kernel's own lookups (rhs_flat's
_lookup_flat on pack_tab, and rhs_point's lookup on U[c]) against the standard background/thermodynamics
splines of the same cosmology, on its tau grid, and requires round-off agreement.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gravitax import kernel_spec as K  # noqa: E402


@pytest.fixture(scope="module")
def two_cosmologies():
    fid = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9,
           "tau_reion": 0.0544}
    other = dict(fid, omega_c_h2=0.1176, h=0.6844)   # ~ -2 sigma omch2, +2 sigma h: tau0 differs
    arrays, objs = K.build_kernel_inputs([fid, other])
    assert abs(arrays["tau0"][1] - arrays["tau0"][0]) > 10.0, arrays["tau0"]
    return arrays, objs


@pytest.mark.parametrize("c", [0, 1])
def test_packed_tables_equal_production_on_own_grid(two_cosmologies, c):
    arrays, objs = two_cosmologies
    g = objs[c]["pgrid"]
    tau = np.geomspace(1.0, float(arrays["tau0"][c]) - 1.0, 4000)   # this cosmology's own range
    u = jnp.log(jnp.asarray(tau))
    tab = jnp.asarray(K.pack_tab(arrays, c))
    for j, name in enumerate(("sp_a", "sp_opacity", "sp_cs2")):
        want = np.log(np.asarray(g[name].evaluate(jnp.asarray(tau))))
        got_flat = np.log(np.asarray(K._lookup_flat(tab, j, u)))
        U_c = arrays["U"][c] if np.ndim(arrays["U"]) == 2 else arrays["U"]
        got_point = np.log(np.asarray(K.lookup(jnp.asarray(U_c), jnp.asarray(arrays["Y"][c, j]),
                                                jnp.asarray(arrays["S"][c, j]), jnp.asarray(tau))))
        assert np.max(np.abs(got_flat - want)) < 1e-10, (c, name, float(np.max(np.abs(got_flat - want))))
        assert np.max(np.abs(got_point - want)) < 1e-10, (c, name, float(np.max(np.abs(got_point - want))))


def test_check_packed_tables_accepts_the_builder_output(two_cosmologies):
    arrays, _ = two_cosmologies
    worst = K.check_packed_tables(arrays)
    assert worst < 1e-10, worst
