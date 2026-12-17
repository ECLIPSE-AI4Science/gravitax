"""Example 04 (NumPyro's NUTS through gravitax.grad_via_jacfwd) runs on the CPU, and the gradient the sampler uses equals
J^T of the likelihood's residual, with J from jax.jacfwd of the bare spectrum."""
import importlib.util
import os

import numpy as np
import pytest
import jax
import jax.numpy as jnp

numpyro = pytest.importorskip("numpyro")
jax.config.update("jax_enable_x64", True)

EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "04_hmc_numpyro.py")


def _example():
    spec = importlib.util.spec_from_file_location("example_04_hmc_numpyro", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow
def test_example_04_gradient_and_short_chain():
    ex = _example()
    tt, tt_bare = ex.make_spectrum(), ex.make_spectrum(wrap=False)
    th0 = jnp.array([ex.FIDUCIAL["omega_c_h2"], ex.FIDUCIAL["ln10As"]])
    data = tt(th0)
    sigma = data * jnp.sqrt(2.0 / (2.0 * ex.ELLS + 1.0))
    th1 = th0 * jnp.array([1.01, 1.002])

    def loglike(th):
        return -0.5 * jnp.sum(((tt(th) - data) / sigma) ** 2)
    g = np.asarray(jax.jit(jax.grad(loglike))(th1))
    J = np.asarray(jax.jacfwd(tt_bare)(th1))
    ref = -J.T @ np.asarray((tt_bare(th1) - data) / sigma ** 2)
    assert np.all(np.isfinite(g)) and np.max(np.abs(g - ref)) <= 1e-10 * np.max(np.abs(ref))
    with pytest.raises(Exception):
        jax.grad(lambda th: jnp.sum(tt_bare(th)))(th1)          # the bare function refuses jax.grad

    samples, _ = ex.run(num_warmup=3, num_samples=3, max_tree_depth=3)
    for name in ex.FIDUCIAL:
        s = np.asarray(samples[name])
        assert s.shape == (3,) and np.all(np.isfinite(s))
