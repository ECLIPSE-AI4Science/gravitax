"""A zero-length launch 2 in the massive two-launch driver.

gravitax/gpu/mnu_two_launch.TwoLaunch, P(k) route, CPU build of gradsolve's per-thread Rodas5P with
derivatives. With k_fluid lowered to 0.002  node k = 0.002043 is in the driver's static switch set
(k >= k_fluid) but does not switch (31/k > tau0), so it gets a zero-length launch 2 (t0 = t1 = t_end, the z = 0 save).
Required:
  1. the merged dS is well defined at every save of every node, in every direction (the merge takes that save from launch 1);
  2. the driver's pattern rules hold (since  a zero-length launch 2 has an empty expected derivative window).
Skipped when gradsolve's CUDA-module package is not importable. Two small CPU builds.
"""
import numpy as np
import pytest

C = pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from gravitax.gpu import mnu_two_launch as M  # noqa: E402
from gravitax import kernel_spec as KS  # noqa: E402
from gravitax.background import compute_background  # noqa: E402

THETA = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544,
         "mnu": 0.06, "num_massive_nu": 1}
OPTS = dict(fluid="ncdmfa", trigger_ktau=31.0, k_fluid=0.002, n_q=4, l_max_nu=20)


def test_zero_length_launch2_tangents_merge_finite():
    tau0 = float(compute_background(KS._params(THETA))["tau0"])
    nodes = [0.002043, 0.002253, 31.0 / (tau0 - 20.0)]          # no switch; switch 3 % before tau0; 20 Mpc before
    arr, _ = KS.build_kernel_inputs_mnu_fast([THETA], lane="pk", opts=OPTS, k_nodes=nodes)
    assert not np.isfinite(arr["tau_switch"][0, 0]) and np.all(np.isfinite(arr["tau_switch"][0, 1:]))
    inp = dict(tab=arr["tab"], p=arr["p"], y0=arr["y0"], src_tab=arr["src_tab"], t_save=arr["tau_save"], t0=arr["t0"],
               t_end=arr["t_end"], tau_switch=arr["tau_switch"], rtol=arr["rtol"], atol=arr["atol"])
    NT = 2
    y0, p = np.asarray(arr["y0"]), np.asarray(arr["p"])
    dp = np.zeros((NT,) + p.shape)
    dp[1, ..., 7] = p[..., 7]                                       # direction 1: amnu (scaled)
    tan = dict(dy0=np.stack([y0, np.zeros_like(y0)]), dp=dp, dtab=np.zeros((NT,) + arr["tab"].shape),
               dsrc=np.zeros((NT,) + arr["src_tab"].shape), dt_save=None)
    with jax.default_device(jax.devices("cpu")[0]):
        drv = M.TwoLaunch("pk", OPTS, nodes, device="cpu", tangents=NT)
        assert 0 in drv.sw.tolist()                                  # node 0 is in the static switch set
        o = drv.run(inp, tan)
    assert int(np.asarray(o["n_acc2"])[0, drv.sw.tolist().index(0)]) == 0       # its launch 2 has zero steps
    dS = np.asarray(o["dS"])                                         # (NT, B, N_K, NS, NSRC), merged
    assert dS.shape[0] == NT
    assert np.all(np.isfinite(dS)), "unexpected merged dS: " + str(np.argwhere(~np.isfinite(dS))[:5].tolist())
    assert np.all(np.isfinite(np.asarray(o["S"])))
    summ = M.summarise(o)
    assert summ["ok"], summ
