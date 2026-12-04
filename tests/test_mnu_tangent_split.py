"""mnu_e2e.run_split (the tangent kernels' direction split) against the all-direction tangent build: TwoLaunch on a
subset of the P(k) lane's k nodes, CPU build, B = 2, three massive states, rec='gpu', the five kernel directions, splits of 2 and 1 tangents.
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
    nt = 0

    def check(self):
        return {}


@pytest.mark.slow
def test_run_split_equals_all_direction_build(monkeypatch):
    real = ME._driver
    monkeypatch.setattr(ME, "_driver", lambda lane, opts, k, dev, tangents=0: _StubDrv() if tangents else
                        real(lane, opts, k, dev))
    th = {k: jnp.asarray(v, jnp.float64) for k, v in TH.items()}
    ms = ME.MassiveSpectra(3, lanes=("pk",), device="cpu", rec="gpu", pre_device="cpu")
    kd = ME.KDIRS
    pr, tan = ms.pre_tangents(th, kd)
    k = ms.k_pk
    sw = M.switch_set(k, ms.opts)
    assert sw.size
    idx = np.unique(np.array([0, int(sw[0]), int(sw[-1])]))
    j = jnp.asarray(idx)
    inp = ms.kernel_inputs("pk", pr["pk"])
    T = tan["pk"]
    inp = dict(inp, p=inp["p"][:, j], y0=inp["y0"][:, j], t0=inp["t0"][j], tau_switch=inp["tau_switch"][:, j],
               rtol=inp["rtol"][j], atol=inp["atol"][j])
    tin = dict(dtab=T["tab"], dp=T["p"][:, :, j], dy0=T["y0"][:, :, j], dsrc=T["src"], dt_save=T["t_save"])
    o5 = M.TwoLaunch("pk", ms.opts, k[idx], device="cpu", tangents=len(kd)).run(inp, tin)
    for ns in (2, 1):
        o = ME.run_split(M.TwoLaunch("pk", ms.opts, k[idx], device="cpu", tangents=ns), inp, tin, len(kd))
        for kk in ("S", "status1", "status2", "n_acc1", "n_rej1", "n_acc2", "n_rej2", "tstatus1", "tstatus2"):
            if o5.get(kk) is not None:
                assert np.array_equal(np.asarray(o5[kk]), np.asarray(o[kk])), (ns, kk)
        a, b = np.asarray(o5["dS"]), np.asarray(o["dS"])
        assert a.shape == b.shape
        for i in range(len(kd)):
            assert np.max(np.abs(a[i] - b[i])) <= 1e-12 * max(np.max(np.abs(a[i])), 1e-300), (ns, kd[i])