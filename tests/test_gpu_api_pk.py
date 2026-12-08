"""gravitax.gpu_api_pk: the options of the setting, the per-cosmology status, the returned dict and the argument checks (no GPU)."""
import numpy as np
import pytest

from gravitax import gpu_api as A
from gravitax import gpu_api_pk as M


def test_exported():
    import gravitax
    assert gravitax.gpu_pk_derivatives is M.gpu_pk_derivatives and gravitax.GPUPkDerivatives is M.GPUPkDerivatives
    assert M.SETTINGS == ("default_pk_derivatives",) and "default_pk_derivatives" in A._setting_files()
    assert "default_pk_derivatives" not in A.available_settings()          # gpu_spectra does not run it


@pytest.mark.parametrize("name", [s for s in A._setting_files() if s != "default_pk_derivatives"])
def test_other_settings_refused(name):
    with pytest.raises(ValueError, match="not available in this release"):
        M.GPUPkDerivatives(name)


def test_route_options_of_the_setting():
    o = M.route_options(A.setting_environment("default_pk_derivatives"))
    assert o == dict(factor=1.0, warp_bmax=16, block=128, warp_field="matvec")


@pytest.mark.parametrize("args", ["--factor 1 --nodes full --z0 --loopfree --lean", "--factor 1 --z0 --loopfree",
                                  "--factor 1 --nodes k5 --pre-rec jax --z0 --loopfree --lean", "--z0 --loopfree --lean --other 1"])
def test_other_options_are_not_available(args):
    with pytest.raises(ValueError, match="not available in this release"):
        M.route_options({"PKD_ARGS": args})


def test_cosmology_status():
    B, nk, nt = 3, 4, 3
    lane = np.zeros(B * nk, int); lane[nk + 1] = 2                       # cosmology 1, one mode
    ltan = np.zeros(nt * B * nk, int); ltan[(1 * B + 2) * nk] = 1          # direction 1, cosmology 2
    rec = np.zeros(B, int)
    rtan = np.zeros(nt * B, int); rtan[2 * B + 0] = 3                     # direction 2, cosmology 0
    assert M.cosmology_status(lane, ltan, rec, rtan, B, nt).tolist() == [1, 1, 1]
    assert M.cosmology_status(np.zeros(B * nk), np.zeros(nt * B * nk), np.zeros(B), np.zeros(nt * B), B, nt).tolist() == [0, 0, 0]


def test_assemble_output():
    k = np.geomspace(*M.K_OUT)
    pk, dpk = np.arange(2 * 400.0).reshape(2, 400), np.arange(5 * 2 * 400.0).reshape(5, 2, 400)
    out = M.assemble_output(k, pk, dpk, np.zeros(2, np.int64), "default_pk_derivatives")
    assert out["k"].shape == (400,) and out["z"].tolist() == [0.0] and out["pk"].shape == (2, 400)
    assert out["d_pk"].shape == (2, 5, 400) and np.array_equal(out["d_pk"][1, 3], dpk[3, 1])
    assert out["directions"] == ("omega_b_h2", "omega_c_h2", "h", "logA", "n_s") and out["setting"] == "default_pk_derivatives"


@pytest.mark.parametrize("kw", [dict(setting="default_derivatives"), dict(setting="default_pk_small"), dict(kernel_device="tpu")])
def test_unsupported_arguments(kw):
    with pytest.raises(ValueError, match="not available in this release"):
        M.GPUPkDerivatives(**kw)
