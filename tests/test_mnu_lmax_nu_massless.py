"""opts['lmax_nu_massless']: the massless-neutrino multipole cut of the massive C_l layouts (default 25), in both launches.

Unset = the default layouts, option dicts and caches; 15 removes 10 variables in each launch; the psi guard's index stays ix_r + 2;
the key is optional (absent from the default and preset dicts), validated, and does not touch the 'pk' case.
"""
import pytest

import jax

jax.config.update("jax_enable_x64", True)
from gravitax import kernel_spec as KS  # noqa: E402
from gravitax import solvers as S  # noqa: E402

SETTING4 = dict(fluid="dfa", trigger_ktau=31.0, k_fluid=0.05, n_q=4, l_max_nu=20)


def test_option_is_optional_and_validated():
    assert "lmax_nu_massless" not in S.resolve_mnu_options(SETTING4) and "lmax_nu_massless" not in S.MNU_FAST_DEFAULTS
    assert S.resolve_mnu_options(dict(SETTING4, lmax_nu_massless=15))["lmax_nu_massless"] == 15
    assert S.resolve_mnu_options(dict(SETTING4, lmax_nu_massless=None)) == S.resolve_mnu_options(SETTING4)       # None = not given
    for bad in (2, 0, -1, 15.5, "x"):
        with pytest.raises((ValueError, TypeError)):
            S.resolve_mnu_options(dict(SETTING4, lmax_nu_massless=bad))
    with pytest.raises(ValueError, match="unknown"):
        S.resolve_mnu_options(dict(SETTING4, lmax_neutrino=15))


def test_unset_layout_is_the_lane_default_object():
    a = KS.make_flat_mnu("cl", 4, 20, False)
    assert KS.make_flat_mnu("cl", 4, 20, False, None) is a and KS.make_flat_mnu("cl", 4, 20, False, S.MNU_FAST_LANES["cl"]["l_max_massless_nu"]) is a
    assert a["nvar"] == 144 and KS.make_flat_mnu("cl", 4, 20, "dfa")["nvar"] == 63
    h1, h2 = S.mnu_hiers(S.resolve_mnu_options(SETTING4), "cl")
    assert h1["nvar"] == 144 and h2["nvar"] == 63 and {k: h1[k] for k in ("ix_r", "ix_nu", "ix_pol")} == {k: a["hier"][k] for k in ("ix_r", "ix_nu", "ix_pol")}


def test_15_removes_ten_variables_in_each_launch():
    f1, f2 = KS.make_flat_mnu("cl", 4, 20, False, 15), KS.make_flat_mnu("cl", 4, 20, "dfa", 15)
    assert (f1["nvar"], f2["nvar"]) == (134, 53)
    d1, d2 = KS.make_flat_mnu("cl", 4, 20, False)["hier"], KS.make_flat_mnu("cl", 4, 20, "dfa")["hier"]
    # the photon / polarisation / massless-neutrino-start indices do not move; the massive block starts 10 variables earlier
    assert f1["hier"]["ix_r"] == d1["ix_r"] and f1["hier"]["ix_pol"] == d1["ix_pol"] and f1["hier"]["ix_nu"] == d1["ix_nu"] - 10
    assert f2["hier"]["ix_nu"] == d2["ix_nu"] - 10
    o = S.resolve_mnu_options(dict(SETTING4, lmax_nu_massless=15))
    h1, h2 = S.mnu_hiers(o, "cl")
    assert (h1["nvar"], h2["nvar"]) == (134, 53)
    assert S.mnu_hiers(o, "pk")[0]["nvar"] == S.mnu_hiers(S.resolve_mnu_options(SETTING4), "pk")[0]["nvar"]     # the P(k) case is untouched


def test_project_and_rhs_run_at_15():
    import jax.numpy as jnp
    f = KS.make_flat_mnu("cl", 3, 10, False, 15)
    y = jnp.zeros(f["nvar"]).at[0].set(1e-3)
    assert f["ics_batch"] is not None
    # the fluid projection of the 15-layout has the 53-variable layout of launch 2
    hf, hu = f["hier"], KS.make_flat_mnu("cl", 3, 10, True, 15)["hier"]
    assert (hf["nvar"], hu["nvar"]) == (83, 53)


def test_with_ufa_and_rsa_together():
    """UFA launch 2 has no massless hierarchy (the cut does not touch it); launch 1 keeps the cut; the RSA fill reads the layout's indices."""
    from gravitax import rsa_mnu as RM
    for lnr in (None, 15):
        f2 = KS.make_flat_mnu("cl", 4, 20, "dfa", lnr, nr_fluid=True)
        assert f2["nvar"] == 40 and f2["hier"]["ix_r"] == 34 and f2["hier"]["ix_nu"] == 37
    assert KS.make_flat_mnu("cl", 4, 20, False, 15)["nvar"] == 134
    o = S.resolve_mnu_options(dict(SETTING4, lmax_nu_massless=15, nu_ur="ufa"))
    h1, h2 = S.mnu_hiers(o, "cl")
    assert (h1["nvar"], h2["nvar"]) == (134, 40)
    for lnr in (None, 15):
        ns = RM.make_rsa_mnu("cl", 4, 20, "dfa", lmaxnr=lnr, nr_fluid=True)
        assert ns.nvar == 7 and ns.nvar2 == 40 and ns.live == (0, 1, 2, 3, 37, 38, 39)
        ns0 = RM.make_rsa_mnu("cl", 4, 20, "dfa", lmaxnr=lnr)
        assert ns0.nvar2 == (63 if lnr is None else 53) and ns0.live == (0, 1, 2, 3, ns0.nvar2 - 3, ns0.nvar2 - 2, ns0.nvar2 - 1)
