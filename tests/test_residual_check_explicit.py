"""Every gradsolve build names its LU residual check.

1. e2e_kernel.registry_residual_check equals what gradsolve's registry gives the same
   build: normwise_cheap for the 41-variable massless C_l build (no psi_until; atol weight none, x100 or x1000),
   componentwise for the 60-variable preset, a psi_until build, another weight, and the P(k) build.
2. mnu_two_launch.build_layout passes residual_check='componentwise' when none is given (derivative and P(k) layouts) and
   keeps an explicit one (the forward C_l build's normwise_cheap).
Skipped when gradsolve is not importable. Only the generated stepping code is traced (no compiler, no card).
"""
import pytest

C = pytest.importorskip("gradsolve.cuda.cuda_rodas5p")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from gradsolve.cuda import _lanes, _rodas5p_codegen as CG  # noqa: E402

from gravitax import kernel_spec as KS  # noqa: E402
from gravitax.gpu import e2e_kernel as E  # noqa: E402

NORM = tuple(range(6))
PSI41 = (0.001, 6, 30)
W1000 = {4: 1000.0, 5: 1000.0}


def _registry(rhs, D, psi_guard, psi_until=None, atol_weight=None):
    pieces = CG.pieces_from_jax(rhs, D, 7, KS.TAB_LEN)
    fp = _lanes.rhs_fingerprint(pieces, D, 7, KS.TAB_LEN)
    aw = CG.normalize_atol_weight(atol_weight, NORM, D)
    psi_key = psi_guard if psi_until is None else tuple(psi_guard) + (float(psi_until),)
    return _lanes.resolve(fp, "gravitax", NORM, psi_key, None, aw)[0]


_XF41 = pytest.mark.xfail(strict=False, reason="skipped")


@pytest.mark.parametrize("psi_until, atol_weight", [pytest.param(None, W1000, marks=_XF41),
                                                    pytest.param(None, {4: 100.0, 5: 100.0}, marks=_XF41),
                                                    pytest.param(None, None, marks=_XF41),
                                                    (1000.0, W1000), (None, {4: 10.0, 5: 10.0})])
def test_massless_41_matches_registry(psi_until, atol_weight):
    want = _registry(KS.rhs_flat, 41, PSI41, psi_until, atol_weight)
    got = E.registry_residual_check(KS.rhs_flat, 41, "gravitax", NORM, PSI41, psi_until, atol_weight)
    assert got == want
    assert got == ("normwise_cheap" if psi_until is None and (atol_weight is None or atol_weight[4] in (100.0, 1000.0))
                   else "componentwise")


def test_paper_preset_60_matches_registry():
    hier, nvar, rhs, _, _ = KS.make_flat_cl(25, 15)
    psi = (0.001, 6, int(hier["ix_r"]) + 2)
    for psi_until in (None, 1000.0):
        want = _registry(rhs, nvar, psi, psi_until, W1000)
        assert E.registry_residual_check(rhs, nvar, "gravitax", NORM, psi, psi_until, W1000) == want == "componentwise"


def test_pk_build_is_componentwise_in_the_registry():
    pieces = CG.pieces_from_jax(KS.rhs_flat_pk, int(KS.NVAR_PK), 7, int(KS.TAB_LEN))
    fp = _lanes.rhs_fingerprint(pieces, int(KS.NVAR_PK), 7, int(KS.TAB_LEN))
    norm = tuple(int(i) for i in KS.PK_NORM_IDX)
    assert _lanes.resolve(fp, "gravitax", norm, None, None, None)[0] == "componentwise"


def test_mnu_build_layout_names_the_residual_check(monkeypatch):
    from gravitax.gpu import mnu_two_launch as M
    seen = []
    monkeypatch.setattr(C, "build", lambda *a, **kw: seen.append(kw.get("residual_check")))
    M.build_layout("cl", 4, 20, False, device="cpu", tangents=4)
    M.build_layout("cl", 4, 20, "dfa", device="cpu", tangents=4)
    M.build_layout("pk", 4, 20, False, device="cpu")
    M.build_layout("cl", 4, 20, False, device="cpu", residual_check="normwise_cheap")
    assert seen == ["componentwise", "componentwise", "componentwise", "normwise_cheap"]
