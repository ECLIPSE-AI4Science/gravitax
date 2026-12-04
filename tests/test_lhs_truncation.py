"""lhs_cosmologies rows nest up to n = 8."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from gravitax.gpu.cosmo_pool import lhs_cosmologies  # noqa: E402


@pytest.mark.parametrize("m,n", [(1, 8), (4, 8), (5, 8)])
def test_rows_nest_up_to_eight(m, n):
    a, b = lhs_cosmologies(n=m, seed=137), lhs_cosmologies(n=n, seed=137)
    for k in ("omega_b_h2", "omega_c_h2", "h", "n_s", "A_s", "tau_reion"):
        assert np.array_equal(a[k], b[k][:m]), k


@pytest.mark.parametrize("m,n", [(8, 16), (1, 1860)])
def test_rows_do_not_nest_above_eight(m, n):
    a, b = lhs_cosmologies(n=m, seed=137), lhs_cosmologies(n=n, seed=137)
    assert not np.array_equal(a["h"], b["h"][:m]), "lhs_cosmologies nesting changed"