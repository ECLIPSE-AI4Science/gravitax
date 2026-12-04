"""Unit tests of gravitax.lensing_corr (lensing implementation).

Single process, small sizes (lmax <= 64 except the d-table spot checks).
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax import lensing_corr as lc  # noqa: E402

TP = 2.0 * np.pi


def _ell(lmax):
    l = np.arange(lmax + 1, dtype=float)
    return l, l * (l + 1.0), (2 * l + 1) / (4 * np.pi)


def _toy_spectra(lmax, amp_psi=1.0e-6):
    """Smooth toy unlensed spectra (C_l, not D_l) and a toy C^psi giving sigma^2 ~ 1e-6."""
    l, L, pre = _ell(lmax)
    Ls = np.where(L > 0, L, 1.0)
    ctt = np.where(l >= 2, 1.0e3 / Ls * (1 + 0.5 * np.cos(l / 3.0)), 0.0)
    cee = np.where(l >= 2, 0.1 * ctt * (1 + 0.3 * np.sin(l / 2.0)), 0.0)
    cte = np.where(l >= 2, 0.3 * np.sqrt(ctt * cee) * np.cos(l / 4.0), 0.0)
    cpsi = np.where(l >= 2, amp_psi / Ls ** 2, 0.0)
    return [jnp.asarray(a) for a in (ctt, cee, cte, cpsi)]


@pytest.fixture(scope="module")
def setup():
    lmax, nth = 40, 96
    w, tabs = lc.get_tables(lmax, nth)
    ctt, cee, cte, cpsi = _toy_spectra(lmax)
    return dict(lmax=lmax, w=w, tabs=tabs, ctt=ctt, cee=cee, cte=cte, cpsi=cpsi)


# ---- 1. tables convention -------------------------------------------------------------
@pytest.mark.parametrize("name,l,ref", [
    ("d20", 2, 9.286422556363e-02), ("d13", 3, 1.410358771746e-01), ("d04", 4, 1.202526490495e-02),
    ("d2m4", 5, 1.351386663568e-03), ("d1m3", 6, 7.750164581896e-02),
    ("d4m4", 7, 3.404034957882e-04), ("d3m3", 3, 6.148723634508e-05)])
def test_d_table_values(name, l, ref):
    m, n = lc.PAIRS[name]
    t = lc.wigner_d_table(m, n, max(l, 8), np.array([np.cos(0.4)]))
    assert t[0, l] == pytest.approx(ref, rel=1e-10)


def test_d_high_l_and_low_l_forms():
    t = lc.wigner_d_table(1, -1, 1000, np.array([np.cos(0.01)]))
    assert t[0, 1000] == pytest.approx(2.545921339069e-01, rel=1e-10)
    b = 0.7
    x = np.array([np.cos(b)])
    assert lc.wigner_d_table(1, 1, 3, x)[0, 1] == pytest.approx((1 + np.cos(b)) / 2, rel=1e-14)
    assert lc.wigner_d_table(1, -1, 3, x)[0, 1] == pytest.approx((1 - np.cos(b)) / 2, rel=1e-14)
    assert lc.wigner_d_table(2, 0, 3, x)[0, 2] == pytest.approx(np.sqrt(6) / 4 * np.sin(b) ** 2, rel=1e-14)
    assert lc.wigner_d_table(1, 0, 3, x)[0, 1] == pytest.approx(-np.sin(b) / np.sqrt(2), rel=1e-14)


def test_d_symmetries_and_beta_zero():
    x = np.cos(np.array([0.0, 0.3, 1.2, 2.9]))
    for (m, n) in [(1, 3), (2, 0), (0, 4), (2, -4), (1, -1), (3, -3)]:
        t = lc.wigner_d_table(m, n, 12, x)
        tr = lc.wigner_d_table(n, m, 12, x)
        tm = lc.wigner_d_table(-n, -m, 12, x)
        assert np.allclose(t, (-1.0) ** (m - n) * tr, atol=1e-14)
        assert np.allclose(t, tm, atol=1e-14)
    for (m, n) in lc.PAIRS.values():
        t = lc.wigner_d_table(m, n, 12, np.array([1.0]))
        assert np.allclose(t[0], (1.0 if m == n else 0.0) * (np.arange(13) >= abs(m)), atol=1e-14)


def test_gauss_legendre_exact():
    x, w = lc.gauss_legendre_nodes(64)
    assert np.sum(w) == pytest.approx(2.0, rel=1e-14)
    assert np.sum(w * x ** 10) == pytest.approx(2.0 / 11, rel=1e-13)
    x, w = lc.gauss_legendre_nodes(32, xmin=np.cos(0.3))
    assert np.sum(w) == pytest.approx(1 - np.cos(0.3), rel=1e-14)


# ---- 2. deflection statistics ---------------------------------------------------------
def test_deflection_stats(setup):
    s, c = lc.deflection_stats(setup["tabs"], setup["cpsi"])
    s, c = np.asarray(s), np.asarray(c)
    assert np.all(s >= 0)
    assert np.all(np.abs(c) <= s + 1e-20)
    s2, c2 = lc.deflection_stats(setup["tabs"], 3.0 * setup["cpsi"])
    assert np.allclose(np.asarray(s2), 3 * s, rtol=1e-12, atol=0)        # round-off bound
    assert np.allclose(np.asarray(c2), 3 * c, rtol=1e-12, atol=1e-30)
    s0, c0 = lc.deflection_stats(lc.wigner_tables(setup["lmax"], np.array([1.0])), setup["cpsi"])
    assert abs(float(s0[0])) < 1e-20 and abs(float(c0[0])) < 1e-20


# ---- 3. zero lensing ------------------------------------------------------------------
def test_zero_lensing(setup):
    s = jnp.zeros_like(setup["w"])
    r = lc.corr_functions(setup["tabs"], setup["ctt"], setup["cee"], setup["cte"], s, s)
    for f in ("tt", "plus", "minus", "x"):
        assert np.all(np.asarray(r["dxi"][f]) == 0.0)
        assert np.array_equal(np.asarray(r["xi_lensed"][f]), np.asarray(r["xi"][f]))
    # unlensed forms of the inverse transform
    l, L, pre = _ell(setup["lmax"])
    d = {k: np.asarray(v) for k, v in setup["tabs"].items()}
    assert np.allclose(np.asarray(r["xi"]["tt"]), d["d00"] @ (pre * np.asarray(setup["ctt"])), rtol=1e-14)
    assert np.allclose(np.asarray(r["xi"]["plus"]), d["d22"] @ (pre * np.asarray(setup["cee"])), rtol=1e-14)
    assert np.allclose(np.asarray(r["xi"]["minus"]), d["d2m2"] @ (pre * np.asarray(setup["cee"])), rtol=1e-14)
    assert np.allclose(np.asarray(r["xi"]["x"]), d["d20"] @ (pre * np.asarray(setup["cte"])), rtol=1e-14)


def test_zero_lensing_entry_point():
    lmax = 30
    ell_range = np.arange(2, lmax + 1)
    ctt, cee, cte, _ = _toy_spectra(lmax)
    L = ell_range * (ell_range + 1.0)
    dl = lambda c: np.asarray(c)[2:] * L / TP
    out = lc.lensed_dl(ell_range, dl(ctt), dl(cee), dl(cte), np.zeros(len(ell_range)), lmax=lmax, ntheta=64)
    assert np.allclose(out["Dl_TT_lensed"], dl(ctt), rtol=1e-13)
    assert np.allclose(out["Dl_EE_lensed"], dl(cee), rtol=1e-13)
    assert np.allclose(out["Dl_TE_lensed"], dl(cte), rtol=1e-13, atol=1e-15)
    assert np.allclose(out["Dl_BB_lensed"], 0.0, atol=1e-14)


# ---- 4. zero separation ---------------------------------------------------------------
def test_zero_separation(setup):
    tabs0 = lc.wigner_tables(setup["lmax"], np.array([1.0]))
    s, c = lc.deflection_stats(tabs0, setup["cpsi"])
    r = lc.corr_functions(tabs0, setup["ctt"], setup["cee"], setup["cte"], s, c)
    assert float(r["xi_lensed"]["tt"][0]) == pytest.approx(float(r["xi"]["tt"][0]), rel=1e-14)
    assert float(r["xi_lensed"]["plus"][0]) == pytest.approx(float(r["xi"]["plus"][0]), rel=1e-14)
    assert abs(float(r["xi_lensed"]["minus"][0])) < 1e-14 * abs(float(r["xi"]["plus"][0]))
    assert abs(float(r["xi_lensed"]["x"][0])) < 1e-14 * abs(float(r["xi"]["tt"][0]))


# ---- 5. kernel reference values -------------------------------------------
_CASES = [
    (2, 0.3, 5e-7, 6e-8, [8.690004193807e-01, -1.291801520976e-06, 9.558347185090e-01, -4.779174778736e-07,
                          4.987109515785e-04, 3.650671735093e-09, 5.347983940973e-02, 1.194619404621e-08]),
    (10, 0.05, 3e-7, 7e-8, [9.324003976049e-01, -1.525536626101e-05, 9.348181038410e-01, -1.474353829640e-05,
                            1.908399815544e-04, 6.047390906574e-08, 3.330233291125e-02, 1.240508412425e-06]),
    (1500, 0.002, 1.5e-8, 4e-9, [-2.538791782072e-01, 6.511754703469e-03, -2.538783020602e-01, 6.511727987400e-03,
                                 1.310555180758e-01, -1.111645355418e-03, 4.776864843705e-01, -8.419786561443e-03]),
    (1500, 0.3, 5e-7, 6e-8, [-2.003645886371e-02, 1.759666254692e-02, -2.003743151372e-02, 1.759747964012e-02,
                             -1.999269050161e-02, 1.755758868806e-02, 2.002635333199e-02, -1.758761931543e-02]),
    (4000, 0.001, 5e-9, 1.5e-9, [-3.773480146176e-01, 1.976875841094e-02, -3.773480498172e-01, 1.976875632324e-02,
                                 2.725597665565e-01, -8.643815104379e-03, 3.490792079628e-01, -1.492492693205e-02]),
]


@pytest.mark.parametrize("l,b,s,c,ref", _CASES)
def test_kernel_regression(l, b, s, c, ref):
    tabs = lc.wigner_tables(l, np.array([np.cos(b)]))
    unit_cl = np.zeros(l + 1)
    unit_cl[l] = 4 * np.pi / (2 * l + 1)          # C_l = 1 with pre_l divided out
    unit_cl = jnp.asarray(unit_cl)
    r = lc.corr_functions(tabs, unit_cl, unit_cl, unit_cl, jnp.array([s]), jnp.array([c]))
    got = []
    for f in ("tt", "plus", "minus", "x"):
        got += [float(r["xi_lensed"][f][0]), float(r["dxi"][f][0])]
    tol = 1e-9 if l < 1500 else 1e-8
    assert np.allclose(got, ref, rtol=tol, atol=0)


def test_kernels_finite_low_l():
    for l in (0, 1, 2, 3):
        lm = max(l, 4)
        tabs = lc.wigner_tables(lm, np.array([np.cos(0.5)]))
        unit_cl = np.zeros(lm + 1)
        unit_cl[l] = 1.0
        unit_cl = jnp.asarray(unit_cl)
        for s, c in [(0.0, 0.0), (1e-6, 5e-7), (0.3, 0.2)]:
            r = lc.corr_functions(tabs, unit_cl, unit_cl, unit_cl, jnp.array([s]), jnp.array([c]))
            for f in ("tt", "plus", "minus", "x"):
                assert np.isfinite(float(r["dxi"][f][0]))


def test_cgl_first_order_switch():
    """Optional first-order C_gl terms: total power is conserved at zero separation."""
    lmax = 40
    tabs0 = lc.wigner_tables(lmax, np.array([1.0, np.cos(0.4)]), with_cgl=True)
    ctt, cee, cte, cpsi = _toy_spectra(lmax)
    s, c = lc.deflection_stats(tabs0, cpsi)
    _, L, pre = _ell(lmax)
    g = float(np.sum(pre * L * np.asarray(cpsi))) - s
    r = lc.corr_functions(tabs0, ctt, cee, cte, s, c, g=g)
    r0 = lc.corr_functions(tabs0, ctt, cee, cte, s, c)
    for f in ("tt", "plus", "minus", "x"):
        assert abs(float(r["dxi"][f][0])) < 1e-14 * float(np.max(np.abs(np.asarray(r["xi"][f])))) + 1e-300
        assert abs(float(r["dxi"][f][1] - r0["dxi"][f][1])) > 0       # the switch changes the result


# ---- 6/7. first and second order in C^psi ---------------------------------------------
def _rule_first_second(setup, which):
    """First and second derivative at eps = 0 written from the analytic expansion (independent of _ROWS)."""
    lmax = setup["lmax"]
    l, L, pre = _ell(lmax)
    d = {k: np.asarray(v) for k, v in setup["tabs"].items()}
    s1, c1 = [np.asarray(a) for a in lc.deflection_stats(setup["tabs"], setup["cpsi"])]
    sq = lambda v: np.sqrt(np.maximum(v, 0))
    g = lambda m: (l >= m).astype(float)
    ctt, cee, cte = (np.asarray(setup[k]) for k in ("ctt", "cee", "cte"))
    # rows (table, p, k, a, spectrum): exactly the tables of the module
    rows = {
        "tt": [("d00", 0, 0, 1 + 0 * L, ctt), ("d1m1", 1, 0, L / 2, ctt), ("d00", 2, 0, L ** 2 / 16, ctt),
               ("d2m2", 2, 2, L * (L - 2) / 16 * g(2), ctt)],
        "plus": [("d22", 0, 4, g(2), cee), ("d13", 1, 14 / 3, 0.5 * sq((L - 2) * (L - 6)) * g(3), cee),
                 ("d22", 2, 4, (L - 4) ** 2 / 16 * g(2), cee),
                 ("d04", 2, 6, sq(L * (L - 2) * (L - 6) * (L - 12)) / 16 * g(4), cee)],
        "minus": [("d2m2", 0, 4, g(2), cee), ("d1m1", 1, 8 / 3, (L - 2) / 4 * g(2), cee),
                  ("d3m3", 1, 20 / 3, (L - 6) / 4 * g(3), cee), ("d2m2", 2, 4, (L - 4) ** 2 / 16 * g(2), cee),
                  ("d00", 2, 2, L * (L - 2) / 32 * g(2), cee), ("d4m4", 2, 10, (L - 6) * (L - 12) / 32 * g(4), cee)],
        "x": [("d20", 0, 2, g(2), cte), ("d11", 1, 4 / 3, 0.25 * sq(L * (L - 2)) * g(2), cte),
              ("d1m3", 1, 10 / 3, 0.25 * sq(L * (L - 6)) * g(3), cte),
              ("d20", 2, 2, L * (3 * L - 10) / 32 * g(2), cte),
              ("d2m4", 2, 6, sq(L * (L - 2) * (L - 6) * (L - 12)) / 32 * g(4), cte)],
    }
    out1, out2 = {}, {}
    for f, rr in rows.items():
        t1 = np.zeros_like(s1)
        t2 = np.zeros_like(s1)
        for tab, p, k, a, C in rr:
            coef = pre * C * a
            if p == 0:
                t1 += d[tab] @ (coef * (-(L - k) / 2)) * s1
                t2 += d[tab] @ (coef * ((L - k) / 2) ** 2) * s1 ** 2
            elif p == 1:
                t1 += d[tab] @ coef * c1
                t2 += -c1 * s1 * (d[tab] @ (coef * (L - k)))
            else:
                t2 += 2 * c1 ** 2 * (d[tab] @ coef)
        out1[f], out2[f] = t1, t2
    return out1, out2


def test_first_and_second_derivative(setup):
    r1, r2 = _rule_first_second(setup, None)

    def dxi(eps):
        s, c = lc.deflection_stats(setup["tabs"], eps * setup["cpsi"])
        return lc.corr_functions(setup["tabs"], setup["ctt"], setup["cee"], setup["cte"], s, c)["dxi"]

    for f in ("tt", "plus", "minus", "x"):
        g1 = jax.jacfwd(lambda e: dxi(e)[f])(0.0)
        g2 = jax.jacfwd(jax.jacfwd(lambda e: dxi(e)[f]))(0.0)
        assert np.allclose(np.asarray(g1), r1[f], rtol=1e-11, atol=1e-13 * np.max(np.abs(r1[f]))), f
        assert np.allclose(np.asarray(g2), 2.0 * 0 + r2[f], rtol=1e-9, atol=1e-11 * np.max(np.abs(r2[f]))), f


def test_small_amplitude_scaling(setup):
    r1, r2 = _rule_first_second(setup, None)

    def rem(eps):
        s, c = lc.deflection_stats(setup["tabs"], eps * setup["cpsi"])
        dx = lc.corr_functions(setup["tabs"], setup["ctt"], setup["cee"], setup["cte"], s, c)["dxi"]["tt"]
        return np.asarray(dx) - eps * r1["tt"] - 0.5 * eps ** 2 * r2["tt"]

    # for the TT function the remainder is O(eps^3): ratio ~ 8 when eps doubles
    a, b = rem(0.01), rem(0.02)
    ratio = np.linalg.norm(b) / np.linalg.norm(a)
    assert 7.0 < ratio < 9.0


# ---- inverse transform and entry point ------------------------------------------------
def test_inverse_round_trip(setup):
    """xi (unlensed) -> C_l by the quadrature returns the input spectra."""
    s = jnp.zeros_like(setup["w"])
    r = lc.corr_functions(setup["tabs"], setup["ctt"], setup["cee"], setup["cte"], s, s)
    w, d = setup["w"], setup["tabs"]
    assert np.allclose(TP * (w * r["xi"]["tt"]) @ d["d00"], setup["ctt"], rtol=1e-12, atol=1e-12)
    assert np.allclose(TP * (w * r["xi"]["x"]) @ d["d20"], setup["cte"], rtol=1e-12, atol=1e-12)
    assert np.allclose(TP * (w * r["xi"]["plus"]) @ d["d22"], setup["cee"], rtol=1e-12, atol=1e-12)


def _entry_args(lmax=40):
    ell_range = np.arange(2, lmax + 1)
    ctt, cee, cte, cpsi = (np.asarray(a) for a in _toy_spectra(lmax))
    L = ell_range * (ell_range + 1.0)
    dl = lambda c: c[2:] * L / TP
    return ell_range, dl(ctt), dl(cee), dl(cte), cpsi[2:] * L ** 2 / TP


def test_entry_point_lensing_effects():
    ell_range, a, b, c, p = _entry_args()
    out = lc.lensed_dl(ell_range, a, b, c, p, lmax=40, ntheta=128)
    assert set(out) == {"Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed"}
    assert all(v.shape == ell_range.shape for v in out.values())
    assert np.all(np.isfinite(np.concatenate(list(out.values()))))
    # lensing smooths and creates BB from E; total TT power over 2l+1-weighted C_l: finite change
    assert np.max(np.abs(out["Dl_BB_lensed"])) > 0
    x000 = lc.lensed_dl(ell_range, a, b, c, p, lmax=40, ntheta=128, exponents="x000")
    assert np.allclose(x000["Dl_TT_lensed"], out["Dl_TT_lensed"], rtol=2e-3)


def test_beta_block_and_vmap():
    ell_range, a, b, c, p = _entry_args()
    base = lc.lensed_dl(ell_range, a, b, c, p, lmax=40, ntheta=128)
    blk = lc.lensed_dl(ell_range, a, b, c, p, lmax=40, ntheta=128, beta_block=32)
    for k in base:
        assert np.allclose(base[k], blk[k], rtol=1e-12, atol=1e-16)
    w, tabs = lc.get_tables(40, 128)
    pad = lambda v: jnp.zeros(41).at[2:].set(v)
    batch = jnp.stack([1.0 * pad(p), 1.5 * pad(p)])
    f = jax.vmap(lambda pp: lc.lensed_dl_from_tables(tabs, w, pad(a), pad(b), pad(c), pp)["tt"])
    res = f(batch)
    assert np.allclose(res[0][2:], base["Dl_TT_lensed"], rtol=1e-12)
    single = lc.lensed_dl(ell_range, a, b, c, 1.5 * p, lmax=40, ntheta=128)["Dl_TT_lensed"]
    assert np.allclose(res[1][2:], single, rtol=1e-12)


def test_jit_jacfwd_vjp():
    ell_range, a, b, c, p = _entry_args(30)
    w, tabs = lc.get_tables(30, 64)
    pad = lambda v: jnp.zeros(31).at[2:].set(v)

    def f(theta):
        # a one-parameter family: amplitude of C^psi and of the TT spectrum
        out = lc.lensed_dl_from_tables(tabs, w, theta[1] * pad(a), pad(b), pad(c), theta[0] * pad(p))
        return out["tt"][2:]

    th = jnp.array([1.0, 1.0])
    j = jax.jit(jax.jacfwd(f))(th)
    assert np.all(np.isfinite(np.asarray(j)))
    val, vjp = jax.vjp(f, th)
    ct = jnp.asarray(np.linspace(0.5, 1.5, len(ell_range)))
    g = vjp(ct)[0]
    assert np.allclose(np.asarray(g), np.asarray(j).T @ np.asarray(ct), rtol=1e-10)
    h = 1e-6
    fd = (f(th + h * jnp.array([1.0, 0])) - f(th - h * jnp.array([1.0, 0]))) / (2 * h)
    assert np.allclose(np.asarray(j[:, 0]), np.asarray(fd), rtol=1e-6, atol=1e-6 * np.max(np.abs(fd)))
    # differentiating the user entry point as well
    g2 = jax.jacfwd(lambda q: lc.lensed_dl(ell_range, a, b, c, q * p, lmax=30, ntheta=64)["Dl_BB_lensed"])(1.0)
    assert np.all(np.isfinite(np.asarray(g2)))