r"""Symbolic check of the adiabatic initial-condition series against the synchronous-gauge equations.

The growing adiabatic mode of Ma & Bertschinger 1995 (their eq. 96) is expanded in powers
of x = k tau and of omega tau, where the scale factor is a(tau) = a_rad tau (1 + omega tau/4) and
omega = (grho_b + grho_c)/sqrt(3 grho_rad). The equations used are the synchronous-gauge Einstein constraints
(their eq. 21a, 21b) and the density and velocity equations of CDM, baryons, photons (tight coupling, no photon
shear) and massless neutrinos (density, velocity, shear). Each unknown is a polynomial in tau whose coefficients are
solved for order by order: lowest order in k for each equation, zeroth and first order in omega.

What this file pins down:

* every leading coefficient the code uses (x^2 for the densities, the neutrino shear and eta, x^3 for the heat fluxes
  and the octupole) is the solution of the equations;
* the omega tau coefficients the code keeps on delta_gamma (and delta_nu, delta_b, delta_c) and on the neutrino
  shear are the solution of the equations.
"""
import numpy as np
import pytest

sp = pytest.importorskip("sympy")

import jax
jax.config.update("jax_enable_x64", True)

from gravitax import perturbations as P

AMP = -0.5     # normalisation constant C


@pytest.fixture(scope="module")
def series():
    t, k, w, Rn, fb, A, C = sp.symbols("t k w Rn fb A C", positive=True)
    unknowns = []

    def poly(prefix, terms):
        expr = 0
        for (pk, pt, pw) in terms:
            s = sp.Symbol(f"{prefix}_{pk}{pt}{pw}")
            unknowns.append(s)
            expr += s * k ** pk * t ** pt * w ** pw
        return expr

    h = poly("h", [(2, 2, 0), (2, 3, 1)])
    eta = 2 * C + poly("e", [(2, 2, 0), (2, 3, 1)])
    dg = poly("dg", [(2, 2, 0), (2, 3, 1)])
    th = poly("th", [(4, 3, 0), (4, 4, 1)])           # theta_gamma = theta_b (tight coupling)
    dn = poly("dn", [(2, 2, 0), (2, 3, 1)])
    thn = poly("thn", [(4, 3, 0), (4, 4, 1)])
    sg = poly("sg", [(2, 2, 0), (2, 3, 1)])
    dc = poly("dc", [(2, 2, 0), (2, 3, 1)])
    db = poly("db", [(2, 2, 0), (2, 3, 1)])

    a = A * t * (1 + w * t / 4)
    H = 1 / t + w / 4                                  # conformal Hubble rate to first order in omega
    wb, wc = fb * w, (1 - fb) * w
    rho_g = 3 * A ** 2 * (1 - Rn) / a ** 2             # 8 pi G a^2 rho, per species
    rho_n = 3 * A ** 2 * Rn / a ** 2
    rho_c = 3 * A * wc / a
    rho_b = 3 * A * wb / a
    drho_tot = rho_g * dg + rho_n * dn + rho_c * dc + rho_b * db
    dgth = sp.Rational(4, 3) * rho_g * th + sp.Rational(4, 3) * rho_n * thn + rho_b * th
    inv_R = sp.Rational(3, 4) * rho_b / rho_g          # photon-baryon momentum sharing, 3 rho_b / (4 rho_gamma)
    d = sp.diff
    R = sp.Rational
    equations = [
        k ** 2 * eta - H * d(h, t) / 2 + drho_tot / 2,                     # Hamiltonian constraint
        k ** 2 * d(eta, t) - dgth / 2,                                  # momentum constraint
        d(dg, t) + R(4, 3) * th + R(2, 3) * d(h, t),                    # photon density
        (1 + inv_R) * d(th, t) - k ** 2 * dg / 4 + inv_R * H * th,      # tight-coupled photon-baryon velocity
        d(dc, t) + d(h, t) / 2,                                         # CDM density
        d(db, t) + th + d(h, t) / 2,                                    # baryon density
        d(dn, t) + R(4, 3) * thn + R(2, 3) * d(h, t),                   # neutrino density
        d(thn, t) - k ** 2 * (dn / 4 - sg),                             # neutrino velocity
        d(sg, t) - R(2, 15) * (2 * thn + d(h, t) + 6 * d(eta, t)),      # neutrino shear
    ]
    conditions = []
    for e in equations:
        e = sp.expand(sp.series(sp.expand(e), w, 0, 2).removeO())
        pmin = min(sp.Poly(m, k).degree() if m.has(k) else 0 for m in sp.Add.make_args(e))
        ek = e.coeff(k, pmin) if pmin > 0 else e.subs(k, 0)
        for pw in (0, 1):
            ew = sp.expand(ek.coeff(w, pw)) if pw > 0 else sp.expand(ek.subs(w, 0))
            conditions.extend(sp.collect(ew, t, evaluate=False).values())
    solutions = sp.solve(conditions, unknowns, dict=True)
    assert len(solutions) == 1
    sol = {str(u): sp.simplify(solutions[0].get(u, u).subs(C, AMP)) for u in unknowns}
    return sol, Rn, fb


R_NU_VALUES = (0.0, 0.2271, 0.4)
FB_VALUES = (0.1, 0.16, 0.3)


def _val(expr, Rn, fb, r, f):
    return float(sp.sympify(expr).subs({Rn: r, fb: f}))


@pytest.mark.parametrize("r_nu", R_NU_VALUES)
@pytest.mark.parametrize("omega_tau", [0.0, 1e-3])
def test_code_series_matches_equations(series, r_nu, omega_tau):
    sol, Rn, fb = series
    x = 1e-3
    delta_g, q_g, q_nu, pi_nu, f_nu3, eta = (float(v) for v in P._rad_era_adiabatic_mode(1.0, x, omega_tau, r_nu, 1.0))
    f = 0.16                                     # the baryon fraction does not enter the terms compared here
    v = lambda name: _val(sol[name], Rn, fb, r_nu, f)

    # photon density: x^2 and the omega tau coefficient
    np.testing.assert_allclose(delta_g, x ** 2 * (v("dg_220") + v("dg_231") * omega_tau), rtol=1e-12)
    # neutrino shear: x^2 and the omega tau coefficient (pi_nu = 2 sigma_nu)
    np.testing.assert_allclose(pi_nu, 2 * x ** 2 * (v("sg_220") + v("sg_231") * omega_tau), rtol=1e-12)
    # leading heat fluxes: q = 4 theta/(3k) with theta = k^4 tau^3 coefficient -> k x^3
    if omega_tau == 0.0:
        np.testing.assert_allclose(q_g, 4.0 / 3.0 * v("th_430") * x ** 3, rtol=1e-12)
        np.testing.assert_allclose(q_nu, 4.0 / 3.0 * v("thn_430") * x ** 3, rtol=1e-12)
    # eta: the omega = 0 series at any omega tau
    np.testing.assert_allclose(eta, 2 * AMP + v("e_220") * x ** 2, rtol=1e-13)


@pytest.mark.parametrize("r_nu", R_NU_VALUES)
def test_octupole_follows_from_the_shear(series, r_nu):
    """F_3' = (3k/7) F_2 - (4k/7) F_4 with F_4 higher order in x: F_3 = (3k/7) integral of F_2 dtau."""
    sol, Rn, fb = series
    x = 1e-3
    _, _, _, pi_nu, f_nu3, _ = (float(v) for v in P._rad_era_adiabatic_mode(1.0, x, 0.0, r_nu, 1.0))
    # F_2 = pi_nu = c2 x^2  ->  F_3 = (3/7) c2 x^3 / 3
    np.testing.assert_allclose(f_nu3, (3.0 / 7.0) * pi_nu * x / 3.0, rtol=1e-12)


@pytest.mark.parametrize("r_nu", R_NU_VALUES)
def test_matter_densities_share_the_photon_factor(series, r_nu):
    sol, Rn, fb = series
    for name in ("dc", "db"):
        for tag in ("220", "231"):
            np.testing.assert_allclose(_val(sol[f"{name}_{tag}"], Rn, fb, r_nu, 0.16),
                                       0.75 * _val(sol[f"dg_{tag}"], Rn, fb, r_nu, 0.16), rtol=1e-12)
    for tag in ("220", "231"):
        np.testing.assert_allclose(_val(sol[f"dn_{tag}"], Rn, fb, r_nu, 0.16),
                                   _val(sol[f"dg_{tag}"], Rn, fb, r_nu, 0.16), rtol=1e-12)