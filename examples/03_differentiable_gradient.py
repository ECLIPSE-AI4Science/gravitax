"""Example 03 — CMB derivatives by automatic differentiation.

The pipeline (background -> recombination -> perturbation ODE -> source
functions -> line-of-sight integration -> C_ell assembly) is differentiated with
jax.jacfwd. Here we take the derivative of a TT summary statistic with respect to
the cold dark matter density omega_c h^2, and check it against a central finite
difference of the same model.

compute_cls is differentiated on grids fixed at a reference cosmology: the
output time grid, the fine wavenumber grid and the range of the Bessel tables are
computed once and passed as keywords. The reduced grid keeps this demo short.
Automatic differentiation is exact for the spectra computed on this grid, as the
finite-difference check shows. For analysis, use the default grids.

    python examples/03_differentiable_gradient.py
"""
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.assembly import compute_cls
from gravitax.grids import place_k_nodes, place_tau_nodes

FIXED = {"N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245,
         "k_pivot": 0.05, "ell_max": 2500, "mnu": 0.0, "n_run": 0.0}
FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736,
       "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}

# The reduced grid of this demo (see the docstring).
N_K_ODE, N_K_FINE, N_TAU = 24, 256, 256
# Spacing in x of the tabulated spherical Bessel functions; coarser than the default of compute_cls (0.01), which
# keeps the tables small.
BESSEL_DX = 0.1
# The wavenumber range of compute_cls's default ODE nodes (Chebyshev nodes in ln k from 1e-5 to 0.5 / Mpc).
K_MIN, K_MAX = 1e-5, 0.5


def make_params(omega_c_h2):
    p = dict(FID); p["omega_c_h2"] = omega_c_h2; p.update(FIXED)
    return p


def build_grids():
    """The grids compute_cls integrates on, computed once at the fiducial cosmology and held fixed: the output
    time grid, the fine wavenumber grid of the line-of-sight integral and the range of the Bessel tables. The
    ODE wavenumbers are left to compute_cls (its default nodes do not depend on the cosmology)."""
    p0 = {k: float(v) for k, v in make_params(FID["omega_c_h2"]).items()}
    bg0 = compute_background(p0)
    th0 = compute_thermodynamics(bg0, p0)
    k_fine = place_k_nodes(purpose="envelope", n_nodes=N_K_FINE, bg=bg0, thermo=th0, params=p0,
                           k_range=(K_MIN, K_MAX))
    tau_out = place_tau_nodes(n_nodes=N_TAU, k_top=K_MAX, bg=bg0, thermo=th0,
                              tau_range=(1.0, bg0["tau0"] - 1))
    bessel_xmax = float(k_fine[-1]) * (float(bg0["tau0"]) - float(tau_out[0])) + 2.0
    return dict(z_re=float(th0["z_reion"]),
                grids=dict(N_k_ode=N_K_ODE, k_fine=k_fine, tau_out=tau_out, bessel_xmax=bessel_xmax,
                           bessel_dx=BESSEL_DX))


def main():
    s = build_grids()

    def summary(omega_c_h2):
        p = make_params(omega_c_h2)
        bg = compute_background(params=p)
        thermo = compute_thermodynamics(bg, p, z_re_fixed=s["z_re"])
        out = compute_cls(bg, thermo, p, **s["grids"])
        return jnp.sum(out["Dl_TT"])

    x0 = FID["omega_c_h2"]

    print("Autodiff derivative...")
    t0 = time.perf_counter()
    d_ad = float(jax.jacfwd(summary)(x0))
    print(f"  d(sum Dl_TT)/d(omega_c h^2) = {d_ad:+.6e}   ({time.perf_counter() - t0:.1f}s)")

    print("Central finite difference of the same model...")
    eps = x0 * 1e-4
    d_fd = float((summary(x0 + eps) - summary(x0 - eps)) / (2 * eps))
    print(f"  d(sum Dl_TT)/d(omega_c h^2) = {d_fd:+.6e}")

    rel = abs(d_ad - d_fd) / abs(d_fd)
    print(f"\n  relative agreement |AD - FD| / |FD| = {rel:.2e}")
    # A central difference of a model on fixed grids carries a small error of its own; the check allows for it.
    assert rel < 5e-3, "autodiff and finite differences disagree"
    print("  OK — autodiff matches finite differences.")


if __name__ == "__main__":
    main()
