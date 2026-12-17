"""Example 03 — exact CMB derivatives via autodiff.

The whole pipeline (background -> recombination -> perturbation ODE -> source
functions -> line-of-sight integration -> C_ell assembly) is differentiable.
Here we take an EXACT derivative of a TT summary statistic with respect to the
cold dark matter density omega_c h^2 using autodiff, and
check it against a central finite difference of the same model.

Uses a reduced grid for a quick demo.

    python examples/03_differentiable_gradient.py
"""
import time
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics, solve_recombination_history
from gravitax.assembly import compute_cls
from gravitax.grids import place_k_nodes, place_tau_nodes

FIXED = {"N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245,
         "k_pivot": 0.05, "ell_max": 2500, "mnu": 0.0, "n_run": 0.0}
FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736,
       "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}

# Reduced grid for a fast demo.
N_K_ODE, N_K_FINE, N_TAU = 24, 256, 256


def make_params(omega_c_h2):
    p = dict(FID); p["omega_c_h2"] = omega_c_h2; p.update(FIXED)
    return p


def build_scaffolding():
    """Recombination and grids are computed at the fiducial cosmology and held
    at the fiducial cosmology."""
    p0 = {k: float(v) for k, v in make_params(FID["omega_c_h2"]).items()}
    bg0 = compute_background(p0)
    recomb = solve_recombination_history(bg0, p0)
    th0 = compute_thermodynamics(bg0, p0)
    z_re = float(th0["z_reion"])
    k_arr = place_k_nodes(purpose="acoustic", n_nodes=N_K_ODE, bg=bg0, thermo=th0, params=p0)
    k_lo, k_hi = k_arr[0], k_arr[-1]
    k_fine = place_k_nodes(
            purpose="envelope",
            n_nodes=N_K_FINE,
            bg=bg0,
            thermo=th0,
            params=p0,
            k_range=(k_lo, k_hi))
    tau_out = place_tau_nodes(
            n_nodes=N_TAU,
            k_top=k_arr[-1],
            bg=bg0,
            thermo=th0,
            tau_range=(1.0, bg0["tau0"] - 1))
    bessel_xmax = float(k_fine[-1]) * (float(bg0["tau0"]) - float(tau_out[0])) + 2.0
    return dict(recomb=recomb, z_re=z_re, k_arr=k_arr, k_fine=k_fine,
                tau_out=tau_out, bessel_xmax=bessel_xmax)


def main():
    s = build_scaffolding()

    def summary(omega_c_h2):
        p = make_params(omega_c_h2)
        bg = compute_background(params=p)
        thermo = compute_thermodynamics(bg, p, recomb_data=s["recomb"],
                                        z_re_fixed=s["z_re"])
        out = compute_cls(bg, thermo, p, k_arr=s["k_arr"], k_fine=s["k_fine"],
                          tau_out=s["tau_out"], bessel_xmax=s["bessel_xmax"],
                          solver="rodas5")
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
    assert rel < 1e-3, "autodiff and finite differences disagree"
    print("  OK — autodiff matches finite differences.")


if __name__ == "__main__":
    main()
