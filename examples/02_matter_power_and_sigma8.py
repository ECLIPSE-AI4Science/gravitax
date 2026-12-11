"""Example 02 — matter power spectrum P(k) and sigma_8.

Computes the linear matter power spectrum at z=0 and the derived sigma_8 at the
Planck 2018 fiducial cosmology with compute_pk's performance preset, and saves a
log-log plot.

    python examples/02_matter_power_and_sigma8.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gravitax.params import CosmologicalParams
from gravitax.background import compute_background
from gravitax.thermodynamics import compute_thermodynamics
from gravitax.power_spectrum import compute_pk, sigma8, PK_PERFORMANCE_RECOMB_SPLIT


def main():
    params = CosmologicalParams().to_dict()  # Planck 2018 fiducial
    bg = compute_background(params=params)
    # the thermodynamics that compute_pk's performance preset takes
    thermo = compute_thermodynamics(bg=bg, params=params, recomb_split=PK_PERFORMANCE_RECOMB_SPLIT)

    print("Computing P(k)...")
    pk = compute_pk(bg, thermo, params, precision="performance")   # dict: 'k' (Mpc^-1), 'P_k' (n_z, n_k)
    k = np.asarray(pk["k"])
    p_z0 = np.asarray(pk["P_k"])[0]       # z = 0

    s8 = float(sigma8(pk["k"], pk["P_k"][0], params["h"]))
    print(f"  sigma_8 = {s8:.5f}")
    print(f"  P(k=0.1) = {np.interp(0.1, k, p_z0):.1f} Mpc^3")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(k, p_z0, lw=1.2)
    ax.set_xlabel("$k$  [Mpc$^{-1}$]")
    ax.set_ylabel("$P(k)$  [Mpc$^3$]")
    ax.set_title(f"Linear matter power spectrum (z=0), $\\sigma_8$ = {s8:.4f}")
    fig.tight_layout()
    out = "example_02_matter_power.png"
    fig.savefig(out, dpi=110)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
