"""Example 01 — CMB power spectra via the high-level API.

Workflow: set_params -> get_results -> get_cmb_power_spectra.
Computes unlensed and lensed TT/EE/TE/BB at the Planck 2018 fiducial cosmology
and saves an overlay plot.

    python examples/01_cmb_power_spectra.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gravitax


def main():
    # Planck 2018 flat LCDM. lens_potential_accuracy>0 turns on lensed spectra.
    pars = gravitax.set_params(
        H0=67.36, ombh2=0.02237, omch2=0.1200,
        tau=0.0544, ns=0.9649, As=2.1e-9,
        lmax=2500, lens_potential_accuracy=1,
    )
    print("Solving...")
    results = gravitax.get_results(pars)

    spec = results.get_cmb_power_spectra(CMB_unit="muK")
    # Each block is (lmax+1, 4) with columns [TT, EE, BB, TE].
    unlensed = spec["unlensed_scalar"]
    lensed = spec["total"]
    n_ell = unlensed.shape[0]
    ell = np.arange(n_ell)

    print(f"  Dl_TT^unlensed(220) = {unlensed[220, 0]:.2f} muK^2")
    print(f"  Dl_TT^lensed(220)   = {lensed[220, 0]:.2f} muK^2")
    print(f"  Dl_BB^lensed(100)   = {lensed[100, 2]:.4f} muK^2  (BB is lensing-only)")
    derived = results.get_derived_params()
    print(f"  100*theta_star = {derived['thetastar']:.4f}   z_star = {derived['zstar']:.1f}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    panels = [("TT", 0), ("EE", 1), ("TE", 3), ("BB", 2)]
    for ax, (name, col) in zip(axes.ravel(), panels):
        lo = 2
        ax.plot(ell[lo:], unlensed[lo:, col], label="unlensed", lw=1.0)
        ax.plot(ell[lo:], lensed[lo:, col], label="lensed", lw=1.0, alpha=0.8)
        ax.set_title(f"$D_\\ell^{{{name}}}$")
        ax.set_xlabel("$\\ell$")
        ax.set_ylabel("$\\mu K^2$")
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out = "example_01_cmb_power_spectra.png"
    fig.savefig(out, dpi=110)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
