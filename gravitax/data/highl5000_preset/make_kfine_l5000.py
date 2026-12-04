"""Fine-k grid for the l <= 5000 setting: the preset grid (k_fine_box.npy) with its spacing
capped at CAP = pi / (PMIN * chi_star_max), so that the oscillation exp(2 i k chi_star) of |Delta_l(k)|^2 has at least PMIN points
per period pi / chi_star for every chi_star of the prior box, from the k where the preset's spacing first reaches CAP up to the
top node (0.5).

Rule: the preset's points are kept verbatim up to and including the first point k_c where the preset spacing reaches CAP (the
preset spacing grows smoothly through CAP there, so there is no jump), then uniform spacing (top - k_c) / n <= CAP, n =
ceil((top - k_c) / CAP), to the top node. The first and last points equal the preset's. chi_star_max = tau0_max - tau_star_min of the prior box (box_grids.json, an upper bound on tau0 - tau_star).
Selected through E2E_KFINE_FILE=<OUT_NPY>; the preset file is not touched.

usage: make_kfine_l5000.py PRESET_DIR OUT_NPY [PMIN=4] [KTOP]
   KTOP (> 0.5, optional; for E2E_KTOP): the grid above is kept verbatim to the preset's
   top 0.5 and continued with uniform spacing (KTOP - 0.5) / ceil((KTOP - 0.5) / CAP) <= CAP to KTOP (the new top k node).
   Without KTOP the output is unchanged.
   The script prints the cap, the point counts and the worst points per period for the chosen PMIN."""
import json, os, sys
import numpy as np

P, out = sys.argv[1], sys.argv[2]
PMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
KTOP = float(sys.argv[4]) if len(sys.argv) > 4 else None
kf0 = np.load(os.path.join(P, "k_fine_box.npy"))
box = json.load(open(os.path.join(P, "box_grids.json")))
chi_max = box["chi"]["tau0_max"] - box["scalar_ranges_build"]["tau_star"][0]
chi_min = box["chi"]["tau0_min"] - box["scalar_ranges_build"]["tau_star"][1]
cap = np.pi / (PMIN * chi_max)
d0 = np.diff(kf0)
c = int(np.argmax(d0 >= cap))                     # first preset interval at or above the cap; keep points 0..c
assert d0[c] >= cap and np.all(d0[:c] < cap), "This configuration is not available in this release."
top = float(kf0[-1])
n = int(np.ceil((top - kf0[c]) / cap))
body = kf0[c] + (top - kf0[c]) * np.arange(1, n + 1) / n
k = np.concatenate([kf0[:c + 1], body])
k[-1] = top                                       # exactly the preset's top node
d = np.diff(k)
assert np.all(d > 0) and k[0] == kf0[0] and k[-1] == kf0[-1] and np.array_equal(k[:c + 1], kf0[:c + 1])
assert d[c:].max() <= cap * (1 + 1e-12)
if KTOP is not None:
    assert KTOP > top, (KTOP, top)
    m = int(np.ceil((KTOP - top) / cap))
    ext = top + (KTOP - top) * np.arange(1, m + 1) / m
    ext[-1] = KTOP
    k = np.concatenate([k, ext]); d = np.diff(k)
    assert np.all(d > 0) and d[-m:].max() <= cap * (1 + 1e-12)
np.save(out, k)
per = lambda chi, i: np.pi / (chi * d[i])          # noqa: E731  points per period at interval i
worst = min(per(chi_max, i) for i in range(d.size))
print(json.dumps(dict(out=out, pmin=PMIN, ktop=KTOP, top=float(k[-1]), chi_star_max=chi_max, chi_star_min=chi_min, cap=cap, k_c=float(kf0[c]), n_preset_kept=c + 1,
                      n_uniform=n, h_uniform=float(d[-1]), jump_ratio_at_k_c=float(d[c] / d0[c - 1]), N=int(k.size), N_preset=int(kf0.size),
                      extra=int(k.size - kf0.size), extra_pct=round(100 * (k.size / kf0.size - 1), 2),
                      worst_points_per_period_at_chi_star_max=float(worst),
                      preset_worst_points_per_period_at_chi_star_max=float(np.pi / (chi_max * d0.max()))), indent=1))
