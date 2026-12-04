"""A denser LOS save grid (E2E_CHI_FILE) in the reionization window.
Takes a chi grid (sorted, Mpc) and puts M - 1 evenly spaced extra points into every interval whose both ends lie in [LO, HI];
everything outside the window is unchanged. Reason: with CMB k nodes to 0.7 the reionization-era TT source projects to
l = k chi_reion, and its oscillation in chi has period 2 pi / k = 9.0 Mpc at k = 0.7. The base reference-preset grid
(reference_preset/chi_box.npy: 2.0-8.0 Mpc apart at chi 4-10 Gpc, median 5.7 Mpc) puts only about 1 to 4.5 points on that
period; the denser grid adds points in the window so that the oscillation is sampled more finely.
usage: python make_chi_reion.py CHI_IN CHI_OUT M [LO HI]     defaults LO 3000, HI 10000 Mpc
"""
import sys
import numpy as np

src, dst, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
lo, hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (3000.0, 10000.0)
c0 = np.load(src)
dec = bool(c0.ndim == 1 and np.all(np.diff(c0) < 0))   # the preset grid runs from far to near (time order); keep its order
c = c0[::-1] if dec else c0
assert c.ndim == 1 and np.all(np.diff(c) > 0), "chi grid must be 1-D and monotonic"
inw = (c[:-1] >= lo) & (c[1:] <= hi)
extra = [c[i] + (c[i + 1] - c[i]) * j / m for i in np.nonzero(inw)[0] for j in range(1, m)]
out = np.sort(np.concatenate([c, np.asarray(extra, dtype=c.dtype)]))
assert np.all(np.diff(out) > 0)
np.save(dst, out[::-1] if dec else out)
d_in, d_out = np.diff(c)[inw], np.diff(out)[(out[:-1] >= lo) & (out[1:] <= hi)]
print(f"{src} -> {dst}: M {m}, window [{lo:g}, {hi:g}] Mpc, {inw.sum()} intervals, n {c.size} -> {out.size}; "
      f"spacing in window median {np.median(d_in):.2f} -> {np.median(d_out):.2f} Mpc, max {d_in.max():.2f} -> {d_out.max():.2f}")
