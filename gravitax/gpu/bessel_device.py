"""Spherical Bessel tables built on the device by recurrence, in place of the scipy build of
gravitax.los_integration._tabulate_jl (minutes of CPU time for the GPU routes' tables, which they then wrote to disk).

tabulate_jl_device(ells, x_max, dx) returns the same 8-tuple as _tabulate_jl: (x0, inv_dx, n_x, j_l, j_{l+1}, j_l', j_{l+1}') on the
same x grid (np.linspace(0, dx (n_x - 1), n_x), n_x = 2 + ceil(x_top / dx)), with the same conventions: a row is zero below
los_integration._first_row_index(l, dx); the derivative rows are l / x j_l - j_{l+1} formed from those zeroed rows, and zero at
x <= _ORIGIN_CUTOFF; j_0(0) = 1. The four tables are JAX arrays on the default device; nothing is written to disk.

Method, per chunk of x samples (one compiled loop for every chunk):
- chunks reaching below L_UP = l_top + 20 l_top^(1/3) + 30 (l_top = max(ells) + 2): downward recurrence
  f_{l-1} = (2l + 1) / x f_l - f_{l+1} from f_{L+1} = 0, f_L = 1 at L = m + 20 m^(1/3) + 30, m = max(largest x of the chunk, l_top)
  (j_l is the recessive solution above x, so the start error decays by tens of orders of magnitude before the needed orders), with
  exact power-of-two rescaling against overflow, then normalised by least squares to j_0 = sin x / x and j_1 = sin x / x^2 - cos x / x;
- chunks wholly above L_UP: upward recurrence from j_0 and j_1 (every needed order lies inside the oscillating region, where the
  recurrence is stable).
The chunks are assembled into the four preallocated tables one by one, so the peak device memory is the tables plus one chunk."""
import math
import time

import numpy as np

_SCALE_EXP = 400                      # rescale by 2**-400 when |f| exceeds 2**400 (exact: a power of two)
_FN = {}


def _start_order(x_hi, l_top):
    m = max(float(x_hi), float(l_top))
    return int(math.ceil(m + 20.0 * m ** (1.0 / 3.0) + 30.0))


def _fns():
    if _FN:
        return _FN
    import jax
    import jax.numpy as jnp
    from jax import lax

    big, small = 2.0 ** _SCALE_EXP, 2.0 ** -_SCALE_EXP

    def run(x, l_start, upward, slot_of_l, n_slots):
        """x (C,) > 0. slot_of_l (l_top + 2,): the output slot of order l (n_slots = none). (n_slots + 1, C): j_l of every slot."""
        C = x.shape[0]
        n_l = slot_of_l.shape[0]
        out0 = jnp.zeros((n_slots + 1, C), x.dtype)
        j0 = jnp.sin(x) / x
        j1 = jnp.sin(x) / (x * x) - jnp.cos(x) / x

        def up(_):
            out = out0.at[slot_of_l[0]].set(j0).at[slot_of_l[1]].set(j1)

            def body(l, c):
                fm, f, out = c                                   # f_{l-1}, f_l
                fp = (2.0 * l + 1.0) / x * f - fm
                return f, fp, out.at[slot_of_l[l + 1]].set(fp)
            return lax.fori_loop(1, n_l - 2, body, (j0, j1, out))[2]

        def down(_):
            def body(i, c):
                fp, f, E, out, oE = c                           # f_{l+1}, f_l at l = l_start - i
                l = l_start - i
                s = jnp.where(l < n_l, slot_of_l[jnp.minimum(l, n_l - 1)], n_slots)
                out = out.at[s].set(f)
                oE = oE.at[s].set(E)
                fm = (2.0 * l + 1.0) / x * f - fp
                r = jnp.abs(fm) > big
                return (jnp.where(r, f * small, f), jnp.where(r, fm * small, fm), E + r.astype(jnp.int32), out, oE)
            f1, f0, E, out, oE = lax.fori_loop(0, l_start, body, (jnp.zeros_like(x), jnp.ones_like(x), jnp.zeros(C, jnp.int32),
                                                                 out0, jnp.zeros((n_slots + 1, C), jnp.int32)))
            out = out.at[slot_of_l[0]].set(f0)
            oE = oE.at[slot_of_l[0]].set(E)
            nrm = (j0 * f0 + j1 * f1) / (f0 * f0 + f1 * f1)     # least squares against j_0 and j_1 (units of the last exponent)
            return out * nrm[None, :] * jnp.exp2((E[None, :] - oE).astype(x.dtype) * (-float(_SCALE_EXP)))

        return lax.cond(upward, up, down, None)

    def place(tabs, V, c0, xc, starts, r0, r1, r2, ells_f, cutoff, zero_slot):
        """Mask the chunk's rows below their start index, form the four tables' columns and write them at c0."""
        C = xc.shape[0]
        idx = c0 + jnp.arange(C)
        origin = xc <= cutoff
        V = jnp.where(idx[None, :] >= starts[:, None], V, 0.0)
        V = jnp.where(origin[None, :], (jnp.arange(V.shape[0]) == zero_slot)[:, None].astype(V.dtype), V)
        J, J1, J2 = V[r0], V[r1], V[r2]
        inv_x = jnp.where(origin, 0.0, 1.0 / jnp.where(origin, 1.0, xc))[None, :]
        DJ = jnp.where(origin[None, :], 0.0, ells_f[:, None] * inv_x * J - J1)
        DJ1 = jnp.where(origin[None, :], 0.0, (ells_f[:, None] + 1.0) * inv_x * J1 - J2)
        return tuple(lax.dynamic_update_slice(t, u, (0, c0)) for t, u in zip(tabs, (J, J1, DJ, DJ1)))

    _FN["run"] = jax.jit(run, static_argnums=(4,))
    _FN["place"] = jax.jit(place, donate_argnums=(0,))
    return _FN


def tabulate_jl_device(ells_compute, x_max, dx, chunk=None):
    import jax
    import jax.numpy as jnp
    from gravitax import los_integration as LI
    t0 = time.perf_counter()
    ells = np.asarray(ells_compute).astype(int)
    x_top = LI._bucketed_x_max(x_max, dx)
    n_x = 2 + int(np.ceil(x_top / dx))
    x_grid = np.linspace(0.0, dx * (n_x - 1), n_x)
    need = np.unique(np.concatenate([ells, ells + 1, ells + 2]))
    l_top = int(need[-1])
    n_slots = len(need)
    slot_of_l = np.full(l_top + 2, n_slots, dtype=np.int32)
    slot_of_l[need] = np.arange(n_slots, dtype=np.int32)
    if chunk is None:   # about 2 GB of chunk buffers
        chunk = int(max(1 << 12, min(1 << 18, (2 ** 31) // (16 * (n_slots + 1)))))
    C = min(int(chunk), n_x)
    F = _fns()
    pos = {int(l): i for i, l in enumerate(need)}
    r0, r1, r2 = (jnp.asarray([pos[int(l) + d] for l in ells]) for d in (0, 1, 2))
    starts = jnp.asarray(np.array([LI._first_row_index(int(l), dx) for l in need] + [n_x + 1], dtype=np.int64))
    zero_slot = int(slot_of_l[0]) if 0 in pos else n_slots + 1   # a row index that never matches when l = 0 is not needed
    ells_f = jnp.asarray(ells, dtype=jnp.float64)
    sl = jnp.asarray(slot_of_l)
    l_up = l_top + 20.0 * l_top ** (1.0 / 3.0) + 30.0
    tabs = tuple(jnp.zeros((len(ells), n_x), jnp.float64) for _ in range(4))
    c0s = list(range(0, n_x - C, C)) + [n_x - C]                  # the last chunk ends at n_x (it may overlap the one before)
    for c0 in c0s:
        xc = x_grid[c0:c0 + C]
        upward = bool(xc[0] > l_up)
        V = F["run"](jnp.asarray(np.where(xc > LI._ORIGIN_CUTOFF, xc, 1.0)), jnp.int32(l_top if upward else _start_order(xc[-1], l_top)),
                     jnp.asarray(upward), sl, n_slots)
        tabs = F["place"](tabs, V, jnp.int64(c0), jnp.asarray(xc), starts, r0, r1, r2, ells_f, LI._ORIGIN_CUTOFF, zero_slot)
    tabs = jax.block_until_ready(tabs)
    LI.LAST_BESSEL_BUILD.clear()
    LI.LAST_BESSEL_BUILD.update(LI.bessel_table_cost(ells, x_max, dx))
    LI.LAST_BESSEL_BUILD.update(source="device", measured_build_s=time.perf_counter() - t0, chunk=C, n_chunks=len(c0s),
                                device=str(tabs[0].devices()))
    return (x_grid[0], 1.0 / dx, n_x, *tabs, dx)
