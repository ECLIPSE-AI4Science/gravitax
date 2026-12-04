"""Two routes for the derivative of the lensing step on a batch (for
derivative computations). Inputs U (B, 4, n): unlensed D_l^TT, EE, TE and D_L^pp on ells_all (2 .. lmax); Ud the same
shape, one tangent direction. Outputs (L, Ld), each (B, 4, n): lensed TT, EE, TE, BB and their tangents.

lens_jvp_per_cosmology: the per-cosmology route (lens_jvp): the derivative of compute_lensed_cls one cosmology at a time, jax.lax.map in passes of `chunk`.
lens_jvp_batched: the derivative of the batched Pallas lensing (compute_lensed_cls_batch_chunked, fused, Pallas sums with the
  custom derivative rule lensing_pallas.xi_diff), passes of `chunk` cosmologies; `tables` must hold "_stack"
  (lensing_pallas.stack_tables)."""
import jax
import jax.numpy as jnp

from gravitax.lensing import compute_lensed_cls, compute_lensed_cls_batch_chunked

KEYS = ("Dl_TT_lensed", "Dl_EE_lensed", "Dl_TE_lensed", "Dl_BB_lensed")


def lens_jvp_per_cosmology(U, Ud, ells_all, tables, lmax, chunk):
    def one_spec(v):
        L = compute_lensed_cls(ells_all, v[0], v[1], v[2], v[3], lmax=lmax, tables=tables)
        return jnp.stack([L[k] for k in KEYS])
    return jax.lax.map(lambda x: jax.jvp(one_spec, (x[0],), (x[1],)), (U, Ud), batch_size=chunk)


def lens_jvp_batched(U, Ud, ells_all, tables, lmax, chunk, pallas_opts):
    def f(V):
        y = compute_lensed_cls_batch_chunked(ells_all, V[:, 0], V[:, 1], V[:, 2], V[:, 3], tables, lmax, chunk, fused=True,
                                             l_unroll=dict(pallas=True, **pallas_opts))
        return jnp.stack(y, axis=1)
    return jax.jvp(f, (U,), (Ud,))
