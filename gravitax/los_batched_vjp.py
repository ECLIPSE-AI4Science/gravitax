"""Reverse mode of the batched line-of-sight step (los_batched.los_cl_chi_nodes_jvp's primal).

los_batched.los_cl_chi_nodes_jvp computes, per cosmology, multipole l and channel pair,

    I(l) = sum_k q(k) X(l, k) Y(l, k),    (X, Y) = (T, T), (E, E), (T, E), (P, P),
    T = J a_j0 + J' a_j1 + J'' a_j2,  E = Jx2 a_E,  P = J a_lens,  a = M (W s),

with W the interpolation from the ODE nodes to the fine k, M the constant late-taper mask and J, J', J'', Jx2 constant
kernels: I is quadratic in the sources s and linear in q. Given the cotangent Ibar (B, 4, n_l) of (TT, EE, TE, pp):

    Tbar = q (2 Ibar_TT T + Ibar_TE E),  Ebar = q (2 Ibar_EE E + Ibar_TE T),  Pbar = 2 q Ibar_pp P,
    abar = M (J^T Tbar, J^T Pbar, J'^T Tbar, J''^T Tbar, Jx2^T Ebar),   sbar = W^T abar,
    qbar(k) = sum_l (Ibar_TT T^2 + Ibar_EE E^2 + Ibar_TE T E + Ibar_pp P^2).

For each chunk of fine k the transfer functions T, E, P are recomputed (one primal projection) and the cotangent is
contracted back through the same kernels (one transposed projection). Nothing is kept per chunk: JAX's own reverse mode
of the scan would store every chunk's transfer functions (and, without hoisted tables, its Bessel kernels) as residuals.

Precision follows the forward: every contraction in proj_dtype with proj_precision, sbar and qbar accumulated in the
sources' dtype. With 'bf16x3' and a single cosmology a zero cosmology is appended, so every product keeps at least two
columns (los_batched's rule). E2E_CHI_STRETCH (stretch) is not supported.
"""
import jax
import jax.numpy as jnp

from gravitax.los_batched import precision_of
from gravitax.los_gemm import _kernels


def _late_fac(k, late, keep, dtype):
    """The late taper's constant mask on the five channels (j0, lens, j1, j2, E), (B, 5, m, n_chi) (los_batched's rule)."""
    k0, k1, pp = late
    k1 = 2.0 * k0 if k1 is None else k1
    sk = jnp.sin(0.5 * jnp.pi * jnp.clip((k - k0) / (k1 - k0), 0.0, 1.0)) ** 2
    mk = 1.0 + sk[None, :, None] * (keep[:, None, :] - 1.0)                               # (B, m, n_chi)
    ones = jnp.ones_like(mk)
    return jnp.stack([mk, mk if pp else ones, mk, mk, mk], axis=1).astype(dtype)


def _transfers(es, W, src, fac, J, Jd, Jdd, Jx2, out_dt):
    """T, E, P (B, l, m) of one chunk of fine k, in out_dt (the projection as los_batched's)."""
    a = es("mk,xckt->xcmt", W, src)                                     # (B, 5, m, n_chi): (j0, lens, j1, j2, E)
    if fac is not None:
        a = a * fac
    JP = es("lmt,xcmt->xclm", J, a[:, 0:2])
    T = JP[:, 0] + es("lmt,xmt->xlm", Jd, a[:, 2]) + es("lmt,xmt->xlm", Jdd, a[:, 3])
    Em = es("lmt,xmt->xlm", Jx2, a[:, 4])
    return tuple(x.astype(out_dt) for x in (T, Em, JP[:, 1]))


def los_cl_chi_nodes_fwd(s_nodes, Wk, k_fine, chi, w, ells_compute, bessel_eval, q, k_chunk=250, proj_dtype=None,
                         proj_precision=None, kernel_tables=None, late=None, keep=None, store_dtype=None):
    """The primal of los_cl_chi_nodes_jvp (I (B, 4, n_l)) and its transfer functions (T, E, P), each
    (n_chunks, B, n_l, k_chunk) in store_dtype (default: proj_dtype, else s_nodes' dtype), for los_cl_chi_nodes_vjp(transfers=...).
    With bf16x3 and one cosmology a zero cosmology is appended inside (two columns, los_batched's rule) and dropped from the outputs."""
    B0 = s_nodes.shape[0]
    if proj_precision == "bf16x3" and B0 < 2:   # one cosmology: a zero cosmology keeps two columns (as los_cl_chi_nodes_vjp)
        s_nodes, q = jnp.concatenate([s_nodes, jnp.zeros_like(s_nodes)]), jnp.concatenate([q, q])
        if keep is not None:
            keep = jnp.concatenate([keep, keep])
    B, _, n_ode, n_chi = s_nodes.shape
    n_l, n_k = ells_compute.shape[0], k_fine.shape[0]
    out_dt = s_nodes.dtype
    sdt = store_dtype or proj_dtype or out_dt
    il_all = jnp.arange(n_l)
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    Wp = jnp.concatenate([Wk, jnp.zeros((n_pad, n_ode), Wk.dtype)])
    qp = jnp.concatenate([q, jnp.zeros((B, n_pad), q.dtype)], axis=1)
    nc = kp.shape[0] // k_chunk
    kc, Wc = kp.reshape(nc, k_chunk), Wp.reshape(nc, k_chunk, n_ode)
    qc = jnp.moveaxis(qp.reshape(B, nc, k_chunk), 1, 0)
    src = s_nodes
    if proj_dtype is None:
        es = jnp.einsum
    else:
        _prec = precision_of(proj_precision)
        es = lambda *a: jnp.einsum(*a, precision=_prec)  # noqa: E731
        src, Wc = src.astype(proj_dtype), Wc.astype(proj_dtype)

    def body(acc, xs):
        if kernel_tables is None:
            k, W, qk = xs
            J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
        else:
            k, W, qk, Kt = xs
            J, Jd, Jdd, Jx2 = Kt[0], Kt[1], Kt[2], Kt[3]
        if proj_dtype is not None:
            J, Jd, Jdd, Jx2 = (x.astype(proj_dtype) for x in (J, Jd, Jdd, Jx2))
        fac = None if late is None else _late_fac(k, late, keep, src.dtype)
        T, Em, P = _transfers(es, W, src, fac, J, Jd, Jdd, Jx2, out_dt)
        q3 = qk[:, None, :]
        I = jnp.stack([jnp.sum(T * T * q3, -1), jnp.sum(Em * Em * q3, -1), jnp.sum(T * Em * q3, -1), jnp.sum(P * P * q3, -1)], axis=1)
        return acc + I, tuple(x.astype(sdt) for x in (T, Em, P))

    xs = (kc, Wc, qc) if kernel_tables is None else (kc, Wc, qc, kernel_tables)
    I, trans = jax.lax.scan(body, jnp.zeros((B, 4, n_l), out_dt), xs)
    return I[:B0], tuple(x[:, :B0] for x in trans)


def los_cl_chi_nodes_vjp(s_nodes, Ibar, Wk, k_fine, chi, w, ells_compute, bessel_eval, q, k_chunk=250,
                         proj_dtype=None, proj_precision=None, kernel_tables=None, late=None, keep=None, transfers=None):
    """Cotangents of los_cl_chi_nodes_jvp's primal output I with respect to s_nodes and q.

    s_nodes (B, 5, n_ode, n_chi), q (B, n_kf), Ibar (B, 4, n_l) the cotangent of I; the other arguments as
    los_batched.los_cl_chi_nodes_jvp (kernel_tables: the dense hoisted array; late, keep: the late taper).
    transfers (optional): los_cl_chi_nodes_fwd's stored transfer functions (T, E, P), each (n_chunks, B, n_l, k_chunk): the
    primal projection is then not recomputed (s_nodes is read for its shape and dtype only).
    Returns sbar (B, 5, n_ode, n_chi) and qbar (B, n_kf), in s_nodes' dtype."""
    B, _, n_ode, n_chi = s_nodes.shape
    n_l, n_k = ells_compute.shape[0], k_fine.shape[0]
    if Ibar.shape != (B, 4, n_l):
        raise ValueError(f"Ibar shape {Ibar.shape}, expected {(B, 4, n_l)}")
    if proj_dtype is None and proj_precision is not None:
        raise ValueError("proj_precision needs proj_dtype")
    if kernel_tables is not None and hasattr(kernel_tables, "blocks"):
        raise NotImplementedError("This configuration is not available in this release.")
    out_dt = s_nodes.dtype
    pad_b = 1 if (proj_precision == "bf16x3" and B < 2) else 0
    if pad_b and transfers is not None:
        transfers = tuple(jnp.concatenate([x, jnp.zeros_like(x)], axis=1) for x in transfers)
    if pad_b:
        s_nodes = jnp.concatenate([s_nodes, jnp.zeros_like(s_nodes)])
        Ibar = jnp.concatenate([Ibar, jnp.zeros_like(Ibar)])
        q = jnp.concatenate([q, q])
        if keep is not None:
            keep = jnp.concatenate([keep, keep])
    Bp = B + pad_b
    il_all = jnp.arange(n_l)
    n_pad = (-n_k) % k_chunk
    kp = jnp.concatenate([k_fine, jnp.full((n_pad,), k_fine[-1], k_fine.dtype)])
    Wp = jnp.concatenate([Wk, jnp.zeros((n_pad, n_ode), Wk.dtype)])
    qp = jnp.concatenate([q, jnp.zeros((Bp, n_pad), q.dtype)], axis=1)
    nc = kp.shape[0] // k_chunk
    kc, Wc = kp.reshape(nc, k_chunk), Wp.reshape(nc, k_chunk, n_ode)
    qc = jnp.moveaxis(qp.reshape(Bp, nc, k_chunk), 1, 0)                                 # (nc, B, m)
    if kernel_tables is not None and kernel_tables.shape[:2] != (nc, 4):
        raise ValueError(f"kernel_tables shape {kernel_tables.shape} does not match {nc} chunks of {k_chunk}")
    src = s_nodes
    if proj_dtype is None:
        es = jnp.einsum
    else:
        _prec = precision_of(proj_precision)
        es = lambda *a: jnp.einsum(*a, precision=_prec)  # noqa: E731
        src, Wc = src.astype(proj_dtype), Wc.astype(proj_dtype)
    Ib = Ibar.astype(out_dt)
    I_tt, I_ee, I_te, I_pp = (Ib[:, i, :, None] for i in range(4))                     # (B, l, 1)

    def body(sb, xs):
        xs = list(xs)
        trans = xs.pop() if transfers is not None else None
        if kernel_tables is None:
            k, W, qk = xs
            J, Jd, Jdd, Jx2 = _kernels(k, chi, w, ells_compute, il_all, bessel_eval)
        else:
            k, W, qk, Kt = xs
            J, Jd, Jdd, Jx2 = Kt[0], Kt[1], Kt[2], Kt[3]
        if proj_dtype is not None:
            J, Jd, Jdd, Jx2 = (x.astype(proj_dtype) for x in (J, Jd, Jdd, Jx2))
        fac = None
        if late is not None:
            fac = _late_fac(k, late, keep, src.dtype)
        if trans is None:
            T, Em, P = _transfers(es, W, src, fac, J, Jd, Jdd, Jx2, out_dt)
        else:
            T, Em, P = (x.astype(out_dt) for x in trans)                                     # (B, l, m)
        qb = jnp.sum(I_tt * T * T + I_ee * Em * Em + I_te * T * Em + I_pp * P * P, axis=1)  # (B, m)
        qq = qk[:, None, :]
        Tb = qq * (2.0 * I_tt * T + I_te * Em)
        Eb = qq * (2.0 * I_ee * Em + I_te * T)
        Pb = qq * (2.0 * I_pp * P)
        if proj_dtype is not None:
            Tb, Eb, Pb = (x.astype(proj_dtype) for x in (Tb, Eb, Pb))
        JPb = es("lmt,xclm->xcmt", J, jnp.stack([Tb, Pb], axis=1))                       # (B, 2, m, n_chi)
        ab = jnp.stack([JPb[:, 0], JPb[:, 1], es("lmt,xlm->xmt", Jd, Tb), es("lmt,xlm->xmt", Jdd, Tb),
                        es("lmt,xlm->xmt", Jx2, Eb)], axis=1)
        if fac is not None:
            ab = ab * fac
        return sb + es("mk,xcmt->xckt", W, ab).astype(out_dt), qb

    xs = (kc, Wc, qc) if kernel_tables is None else (kc, Wc, qc, kernel_tables)
    if transfers is not None:
        xs = xs + (tuple(transfers),)
    sb, qbc = jax.lax.scan(body, jnp.zeros((Bp, 5, n_ode, n_chi), out_dt), xs)
    qbar = jnp.moveaxis(qbc, 0, 1).reshape(Bp, nc * k_chunk)[:, :n_k]
    return sb[:B], qbar[:B]
