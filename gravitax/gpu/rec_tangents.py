#!/usr/bin/env python
"""rec_tangents: derivatives of the recombination kernel along parameter directions.

The recombination kernel (GRAVITAX's e2e_kernel._make_pre_rec) plus ``tangents = D``: cuda_rodas5p on GRAVITAX's
``rec_flat_ascending`` (D = 3 states x_H, x_He, T_mat; P = 9 parameters in REC_P_NAMES order; no table), s = -z from
-2800 to 0, the state saved at s = -REC_SAVE_Z (11201 points, GRAVITAX's order z = 2800 -> 0) through ``sources = y``,
controller "gradsolve", the componentwise residual check on every stage, rtol 1e-8, atol 1e-10.
Each (cosmology, direction) is one work item: it integrates the state together with its derivative along the
direction, y_dot' = J y_dot + f_p p_dot, with the same Rodas5P stages, and writes the dense-output derivative at the saves.
t0, t1 and the saves do not depend on theta: no time derivatives.

Interface (one batched call, float64, inputs on the build's device):
    rec_tangents(p, y0, p_dot, y0_dot) -> (ys, ys_dot, status, tstatus)
    p (B, 9), y0 (B, 3) = rec_y0(p), p_dot (B, D, 9), y0_dot (B, D, 3) = derivative of rec_y0 along p_dot
    ys (B, 11201, 3), ys_dot (B, D, 11201, 3), status (B,) int32 (0 = reached z = 0), tstatus (B, D) int32
    (0 = ok).
Module switches are read when the right-hand side is traced.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp

REC_RTOL, REC_ATOL, REC_MAX_STEPS = 1e-8, 1e-10, 50000


def build(R, nt=3, device="cpu", cpu_threads=None, **build_kw):
    """The tangent handle (nt directions). cpu_threads (CPU build): None = on when GRADSOLVE_CPU_THREADS is set."""
    from gradsolve.cuda import cuda_rodas5p as C
    thr = bool(os.environ.get("GRADSOLVE_CPU_THREADS")) if cpu_threads is None else bool(cpu_threads)
    extra = dict(cpu_threads=True) if device == "cpu" and thr else {}
    return C.build(lambda s, y, p: R.rec_flat_ascending(s, y, p), R.REC_NVAR, len(R.REC_P_NAMES), 0,
                   controller="gradsolve", device=device, residual_check="componentwise",
                   sources=lambda t_, y, p, s: y, src_row=1, tangents=int(nt), **extra, **build_kw)


def make_rec_tangents(R, nt=3, device="cpu", rtol=REC_RTOL, atol=REC_ATOL, max_steps=REC_MAX_STEPS, block=128,
                      cpu_threads=None, handle=None, **build_kw):
    """Returns the jitted rec_tangents(p, y0, p_dot, y0_dot) -> (ys, ys_dot, status, tstatus); its attribute
    ``full`` returns every kernel output as well (in the kernel's direction-major layout), and ``handle`` is the build."""
    from gradsolve.cuda import cuda_rodas5p as C
    h = handle if handle is not None else build(R, nt, device, cpu_threads, **build_kw)
    ts = jnp.asarray(-R.REC_SAVE_Z, jnp.float64)
    st0 = jnp.zeros((1, ts.shape[0]), jnp.float64)            # the sources read no srctab entry

    def _kernel(p, y0, p_dot, y0_dot):
        B = p.shape[0]
        if p.shape != (B, 9) or y0.shape != (B, 3) or p_dot.shape != (B, h.nt, 9) or y0_dot.shape != (B, h.nt, 3):
            raise ValueError(f"rec_tangents: shapes p {p.shape}, y0 {y0.shape}, p_dot {p_dot.shape}, y0_dot "
                             f"{y0_dot.shape}; expected (B, 9), (B, 3), (B, {h.nt}, 9), (B, {h.nt}, 3)")
        inp = C.prepare_device(h, y0, p, t0=-R.REC_Z0, t1=-R.REC_Z1, rtol=rtol, atol=atol, dt0=None,
                               save_times=ts, srctab=st0, order=None,
                               dy0=jnp.moveaxis(y0_dot, 1, 0), dparams=jnp.moveaxis(p_dot, 1, 0))
        return C.run(h, inp, max_steps=max_steps, block=block)

    full = jax.jit(_kernel)

    @jax.jit
    def rec_tangents(p, y0, p_dot, y0_dot):
        yf, na, nr, st, ys, dyf, dys, tst = _kernel(p, y0, p_dot, y0_dot)
        return ys, jnp.moveaxis(dys, 0, 1), st, jnp.transpose(tst)

    rec_tangents.full, rec_tangents.handle = full, h
    return rec_tangents
