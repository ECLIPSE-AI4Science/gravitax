"""CMB spectra and their derivatives to l = 5000, with linear or nonlinear lensing.

Active when E2E_HIGHL=1. With E2E_HIGHL unset, apply() returns None and changes nothing.
Settings: gravitax/data/highl5000_preset/highl5000.env (source the base settings file first, then that file).

apply(out_dir) sets module attributes of gravitax.gpu.e2e_kernel and gravitax.assembly. Call it after
'import gravitax.gpu.e2e_kernel' and before statics / pre / make_kernel / make_post.

  E2E_HIGHL_ELL_MAX (5000)     maximum multipole (e2e_kernel.ELL_MAX and BASE['ell_max']); the multipole knots follow
                               e2e_kernel's own rule
  E2E_HIGHL_SPLINE (cubic2)    spline through the knots to every l: 'cubic2' (C2), 'cubic' or 'none'
  E2E_HIGHL_KEXT (5.0)         k_ext_max of the Limber C_L^pp tail (assembly._compute_cl_pp_limber_jax)
  E2E_KTOP, E2E_KTOP_N         add a Chebyshev k panel [0.5, E2E_KTOP] with E2E_KTOP_N nodes (the node at 0.5 is shared, so
                               E2E_KTOP_N - 1 nodes are new); the new nodes take the tolerances of the k = 0.5 node; the
                               tolerance table is written to out_dir/tols_ktop.npz and replaces e2e_kernel.TOLS_FILE.
                               E2E_KFINE_FILE must end at E2E_KTOP.
  E2E_KMID                     'EDGE:N1:N2': split the k panel [8e-3, 0.5] into [8e-3, EDGE] with N1 nodes and
                               [EDGE, 0.5] with N2 nodes; written to out_dir/tols_kmid.npz.
  E2E_HIGHL_TOL_FACTOR         factor on the per-node C_l tolerances for a driver of your own (default PRESET_TOL_FACTOR,
                               else 0.1): apply() returns it as 'tol_factor' and writes it to out_dir/highl_setting.txt, and the
                               driver scales the tolerances by it. gravitax.gpu_spectra reads it only with massive neutrinos
                               (accurate_massive_cmb.env); without them it applies GX_TOL_FACTOR or the preset's tolerance factor.
The remaining settings come from the environment file highl5000.env: the fine-k grid, the line-of-sight distances, the
lensing headroom and, for nonlinear lensing, E2E_PP_WEYL=pk with E2E_PP_NONLIN=hmcode2020.

Returns a record dict (None when E2E_HIGHL is unset).
"""
import hashlib
import json
import os

import numpy as np


from gravitax._verbose import vprint as _vprint  # noqa: E402


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _preset_tols_sha(preset_dir=None):
    """Return (path of the settings record, checksum it lists for tols_panels149.npz). The record is preset.json of the given
    folder when that folder has one, else the packaged copy (GRAVITAX_PRESET_DIR selects the packaged folder). Raises KeyError when the
    record has no 'tols_panels149.npz' entry."""
    pj = os.path.join(preset_dir, "preset.json") if preset_dir else None
    if not (pj and os.path.exists(pj)):
        from gravitax.data import reference_preset_file
        pj = reference_preset_file("preset.json")
    rec = json.load(open(pj))["files"].get("tols_panels149.npz")
    if rec is None:
        raise KeyError(f"{pj} has no 'tols_panels149.npz' entry: the k-top base tolerance file cannot be checked")
    return pj, (rec if isinstance(rec, str) else rec.get("sha256"))


def enabled(environ=None):
    return (os.environ if environ is None else environ).get("E2E_HIGHL") == "1"


def _kmid(out_dir, E, A):
    """Read E2E_KMID='EDGE:N1:N2' (unset: nothing changes). The widest k panel [8e-3, 0.5] x 88 is split into
    [8e-3, EDGE] x N1 and [EDGE, 0.5] x N2, refining the node spacing in that range. The 62 nodes up to k = 8e-3 are kept;
    the new nodes take the tolerances interpolated in ln k (log rtol, log atol), constant above k = 0.045. Writes
    out_dir/tols_kmid.npz, which replaces e2e_kernel.TOLS_FILE (E2E_KTOP then extends it)."""
    spec = os.environ.get("E2E_KMID")
    if not spec:
        return None
    edge, n1, n2 = spec.split(":")
    edge, n1, n2 = float(edge), int(n1), int(n2)
    import jax.numpy as jnp
    if not (E.K_INTERP == "cheb_panels" and E.N_K == 149):
        raise AssertionError((E.K_INTERP, E.N_K))
    if not (getattr(E, "MNU", 0.0) == 0):
        raise NotImplementedError("This configuration is not available in this release.")
    edges, ns = A.CHEB_PANELS_DEFAULT
    if not (tuple(edges) == (1e-5, 1e-4, 7e-4, 8e-3, 0.5) and tuple(ns) == (8, 16, 40, 88)):
        raise AssertionError((edges, ns))
    if not (8e-3 < edge < 0.5 and n1 >= 3 and n2 >= 3):
        raise AssertionError(spec)
    base = os.path.realpath(E.TOLS_FILE)
    pj, want = _preset_tols_sha(os.environ.get("PRESET_DIR"))
    if not (_sha(base) == want):
        raise AssertionError(f"E2E_KMID: base tolerance file {base} does not match the record in {pj}.")
    k149 = np.asarray(E.K_NODES)
    tv = {k: np.asarray(v) for k, v in np.load(base).items()}
    if not (np.allclose(tv["k"], k149, rtol=1e-12, atol=0)):
        raise AssertionError(base)
    hi149 = k149 > 0.045
    if not (np.all(tv["rtol"][hi149] == tv["rtol"][-1]) and np.all(tv["atol"][hi149] == tv["atol"][-1])):
        raise ValueError("This configuration is not available in this release.")
    A.CHEB_PANELS_DEFAULT = ((1e-5, 1e-4, 7e-4, 8e-3, edge, 0.5), (8, 16, 40, n1, n2))
    kn = A._cheb_panel_nodes()
    keep = 8 + 16 + 40 - 2
    if not (np.array_equal(kn[:keep], k149[:keep]) and kn[keep - 1] == k149[keep - 1]):
        raise ValueError("This configuration is not available in this release.")
    lk = np.log(k149)
    rt = np.exp(np.interp(np.log(kn), lk, np.log(tv["rtol"])))
    at = np.exp(np.interp(np.log(kn), lk, np.log(tv["atol"])))
    rt[:keep], at[:keep] = tv["rtol"][:keep], tv["atol"][:keep]
    hi = kn > 0.045
    rt[hi], at[hi] = tv["rtol"][-1], tv["atol"][-1]
    os.makedirs(out_dir, exist_ok=True)
    tf = os.path.join(out_dir, "tols_kmid.npz")
    np.savez(tf, k=kn, rtol=rt, atol=at,
             rule=np.asarray(str(tv["rule"]) + f"; panel [8e-3, 0.5] x 88 split at {edge:g} into {n1} + {n2} nodes, tolerances interpolated in ln k"))
    E.K_NODES = jnp.asarray(kn); E.N_K = int(kn.shape[0])
    E.T0 = jnp.maximum(jnp.minimum(0.001 / E.K_NODES, 0.1), 1e-5)             # start-time rule of the kernel module
    E.TOLS_FILE = tf
    E.LABEL = E.LABEL + f"; E2E_KMID={spec} ({E.N_K} k nodes before any k-top panel)"
    return dict(kmid=spec, n_k=E.N_K, tols_file=tf, base_tols_file=base, base_tols_sha256=_sha(base))


def _ktop(out_dir, E, A, kmid=None):
    """Add the k panel [0.5, E2E_KTOP] with E2E_KTOP_N nodes; return None when both variables are unset."""
    top, n = os.environ.get("E2E_KTOP"), os.environ.get("E2E_KTOP_N")
    if not top and not n:
        return None
    if not (top and n):
        raise AssertionError("E2E_KTOP and E2E_KTOP_N go together")
    top, n = float(top), int(n)
    import jax.numpy as jnp
    n0 = int(E.N_K)                                   # 149, or the E2E_KMID count
    if not (E.K_INTERP == "cheb_panels" and (n0 == 149 or kmid)):
        raise AssertionError((E.K_INTERP, E.N_K))
    if not (getattr(E, "MNU", 0.0) == 0):
        raise NotImplementedError("This configuration is not available in this release.")
    edges, ns = A.CHEB_PANELS_DEFAULT
    if not (float(edges[-1]) == 0.5 and top > 0.5 and n >= 3):
        raise AssertionError((edges, top, n))
    base = os.path.realpath(E.TOLS_FILE)
    A.CHEB_PANELS_DEFAULT = (tuple(edges) + (top,), tuple(ns) + (n,))
    kn = A._cheb_panel_nodes()
    k149 = np.asarray(E.K_NODES)
    if not (np.array_equal(kn[:n0], k149)):
        raise ValueError("This configuration is not available in this release.")
    E.K_NODES = jnp.asarray(kn); E.N_K = int(kn.shape[0])
    E.T0 = jnp.maximum(jnp.minimum(0.001 / E.K_NODES, 0.1), 1e-5)             # start-time rule of the kernel module
    tv = {k: np.asarray(v) for k, v in np.load(base).items()}
    if not (np.allclose(tv["k"], k149, rtol=1e-12, atol=0)):
        raise AssertionError(base)
    hi = k149 > 0.045
    if not (np.all(tv["rtol"][hi] == tv["rtol"][-1]) and np.all(tv["atol"][hi] == tv["atol"][-1])):
        raise ValueError("This configuration is not available in this release.")
    m = E.N_K - n0
    os.makedirs(out_dir, exist_ok=True)
    tf = os.path.join(out_dir, "tols_ktop.npz")
    np.savez(tf, k=kn, rtol=np.concatenate([tv["rtol"], np.full(m, tv["rtol"][-1])]),
             atol=np.concatenate([tv["atol"], np.full(m, tv["atol"][-1])]),
             rule=np.asarray(str(tv["rule"]) + f"; + panel [0.5, {top:g}] x {n} at the rule's k > 0.045 value"))
    E.TOLS_FILE = tf
    kf = np.load(E.KF_FILE) if E.KF_FILE else None
    if not (kf is not None and abs(kf[-1] / top - 1) < 1e-12):
        raise AssertionError(f"E2E_KFINE_FILE must end at E2E_KTOP={top:g}; got {None if kf is None else kf[-1]}")
    # the base tolerance file must match the settings record, and the new file extends it unchanged
    pj, want = _preset_tols_sha(os.environ.get("PRESET_DIR"))
    if not (kmid or _sha(base) == want):
        raise AssertionError(f"E2E_KTOP: base tolerance file {base} does not match the record in {pj}.")
    t = np.load(tf)
    if not (np.allclose(t["k"][:n0], tv["k"], rtol=1e-12, atol=0) and np.array_equal(t["rtol"][:n0], tv["rtol"]) \
        and np.array_equal(t["atol"][:n0], tv["atol"])):
        raise ValueError("This configuration is not available in this release.")
    if not (np.all(t["rtol"][n0:] == tv["rtol"][-1]) and np.all(t["atol"][n0:] == tv["atol"][-1])):
        raise ValueError("This configuration is not available in this release.")
    E.LABEL = E.LABEL + f"; E2E_KTOP={top:g} E2E_KTOP_N={n} ({E.N_K} k nodes, fine k {kf.size} to {top:g})"
    return dict(ktop=top, ktop_n=n, n_k=E.N_K, new_nodes=m, tols_file=tf, base_tols_file=base, base_tols_sha256=_sha(base),
                n_kf=int(kf.size), kfine=E.KF_FILE)


def apply_kmid(out_dir):
    """E2E_KMID for a setting without E2E_HIGHL: the same split of the k panel [8e-3, 0.5] that apply() makes (see _kmid), for
    the l <= 2500 route. Call it after 'import gravitax.gpu.e2e_kernel' and before statics / pre / make_kernel / make_post (and
    before gravitax.gpu.pre_tangents is imported). Returns the record dict, or None when E2E_KMID is unset. With E2E_HIGHL=1,
    apply() makes the split; calling this then raises."""
    if not os.environ.get("E2E_KMID"):
        return None
    if enabled():
        raise ValueError("apply_kmid: with E2E_HIGHL=1, highl.apply applies E2E_KMID")
    from gravitax import assembly as A
    import gravitax.gpu.e2e_kernel as E
    return _kmid(out_dir, E, A)


def apply(out_dir):
    # Applies the settings described in the module docstring, writes out_dir/highl_setting.txt and returns the record dict
    # (None when E2E_HIGHL is unset). Reads E2E_HIGHL_ELL_MAX, E2E_HIGHL_SPLINE, E2E_HIGHL_KEXT, E2E_HIGHL_TOL_FACTOR,
    # E2E_LENS_HEADROOM, E2E_KMID, E2E_KTOP and E2E_KTOP_N.
    if not enabled():
        return None
    from gravitax import assembly as A
    import gravitax.gpu.e2e_kernel as E
    ell = int(os.environ.get("E2E_HIGHL_ELL_MAX") or 5000)
    spline = os.environ.get("E2E_HIGHL_SPLINE") or "cubic2"
    kext = float(os.environ.get("E2E_HIGHL_KEXT") or 5.0)
    fac = float(os.environ.get("E2E_HIGHL_TOL_FACTOR") or os.environ.get("PRESET_TOL_FACTOR") or 0.1)
    if not (E.LENSED and E.PP_LIMBER):
        raise AssertionError("E2E_HIGHL requires lensed spectra and the Limber C_L^pp (source the settings file).")
    if not (int(os.environ.get("E2E_LENS_HEADROOM") or 0) >= 1500):
        raise AssertionError("E2E_HIGHL requires E2E_LENS_HEADROOM >= 1500.")
    if not (spline in ("none", "cubic", "cubic2")):
        raise AssertionError(spline)
    E.ELL_MAX = ell
    E.BASE["ell_max"] = ell
    if spline != "none":
        import interpax as _IPX
        A._interp_cl_to_all_ell = lambda ells_all_f, ells_compute_jax, cl: _IPX.interp1d(ells_all_f, ells_compute_jax, cl,
                                                                                         method=spline)
    if kext != 1.4:
        _orig_lim = A._compute_cl_pp_limber_jax

        def _lim(*a, **kw):
            kw["k_ext_max"] = kext
            return _orig_lim(*a, **kw)
        A._compute_cl_pp_limber_jax = _lim
    kmid = _kmid(out_dir, E, A)
    rec = dict(ell_max=ell, spline=spline, kext=kext, tol_factor=fac, kmid=kmid, ktop=_ktop(out_dir, E, A, kmid=kmid),
               env={k: v for k, v in sorted(os.environ.items()) if k.startswith(("E2E_", "PRESET_"))})
    os.makedirs(out_dir, exist_ok=True)
    sf = os.path.join(out_dir, "highl_setting.txt")
    with open(sf, "w") as f:
        f.write("E2E_HIGHL setting: " + json.dumps({k: v for k, v in rec.items() if k != "env"}, default=str) + "\n")
        f.write(f"tolerance factor {fac}\n")
    rec["settings_file"] = sf
    E.LABEL = E.LABEL + f"; E2E_HIGHL l <= {ell} (spline {spline}, Limber k_ext {kext:g}, tolerance factor {fac:g})"
    _vprint("E2E_HIGHL:", json.dumps({k: v for k, v in rec.items() if k != "env"}, default=str), flush=True)
    return rec
