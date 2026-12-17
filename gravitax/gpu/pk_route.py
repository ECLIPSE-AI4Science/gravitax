"""Linear matter power spectrum P_cb(k, z = 0) of CDM plus baryons (massless neutrinos), computed with the P(k)-only route, for
batches of cosmologies.

Route (no line of sight, no lensing, no C_l solve): pk_d1_problem.pre (jit(vmap(pre_one))) computes the background,
thermodynamics, perturbation tables, initial conditions and save times; the CUDA Rodas5P kernel built from
kernel_spec.rhs_flat_pk then integrates the perturbation equations (79 variables: photons and polarisation to l = 12,
massless neutrinos to l = 50; source functions kernel_spec.sources_flat_pk) on the 106 Chebyshev-panel k nodes of
kernel_spec.pk_k_nodes (1e-4 to 100 /Mpc) and the 73 redshift saves of kernel_spec.PK_Z; pk_d1_problem.make_post(K, z = 0)
interpolates delta_cb / k^2 panel by panel (barycentric, in ln k) onto K, multiplies by k^2 and by the primordial spectrum
2 pi^2 / k^3 A_s (k / k_pivot)^(n_s - 1). Output grid: K = 400 log-spaced points, 1e-4 to 1 /Mpc. Arithmetic is float64.

usage: python gravitax/gpu/pk_route.py PARAMS_NPZ|FID OUT_DIR [REFS_DIR[:REFS_DIR2]]
  PARAMS_NPZ is an archive with the sampled parameter columns and a 'fixed' entry; FID uses the fiducial cosmology, held in
  memory. Outputs go to OUT_DIR.

Environment variables read by this module (all optional):
  PKO_BATCHES       batch sizes, space separated (default "1 16 128 512").
  PKO_CONFIGS          configurations to run, space separated (default "analysis fast"); the syntax is given below.
  PKO_DEVICE        device of the kernel, cuda (default) or cpu.
  PKO_REC           recombination model of the thermodynamics, recfast_he_fit (default) or recfast.
  PKO_BLOCK, PKO_BLOCK_SMALL   launch block of the per-thread kernel above 128 cosmologies and up to 128 (default 128, then PKO_BLOCK).
  PKO_LAYOUT        warp selects the warp-per-trajectory kernel layout for batches up to PKO_LAYOUT_BMAX (default 128).
  PKO_WARP_FIELD    matvec or code: how the warp kernel evaluates the right-hand side (needs PKO_LAYOUT=warp).
  PKO_PRECISION     float32 builds the kernel in single precision; the post-processing stays float64.
  PKO_LU            1 or exact: reciprocal form used in the kernel's LU factorisation (lu_reciprocal option).
  PKO_WARP_BLOCK    launch block of the warp kernels, one multiple of 32 or five comma-separated ones (one per phase of the _p5 solve).
  PKO_WARP_MAXRREG  register cap of the warp kernel builds (CUDA only).
  PKO_HIER_RESIDUAL residual check of the kernels with a changed hierarchy (componentwise, normwise or normwise_cheap).
  PKO_PRE_DEVICE    card (default) or cpu: device of the pre stage.
  PKO_PRE_REC       jax (default) or gpu: recombination in the JAX thermodynamics or in the recombination kernel.
  PKO_REC_DEVICE    cpu runs the recombination kernel on the host (with PKO_PRE_REC=gpu and the pre stage on the card).
  PKO_REC_RTOL, PKO_REC_ATOL   relative and absolute tolerance of the recombination kernel.
  PKO_SPLINES       spline table construction, default or fast (sets E2E_SPLINES).
  PKO_REC_SOLVE     lu or cramer: 3x3 solves of the recombination scan (sets E2E_REC_SOLVE).
  PKO_TRIDIAG       lax or pcr: tridiagonal solves of the spline tables (sets E2E_TRIDIAG).
  PKO_REION_ROOT    bisect (default) or grid_newton: root finder of the reionisation redshift.
  PKO_P5_JIT, PKO_P5_FUSE, PKO_P5_MERGE23, PKO_P5_ONE, PKO_P5_ONE_MAXRREG   options of the five-phase solve (gravitax/gpu/pk_p5.py).
  GRADSOLVE_CPU_THREADS   number of host threads of the CPU kernel build.

Configurations (PKO_CONFIGS). A name is a tolerance set, then optional suffixes.
  analysis = kernel_spec.pk_tolerances times the tolerance factor of the preset; fast = the same times 1.
  _k5      only the k nodes of the panels up to 5 /Mpc (97 of the 106); the output grid k <= 1 /Mpc lies inside these panels.
  loose<f>_k5   tolerances scaled by f (3, 10, 30 or 100) on the _k5 node set.
  split<lo>_<hi>[v<vlo>]   per-node tolerance factors: lo below k = 0.4, hi above, vlo below k = 3e-3.
  _h<lg>_<lp>_<lnr>   hierarchy of photons to l = lg, polarisation to l = lp, massless neutrinos to l = lnr (default 12_12_50, 79 variables).
  _n<c1>-<c2>-<c3>-<c4>[-<c5>][_e<e1>[+<e2>...]]   Chebyshev node counts on the panels with edges 1e-4, 3e-3, 0.02, 0.4, 5 (100 with
                five counts); _e replaces the last panel edges by the listed ones (the last must be at least the largest output k, 1).
  _z0      one save at z = 0 (the end of every trajectory) instead of the 73 redshifts.
  _dk      trajectories launched from the highest k down instead of ascending k.
  _ns      kernel built without saves; delta_c and delta_b are read from the final state (implies a single save).
  _p5      five-phase reduced-state kernel of gravitax/gpu/pk_p5.py (needs _ns, no _h): neutrino hierarchy to l = 25 and then a fluid after k tau = 40;
                photons to l = 4 before tau = 180 Mpc, to l = 24 up to max(40 / k, 600 Mpc), then l = 4 with polarisation l = 4.
  Suffix order: base, _k5 or _n, _h, then _z0, _dk, _ns, _p5 (for example fast_k5_h8_8_30_z0_dk, fast_k5_ns_p5)."""
import contextlib, hashlib, importlib.metadata as md, json, os, re, sys, time, traceback

if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
    sys.path.insert(0, ROOT)
    import numpy as np
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    POOL, OUT = sys.argv[1], sys.argv[2]
    REFS = [d for d in (sys.argv[3].split(":") if len(sys.argv) > 3 else []) if d]
    BATCHES = [int(b) for b in os.environ.get("PKO_BATCHES", "1 16 128 512").split()]
    ARMS_RUN = os.environ.get("PKO_CONFIGS", "analysis fast").split()
    KDEV = os.environ.get("PKO_DEVICE", "cuda")
    REC = os.environ.get("PKO_REC", "recfast_he_fit")
    BREAKDOWN = os.environ.get("PKO_BREAKDOWN", "1") == "1"
    BLOCK = int(os.environ.get("PKO_BLOCK", "128"))
    # PKO_BLOCK_SMALL: the launch block for B <= 128 (default: PKO_BLOCK).
    BLOCK_SMALL = int(os.environ.get("PKO_BLOCK_SMALL") or BLOCK)
    # Optional C.build keyword arguments of the P(k) kernel, passed only when set: PKO_LAYOUT=warp (layout="warp"),
    # PKO_WARP_FIELD=matvec|code (warp_field=), PKO_PRECISION=float32 (precision=; with the warp layout it needs warp_field="code").
    # The warp kernel runs at B <= PKO_LAYOUT_BMAX (default 128) with launch block WARP_BLOCK (32); the per-thread kernel runs above it.
    # PKO_PRECISION applies to every build, the layout and field to the warp build only.
    LAYOUT = os.environ.get("PKO_LAYOUT") or ""
    WARP_FIELD = os.environ.get("PKO_WARP_FIELD") or ""
    PRECISION = os.environ.get("PKO_PRECISION") or ""
    LAYOUT_BMAX = int(os.environ.get("PKO_LAYOUT_BMAX") or 128)
    WARP_BLOCK = 32
    # PKO_WARP_BLOCK (default 32): the launch block of the warp kernels, in whole warps: one integer for every warp kernel, or five
    # comma-separated blocks, one per phase of the _p5 solve (the other warp kernels then take the first).
    # PKO_WARP_MAXRREG (default: no cap): register cap of the warp builds. PKO_P5_JIT=1 is read by pk_p5.py (the _p5 solve as one jitted call).
    _WB = [int(x) for x in (os.environ.get("PKO_WARP_BLOCK") or "").replace(" ", "").split(",") if x]
    if not (all(b >= 32 and b % 32 == 0 and b <= 1024 for b in _WB) and len(_WB) in (0, 1, 5)):
        raise AssertionError(f"PKO_WARP_BLOCK: expected one block or five, each a multiple of 32 up to 1024: {_WB}")
    WARP_BLOCK_P5 = WARP_BLOCK if not _WB else (_WB[0] if len(_WB) == 1 else tuple(_WB))
    if _WB:
        WARP_BLOCK = _WB[0]
    WARP_MAXRREG = int(os.environ.get("PKO_WARP_MAXRREG") or 0)
    PK5_JIT_ON = lambda: os.environ.get("PKO_P5_JIT") == "1"      # (pk_p5.JIT reads the same variable)
    if not (LAYOUT in ("", "warp") and WARP_FIELD in ("", "matvec", "code") and PRECISION in ("", "float32") and LAYOUT_BMAX >= 1):
        raise AssertionError((LAYOUT, WARP_FIELD, PRECISION, LAYOUT_BMAX))
    if not (LAYOUT or not WARP_FIELD):
        raise AssertionError("PKO_WARP_FIELD needs PKO_LAYOUT=warp")
    if not (not (LAYOUT and PRECISION == "float32") or WARP_FIELD == "code"):
        raise AssertionError('PKO_PRECISION=float32 with the warp layout needs PKO_WARP_FIELD=code (warp_field="code")')
    PRE_REC = os.environ.get("PKO_PRE_REC", "jax")
    SPLINES = os.environ.get("PKO_SPLINES", "")
    REC_SOLVE = os.environ.get("PKO_REC_SOLVE", "")
    TRIDIAG = os.environ.get("PKO_TRIDIAG", "")        # pcr: tridiagonal solves of the spline tables by parallel cyclic reduction (E2E_TRIDIAG; default lax)
    if not (TRIDIAG in ("", "lax", "pcr")):
        raise AssertionError(TRIDIAG)
    if not (KDEV in ("cuda", "cpu") and REC in ("recfast_he_fit", "recfast")):
        raise AssertionError((KDEV, REC))
    if not (PRE_REC in ("jax", "gpu") and SPLINES in ("", "lapack", "fast") and REC_SOLVE in ("", "lu", "cramer")):
        raise AssertionError((PRE_REC, SPLINES, REC_SOLVE))
    if SPLINES:                                   # e2e_kernel reads these at import
        os.environ["E2E_SPLINES"] = SPLINES
    if REC_SOLVE:
        os.environ["E2E_REC_SOLVE"] = REC_SOLVE
    if TRIDIAG:
        os.environ["E2E_TRIDIAG"] = TRIDIAG
    if not (not os.environ.get("PK_TOL_FACTOR")):
        raise AssertionError("PK_TOL_FACTOR must be unset: it would scale the P(k) tolerances inside pk_d1_problem")
    os.makedirs(OUT, exist_ok=True)
    K = np.geomspace(1e-4, 1.0, 400)
    KB = [(1e-4, 0.01), (0.01, 0.02), (0.02, 0.1), (0.1, 0.45), (0.45, 1.0)]
    SAMPLED = ("omega_b_h2", "omega_c_h2", "h", "n_s", "A_s", "tau_reion")
    FID = {"omega_b_h2": 0.02237, "omega_c_h2": 0.1200, "h": 0.6736, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544}
    FIXED0 = {"N_eff": 3.044, "T_cmb": 2.7255, "Y_He": 0.245, "k_pivot": 0.05}


    def md5(path):
        return hashlib.md5(open(path, "rb").read()).hexdigest()


    # ---- parameter archive (rows, batch plan, fixed block), read before anything is traced
    if POOL == "FID":
        nmax = max(BATCHES)
        P = {k: np.full(nmax, v) for k, v in FID.items()}
        P.update({f"plan_B{B}_rep{r}": np.array([0, B]) for B in BATCHES for r in range(2)})
        P["fixed"] = np.array(json.dumps(FIXED0))
        pool_md5 = "in-memory fiducial parameters"
    else:
        _z = np.load(POOL)
        P = {k: _z[k] for k in _z.files}
        pool_md5 = md5(POOL)
    fixed = json.loads(str(P["fixed"])) if "fixed" in P else dict(FIXED0)

    # ---- GRAVITAX modules; the fixed block and the recombination flag go into e2e_kernel.BASE before pk_d1_problem is imported
    # (its start-time floor T0_FLOOR is computed from E.BASE at import)
    from gravitax.gpu import e2e_kernel as E
    base_before = {k: E.BASE.get(k) for k in ("T_cmb", "N_eff", "Y_He", "k_pivot", "mnu", "recombination", "TCMB", "YHe", "nnu")}
    for key, alias in (("T_cmb", "TCMB"), ("N_eff", "nnu"), ("Y_He", "YHe"), ("k_pivot", None)):
        E.BASE[key] = float(fixed[key])
        if alias and alias in E.BASE:
            E.BASE[alias] = float(fixed[key])
    if REC == "recfast_he_fit":
        E.BASE["recombination"] = "recfast_he_fit"      # the refitted recombination model
    if not (float(E.BASE.get("mnu", 0.0)) == 0.0):
        raise NotImplementedError("This configuration is not available in this release.")
    from gravitax.gpu import pk_d1_problem as PK
    from gravitax.gpu import pk_speed as PS  # variants of the default route
    from gravitax import kernel_spec as KS
    from gravitax.assembly import _panel_barycentric_interp1d, _cheb_panel_nodes
    from gradsolve.cuda import cuda_rodas5p as C

    PRESET_DIR = os.path.join(ROOT, "gravitax", "data", "reference_preset")
    preset = json.load(open(os.path.join(PRESET_DIR, "preset.json")))
    FACTOR_ANALYSIS = float(preset["tolerance_factor"])
    if not (FACTOR_ANALYSIS == 0.1):
        raise AssertionError(FACTOR_ANALYSIS)
    if os.environ.get("PRESET_TOL_FACTOR"):
        if not (float(os.environ["PRESET_TOL_FACTOR"]) == FACTOR_ANALYSIS):
            raise AssertionError("the tolerance factor must equal the tolerance_factor of preset.json")
    if not (os.environ.get("PRESET_GPU_FMA", "1") == "1"):
        raise AssertionError
    if not (preset["pk_kernel"]["rhs"].startswith("kernel_spec.rhs_flat_pk (photons 12, massless nu 50, NVAR 79)")):
        raise AssertionError
    if not (int(KS.NVAR_PK) == 79 and int(KS.PK_LMAXNR) == 50 and int(KS.LMAX) == 12):
        raise AssertionError
    NV, NSAVE = int(KS.NVAR_PK), int(PK.NSAVE)
    KN = np.asarray(PK.K_NODES_NP)
    SPEC_FULL = KS.PK_PANELS
    SPEC_K5 = (tuple(SPEC_FULL[0][:-1]), tuple(SPEC_FULL[1][:-1]))
    if not (float(SPEC_K5[0][-1]) == 5.0 and float(SPEC_K5[0][-2]) < K[-1] < float(SPEC_K5[0][-1])):
        raise AssertionError
    NK_K5 = int(_cheb_panel_nodes(SPEC_K5).size)
    if not (np.array_equal(_cheb_panel_nodes(SPEC_K5), KN[:NK_K5])):
        raise AssertionError("the k <= 5 panels must be the first nodes of the full set")
    ARMS = {"analysis": (FACTOR_ANALYSIS, PK.N_K, SPEC_FULL), "fast": (1.0, PK.N_K, SPEC_FULL),
            "analysis_k5": (FACTOR_ANALYSIS, NK_K5, SPEC_K5), "fast_k5": (1.0, NK_K5, SPEC_K5)}
    # Looser-tolerance configurations: the k <= 5 node set with the P(k) kernel tolerances (rtol and atol) scaled by 3, 10, 30 or 100.
    ARMS.update({f"loose{int(f)}_k5": (float(f), NK_K5, SPEC_K5) for f in (3, 10, 30, 100)})
    # Per-k tolerance split: one factor below K_SPLIT and another above it. Factor arrays over the first NK_K5 nodes.
    K_SPLIT = 0.4
    _lo = KN[:NK_K5] < K_SPLIT
    def _split(f_lo, f_hi, f_vlo=None):
        a = np.where(_lo, float(f_lo), float(f_hi))
        if f_vlo is not None:
            a = np.where(KN[:NK_K5] < 3e-3, float(f_vlo), a)
        return a
    ARMS.update({"split3_100_k5": (_split(3, 100), NK_K5, SPEC_K5), "split10_100_k5": (_split(10, 100), NK_K5, SPEC_K5),
                 "split10_300_k5": (_split(10, 300), NK_K5, SPEC_K5), "split5_300v30_k5": (_split(5, 300, 30), NK_K5, SPEC_K5),
                 "split10_200_k5": (_split(10, 200), NK_K5, SPEC_K5)})
    # ---- configurations beyond the table above: the suffixes of the module docstring (_k5; _n counts [_e edge]; _h lg_lp_lnr)
    _ARM_RE = re.compile(r"^(analysis|fast|loose(\d+)|split(\d+)_(\d+)(?:v(\d+))?)(_k5)?(?:_n(\d+(?:-\d+)+)(?:_e([0-9.]+(?:\+[0-9.]+)*))?)?(?:_h(\d+)_(\d+)_(\d+))?$")
    HIER_DEFAULT = (int(KS.LMAX), int(KS.LMAX), int(KS.PK_LMAXNR))


    def _parse_arm(name):
        m = _ARM_RE.match(name)
        if m is None:
            return None
        base, loose, s_lo, s_hi, s_vlo, k5, counts, edge, hg, hp, hn = m.groups()
        fac = FACTOR_ANALYSIS if base == "analysis" else (1.0 if base == "fast" else (float(loose) if loose else None))
        if not (not (k5 and counts)):
            raise AssertionError(f"{name}: _k5 and _n<counts> cannot be combined")
        if counts:
            cn = tuple(int(x) for x in counts.split("-"))
            if not (4 <= len(cn) <= 5 and min(cn) >= 4):
                raise AssertionError(f"{name}: four or five panel node counts, each at least 4")
            el = tuple(float(e) for e in edge.split("+")) if edge else (float(SPEC_FULL[0][len(cn)]),)   # replaces the last len(el) edges
            edges = tuple(float(e) for e in SPEC_FULL[0][:len(cn) + 1 - len(el)]) + el
            if not (len(edges) == len(cn) + 1 and all(a < b for a, b in zip(edges[:-1], edges[1:])) and edges[-1] >= float(K[-1])):
                raise AssertionError(f"{name}: panel edges {edges}")
            spec = (edges, cn)
        else:
            if not (not edge):
                raise AssertionError(name)
            spec = SPEC_K5 if k5 else SPEC_FULL
        if s_lo:       # split<lo>_<hi>[v<vlo>] on any node set: tolerance factor lo below K_SPLIT, hi above, vlo below k 3e-3 (as the table's split entries)
            kn = np.asarray(_cheb_panel_nodes(spec))
            fac = np.where(kn < K_SPLIT, float(s_lo), float(s_hi))
            if s_vlo:
                fac = np.where(kn < 3e-3, float(s_vlo), fac)
        hier = (int(hg), int(hp), int(hn)) if hg else None
        return fac, spec, (None if hier == HIER_DEFAULT else hier)


    ARM_HIER, ARM_OPT = {}, {}
    _OPT_RE = re.compile(r"^(.+?)((?:_z0|_ns|_dk|_p5)+)$")


    def _resolve_arm(base):
        """Table entry (factor, nk, spec) and hierarchy of a configuration name without the _z0 / _dk / _ns / _p5 suffixes."""
        _mh = re.match(r"^(.+)_h(\d+)_(\d+)_(\d+)$", base)
        if base in ARMS:
            return ARMS[base], ARM_HIER.get(base)
        if _mh and _mh.group(1) in ARMS:                       # a table entry (split..._k5, ...) with a hierarchy suffix
            _hh = tuple(int(x) for x in _mh.groups()[1:])
            return ARMS[_mh.group(1)], (None if _hh == HIER_DEFAULT else _hh)
        _pa = _parse_arm(base)
        if not (_pa is not None):
            raise AssertionError(f"unknown configuration {base!r}")
        return (_pa[0], int(_cheb_panel_nodes(_pa[1]).size), _pa[1]), _pa[2]


    for _a in ARMS_RUN:
        _mo = _OPT_RE.match(_a)
        _base, _opts = (_mo.group(1), frozenset(_mo.group(2).split("_")[1:])) if _mo else (_a, frozenset())
        ARM_OPT[_a] = _opts
        if _a not in ARMS:
            ARMS[_a], ARM_HIER[_a] = _resolve_arm(_base)
    NODES = {a: np.asarray(_cheb_panel_nodes(ARMS[a][2])) for a in ARMS}
    PREFIX = {a: bool(NODES[a].size <= KN.size and np.array_equal(NODES[a], KN[:NODES[a].size])) for a in ARMS}
    if not (all(NODES[a].size == ARMS[a][1] for a in ARMS)):
        raise AssertionError
    ROW0 = int(np.argmin(np.abs(PK.Z_SAVE - 0.0)))
    if not (PK.Z_SAVE[ROW0] == 0.0 and ROW0 == NSAVE - 1):
        raise AssertionError

    # ---- kernel build: the P(k) build options (no tangents), the live mask and the safeguard statistics
    thr = dict(cpu_threads=True) if KDEV == "cpu" and os.environ.get("GRADSOLVE_CPU_THREADS") else {}
    BUILD_KW = dict(sources=KS.sources_flat_pk, src_row=4, controller="gravitax", norm_idx=tuple(int(i) for i in KS.PK_NORM_IDX),
                    device=KDEV, fmad=True, residual_check="componentwise", **thr)
    # PKO_LU=1: lu_reciprocal on the P(k) build; PKO_LU=exact: lu_reciprocal="exact" (exact division).
    if os.environ.get("PKO_LU") == "1":
        BUILD_KW["lu_reciprocal"] = True
    elif os.environ.get("PKO_LU") == "exact":
        BUILD_KW["lu_reciprocal"] = "exact"
    if PRECISION:
        BUILD_KW["precision"] = PRECISION
    WARP_KW = dict(layout="warp", **({"warp_field": WARP_FIELD} if WARP_FIELD else {})) if LAYOUT else None   # added to BUILD_KW for the warp builds
    if LAYOUT and WARP_MAXRREG:
        WARP_KW["maxrregcount"] = WARP_MAXRREG      # PKO_WARP_MAXRREG: applies to CUDA builds only
    t = time.perf_counter()
    H = C.build(KS.rhs_flat_pk, NV, 7, int(KS.TAB_LEN), **BUILD_KW)
    t_built = time.perf_counter()
    build_s = t_built - t
    KDEV_JAX = C._jax_device(H)
    # kernels of another hierarchy (configurations _h<lg>_<lp>_<lnr>): one build each
    HV, HS, BUILD_HIER_S = {}, {None: H}, {}
    # PKO_HIER_RESIDUAL: the residual_check of the builds with another hierarchy (the default kernel keeps BUILD_KW's). Unset: the
    # default's, except for a hierarchy larger than the default's in any multipole (e.g. 12_12_100), which uses 'normwise_cheap'.
    HIER_RES = os.environ.get("PKO_HIER_RESIDUAL") or None
    if not (HIER_RES in (None, "componentwise", "normwise", "normwise_cheap")):
        raise AssertionError(HIER_RES)
    HIER_RES_USED = {}
    for _h in sorted({ARM_HIER.get(a) for a in ARMS_RUN} - {None}):
        HV[_h] = PS.hier_variant(*_h)
        _raised = any(x > y for x, y in zip(_h, HIER_DEFAULT))
        HIER_RES_USED["%d_%d_%d" % _h] = HIER_RES or ("normwise_cheap" if _raised else BUILD_KW["residual_check"])
        t = time.perf_counter()
        HS[_h] = C.build(HV[_h]["rhs"], int(HV[_h]["nvar"]), 7, int(KS.TAB_LEN), **dict(BUILD_KW, residual_check=HIER_RES_USED["%d_%d_%d" % _h]))
        BUILD_HIER_S["%d_%d_%d" % _h] = time.perf_counter() - t
    NVA = {a: (NV if ARM_HIER.get(a) is None else int(HV[ARM_HIER[a]]["nvar"])) for a in ARMS}
    # _ns configurations (final state only): the kernel is built without saves (no sources=, so no dense output); the single save of z = 0 is the
    # end of every trajectory, so delta_c and delta_b are read from the final state yf. One build per hierarchy.
    HS_NS, BUILD_NS_S = {}, {}
    for _a in ARMS_RUN:
        _h = ARM_HIER.get(_a)
        if "ns" in ARM_OPT[_a] and "p5" not in ARM_OPT[_a] and _h not in HS_NS:         # _p5 configurations build their own five kernels
            _kw = {k: v for k, v in BUILD_KW.items() if k not in ("sources", "src_row")}
            if _h is not None:
                _kw["residual_check"] = HIER_RES_USED["%d_%d_%d" % _h]
            t = time.perf_counter()
            HS_NS[_h] = C.build(KS.rhs_flat_pk if _h is None else HV[_h]["rhs"], NV if _h is None else int(HV[_h]["nvar"]), 7, int(KS.TAB_LEN), **_kw)
            BUILD_NS_S["default" if _h is None else "%d_%d_%d" % _h] = time.perf_counter() - t
    # _p5 configurations (the five-phase reduced-state kernel, pk_p5.py): five builds without saves, shared by all _p5 configurations; one P5 object per configuration
    P5S, P5_BUILD_S, P5_LIST, P5_LIST_W, P5_WARP_BUILD_S, P5_WARP_FIELDS = {}, [], None, None, [], []
    if any("p5" in ARM_OPT[_a] for _a in ARMS_RUN):
        for _a in ARMS_RUN:
            if "p5" in ARM_OPT[_a]:
                if not ("ns" in ARM_OPT[_a] and ARM_HIER.get(_a) is None):
                    raise AssertionError(f"{_a}: _p5 requires _ns and the default hierarchy (no _h suffix)")
        from gravitax.gpu import pk_p5 as PK5  # imported only for _p5 configurations
        P5_LIST, P5_BUILD_S = PK5.build_phases(BUILD_KW, log=lambda s: print("GXPK", s, flush=True))
        if LAYOUT:       # warp builds of the five phases (PKO_LAYOUT=warp [, PKO_WARP_FIELD]; float32 through BUILD_KW), used at B <= PKO_LAYOUT_BMAX with block WARP_BLOCK
            P5_LIST_W, P5_WARP_BUILD_S = PK5.build_phases(dict(BUILD_KW, **WARP_KW), log=lambda s: print("GXPK warp", s, flush=True), fields=P5_WARP_FIELDS)
            print("GXPK p5 warp_field per phase", json.dumps([(r["phase"], r["requested"], r["used"]) for r in P5_WARP_FIELDS]), flush=True)
    # warp builds (PKO_LAYOUT=warp): the same builds with layout="warp" [, warp_field=], used at B <= PKO_LAYOUT_BMAX; none when unset
    HW, HW_NS, BUILD_WARP_S = {}, {}, {}
    if LAYOUT:
        def _twin_kw(h, ns=False):
            kw = dict(BUILD_KW, **WARP_KW)
            if ns:
                kw = {k: v for k, v in kw.items() if k not in ("sources", "src_row")}
            if h is not None:
                kw["residual_check"] = HIER_RES_USED["%d_%d_%d" % h]
            return kw
        _hs = {ARM_HIER.get(a) for a in ARMS_RUN if "ns" not in ARM_OPT[a]}          # the kernel with saves, for the configurations that use it
        for _h in sorted(_hs, key=lambda x: (x is not None, x)):
            t = time.perf_counter()
            HW[_h] = C.build(KS.rhs_flat_pk if _h is None else HV[_h]["rhs"], NV if _h is None else int(HV[_h]["nvar"]), 7, int(KS.TAB_LEN), **_twin_kw(_h))
            BUILD_WARP_S["default" if _h is None else "%d_%d_%d" % _h] = time.perf_counter() - t
        for _h in sorted({ARM_HIER.get(a) for a in ARMS_RUN if "ns" in ARM_OPT[a] and "p5" not in ARM_OPT[a]}, key=lambda x: (x is not None, x)):   # _p5 configurations build their own five warp kernels
            t = time.perf_counter()
            HW_NS[_h] = C.build(KS.rhs_flat_pk if _h is None else HV[_h]["rhs"], NV if _h is None else int(HV[_h]["nvar"]), 7, int(KS.TAB_LEN), **_twin_kw(_h, True))
            BUILD_WARP_S["ns_" + ("default" if _h is None else "%d_%d_%d" % _h)] = time.perf_counter() - t


    def kernel_for(arm, B, ns):
        """(handle, launch block) for a batch of B cosmologies: the warp kernel at B <= PKO_LAYOUT_BMAX when PKO_LAYOUT=warp (block WARP_BLOCK),
    else the default per-thread kernel (block PKO_BLOCK_SMALL at B <= 128, PKO_BLOCK above)."""
        h = ARM_HIER.get(arm)
        if LAYOUT and B <= LAYOUT_BMAX:
            return (HW_NS if ns else HW)[h], WARP_BLOCK
        return (HS_NS if ns else HS)[h], (BLOCK_SMALL if B <= 128 else BLOCK)


    def single_save(arm):
        return "z0" in ARM_OPT[arm] or "ns" in ARM_OPT[arm]

    TOL, T0S = {}, {}
    for arm, (fac, nk, _) in ARMS.items():
        rt0, at0 = KS.pk_tolerances(NODES[arm])               # the per-node rule of pk_d1_problem.RTOL / ATOL (PK_TOL_FACTOR unset)
        rt, at = rt0 * fac, at0 * fac
        t0n = np.maximum(np.maximum(np.minimum(0.001 / NODES[arm], 0.1), 1e-5), float(PK.T0_FLOOR))
        if PREFIX[arm]:                                       # the table's configurations: the same numbers as the first nk of the 106
            if not (np.array_equal(rt, np.asarray(PK.RTOL)[:nk] * fac) and np.array_equal(at, np.asarray(PK.ATOL)[:nk] * fac)):
                raise AssertionError(arm)
            if not (np.array_equal(t0n, PK.T0_NP[:nk])):
                raise AssertionError(arm)
        TOL[arm] = (jax.device_put(jnp.asarray(rt), KDEV_JAX), jax.device_put(jnp.asarray(at), KDEV_JAX), rt, at)
        T0S[arm] = jax.device_put(jnp.asarray(t0n), KDEV_JAX)
        if "p5" in ARM_OPT.get(arm, ()):
            P5S[arm] = PK5.P5(NODES[arm], t0n, P5_LIST, P5_LIST_W, LAYOUT_BMAX, WARP_BLOCK_P5)


    def make_post(nodes, spec, row=None):
        """pk_d1_problem.make_post's core (z = 0 row) on the node set 'nodes' and the panel spec 'spec'; the full node set uses
    pk_d1_problem.make_post itself. row: the save row of z = 0 (None: that of the 73-save layout; 0 for the single-save configurations)."""
        nk = nodes.size
        row = ROW0 if row is None else row
        if nk == PK.N_K and np.array_equal(nodes, KN) and row == ROW0:
            post, _ = PK.make_post(K, (0.0,))
            return lambda S, pr: post(S, pr)[:, 0, :]
        lnk_out, lnk_n = jnp.log(jnp.asarray(K)), jnp.log(jnp.asarray(nodes))
        ko, kn = jnp.asarray(K), jnp.asarray(nodes)

        def core(S, A_s, n_s, k_pivot, n_run):
            d = S[:, [row], 0] / kn[:, None] ** 2
            T = _panel_barycentric_interp1d(lnk_out, lnk_n, d, spec=spec)
            dk = T * ko[:, None] ** 2
            k_ratio = ko / k_pivot
            lr = jnp.log(k_ratio)
            Pr = 2.0 * jnp.pi ** 2 / ko ** 3 * A_s * jnp.exp(((n_s - 1.0) + 0.5 * n_run * lr) * lr)
            return (Pr[:, None] * dk ** 2).T[0]
        f = jax.jit(jax.vmap(core))
        return lambda S, pr: f(S, pr["A_s"], pr["n_s"], pr["k_pivot"], pr["n_run"])


    POSTS = {arm: make_post(NODES[arm], ARMS[arm][2], row=(0 if single_save(arm) else None)) for arm in ARMS_RUN}
    _PERMS = {}


    def launch_order(arm, B):
        """order= of prepare_device: 'k' (ascending k, all cosmologies of a k together) or, for the _dk configurations, the
    permutation that runs the highest k first (stable: ties keep the caller's order)."""
        if "dk" not in ARM_OPT[arm]:
            return "k"
        if (arm, B) not in _PERMS:
            _PERMS[(arm, B)] = np.argsort(-np.tile(NODES[arm], B), kind="stable")
        return _PERMS[(arm, B)]


    def solve(pr, B, arm):
        """The P(k) kernel on the configuration's nk nodes of every cosmology: S (B, nk, NSAVE, 3), status, accepted, rejected. The
    pre's y0 / p have the configuration's nodes first (the table's configurations: the first nk of the 106; other node sets: their own pre)."""
        nk, nv = ARMS[arm][1], NVA[arm]
        rt, at = TOL[arm][0], TOL[arm][1]
        if "p5" in ARM_OPT[arm]:        # five launches (pk_p5.py); delta_cb from the final state of each mode's last phase
            return P5S[arm].solve(pr, B, rt, at, T0S[arm], BLOCK_SMALL if B <= 128 else BLOCK)
        if "ns" in ARM_OPT[arm]:        # the kernel without saves: yf is y at t1 = tau0, i.e. z = 0
            Hn, blk = kernel_for(arm, B, True)
            inp = C.prepare_device(Hn, pr["y0"][:, :nk].reshape(B * nk, nv), pr["p"][:, :nk].reshape(B * nk, 7),
                                   t0=jnp.tile(T0S[arm], B), t1=jnp.repeat(pr["t_save"][:, -1], nk), rtol=jnp.tile(rt, B),
                                   atol=jnp.tile(at, B), tab=pr["tab"], group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk),
                                   order=launch_order(arm, B))
            yf, n_acc, n_rej, status = Hn.run(inp, max_steps=int(KS.PK_MAX_STEPS), block=blk)
            if PRECISION:
                yf = yf.astype(jnp.float64)                              # with a float32 kernel the post-processing and the final-state arithmetic stay float64
            pp = pr["p"][:, :nk].reshape(B * nk, 7)                      # sources_flat_pk's delta_cb from the final state
            yc, yb = yf[1], yf[2]
            S = jnp.stack([(pp[:, 3] * yc + pp[:, 4] * yb) / (pp[:, 3] + pp[:, 4]), yc, yb], -1)
            return S.reshape(B, nk, 1, 3), status, n_acc, n_rej
        Hh, blk = kernel_for(arm, B, False)
        if "z0" in ARM_OPT[arm]:        # the single save at z = 0 (= the end of every trajectory, t1 = tau0): the last of the 73
            sv_t, sv_s, ns = pr["t_save"][:, -1:], pr["src"][:, -1:, :], 1
        else:
            sv_t, sv_s, ns = pr["t_save"], pr["src"], NSAVE
        inp = C.prepare_device(Hh, pr["y0"][:, :nk].reshape(B * nk, nv), pr["p"][:, :nk].reshape(B * nk, 7),
                               t0=jnp.tile(T0S[arm], B), t1=jnp.repeat(pr["t_save"][:, -1], nk), rtol=jnp.tile(rt, B),
                               atol=jnp.tile(at, B), tab=pr["tab"], group=jnp.repeat(jnp.arange(B, dtype=jnp.int32), nk),
                               save_times=sv_t, srctab=sv_s, order=launch_order(arm, B))
        yf, n_acc, n_rej, status, S = Hh.run(inp, max_steps=int(KS.PK_MAX_STEPS), block=blk)
        if PRECISION:
            S = S.astype(jnp.float64)                                    # with a float32 kernel the post-processing stays float64
        return S.reshape(B, nk, ns, -1), status, n_acc, n_rej


    # PKO_PRE_DEVICE: 'card' (default) or 'cpu' = the pre stage (thermodynamics and tables, one jit(vmap)) on the host CPU; its outputs
    # are then moved to the kernel's device.
    PRE_DEV = os.environ.get("PKO_PRE_DEVICE", "card")
    if not (PRE_DEV in ("card", "cpu")):
        raise AssertionError(PRE_DEV)
    # PKO_PRE_REC=gpu with PKO_PRE_DEVICE=cpu: the whole pre on the host CPU with the CPU build of the recombination kernel
    # (GRADSOLVE_CPU_THREADS=<n> spreads the cosmologies over n host threads) in place of the JAX recombination scan; its outputs are
    # then moved to the kernel's device, as for PKO_PRE_DEVICE=cpu.
    _PRE_CPU = jax.devices("cpu")[0] if PRE_DEV == "cpu" else None

    # The pre stage per (node set, hierarchy): the default (the 106 nodes, 79 variables) is pk_d1_problem.pre (PKO_PRE_REC=jax) or
    # its variant with the recombination kernel (PKO_PRE_REC=gpu); configurations with other nodes or another hierarchy have their own jit.
    # PKO_REC_DEVICE=cpu: with PKO_PRE_REC=gpu and the pre on the card, only the recombination kernel runs on the host
    # (pk_speed.make_pre_rec(..., rec_device='cpu'); GRADSOLVE_CPU_THREADS threads); the rest of the pre stays on the card.
    REC_DEVICE = os.environ.get("PKO_REC_DEVICE") or None
    if not (REC_DEVICE in (None, "cpu")):
        raise AssertionError(REC_DEVICE)
    if not (REC_DEVICE is None or (PRE_REC == "gpu" and PRE_DEV == "card")):
        raise AssertionError("PKO_REC_DEVICE=cpu requires PKO_PRE_REC=gpu and PKO_PRE_DEVICE=card")
    # PKO_REION_ROOT: root finder of the reionisation redshift, thermodynamics._REION_ROOT: 'bisect' (default; sequential bisections)
    # or 'grid_newton' (a vectorised bracket followed by Newton steps).
    if os.environ.get("PKO_REION_ROOT"):
        from gravitax import thermodynamics as _TH
        if not (os.environ["PKO_REION_ROOT"] in ("bisect", "grid_newton")):
            raise AssertionError(os.environ["PKO_REION_ROOT"])
        _TH._REION_ROOT = os.environ["PKO_REION_ROOT"]
    REC_RTOL_X = float(os.environ.get("PKO_REC_RTOL") or E.REC_RTOL)
    REC_ATOL_X = float(os.environ.get("PKO_REC_ATOL") or E.REC_ATOL)
    PRE_FNS, PRE_BUILD_S = {}, {}


    def pre_key(arm):
        sp = ARMS[arm][2]
        return (None if PREFIX[arm] else (tuple(sp[0]), tuple(sp[1])), ARM_HIER.get(arm))


    def get_pre(arm):
        key = pre_key(arm)
        if key not in PRE_FNS:
            t = time.perf_counter()
            nodes = None if key[0] is None else NODES[arm]
            take = None if key[1] is None else HV[key[1]]["take"]
            if PRE_REC == "gpu":
                PRE_FNS[key] = PS.make_pre_rec("cpu" if PRE_DEV == "cpu" else KDEV, nodes, take, rtol=REC_RTOL_X, atol=REC_ATOL_X, he_fit=(REC == "recfast_he_fit"),
                                               **({"rec_device": REC_DEVICE} if REC_DEVICE else {}))
            else:
                PRE_FNS[key] = PS.make_pre(nodes, take)
            PRE_BUILD_S[str(key)] = time.perf_counter() - t
        return PRE_FNS[key]


    def pre_dev(th, arm):
        fn = get_pre(arm)
        if _PRE_CPU is None:
            return fn(th)
        with jax.default_device(_PRE_CPU):
            pr = fn(jax.device_put(th, _PRE_CPU))
        return jax.device_put(pr, KDEV_JAX)


    for _a in ARMS_RUN:                                   # every build is done here, before the runs
        get_pre(_a)


    def call(th, B, arm):
        pr = pre_dev(th, arm)
        S, status, n_acc, n_rej = solve(pr, B, arm)
        pk = POSTS[arm](S, pr)
        return pk, pr, status, n_acc, n_rej


    def kbands(k, e):
        return {f"{a}-{b}": [100 * float(np.sqrt(np.mean(e[(k >= a) & (k <= b)] ** 2))), 100 * float(np.max(e[(k >= a) & (k <= b)]))]
                for a, b in KB}


    def commit_of(path):
        try:
            return open(path).read().strip()
        except OSError:
            return None


    def versions():
        v = {}
        for p in ("jax", "jaxlib", "gradsolve", "numpy"):
            try:
                v[p] = md.version(p)
            except Exception:
                v[p] = None
        return v


    res = dict(label="GRAVITAX P(k) route", versions=versions(),
               device=str(jax.devices()[0]), kernel_device=KDEV, pre_device=PRE_DEV, jax_enable_x64=bool(jax.config.jax_enable_x64),
               pre_rec=PRE_REC, pre_rec_tol=[REC_RTOL_X, REC_ATOL_X] if PRE_REC == "gpu" else None,
               e2e_splines=os.environ.get("E2E_SPLINES"), e2e_tridiag=os.environ.get("E2E_TRIDIAG"), e2e_rec_solve=os.environ.get("E2E_REC_SOLVE"),
               tree_commit=commit_of(os.path.join(ROOT, "COMMIT")), overlay_commit=commit_of(os.path.join(ROOT, "OVERLAY_COMMIT")),
               engine_commit=E.ENGINE_COMMIT, driver_md5=md5(os.path.abspath(__file__)), pool=POOL, pool_md5=pool_md5,
               pool_fixed=fixed, base_before=base_before,
               base_used={k: E.BASE.get(k) for k in ("T_cmb", "N_eff", "Y_He", "k_pivot", "mnu", "recombination")},
               k=[float(K[0]), float(K[-1]), int(K.size)], z=0.0, output="P_cb (CDM + baryons), linear, massless, Mpc^3",
               route=("pk_d1_problem.pre -> gradsolve C.build(kernel_spec.rhs_flat_pk) prepare_device + run -> "
                      "pk_d1_problem.make_post (panel barycentric in ln k of delta_cb / k^2) on the 400 k"),
               kernel=dict(key=getattr(getattr(H, "gen", None), "key", None), build_s=build_s,
                           build_info={k: str(v) for k, v in (getattr(H, "build_info", None) or {}).items()},
                           build_kw={k: (v if isinstance(v, (int, float, str, bool, tuple)) else str(v)) for k, v in BUILD_KW.items()},
                           nvar=NV, n_k_nodes=int(PK.N_K), n_k_nodes_k5=NK_K5, n_saves=NSAVE, max_steps=int(KS.PK_MAX_STEPS),
                           block=BLOCK, order="k", hier_builds_s=BUILD_HIER_S, hier_residual_check=HIER_RES_USED, no_save_builds_s=BUILD_NS_S, p5_builds_s=P5_BUILD_S, p5_warp_builds_s=P5_WARP_BUILD_S, p5_warp_fields=P5_WARP_FIELDS, p5_fuse=(os.environ.get("PKO_P5_FUSE") == "1"),
                           layout=LAYOUT or None, warp_field=WARP_FIELD or None, precision=PRECISION or None, layout_bmax=(LAYOUT_BMAX if LAYOUT else None),
                           warp_block=(WARP_BLOCK if LAYOUT else None), **({"warp_block_p5": WARP_BLOCK_P5} if _WB else {}), **({"warp_maxrreg": WARP_MAXRREG} if WARP_MAXRREG else {}), **({"p5_jit": True} if PK5_JIT_ON() else {}), **({"p5_merge23": True} if os.environ.get("PKO_P5_MERGE23") == "1" else {}), **({"p5_one": True, "p5_one_maxrreg": os.environ.get("PKO_P5_ONE_MAXRREG") or None} if os.environ.get("PKO_P5_ONE") == "1" else {}), warp_builds_s=BUILD_WARP_S, lu_reciprocal=BUILD_KW.get("lu_reciprocal")),
               arms={a: dict(tol_factor=(ARMS[a][0].tolist() if isinstance(ARMS[a][0], np.ndarray) else ARMS[a][0]), n_k_nodes=ARMS[a][1], panels=[list(map(float, ARMS[a][2][0])),
                                                                               list(map(int, ARMS[a][2][1]))],
                             hierarchy=list(ARM_HIER.get(a) or HIER_DEFAULT), nvar=NVA[a], nodes_are_first_of_106=PREFIX[a],
                             saves=(1 if "z0" in ARM_OPT[a] else NSAVE), launch_order=("highest k first" if "dk" in ARM_OPT[a] else "k"), final_state_kernel=("ns" in ARM_OPT[a]),
                             rtol=TOL[a][2].tolist(), atol=TOL[a][3].tolist()) for a in ARMS_RUN},
               tolerance_rule="kernel_spec.pk_tolerances(pk_k_nodes) (pk_d1_problem.RTOL/ATOL, PK_TOL_FACTOR unset) x configuration factor",
               preset_tolerance_factor=FACTOR_ANALYSIS, t0_floor=float(PK.T0_FLOOR), batches=BATCHES, arms_run=ARMS_RUN,
               timing={}, accuracy={})
    print("GXPK", json.dumps({k: v for k, v in res.items() if k not in ("timing", "accuracy", "arms")}, default=str)[:3000], flush=True)


    def save():
        json.dump(res, open(f"{OUT}/timing.json", "w"), indent=1, default=str)


    def to_host(x):
        return np.asarray(jax.device_get(x))


    # ---- accuracy: massless fiducial, B = 1, every configuration
    th_fid = {k: jnp.asarray([float(FID[k])]) for k in SAMPLED}
    ref = None
    for d in REFS:
        p = f"{d}/class_clref_massless.npz"
        if os.path.exists(p):
            ref = (np.load(p), p)
            break
    pk_fid = {}
    for arm in ARMS_RUN:
        try:
            t = time.perf_counter()
            pk, pr, status, n_acc, n_rej = call(th_fid, 1, arm)
            pk = jax.block_until_ready(pk)
            pk0 = to_host(pk)[0]
            pk_fid[arm] = pk0
            a = dict(finite=bool(np.all(np.isfinite(pk0))), pk_dtype=str(pk0.dtype), wall_untimed_incl_compile_s=time.perf_counter() - t,
                     status_nonzero=int(np.sum(to_host(status) != 0)), accepted_max=int(np.max(to_host(n_acc))),
                     rejected_max=int(np.max(to_host(n_rej))), tau_tab0=float(to_host(pr["tau_tab0"])[0]))
            if not (a["tau_tab0"] <= float(PK.T0_FLOOR)):
                raise AssertionError("start-time check failed")
            if "p5" in ARM_OPT[arm]:
                a["tau0"] = float(to_host(pr["t_save"])[0, -1])
                if not (a["tau0"] < PK5.TAU0_HI):
                    raise AssertionError("tau0 outside the supported range")
                a["p5_phase_steps"] = P5S[arm].steps_summary()
            if ref is None:
                a["note"] = f"massless reference file not found in {REFS}; spectrum saved, not compared"
            else:
                z, path = ref
                if not (np.allclose(np.asarray(z["k"]), K)):
                    raise AssertionError("the k grid of the reference file differs from the output k grid")
                e = np.abs(pk0 / np.asarray(z["pk_cb_z0"]) - 1)
                a.update(ref_file=path, ref_md5=md5(path), bands_pct_rms_max=kbands(K, e), max_rel_all_k=float(np.max(e)))
            full = arm.replace("_k5", "")
            if arm.endswith("_k5") and full in pk_fid:
                a["max_rel_vs_" + full] = float(np.max(np.abs(pk0 / pk_fid[full] - 1)))
            for other in pk_fid:                              # against every earlier configuration of the same tolerance factor (difference of the fiducial's P_cb)
                if other != arm and other != full and np.array_equal(np.asarray(ARMS[other][0]), np.asarray(ARMS[arm][0])):
                    d = np.abs(pk0 / pk_fid[other] - 1)
                    a["vs_" + other] = dict(max_rel_pct=100 * float(np.max(d)), bands_pct_rms_max=kbands(K, d))
            res["accuracy"][arm] = a
            np.savez(f"{OUT}/pk_massless_{arm}.npz", k=K, pk_cb_z0=pk0)
            print(f"GXPK accuracy {arm}", json.dumps(a), flush=True)
        except Exception as e:
            res["accuracy"][arm] = dict(error=f"{type(e).__name__}: {str(e)[:1500]}")
            traceback.print_exc(limit=None)
        save()


    def spans(B):
        out, r = [], 0
        while f"plan_B{B}_rep{r}" in P:
            lo, hi = (int(x) for x in P[f"plan_B{B}_rep{r}"])
            if not (hi - lo == B):
                raise AssertionError
            out.append((r, lo, hi))
            r += 1
        if not (out):
            raise AssertionError(f"no plan for B={B}")
        return out


    def peak_bytes():
        try:
            return (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use")
        except Exception:
            return None


    # ---- batch runs: configuration outer, batch size B inner; saved after every (configuration, B)
    if os.environ.get("PKO_SKIP_TIMING") != "1":
        rows = {k: np.asarray(P[k], dtype=np.float64) for k in SAMPLED}
        for arm in ARMS_RUN:
            res["timing"][arm] = {}
            for B in BATCHES:
                rec = dict(B=B, arm=arm, reps=[])
                try:
                    for rep, lo, hi in spans(B):
                        th = {k: jnp.asarray(rows[k][lo:hi]) for k in SAMPLED}
                        jax.block_until_ready(th)                                  
                        t0 = time.perf_counter()
                        pk, pr, status, n_acc, n_rej = call(th, B, arm)
                        jax.block_until_ready(pk)
                        t_after = time.perf_counter()
                        wall = t_after - t0
                        arr, st, na = to_host(pk), to_host(status), to_host(n_acc)
                        if "p5" in ARM_OPT[arm]:
                            if not (float(np.max(to_host(pr["t_save"])[:, -1])) < PK5.TAU0_HI):
                                raise AssertionError("tau0 outside the supported range")
                        r = dict(rep=rep, rows=[lo, hi], wall_s=wall, per_cosmology_s=wall / B, cold=(rep == 0),
                                 finite=bool(np.all(np.isfinite(arr))), dtype=str(arr.dtype), status_nonzero=int(np.sum(st != 0)),
                                 accepted_median=float(np.median(na)), accepted_max=int(np.max(na)),
                                 tau_tab0_max=float(np.max(to_host(pr["tau_tab0"]))))
                        if "p5" in ARM_OPT[arm]:
                            r["p5_phase_steps"] = P5S[arm].steps_summary()
                        rec["reps"].append(r)
                        np.savez(f"{OUT}/pk_{arm}_B{B}_rep{rep}.npz", rows=np.arange(lo, hi), k=K, pk_cb_z0=arr)
                        print(f"GXPK {arm} B={B} rep {rep}{' (cold)' if rep == 0 else ''} wall {wall:.4f} s per cosmology "
                              f"{1e3 * wall / B:.3f} ms finite {r['finite']} status!=0 {r['status_nonzero']} "
                              f"acc median {r['accepted_median']:.0f} max {r['accepted_max']}", flush=True)
                    w = [r["per_cosmology_s"] for r in rec["reps"] if not r["cold"]]
                    rec.update(warm_per_cosmology_median_s=float(np.median(w)), warm_per_cosmology_min_s=float(np.min(w)),
                               n_warm=len(w), peak_bytes_in_use=peak_bytes(),
                               all_status_zero=all(r["status_nonzero"] == 0 for r in rec["reps"]),
                               floor_ok=all(r["tau_tab0_max"] <= float(PK.T0_FLOOR) for r in rec["reps"]))
                    print(f"GXPK {arm} B={B} warm per cosmology median {1e3 * rec['warm_per_cosmology_median_s']:.3f} ms "
                          f"min {1e3 * rec['warm_per_cosmology_min_s']:.3f} ms (n {len(w)})", flush=True)
                    if BREAKDOWN:
                        rep, lo, hi = spans(B)[-1]
                        th = {k: jnp.asarray(rows[k][lo:hi]) for k in SAMPLED}
                        jax.block_until_ready(th)
                        t0 = time.perf_counter(); pr = jax.block_until_ready(pre_dev(th, arm)); t1 = time.perf_counter()
                        S = jax.block_until_ready(solve(pr, B, arm)[0]); t2 = time.perf_counter()
                        jax.block_until_ready(POSTS[arm](S, pr)); t3 = time.perf_counter()
                        rec["breakdown_s"] = dict(rows=[lo, hi], pre=t1 - t0, kernel=t2 - t1, post=t3 - t2, total=t3 - t0)
                        print(f"GXPK {arm} B={B} breakdown pre {t1 - t0:.4f} kernel {t2 - t1:.4f} post {t3 - t2:.4f} s", flush=True)
                        if PRE_REC == "gpu":   # the pre's two parts, each its own jit: recombination (kernel) and the rest
                            fn = get_pre(arm)
                            _thp = th if _PRE_CPU is None else jax.device_put(th, _PRE_CPU)
                            with (contextlib.nullcontext() if _PRE_CPU is None else jax.default_device(_PRE_CPU)):
                                fn.parts(_thp)
                                rd, _st, _pr, tm = fn.parts(_thp)
                            rec["breakdown_pre_s"] = tm
                            print(f"GXPK {arm} B={B} pre breakdown recombination part {tm['rec']:.4f} rest {tm['rest']:.4f} s", flush=True)
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
                    traceback.print_exc(limit=None)
                    print(f"GXPK {arm} B={B} FAILED {rec['error'][:300]}", flush=True)
                res["timing"][arm][str(B)] = rec
                save()
    print("GXPK done", flush=True)
