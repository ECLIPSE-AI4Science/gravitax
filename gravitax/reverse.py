"""Gradients of functions of GRAVITAX outputs, computed from ONE forward-mode Jacobian of a wrapped function.

GRAVITAX's derivatives are forward mode (``jax.jacfwd``).
A user who writes ``loss = f(spectra(theta))`` still wants ``jax.grad(loss)(theta)``. ``grad_via_jacfwd(fn)`` returns a
function with the same values as ``fn`` and a ``jax.custom_vjp``: the forward pass computes y = fn(x) and the Jacobian
J = dy/dx (one traced ``jax.jacfwd`` call, ONE evaluation of the primal), the backward pass returns J^T g for the
cotangent g. Cost: n tangent directions (n = number of input components) once per call. Use it for
n up to about ten to a hundred.

Opt-in: no other function of the package calls this module, and importing it changes no result.

    from gravitax.reverse import grad_via_jacfwd

    def spectra(theta):                      # any function jax.jacfwd can differentiate, pytree in, pytree out
        ...
    spectra_r = grad_via_jacfwd(spectra)     # same values as spectra
    g = jax.grad(lambda th: loss(spectra_r(th)))(theta)

Inputs and outputs are pytrees of floating-point arrays (dict, tuple, array ...). The cotangent comes back with the
structure and dtypes of the input.

BATCHED FORM, ``grad_via_jacfwd(fn, batched=True)``: every leaf of the input has a leading batch axis B, ``fn`` maps a batch
to a batch (output leaves also (B, ...)), and the B samples are independent, as in a batched call
(``compute_cls_batch``). The Jacobian is then block diagonal and is built from n jvps of the batched
function, each along one input component of ALL samples at once (cost n tangent directions, not B*n); the backward pass
contracts per sample. Without ``batched``, a batch is handled by ``jax.vmap`` of the single-sample wrapper (needs a
vmap-able ``fn``).

OWN JACOBIAN, ``grad_via_jacfwd(fn, jac=jac)``: for a function ``jax.jacfwd`` cannot trace (a custom GPU kernel with its own
tangent build), supply ``jac(x) -> (y, J)``: y = fn(x) and the Jacobian as one array in the flat layout below. The wrapper
then only does the bookkeeping (flatten, contract, unflatten).
Flat layout: per sample the output leaves (in jax.tree_util order, each flattened C-order) are concatenated into a
vector of length m and the input leaves likewise into one of length n. J has shape (m, n), or (B, m, n) when batched.
A dict is ordered by sorted keys, as jax.tree_util does.

Scope.
  forward mode  jax.jvp / jax.jacfwd of the WRAPPED function raise (custom_vjp has no tangent rule): differentiate ``fn``.
  second order  differentiating the gradient again (jax.hessian of the wrapped function)
                raises NotImplementedError, whenever the Jacobian depends on the input: the backward pass would otherwise
                drop the derivative of J. Use jax.jacfwd(jax.jacfwd(fn)) where fn supports it.
  closed-over values are constants: only the single argument x is differentiated.
  jac=          in gradient mode (jax.grad, jax.vjp) the primal output is the y that jac returns, not a second fn(x) call (one
                evaluation of the route per gradient). jac may be an untraceable host function (a kernel driver): the
                wrapper then works outside jit / vmap.
  jit, vmap, grad of the wrapper all work; the wrapper is not a pure_callback and adds no host sync.

GPU ROUTES, ``gpu_function(route, outputs)``: the GPU functions return their values together with their Jacobian
(out[key] (B, n) and out['d_' + key] (B, n_dir, n) along out['directions']). gpu_function turns such a route into
f(theta, **fixed) -> {key: (B, n)} whose jax.grad / jax.vjp contract that Jacobian: theta is a dict of (B,) arrays of the
differentiated parameters, fixed the other inputs of the route as concrete (B,) arrays. A_s enters the routes through
logA = ln(10^10 A_s), so its column is the logA column divided by A_s. A derivative the route does not compute (tau_reion)
raises instead of returning zero. f works outside jit / vmap (the route is a host call).
"""
from __future__ import annotations

import math
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["grad_via_jacfwd", "gpu_function"]


# ---------------------------------------------------------------------------------------------------------------------
# flat layout: per sample, leaves in tree order, each flattened C-order, concatenated
def _check_tree(tree, batched, what):
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        raise ValueError(f"grad_via_jacfwd: {what} has no array leaves")
    for leaf in leaves:
        if not jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating):
            raise TypeError(f"grad_via_jacfwd: {what} leaves must be floating-point arrays, got dtype {jnp.asarray(leaf).dtype}")
    if batched:
        shapes = {jnp.shape(leaf) for leaf in leaves}
        if any(len(s) == 0 for s in shapes):
            raise ValueError(f"grad_via_jacfwd(batched=True): every {what} leaf needs a leading batch axis")
        if len({s[0] for s in shapes}) != 1:
            raise ValueError(f"grad_via_jacfwd(batched=True): {what} leaves disagree on the batch size: {sorted(shapes)}")
    return leaves


def _flat(tree, batched):
    """Tree of arrays -> (m,) vector, or (B, m) when batched."""
    leaves = jax.tree_util.tree_leaves(tree)
    if batched:
        b = jnp.shape(leaves[0])[0]
        return jnp.concatenate([jnp.reshape(leaf, (b, -1)) for leaf in leaves], axis=1)
    return jnp.concatenate([jnp.ravel(leaf) for leaf in leaves])


def _unflat(vec, template, batched):
    """Inverse of _flat for the structure, shapes and dtypes of template (a tree of arrays); casts to the leaf dtypes."""
    leaves, treedef = jax.tree_util.tree_flatten(template)
    shapes = [jnp.shape(leaf) for leaf in leaves]
    sizes = [math.prod(s[1:] if batched else s) for s in shapes]
    out, i = [], 0
    for leaf, s, size in zip(leaves, shapes, sizes):
        part = vec[..., i:i + size]
        out.append(jnp.reshape(part, s).astype(jnp.asarray(leaf).dtype))
        i += size
    return jax.tree_util.tree_unflatten(treedef, out)


def _n_in(x, batched):
    return sum(math.prod(jnp.shape(leaf)[1:] if batched else jnp.shape(leaf)) for leaf in jax.tree_util.tree_leaves(x))


# ---------------------------------------------------------------------------------------------------------------------
def _value_and_jac(fn, x, batched):
    """(y, J): y = fn(x) once, J the flat forward-mode Jacobian (module docstring), from ONE traced jacfwd / n jvps."""
    if not batched:
        def f(v):
            y = fn(_unflat(v, x, False))
            _check_tree(y, False, "output")
            return _flat(y, False), y
        jac, y = jax.jacfwd(f, has_aux=True)(_flat(x, False))
        return y, jac                                           # (m, n)
    n = _n_in(x, True)
    b = jnp.shape(jax.tree_util.tree_leaves(x)[0])[0]

    def jv(e):
        t = _unflat(jnp.broadcast_to(e, (b, n)), x, True)       # the same unit direction in every sample
        y, ydot = jax.jvp(fn, (x,), (t,))
        _check_tree(y, True, "output")
        return y, _flat(ydot, True)                             # (B, m)
    y, tj = jax.vmap(jv, out_axes=(None, 0))(jnp.eye(n, dtype=jnp.asarray(jax.tree_util.tree_leaves(x)[0]).dtype))
    return y, jnp.transpose(tj, (1, 2, 0))                      # (n, B, m) -> (B, m, n)


@jax.custom_jvp
def _first_order_only(j):
    return j


@_first_order_only.defjvp
def _first_order_only_jvp(primals, tangents):
    raise NotImplementedError(
        "This operation is not available in this release.")


def grad_via_jacfwd(fn, *, batched=False, jac=None):
    """Wrap fn(x) so that jax.grad / jax.vjp work, with the backward pass J^T g from one forward-mode Jacobian (module docstring).

    fn       x -> y, pytrees of floating-point arrays. Evaluated as is for the values.
    batched  True: every leaf of x and y has a leading batch axis B and the B samples are independent (batched calls).
    jac      optional jac(x) -> (y, J), J in the module docstring's flat layout ((m, n), or (B, m, n) when batched), for an
             fn that jax.jacfwd cannot trace. Default: jax.jacfwd (batched: n jvps) of fn.
    Returns  a function of x with fn's values and a custom_vjp.
    """
    if not callable(fn):
        raise TypeError("grad_via_jacfwd: fn must be callable")
    batched = bool(batched)

    @jax.custom_vjp
    def wrapped(x):
        return fn(x)

    def fwd(x):
        _check_tree(x, batched, "input")
        y, j = jac(x) if jac is not None else _value_and_jac(fn, x, batched)
        j = jnp.asarray(j)
        n = _n_in(x, batched)
        if j.ndim != (3 if batched else 2) or j.shape[-1] != n:
            raise ValueError(f"grad_via_jacfwd: the Jacobian has shape {j.shape}; expected "
                             f"{'(B, m, n)' if batched else '(m, n)'} with n = {n} input components")
        if jac is not None:
            m = _flat(y, batched).shape[-1]
            if j.shape[-2] != m:
                raise ValueError(f"grad_via_jacfwd: the Jacobian has {j.shape[-2]} rows, the output has {m} components")
        return y, (_first_order_only(j), x)

    def bwd(res, g):
        j, x = res
        gv = _flat(g, batched)                                  # (m,) or (B, m)
        ct = jnp.einsum("bmn,bm->bn", j, gv) if batched else j.T @ gv
        return (_unflat(ct, x, batched),)

    wrapped.defvjp(fwd, bwd)
    wrapped.__name__ = getattr(fn, "__name__", "wrapped")
    wrapped.__doc__ = getattr(fn, "__doc__", None)
    return wrapped


# ---------------------------------------------------------------------------------------------------------------------
# GPU routes: gradients from the route's own Jacobian
_NOT_AVAILABLE = "This operation is not available in this release."


def _gpu_columns(directions, names, A_s):
    """For each differentiated input (tree order of theta): (index into directions, per-sample factor (B,)) such that the
    input's Jacobian column is d_out[:, index, :] * factor[:, None]. A_s: d logA / d A_s = 1 / A_s."""
    cols = []
    for name in names:
        d = "logA" if name == "A_s" else name
        if d not in directions:
            raise ValueError(_NOT_AVAILABLE)
        cols.append((directions.index(d), 1.0 / A_s if name == "A_s" else np.ones_like(A_s)))
    return cols


def _mixed_source(route):
    """A callable returning the GPUDerivatives instance whose gradient takes the mixed path (one reverse pass through the line of
    sight and lensing, gpu_api_grad._Route.mixed_backward), or None (the Jacobian path)."""
    from gravitax import gpu_api_grad as GG
    if route is GG.gpu_derivatives:
        def get():
            if "default_derivatives" not in GG._INSTANCES:
                GG._INSTANCES["default_derivatives"] = GG.GPUDerivatives("default_derivatives")
            return GG._INSTANCES["default_derivatives"]
        return get
    if hasattr(route, "_mixed_forward") and hasattr(route, "_mixed_backward"):
        return lambda: route
    return None


# The mixed path's residuals live on the host side (GPU arrays and closures are not JAX residual types): the custom_vjp residual is
# an integer token into this registry. A token is used once (jax.grad, or one call of a jax.vjp pullback); the four most recent
# are kept, so a pullback that is never called does not hold device memory for long.
_MIXED_RES = {}
LAST_TIMES = {}           # the last mixed-path call's host times (s): fwd_total / fwd_route (inside _mixed_forward), bwd_total / bwd_route
_JIT_PATH = True          # f under jax.jit (theta traced) on the mixed path: jax.pure_callback; False restores the refusal
_MIXED_NEXT = [0]
_MIXED_KEEP = 4


def _stash(obj):
    k = _MIXED_NEXT[0]
    _MIXED_NEXT[0] += 1
    _MIXED_RES[k] = obj
    for old in sorted(_MIXED_RES)[:-_MIXED_KEEP]:
        del _MIXED_RES[old]
    return jax.device_put(np.int32(k), jax.devices("cpu")[0])          # on the host: no transfer to the accelerator


def _take(token):
    k = int(token)
    if k not in _MIXED_RES:
        raise ValueError("gpu_function: the residuals of this call are gone (a pullback is used once, and only the four most "
                         "recent calls keep theirs): call the function again")
    return _MIXED_RES.pop(k)


def _mixed_apply(get, values, jac, outputs, names, fx, theta):
    """f's value with the mixed gradient: custom_vjp whose forward is the route's _mixed_forward (or, when that returns None,
    the Jacobian of jac) and whose backward is _mixed_backward (or the contraction of that Jacobian)."""
    keys = sorted(outputs)

    @jax.custom_vjp
    def g(th):
        return values(th)

    def g_fwd(th):
        t0 = time.perf_counter()
        try:
            p = {k: np.asarray(v, dtype=np.float64) for k, v in jax.device_get(th).items()}   # one batched transfer
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
            raise ValueError(_NOT_AVAILABLE) from None
        t1 = time.perf_counter()
        r = get()._mixed_forward({**p, **fx})
        t2 = time.perf_counter()
        LAST_TIMES.clear()
        LAST_TIMES.update(fwd_route=t2 - t1)
        if r is None:
            y, J = jac(th)
            LAST_TIMES["fwd_total"] = time.perf_counter() - t0
            return y, _stash(("jac", J, None))
        vals, res = r
        out = {k: jnp.asarray(vals[k]) for k in outputs}, _stash(("mixed", res, p.get("A_s")))
        LAST_TIMES["fwd_total"] = time.perf_counter() - t0
        return out

    def g_bwd(token, ct):
        t0 = time.perf_counter()
        kind, payload, a_s = _take(token)
        if kind == "jac":                                     # J (B, m, n_in): outputs in sorted key order, inputs in names
            gflat = jnp.concatenate([jnp.reshape(ct[k], (ct[k].shape[0], -1)) for k in keys], axis=1)
            tb = jnp.einsum("bm,bmn->bn", gflat, payload)
            return ({n: tb[:, i].astype(jnp.result_type(theta[n])) for i, n in enumerate(names)},)
        t1 = time.perf_counter()
        gd = get()._mixed_backward(payload, {k: ct[k] for k in outputs})
        LAST_TIMES["bwd_route"] = time.perf_counter() - t1
        out = {}
        for n in names:
            d = "logA" if n == "A_s" else n
            if d not in gd:
                raise ValueError(_NOT_AVAILABLE)
            v = gd[d] / a_s if n == "A_s" else gd[d]              # d / dA_s = (d / d logA) / A_s
            out[n] = jnp.asarray(v, dtype=jnp.result_type(theta[n]))
        LAST_TIMES["bwd_total"] = time.perf_counter() - t0
        return (out,)

    g.defvjp(g_fwd, g_bwd)
    return g(theta)


def _abstract(x):
    """True when x is traced without a concrete value inside (jax.jit, eval_shape): eager autodiff and vmap tracers wrap concrete
    values (primal / val) and keep the eager path."""
    for _ in range(32):
        if not isinstance(x, jax.core.Tracer):
            return not isinstance(x, (jax.Array, np.ndarray, np.generic, int, float, complex))   # a jaxpr variable: traced
        nxt = getattr(x, "primal", None)
        if nxt is None:
            nxt = getattr(x, "val", None)
        if nxt is None:
            return True
        x = nxt
    return True


def _fixed_kind(x):
    """How a fixed (non-differentiated) input arrives: 'concrete' (an array with a value), 'staged' (a jax.jit / eval_shape tracer:
    a jaxpr variable with nothing inside, so it can travel to the host as a callback operand) or 'other' (a tracer that wraps a
    primal or a batched value: jax.grad / jvp / jacfwd / vmap of a fixed input, which the route cannot differentiate)."""
    if not isinstance(x, jax.core.Tracer):
        return "concrete"
    if any(getattr(x, a, None) is not None for a in ("primal", "tangent", "batch_dim")):
        return "other"                                       # JVPTracer / LinearizeTracer (primal, tangent), BatchTracer
    v = getattr(x, "val", None)                              # a jit tracer's val is its jaxpr variable, not an array
    if isinstance(v, (jax.Array, np.ndarray, np.generic, jax.core.Tracer)):
        return "other"
    return "staged"


def _host_call(fn, shapes, *args):
    """jax.pure_callback(fn, shapes, *args) that refuses jax.vmap with the package's message."""
    @jax.custom_batching.custom_vmap
    def call(*a):
        return jax.pure_callback(fn, shapes, *a)

    @call.def_vmap
    def _refuse(axis_size, in_batched, *a):
        raise ValueError(_NOT_AVAILABLE)
    return call(*args)


_JIT_WARM = set()        # (id(route), B, outputs) whose jit-path programs are compiled (_warm_jit_path)
WARM_TIMES = {}           # the same keys: host seconds of the warm-up (mixed forward + backward, plain call)


def _callback_context():
    """The JAX context the host callbacks of the jit path run in: inside jax.pure_callback JAX makes the CPU the default device
    (jax_default_device = cpu:0), which is part of every jit cache key. The warm-up runs under the same context so that the callbacks
    find its compiled programs in memory instead of tracing and loading them again, and no program is compiled for the first time
    inside a callback."""
    return jax.default_device(jax.devices("cpu")[0])


def _outside_trace(fn):
    """fn() in a new thread and wait for it. JAX's trace state is per thread, so fn's JAX operations run (and compile) as eager calls
    even while the calling thread traces a jitted function. (jax.ensure_compile_time_eval is not enough: it also forces evaluation
    inside the route's own kernel tracing, e.g. a Pallas kernel's program_id.) fn's exception is raised here."""
    out = {}

    def target():
        try:
            out["v"] = fn()
        except BaseException as e:  # noqa: BLE001
            out["e"] = e
    t = threading.Thread(target=target, name="gravitax-jit-warm")
    t.start()
    t.join()
    if "e" in out:
        raise out["e"]
    return out.get("v")


def _warm_jit_path(inst, B, keys):
    """Compile, outside any callback, every program the jit path's host callbacks run for this batch size and these outputs.
    On the GPU, a first compilation inside the pure_callback of a running program does not return, so the callbacks
    must only run programs that are already compiled. Once per (route, B, outputs), at trace time: one eager mixed forward and
    backward (the gradient path, with the callback's cotangent layout) and one plain call of the route (the jitted value path, and
    the fallback when a status is not zero), at the route's placeholder inputs (inst._warm_params(B)). The float64 re-run of the
    plain call runs in its own process. A route without _warm_params is not warmed."""
    wp = getattr(inst, "_warm_params", None)
    key = (id(inst), int(B), tuple(keys))
    if wp is None or key in _JIT_WARM:
        return
    def warm():
        with _callback_context():
            _warm_body()

    def _warm_body():
        p = wp(int(B))
        t0 = time.perf_counter()
        r = inst._mixed_forward(p)
        if r is not None:
            vals, res = r
            inst._mixed_backward(res, {k: np.zeros(np.shape(vals[k]), np.float64) for k in keys})
        t1 = time.perf_counter()
        inst(p)
        WARM_TIMES[key] = dict(mixed=t1 - t0, plain=time.perf_counter() - t1)
    _outside_trace(warm)
    _JIT_WARM.add(key)


def _mixed_apply_jit(get, outputs, names, fixed, theta):
    """f under jax.jit: the same host code as _mixed_apply, through jax.pure_callback inside a custom_vjp (value and tape in one host
    call, the backward in another; the residual stays in the host registry, the custom_vjp carries its token). Not under vmap.
    fixed {name: (B,) array, concrete or a jax.jit tracer}: a second operand of the custom_vjp and of the host calls, so one compiled
    function serves every value of a traced fixed input. Its cotangent is zero by construction: f refuses any differentiation of a
    fixed input before this point (_fixed_kind)."""
    inst = get()
    keys = tuple(outputs)
    B = int(jnp.shape(next(iter(theta.values())))[0])
    _warm_jit_path(inst, B, keys)          # before any callback runs: nothing may compile inside one
    n = int(getattr(inst, "n_out", None) or inst.route.N_OUT)
    v_shape = jax.ShapeDtypeStruct((len(keys), B, n), jnp.float64)
    t_shape = jax.ShapeDtypeStruct((), jnp.int32)
    g_shape = jax.ShapeDtypeStruct((len(names), B), jnp.float64)

    fnames = sorted(fixed)

    def params(thv, fxv):
        return {**{nm: np.asarray(thv[i], dtype=np.float64) for i, nm in enumerate(names)},
                **{nm: np.asarray(fxv[i], dtype=np.float64) for i, nm in enumerate(fnames)}}

    def host_values(thv, fxv):
        out = inst(params(thv, fxv))
        return np.stack([np.asarray(out[k], dtype=np.float64) for k in keys])

    def host_fwd(thv, fxv):
        p = params(thv, fxv)
        r = inst._mixed_forward(p)
        if r is None:                                        # the route's own handling: the Jacobian of its call
            out = inst(p)
            directions = tuple(out["directions"])
            cols = _gpu_columns(directions, names, p["A_s"] if "A_s" in p else np.ones(B))
            J = {k: np.stack([np.asarray(out["d_" + k], dtype=np.float64)[:, i, :] * s[:, None] for i, s in cols], axis=0) for k in keys}
            vals = np.stack([np.asarray(out[k], dtype=np.float64) for k in keys])
            return vals, np.int32(np.asarray(_stash(("jac", J, None))))
        vals, res = r
        return np.stack([np.asarray(vals[k], dtype=np.float64) for k in keys]), np.int32(np.asarray(_stash(("mixed", res, p.get("A_s")))))

    def host_bwd(token, ct):
        kind, payload, a_s = _take(token)
        if kind == "jac":                                     # payload {key: (n_in, B, n)}
            return np.stack([sum(np.sum(payload[k][i] * ct[j], axis=1) for j, k in enumerate(keys)) for i in range(len(names))])
        gd = inst._mixed_backward(payload, {k: ct[j] for j, k in enumerate(keys)})
        out = []
        for nm in names:
            d = "logA" if nm == "A_s" else nm
            if d not in gd:
                raise ValueError(_NOT_AVAILABLE)
            v = np.asarray(gd[d], dtype=np.float64)
            out.append(v / a_s if nm == "A_s" else v)
        return np.stack(out)

    @jax.custom_vjp
    def g(thv, fxv):
        return _host_call(host_values, v_shape, thv, fxv)

    def g_fwd(thv, fxv):
        v, tok = _host_call(host_fwd, (v_shape, t_shape), thv, fxv)
        return v, (tok, jnp.zeros_like(fxv))

    def g_bwd(res, ct):
        tok, zero_fx = res
        return _host_call(host_bwd, g_shape, tok, ct), zero_fx

    g.defvjp(g_fwd, g_bwd)
    thv = jnp.stack([jnp.asarray(theta[nm], dtype=jnp.float64) for nm in names])
    fxv = (jnp.stack([jnp.asarray(fixed[nm], dtype=jnp.float64) for nm in fnames]) if fnames
           else jnp.zeros((0, B), dtype=jnp.float64))
    v = g(thv, fxv)
    return {k: v[i] for i, k in enumerate(keys)}


def gpu_function(route, outputs):
    """f(theta, **fixed) -> {key: (B, n) for key in outputs}, differentiable in theta with the route's own Jacobian.

    route    params -> dict with out[key] (B, n), out['d_' + key] (B, n_dir, n) and out['directions'] (a GPU function of
             the package, or an instance of its class). params is the union of theta and fixed, as numpy arrays.
    outputs  the keys returned (e.g. ('tt', 'ee', 'te', 'bb', 'pp') or ('pk',)).
    theta    dict of (B,) floating-point arrays: the differentiated parameters.
    fixed    keyword arguments: the route's other inputs, (B,) arrays (tau_reion, which has no direction). Under jax.jit they may be
             traced (gpu_derivatives: one compilation serves all their values); they are never differentiated (jax.grad, jvp or
             vmap with respect to a fixed input raises).
    One route call per value and one per gradient. Outside jit / vmap only.
    gpu_derivatives (or a GPUDerivatives instance): the gradient takes the mixed path, the tangent kernel forward and one reverse
    pass through the line of sight and the lensing step, instead of contracting the Jacobian of the spectra; a call with a
    non-zero status takes the Jacobian path (with the route's own fallback)."""
    outputs = tuple(outputs)
    mixed = _mixed_source(route)
    if not outputs:
        raise ValueError("gpu_function: outputs is empty")

    def call(th, fixed):
        try:
            p = {k: np.asarray(v, dtype=np.float64) for k, v in th.items()}
        except jax.errors.TracerArrayConversionError:
            raise ValueError(_NOT_AVAILABLE) from None
        out = route({**p, **fixed})
        return p, out

    def f(theta, **fixed):
        if not isinstance(theta, dict) or not theta:
            raise TypeError("gpu_function: theta must be a non-empty dict of (B,) arrays")
        overlap = set(theta) & set(fixed)
        if overlap:
            raise ValueError(f"gpu_function: {sorted(overlap)} given both as theta and as fixed")
        kinds = [_fixed_kind(v) for v in jax.tree_util.tree_leaves(fixed)]
        if "other" in kinds:
            raise ValueError(_NOT_AVAILABLE)                     # a fixed input is being differentiated or batched
        staged = "staged" in kinds                              # a fixed input traced by jax.jit: the jit path carries it
        traced = staged or any(_abstract(v) for v in jax.tree_util.tree_leaves(theta))
        if staged and (mixed is None or not _JIT_PATH):
            raise ValueError(_NOT_AVAILABLE)                     # only the mixed path has a jit path
        B = int(jnp.shape(next(iter(theta.values())))[0])
        for k, v in fixed.items():
            if jnp.shape(v) != (B,):
                raise ValueError(f"gpu_function: fixed input {k!r} has shape {jnp.shape(v)}, expected ({B},) like theta")
        fx = {k: np.asarray(v, dtype=np.float64) for k, v in fixed.items()} if not staged else None
        names = sorted(theta)                                   # jax.tree_util order of a dict

        def values(th):
            _, out = call(th, fx)
            return {k: jnp.asarray(out[k]) for k in outputs}

        def jac(th):
            p, out = call(th, fx)
            directions = tuple(out["directions"])
            a_s = p["A_s"] if "A_s" in p else np.asarray(fx.get("A_s", np.ones_like(next(iter(p.values())))))
            cols = _gpu_columns(directions, names, a_s)
            blocks = []
            for key in sorted(outputs):                         # tree order of the output dict
                d = np.asarray(out["d_" + key], dtype=np.float64)       # (B, n_dir, n)
                blocks.append(np.stack([d[:, i, :] * s[:, None] for i, s in cols], axis=-1))   # (B, n, n_in)
            return {k: jnp.asarray(out[k]) for k in outputs}, jnp.asarray(np.concatenate(blocks, axis=1))

        if mixed is not None and traced and _JIT_PATH:
            return _mixed_apply_jit(mixed, outputs, sorted(theta), fixed, theta)
        if mixed is not None:
            return _mixed_apply(mixed, values, jac, outputs, names, fx, theta)
        return grad_via_jacfwd(values, batched=True, jac=jac)(theta)

    f.__name__ = getattr(route, "__name__", "gpu_function")
    return f
