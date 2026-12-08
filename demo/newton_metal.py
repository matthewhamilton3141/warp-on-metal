"""Run an unmodified Newton scene on the Apple GPU.

Newton builds its model on the CPU as usual. `to_metal(obj, ...)` then moves every Warp array that
the scene's objects hold into Metal-backed memory (Warp still sees them as CPU arrays: unified memory).
`route_launches()` patches wp.launch so a CPU launch whose array arguments all live in Metal memory runs
on the GPU through warp_metal instead; anything else stays on Warp's CPU backend (after a GPU sync).
Newton's own code and kernels are untouched.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses

import warp as wp

import warp_metal as wm
from warp_metal import geometry

_SKIP_TYPES = (str, bytes, int, float, bool, type(None))


def _children(obj):
    if isinstance(obj, dict):
        return list(obj.items())
    if isinstance(obj, (list, tuple)):
        return list(enumerate(obj))
    if hasattr(obj, "__dict__"):
        return list(vars(obj).items())
    return []


def _span(a: wp.array) -> tuple[int, int]:
    """[first byte, one past the last byte) an array can touch."""
    item = wp.types.type_size_in_bytes(a.dtype)
    end = a.ptr + item + sum((n - 1) * st for n, st in zip(a.shape, a.strides) if n > 0)
    return a.ptr, end


def to_metal(*roots, memo: dict | None = None, max_depth: int = 4) -> dict:
    """Replace every wp.array reachable from roots (attributes, dicts, lists, wp.struct fields) with a
    Metal-backed copy. Arrays shared between objects stay shared, and an array that is a view into
    another reachable array (Newton's rigid_contact_count is contact_counters[0:1]) becomes a view
    into that array's Metal copy, so writes through either stay visible to both. Returns {id(old): new}."""
    memo = {} if memo is None else memo
    seen = set()
    found: dict[int, wp.array] = {}
    sites = []  # (container, key, array)

    def walk(obj, depth):
        if depth > max_depth or id(obj) in seen or isinstance(obj, _SKIP_TYPES):
            return
        mod = type(obj).__module__ or ""
        if not (isinstance(obj, (dict, list)) or mod.startswith(("newton", "warp", "__main__")) or depth == 0):
            return
        seen.add(id(obj))
        for key, val in _children(obj):
            if isinstance(val, wp.HashGrid) and not isinstance(val, geometry.HashGrid):
                # a CPU grid's id is a host pointer the GPU can't read: give Newton a Metal grid instead
                setattr(obj, key, geometry.HashGrid.from_warp(val))
            elif type(val) is wp.array and val.device.is_cpu and not wm.is_metal_array(val):
                found[id(val)] = val
                sites.append((obj, key, val))
            else:
                walk(val, depth + 1)

    for r in roots:
        walk(r, 0)

    # owners first: by start address, the widest array at each address before the views inside it
    owners: list[tuple[int, int, wp.array]] = []  # (old start, old end, Metal copy)
    for a in sorted(found.values(), key=lambda a: (a.ptr or 0, -(_span(a)[1] if a.ptr else 0))):
        if id(a) in memo:
            continue
        if not a.ptr or not a.size:
            memo[id(a)] = wm.empty(a.shape, a.dtype)
            continue
        lo, hi = _span(a)
        host = next((o for o in owners if o[0] <= lo and hi <= o[1]), None)
        if host is None:
            new = wm.clone(a)
            if not a.is_contiguous:  # the copy is packed: views into the original can't be mapped onto it
                memo[id(a)] = new
                continue
            owners.append((lo, hi, new))
            memo[id(a)] = new
        else:
            view = wp.array(ptr=host[2].ptr + (lo - host[0]), dtype=a.dtype, shape=a.shape, strides=a.strides,
                            device="cpu", copy=False)
            view._wm_owner = host[2]  # keep the Metal allocation alive as long as the view
            memo[id(a)] = view

    for obj, key, val in sites:
        new = memo[id(val)]
        if isinstance(obj, (dict, list)):
            obj[key] = new
        elif not isinstance(obj, tuple):
            try:
                setattr(obj, key, new)
            except (AttributeError, dataclasses.FrozenInstanceError):
                pass
    wm.synchronize()
    return memo


def size_narrow_phase_for_gpu(pipeline, block_dim: int = 128) -> bool:
    """Give the narrow phase GPU-sized launches: one thread per candidate pair, `block_dim` per group.

    Newton sizes NarrowPhase from the device the model is built on. Built on the CPU, that is 256 threads
    in groups of one, so on the GPU each thread walks ~64 pairs in turn and 31 of every 32 SIMD lanes
    idle. The primitive and convex kernels grid-stride and read wp.block_dim(), so the contacts are the
    same at any size. Mesh, heightfield, hydroelastic and group-reduction paths have tile launches with
    their own fixed sizes: a pipeline that uses any of them is left as built (returns False).
    """
    nph = pipeline.narrow_phase
    if (nph.has_meshes or nph.has_heightfields or nph.hydroelastic_sdf is not None
            or nph._group_reduction is not None):
        return False
    threads = -(-pipeline.shape_pairs_max // block_dim) * block_dim
    nph.block_dim = nph.split_convex_block_dim = block_dim
    nph.total_num_threads = nph.split_convex_total_num_threads = threads
    return True


def _arrays(values):
    for v in values:
        if isinstance(v, wp.array):
            yield v
        elif hasattr(v, "_cls") and hasattr(v._cls, "vars"):  # wp.struct instance
            yield from _arrays(getattr(v, name) for name in v._cls.vars)


stats = collections.Counter()
cpu_only: dict[str, str] = {}  # kernel key -> first MSL error, for kernels that fall back to CPU
_orig_launch = None


def route_launches():
    """Patch wp.launch: all-Metal arguments → GPU; otherwise Warp CPU (after syncing the GPU)."""
    global _orig_launch
    if _orig_launch is not None:
        return
    _orig_launch = wp.launch

    def launch(kernel, dim, inputs=(), outputs=(), *args, device=None, block_dim=None, **kwargs):
        arrays = [a for a in _arrays(list(inputs) + list(outputs)) if a.ptr]
        on_cpu = device is None or str(device) == "cpu" or getattr(device, "is_cpu", False)
        if (on_cpu and arrays and kernel.key not in cpu_only and all(wm.is_metal_array(a) for a in arrays)
                and not args and not kwargs.get("adjoint")):
            try:
                wm.launch(kernel, dim, inputs, outputs, block_dim=block_dim or 256)
                stats["metal:" + kernel.key] += 1
                return
            except RuntimeError as e:
                if "MSL compile failed" not in str(e):
                    raise
                # Metal can't build this kernel yet: run it on Warp's CPU backend over the same
                # (unified) memory from now on, so the scene still steps.
                errs = [line for line in str(e).splitlines() if "error:" in line]
                cpu_only[kernel.key] = errs[0] if errs else str(e).splitlines()[0]
        if arrays and any(wm.is_metal_array(a) for a in arrays):
            stats["MIXED:" + kernel.key] += 1
        else:
            stats["cpu:" + kernel.key] += 1
        wm.synchronize()
        return _orig_launch(kernel, dim, inputs, outputs, *args, device=device, block_dim=block_dim, **kwargs)

    wp.launch = launch

    orig_copy = wp.copy

    def copy(dest, src, dest_offset=0, src_offset=0, count=0, *a, **k):
        metal = wm.is_metal_array(dest) or wm.is_metal_array(src)
        if metal and not (dest_offset or src_offset or count or a or k):
            return wm.copy(dest, src)  # GPU copy, in stream order, when both are Metal arrays
        if metal:
            wm.synchronize()
        return orig_copy(dest, src, dest_offset, src_offset, count, *a, **k)

    wp.copy = copy


@contextlib.contextmanager
def metal_allocations():
    """While active, arrays Warp code allocates on the CPU (Newton's per-step scratch:
    wp.zeros(n, device=model.device)) are Metal-backed instead, so the GPU kernels that use them can
    run on Metal. Warp still sees them as CPU arrays (unified memory)."""
    saved = {n: getattr(wp, n) for n in ("zeros", "empty", "full", "zeros_like", "empty_like", "full_like", "clone")}
    cpu = lambda d: d is None or str(d) == "cpu" or getattr(d, "is_cpu", False)

    def rg(src, r):
        return src.requires_grad if r is None else r

    def clone(src, device=None, requires_grad=None, *a, **k):
        if not (cpu(device) and isinstance(src, wp.array) and not a and not k):
            return saved["clone"](src, device, requires_grad, *a, **k)
        out = wm.empty(src.shape, src.dtype, requires_grad=rg(src, requires_grad))
        wm.copy(out, src)
        return out

    patched = dict(
        zeros=lambda shape=0, dtype=float, device=None, requires_grad=False, *a, **k: (
            wm.zeros(shape, dtype, requires_grad) if cpu(device) and not a and not k
            else saved["zeros"](shape, dtype, device, requires_grad, *a, **k)),
        empty=lambda shape=0, dtype=float, device=None, requires_grad=False, *a, **k: (
            wm.empty(shape, dtype, requires_grad) if cpu(device) and not a and not k
            else saved["empty"](shape, dtype, device, requires_grad, *a, **k)),
        full=lambda shape=0, value=0, dtype=None, device=None, requires_grad=False, *a, **k: (
            wm.full(shape, value, dtype if dtype is not None else (wp.int32 if isinstance(value, int) else type(value)), requires_grad)
            if cpu(device) and not a and not k else saved["full"](shape, value, dtype, device, requires_grad, *a, **k)),
        zeros_like=lambda src, device=None, requires_grad=None, *a, **k: (
            wm.zeros(src.shape, src.dtype, rg(src, requires_grad)) if cpu(device) and not a and not k
            else saved["zeros_like"](src, device, requires_grad, *a, **k)),
        empty_like=lambda src, device=None, requires_grad=None, *a, **k: (
            wm.empty(src.shape, src.dtype, rg(src, requires_grad)) if cpu(device) and not a and not k
            else saved["empty_like"](src, device, requires_grad, *a, **k)),
        full_like=lambda src, value, device=None, requires_grad=None, *a, **k: (
            wm.full(src.shape, value, src.dtype, rg(src, requires_grad)) if cpu(device) and not a and not k
            else saved["full_like"](src, value, device, requires_grad, *a, **k)),
        clone=clone,
    )
    for n, f in patched.items():
        setattr(wp, n, f)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(wp, n, f)
