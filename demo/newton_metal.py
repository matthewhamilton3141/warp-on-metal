"""Run an unmodified Newton scene on the Apple GPU.

Newton builds its model on the CPU as usual. `to_metal(obj, ...)` then moves every Warp array that
the scene's objects hold into Metal-backed memory (Warp still sees them as CPU arrays: unified memory).
`route_launches()` patches wp.launch so a CPU launch whose array arguments all live in Metal memory runs
on the GPU through warp_metal instead; anything else stays on Warp's CPU backend (after a GPU sync).
Newton's own code and kernels are untouched.
"""

from __future__ import annotations

import collections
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


def to_metal(*roots, memo: dict | None = None, max_depth: int = 4) -> dict:
    """Replace every wp.array reachable from roots (attributes, dicts, lists, wp.struct fields) with a
    Metal-backed copy. Arrays shared between objects stay shared. Returns {id(old): new}."""
    memo = {} if memo is None else memo
    seen = set()

    def convert(a):
        if id(a) not in memo:
            memo[id(a)] = wm.clone(a) if a.size else wm.empty(a.shape, a.dtype)
        return memo[id(a)]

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
            elif type(val) is wp.array and val.device.is_cpu:
                new = convert(val)
                if isinstance(obj, dict):
                    obj[key] = new
                elif isinstance(obj, list):
                    obj[key] = new
                elif not isinstance(obj, tuple):
                    try:
                        setattr(obj, key, new)
                    except (AttributeError, dataclasses.FrozenInstanceError):
                        pass
            else:
                walk(val, depth + 1)

    for r in roots:
        walk(r, 0)
    wm.synchronize()
    return memo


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
