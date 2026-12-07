"""NeDO (Neural Deformable Optimizer, github.com/zhojyu/nedo) on the Apple GPU through warp-on-metal.

NeDO is torch + Warp + Triton on CUDA. Here its source is left untouched and only the boundary moves:
  * torch runs on "mps"; NeDO's Warp kernels run on Metal over the same MTLBuffers (warp_metal.torch_interop);
  * wp.from_torch / wp.device_from_torch / wp.get_device / record_cmd launches are routed to warp_metal;
  * the CUDA-only pieces are swapped: its Triton spatial-hash kernels are re-implemented below as Warp
    kernels (same algorithm, same candidate order), its Triton-fused network falls back to NeDO's own torch
    network, and CUDA graphs are off (NeDO's eager path).

    .venv/bin/python demo/nedo_metal.py --config examples/configs/two-layers.yaml --output demo/out/nedo/runs/two-layers
    (paths are relative to the NeDO checkout, default demo/out/nedo/nedo, as in NeDO's README)
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import warp as wp  # noqa: E402

import warp_metal as wm  # noqa: E402
from warp_metal import torch_interop as ti  # noqa: E402


# ---------------------------------------------------------------- Triton stand-in (import-time only)
class _Anything:
    """Absorbs Triton's module-level use (tl.constexpr(...), annotations, decorators)."""

    def __init__(self, name="triton"):
        self._name = name

    def __getattr__(self, item):
        return _Anything(f"{self._name}.{item}")

    def __call__(self, *a, **k):
        if a and callable(a[0]) and not k and len(a) == 1:  # used as a decorator (@triton.jit)
            return _Unported(a[0].__name__)
        return _Anything(self._name)

    def __getitem__(self, item):
        return _Anything(self._name)


class _Unported:
    def __init__(self, name):
        self.name = name

    def __getitem__(self, grid):
        raise NotImplementedError(f"Triton kernel {self.name} has no Metal port")

    def __call__(self, *a, **k):
        raise NotImplementedError(f"Triton kernel {self.name} has no Metal port")


def _install_triton_stub():
    triton = types.ModuleType("triton")
    triton.jit = _Anything("triton.jit")
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (int(n) - 1).bit_length()
    tl = _Anything("triton.language")
    lang = types.ModuleType("triton.language")
    lang.__getattr__ = lambda name: getattr(tl, name)
    triton.language = lang
    for name in ("triton.language.extra", "triton.language.extra.cuda", "triton.language.extra.cuda.libdevice"):
        m = types.ModuleType(name)
        m.__getattr__ = lambda attr, _n=name: _Anything(f"{_n}.{attr}")
        sys.modules[name] = m
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = lang


# ---------------------------------------------------------------- Warp <-> Metal routing
class MetalDevice(str):
    """Stands in for a wp.Device: equals "metal" (what warp_metal.install() routes on)."""

    is_cuda = False
    is_cpu = False
    sm_count = 10  # M4 GPU cores; NeDO sizes grid-stride launches from it

    def __new__(cls):
        return super().__new__(cls, "metal")


METAL = MetalDevice()


class _MetalCommand:
    """What wp.launch(..., record_cmd=True) returns, for NeDO's KernelLauncher."""

    def __init__(self, kernel, dim, inputs):
        self.kernel, self.dim, self.inputs = kernel, dim, list(inputs)

    def set_dim(self, dim):
        self.dim = dim

    def set_param_at_index(self, index, value):
        self.inputs[index] = value

    def launch(self, *args, **kwargs):
        wm.launch(self.kernel, self.dim, self.inputs)


def _is_mps(d) -> bool:
    return isinstance(d, torch.device) and d.type == "mps" or isinstance(d, str) and d.startswith("mps")


def _install_routing(order_queues=True):
    wm.install()
    if order_queues:
        ti.enable()
    orig = {n: getattr(wp, n) for n in ("from_torch", "device_from_torch", "get_device", "get_stream", "launch",
                                        "Mesh")}

    # NeDO sizes its strided contact launches from sm_count, which is 0 on Warp's CPU device
    orig["get_device"]("cpu").sm_count = os.cpu_count()
    # Warp-side allocations NeDO makes with device=<our "metal" device> land on the CPU; the few that
    # kernels read (the collider table) are moved to Metal memory right after (_metal_struct_table).
    wp._src.context.runtime.device_map["metal"] = orig["get_device"]("cpu")

    def from_torch(t, dtype=None, requires_grad=None, grad=None, return_ctype=False):
        if t.device.type == "mps":
            return ti.from_torch(t, dtype=dtype, requires_grad=bool(requires_grad))
        return orig["from_torch"](t, dtype=dtype, requires_grad=requires_grad, grad=grad, return_ctype=return_ctype)

    def device_from_torch(d):
        return METAL if _is_mps(d) else orig["device_from_torch"](d)

    def get_device(d=None):
        if d == "metal" or _is_mps(d):
            return METAL
        return orig["get_device"](d)

    def get_stream(d=None):
        if d == "metal" or _is_mps(d) or getattr(d, "is_cpu", False) or d == "cpu":
            return None  # Metal and Warp's CPU backend have no streams
        return orig["get_stream"](d)

    def launch(kernel, dim, inputs=(), outputs=(), *args, device=None, record_cmd=False, stream=None,
               max_blocks=0, **kwargs):
        if _is_mps(device):
            device = "metal"
        if device != "metal" and any(isinstance(a, wp.array) and wm.is_metal_array(a)
                                     for a in list(inputs) + list(outputs)):
            device = "metal"  # NeDO infers the device from the first argument; Metal arrays look like CPU ones
        if device == "metal":
            # Grid-stride kernels (max_blocks) loop over dim themselves; one thread per element is equivalent.
            if record_cmd:
                return _MetalCommand(kernel, dim, list(inputs) + list(outputs))
            return orig["launch"](kernel, dim, inputs, outputs, *args, device="metal", **kwargs)
        return orig["launch"](kernel, dim, inputs, outputs, *args, device=device, record_cmd=record_cmd,
                              stream=stream, max_blocks=max_blocks, **kwargs)

    MeshBase = orig["Mesh"]

    class Mesh(MeshBase):  # NeDO builds meshes from Metal arrays without passing a device
        def __new__(cls, *args, device=None, **kwargs):
            pts = kwargs.get("points", args[0] if args else None)
            if device is None and pts is not None and wm.is_metal_array(pts):
                device = "metal"
            mesh = MeshBase.__new__(cls, *args, device=device, **kwargs)
            if device == "metal":
                wm.keep_resident(mesh)  # kernels may reach it through ids stored in struct arrays
            return mesh

    Mesh.__name__ = Mesh.__qualname__ = "Mesh"
    for name, fn in (("from_torch", from_torch), ("device_from_torch", device_from_torch),
                     ("get_device", get_device), ("get_stream", get_stream), ("launch", launch), ("Mesh", Mesh)):
        setattr(wp, name, fn)

    def synchronize(*a, **k):
        torch.mps.synchronize()
        wm.synchronize()

    torch.cuda.synchronize = synchronize


# ---------------------------------------------------------------- spatial hash: Warp ports of NeDO's Triton kernels
# Same 64^3 wrapped hash, same 27-cell (18 x-range) neighbourhood, candidates visited in the same order,
# so each row's contact list matches the Triton version (up to float rounding: Triton uses explicit FMAs).
@wp.kernel(enable_backward=False)
def _centers_extent(x: wp.array(dtype=float), prims: wp.array(dtype=wp.int32), centers: wp.array(dtype=float),
                    extent: wp.array(dtype=float), n: int, k: int):
    row = wp.tid()
    ext = float(0.0)
    for axis in range(3):
        lo = x[prims[k * row] * 3 + axis]
        hi = lo
        for vertex in range(1, k):
            v = x[prims[k * row + vertex] * 3 + axis]
            lo = wp.min(lo, v)
            hi = wp.max(hi, v)
        centers[axis * n + row] = (lo + hi) * 0.5
        ext = wp.max(ext, hi - lo)
    wp.atomic_max(extent, 0, ext)


@wp.kernel(enable_backward=False)
def _keys_histogram(centers: wp.array(dtype=float), extent: wp.array(dtype=float), keys: wp.array(dtype=wp.int32),
                    counts: wp.array(dtype=wp.int32), cell_out: wp.array(dtype=float), radius: float, n: int,
                    pair_margin: int):
    row = wp.tid()
    bound = extent[0]
    if pair_margin == 0:
        bound = bound * 0.5
    cell = (radius + bound) * 1.001 + 1.0e-6
    if row == 0:
        cell_out[0] = cell
    kx = int(wp.floor(centers[row] / cell)) & 63
    ky = int(wp.floor(centers[n + row] / cell)) & 63
    kz = int(wp.floor(centers[2 * n + row] / cell)) & 63
    key = kx + 64 * ky + 4096 * kz
    keys[row] = key
    wp.atomic_add(counts, key, 1)


@wp.kernel(enable_backward=False)
def _pack_primitives(x: wp.array(dtype=float), prims: wp.array(dtype=wp.int32), order: wp.array(dtype=wp.int32),
                     vertices: wp.array(dtype=wp.int32), coords: wp.array(dtype=float), n: int, k: int):
    row = wp.tid()
    primitive = order[row]
    for vertex in range(k):
        v = prims[primitive * k + vertex]
        vertices[vertex * n + row] = v
        for axis in range(3):
            coords[(vertex * 3 + axis) * n + row] = x[v * 3 + axis]


@wp.func
def _segment_distance(p: wp.vec3, q: wp.vec3, c: wp.vec3, d: wp.vec3, eps: float):
    u = q - p
    v = d - c
    r = p - c
    a = wp.dot(u, u)
    e = wp.dot(v, v)
    f = wp.dot(v, r)
    cc = wp.dot(u, r)
    b = wp.dot(u, v)
    denom = a * e - b * b
    s = float(0.0)
    if denom > 0.0:
        s = wp.clamp((b * f - cc * e) / denom, 0.0, 1.0)
    t = (b * s + f) / e
    if t < 0.0:
        s = wp.clamp(-cc / a, 0.0, 1.0)
    elif t > 1.0:
        s = wp.clamp((b - cc) / a, 0.0, 1.0)
    t = wp.clamp(t, 0.0, 1.0)
    if e <= eps:
        s = wp.clamp(-cc / a, 0.0, 1.0)
    if a <= eps:
        s = 0.0
        t = wp.clamp(f / e, 0.0, 1.0)
    if e <= eps:
        t = 0.0
    w = t * v - s * u - r  # edge-local coordinates, as in NeDO
    return wp.length(w)


@wp.func
def _point_segment_sq(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    denom = wp.dot(d, d)
    t = float(0.0)
    if denom > 0.0:
        t = wp.clamp(wp.dot(p - a, d) / denom, 0.0, 1.0)
    w = p - (a + t * d)
    return wp.dot(w, w)


@wp.func
def _triangle_distance(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    u = b - a
    v = c - a
    nrm = wp.cross(u, v)
    area = wp.dot(nrm, nrm)
    r = p - a
    best = float(1.0e30)
    if area > 0.0:
        bv = wp.dot(wp.cross(r, v), nrm) / area
        bw = wp.dot(wp.cross(u, r), nrm) / area
        if bv >= 0.0 and bw >= 0.0 and 1.0 - bv - bw >= 0.0:
            w = p - (a + bv * u + bw * v)
            return wp.length(w)
    best = wp.min(best, _point_segment_sq(p, a, b))
    best = wp.min(best, _point_segment_sq(p, a, c))
    best = wp.min(best, _point_segment_sq(p, b, c))
    return wp.sqrt(best)


@wp.func
def _packed(coords: wp.array(dtype=float), slot: int, row: int, n: int):
    base = slot * 3 * n + row
    return wp.vec3(coords[base], coords[base + n], coords[base + 2 * n])


@wp.func
def _gap(lo: wp.vec3, hi: wp.vec3, olo: wp.vec3, ohi: wp.vec3):
    g = wp.vec3(wp.max(wp.max(lo[0] - ohi[0], olo[0] - hi[0]), 0.0),
                wp.max(wp.max(lo[1] - ohi[1], olo[1] - hi[1]), 0.0),
                wp.max(wp.max(lo[2] - ohi[2], olo[2] - hi[2]), 0.0))
    return wp.dot(g, g)


@wp.func
def _range_bounds(seg: int, cx: int, cy: int, cz: int, offsets: wp.array(dtype=wp.int32), min_row: int):
    start_x = (cx - 1) & 63
    y = (cy + (seg // 2 % 3) - 1) & 63
    z = (cz + seg // 6 - 1) & 63
    base = z * 4096 + y * 64
    start = int(0)
    end = int(0)
    if seg % 2 == 0:
        start = start_x
        end = wp.min(64, start_x + 3)
    else:
        end = wp.max(0, start_x + 3 - 64)
    first = wp.max(offsets[base + start], min_row)
    last = offsets[base + end]
    return wp.vec2i(first, last)


@wp.func
def _keep_unfiltered(keys: wp.array(dtype=wp.int64), offsets: wp.array(dtype=wp.int32), source: int, other: int,
                     e: int):
    start = offsets[source]
    end = offsets[source + 1]
    key = wp.int64(source) * wp.int64(e) + wp.int64(other)
    lo = start
    hi = end
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo < end:
        if keys[lo] == key:
            return False
    return True


@wp.kernel(enable_backward=False)
def _query_contacts(x: wp.array(dtype=float), order: wp.array(dtype=wp.int32), keys: wp.array(dtype=wp.int32),
                    offsets: wp.array(dtype=wp.int32), vertices: wp.array(dtype=wp.int32),
                    coords: wp.array(dtype=float), filters: wp.array(dtype=wp.int64),
                    filter_offsets: wp.array(dtype=wp.int32), targets: wp.array(dtype=wp.int32),
                    counts: wp.array(dtype=wp.int32), cell_in: wp.array(dtype=float), radius: float, epsilon: float,
                    n: int, cap: int, vertex_triangle: int, use_filter: int):
    row = wp.tid()
    source = row
    p = wp.vec3()
    q = wp.vec3()
    a = int(0)
    b = int(0)
    cx = int(0)
    cy = int(0)
    cz = int(0)
    min_row = int(0)
    if vertex_triangle != 0:
        p = wp.vec3(x[3 * source], x[3 * source + 1], x[3 * source + 2])
        cell = cell_in[0]
        cx = int(wp.floor(p[0] / cell))
        cy = int(wp.floor(p[1] / cell))
        cz = int(wp.floor(p[2] / cell))
    else:
        source = order[row]
        key = keys[source]
        cx = key & 63
        cy = (key >> 6) & 63
        cz = (key >> 12) & 63
        a = vertices[row]
        b = vertices[n + row]
        p = _packed(coords, 0, row, n)
        q = _packed(coords, 1, row, n)
        min_row = row + 1  # undirected EE: each pair once
    r_aabb_sq = (radius + 1.0e-6) * (radius + 1.0e-6)
    count = int(0)
    for seg in range(18):
        bounds = _range_bounds(seg, cx, cy, cz, offsets, min_row)
        for other_row in range(bounds[0], bounds[1]):
            u = _packed(coords, 0, other_row, n)
            v = _packed(coords, 1, other_row, n)
            hit = False
            if vertex_triangle != 0:
                w = _packed(coords, 2, other_row, n)
                lo = wp.min(u, wp.min(v, w))
                hi = wp.max(u, wp.max(v, w))
                if _gap(p, p, lo, hi) < r_aabb_sq:
                    c = vertices[other_row]
                    d = vertices[n + other_row]
                    ee = vertices[2 * n + other_row]
                    if source != c and source != d and source != ee:
                        hit = _triangle_distance(p, u, v, w) < radius
            else:
                if _gap(wp.min(p, q), wp.max(p, q), wp.min(u, v), wp.max(u, v)) < r_aabb_sq:
                    c = vertices[other_row]
                    d = vertices[n + other_row]
                    if a != c and a != d and b != c and b != d:
                        hit = _segment_distance(p, q, u, v, epsilon) < radius
            if hit:
                other = order[other_row]
                if use_filter != 0:
                    hit = _keep_unfiltered(filters, filter_offsets, source, other, n)
                if hit:
                    if count < cap:
                        targets[source * cap + count] = other
                    count += 1
    counts[source] = count


@wp.kernel(enable_backward=False)
def _query_cross_edges(x: wp.array(dtype=float), src_edges: wp.array(dtype=wp.int32),
                       order: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
                       vertices: wp.array(dtype=wp.int32), coords: wp.array(dtype=float),
                       targets: wp.array(dtype=wp.int32), counts: wp.array(dtype=wp.int32),
                       cell_in: wp.array(dtype=float), radius: float, epsilon: float, n: int, cap: int):
    source = wp.tid()
    a = src_edges[2 * source]
    b = src_edges[2 * source + 1]
    p = wp.vec3(x[3 * a], x[3 * a + 1], x[3 * a + 2])
    q = wp.vec3(x[3 * b], x[3 * b + 1], x[3 * b + 2])
    cell = cell_in[0]
    mid = (p + q) * 0.5
    cx = int(wp.floor(mid[0] / cell))
    cy = int(wp.floor(mid[1] / cell))
    cz = int(wp.floor(mid[2] / cell))
    r_aabb_sq = (radius + 1.0e-6) * (radius + 1.0e-6)
    plo = wp.min(p, q)
    phi = wp.max(p, q)
    count = int(0)
    for seg in range(18):
        bounds = _range_bounds(seg, cx, cy, cz, offsets, 0)
        for other_row in range(bounds[0], bounds[1]):
            u = _packed(coords, 0, other_row, n)
            v = _packed(coords, 1, other_row, n)
            if _gap(plo, phi, wp.min(u, v), wp.max(u, v)) < r_aabb_sq:
                c = vertices[other_row]
                d = vertices[n + other_row]
                if a != c and a != d and b != c and b != d:
                    if _segment_distance(p, q, u, v, epsilon) < radius:
                        if count < cap:
                            targets[source * cap + count] = order[other_row]
                        count += 1
    counts[source] = count


@wp.kernel(enable_backward=False)
def _pack_pairs(counts: wp.array(dtype=wp.int32), cached: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
                sources: wp.array(dtype=wp.int32), targets: wp.array(dtype=wp.int32), cap: int, canonicalize: int):
    row = wp.tid()
    offset = offsets[row]
    for slot in range(counts[row]):
        target = cached[row * cap + slot]
        if canonicalize != 0:
            sources[offset + slot] = wp.min(row, target)
            targets[offset + slot] = wp.max(row, target)
        else:
            sources[offset + slot] = row
            targets[offset + slot] = target


def _flat(t, dtype=None):
    assert t.is_contiguous(), "spatial-hash buffers are contiguous in NeDO"
    return wp.from_torch(t.reshape(-1), dtype=dtype)  # routed: mps -> Metal-backed, cpu -> Warp CPU


def _launch(kernel, dim, inputs):
    wp.launch(kernel, dim, inputs=inputs, device="cpu")  # routed to Metal when the arrays are Metal-backed


class _Port:
    """kernel[grid](*args, **triton_kwargs) -> a Warp launch on Metal."""

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.fn(grid[0], *args)


def _grid_centers_extent(_, x, prims, centers, extent, n, k, _b):
    _launch(_centers_extent, n, [_flat(x), _flat(prims), _flat(centers), _flat(extent.view(torch.float32)), n, k])


def _grid_keys_histogram(_, cx, cy, cz, extent, keys, counts, cell, radius, n, pair_margin, _b):
    centers = cx.untyped_storage()  # cx, cy, cz are rows of one contiguous (3, n) tensor
    assert cy.data_ptr() == cx.data_ptr() + 4 * n and cz.data_ptr() == cx.data_ptr() + 8 * n
    stacked = torch.empty(0, dtype=torch.float32, device=cx.device).set_(centers, cx.storage_offset(), (3 * n,))
    _launch(_keys_histogram, n, [_flat(stacked), _flat(extent.view(torch.float32)), _flat(keys), _flat(counts),
                                   _flat(cell), float(radius), n, int(bool(pair_margin))])


def _pack_primitives_port(_, x, prims, order, vertices, coords, n, k, _b):
    _launch(_pack_primitives, n, [_flat(x), _flat(prims), _flat(order), _flat(vertices), _flat(coords), n, k])


def _query_contacts_port(rows, x, order, keys, offsets, vertices, coords, filters, filter_offsets, targets, counts,
                         cell, radius, epsilon, n, cap, _b, vertex_triangle, use_filter):
    if use_filter and filters.numel():
        filters = filters.to(torch.int64).contiguous()
    else:
        filters = torch.zeros(1, dtype=torch.int64, device=x.device)
        filter_offsets = torch.zeros(2, dtype=torch.int32, device=x.device)
        use_filter = False
    _launch(_query_contacts, rows, [
        _flat(x), _flat(order), _flat(keys), _flat(offsets), _flat(vertices), _flat(coords), _flat(filters),
        _flat(filter_offsets.int()), _flat(targets), _flat(counts), _flat(cell), float(radius), float(epsilon),
        int(n), int(cap), int(bool(vertex_triangle)), int(bool(use_filter))])


def _query_cross_edges_port(rows, x, src_edges, order, offsets, vertices, coords, targets, counts, cell, radius,
                            epsilon, n, cap, _b):
    _launch(_query_cross_edges, rows, [
        _flat(x), _flat(src_edges.int().contiguous()), _flat(order), _flat(offsets), _flat(vertices), _flat(coords),
        _flat(targets), _flat(counts), _flat(cell), float(radius), float(epsilon), int(n), int(cap)])


def _pack_port(blocks, counts, cached, offsets, sources, targets, n, cap, _r, _b, canonicalize=False):
    assert sources.dtype == torch.int32 and targets.dtype == torch.int32
    _launch(_pack_pairs, n, [_flat(counts), _flat(cached), _flat(offsets.int()), _flat(sources), _flat(targets),
                               int(cap), int(bool(canonicalize))])


def _metal_struct_table(items, dtype):
    from warp_metal import runtime as rt

    used = {}
    raw = b"".join(bytes(rt._patch(item._ctype, used)) for item in items)
    out = wm.empty(len(items), dtype)
    ctypes.memmove(out.ptr, raw, len(raw))
    rt.register_handle(out.ptr, list(used.values()))
    wm.keep_resident(out.ptr)
    out._wm_keep = list(items)
    return out


def _install_nedo_ports(device, overrides, iterations=None):
    import nedo.collision as collision
    import nedo.collision.hash as hash_mod
    import nedo.config as config
    import nedo.nn.fused as fused

    # body.py builds a table of per-component colliders with wp.array(shapes, dtype=BodyShape, device=dev).
    # Warp allocates it on the CPU (the "metal" alias below); right after, it is rebuilt in Metal memory
    # with GPU addresses inside and those buffers kept resident (kernels reach them through the table).
    import nedo.collision.body as body_mod

    orig_refit = body_mod.BodyContactQuery.refit

    def refit(self, body, *, merged=True):
        mesh = orig_refit(self, body, merged=merged)
        if body.device.type == "mps" and self.shape_array is not None and not wm.is_metal_array(self.shape_array):
            self.shape_array = _metal_struct_table(self.shapes, self.shape_array.dtype)
        return mesh

    body_mod.BodyContactQuery.refit = refit

    hash_mod.grid_centers_extent = _Port(_grid_centers_extent)
    hash_mod.grid_keys_histogram = _Port(_grid_keys_histogram)
    hash_mod.pack_primitives = _Port(_pack_primitives_port)
    hash_mod.query_contacts = _Port(_query_contacts_port)
    hash_mod.query_cross_edges = _Port(_query_cross_edges_port)
    hash_mod.pack = _Port(_pack_port)
    collision.pack = hash_mod.pack
    fused.FusedOptimizer.supports = staticmethod(lambda network: False)  # NeDO's torch network instead
    config.resolve_device = lambda: device

    import infer

    infer.resolve_device = config.resolve_device
    orig_load = infer.load_plan_and_scene

    def load_plan_and_scene(path, device):
        from dataclasses import replace

        plan, cfg, scene = orig_load(path, device)
        plan.update(overrides)
        solver = replace(cfg.solver, cuda_graph=False)
        if iterations:
            solver = replace(solver, iterations=iterations)
        return plan, replace(cfg, solver=solver), scene

    infer.load_plan_and_scene = load_plan_and_scene
    return infer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nedo", type=Path, default=ROOT / "demo/out/nedo/nedo", help="NeDO checkout")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=Path("checkpoints/2026-12-05.pt"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, help="stop after this many steps")
    ap.add_argument("--iterations", type=int, help="learned-optimizer iterations per step (config default if unset)")
    ap.add_argument("--check-stride", type=int, help="print metrics every N steps")
    ap.add_argument("--device", choices=("mps", "cpu"), default="mps",
                    help="cpu: the same code on torch CPU + Warp's CPU backend (the baseline)")
    args = ap.parse_args()
    output = args.output.resolve()
    os.chdir(args.nedo)
    sys.path.insert(0, str(args.nedo.resolve()))
    _install_triton_stub()
    wp.init()
    _install_routing(order_queues=args.device == "mps")
    overrides = {k: v for k, v in (("steps", args.steps), ("check_stride", args.check_stride)) if v}
    infer = _install_nedo_ports(torch.device(args.device), overrides, args.iterations)
    infer.run_rollout(args.config, args.weights, output)


if __name__ == "__main__":
    main()
