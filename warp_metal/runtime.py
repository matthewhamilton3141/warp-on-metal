"""Metal runtime: device, zero-copy memory, kernel compile cache, launches.

Path: @wp.kernel -> Warp's own CUDA codegen -> codegen.to_msl -> Metal runtime compile
-> launch with args packed by Warp's own pack_arg. Arrays live in shared MTLBuffers that
Warp also sees as ordinary CPU arrays, so CPU and GPU touch the same memory, no copies.

Contract (public API, re-exported by warp_metal/__init__.py):
    empty(shape, dtype, requires_grad=False) -> wp.array   Warp CPU array backed by a shared MTLBuffer
    zeros(shape, dtype, requires_grad=False) -> wp.array
    full(shape, value, dtype, requires_grad=False) -> wp.array
    from_numpy(a, dtype, requires_grad=False) -> wp.array
    clone(src, dtype=None, requires_grad=False) -> wp.array   copy of a wp.array or numpy array
    copy(dest, src)                      element copy between arrays of the same shape (syncs first)
    is_metal_array(a) -> bool
    launch(kernel, dim, inputs=(), outputs=(), block_dim=256,
           adj_inputs=(), adj_outputs=(), adjoint=False)  adjoint=True runs the backward kernel
    launch_tiled(kernel, dim, inputs=(), outputs=(), block_dim=256)   tile kernels (wp.tile_*)
    synchronize()                        wait for all launched work
    install() / uninstall()              opt-in: device="metal" for wp.launch / wp.zeros / ...

Ordering and sync
-----------------
Launches are asynchronous. Each launch is encoded into one open compute command encoder
(serial dispatch type) on the pending command buffer, with a buffer-scope memory barrier
between dispatches, so a launch always sees the writes of every earlier launch. The pending
command buffer is committed (without waiting) every AUTO_FLUSH_DISPATCHES dispatches, so the
GPU starts working on long launch sequences early; command buffers on the one queue run in
commit order. synchronize() commits whatever is pending and waits for everything, raising
any GPU error.

Gradients: a Metal array's .grad is Metal-backed too (requires_grad=True, or arr.requires_grad = True
later). Under install(), wp.Tape records device="metal" launches and tape.backward() replays their
backward kernels on the GPU.

arr.zero_() and arr.fill_(v) on contiguous Metal arrays run on the GPU in stream order (async), so
they need no synchronize() around them.

CPU reads and writes of Metal-backed arrays must happen after synchronize(). To make the
common mistake harmless, wp.array.numpy(), .list() and the numpy array interface synchronize
first when GPU work is outstanding (one global flag check otherwise). A numpy view taken
earlier and read later is not protected.
"""

from __future__ import annotations

import bisect
import ctypes
import hashlib
import os
import re
import struct

import Metal
import numpy as np
import warp as wp
from warp._src.context import _build_launch_bounds_from_tuple, pack_arg
from warp._src.types import array_t, indexedarray_t, launch_bounds_t, type_size_in_bytes, type_to_warp

from . import headers, tiles
from .codegen import cuda_source, to_msl

HEADER = headers.build_header()

dev = Metal.MTLCreateSystemDefaultDevice()
queue = dev.newCommandQueue()

AUTO_FLUSH_DISPATCHES = 256  # commit (not wait) the pending command buffer after this many dispatches
MAX_INLINE_PARAM_BYTES = 4096  # setBytes limit; larger param structs go through a temporary buffer

# ---------------------------------------------------------------- memory
# Registry of live Metal allocations, sorted by CPU base address for bisect lookup.
_bases: list[int] = []
_allocs: dict[int, tuple[int, object, int]] = {}  # base -> (length, MTLBuffer, gpu base address)


def _register(base: int, length: int, buf) -> None:
    i = bisect.bisect_left(_bases, base)
    _bases.insert(i, base)
    _allocs[base] = (length, buf, int(buf.gpuAddress()))


def _unregister(base: int) -> None:
    if _allocs.pop(base, None) is not None:
        i = bisect.bisect_left(_bases, base)
        if i < len(_bases) and _bases[i] == base:
            del _bases[i]


def _lookup(cpu_ptr: int):
    """(gpu_address, MTLBuffer) for a CPU pointer inside a live Metal allocation, else None."""
    i = bisect.bisect_right(_bases, cpu_ptr) - 1
    if i < 0:
        return None
    base = _bases[i]
    length, buf, gpu = _allocs[base]
    if cpu_ptr >= base + length:
        return None
    return gpu + (cpu_ptr - base), buf


def _shape_tuple(shape) -> tuple[int, ...]:
    return (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)


def empty(shape, dtype=float, requires_grad=False) -> wp.array:
    """A Warp CPU array whose memory is a shared MTLBuffer (unified memory, zero-copy).

    The buffer lives exactly as long as the array (and its views, which keep the parent alive);
    launches in flight keep their own reference until they complete.
    """
    shape = _shape_tuple(shape)
    nbytes = int(np.prod(shape, dtype=np.int64)) * type_size_in_bytes(dtype)
    buf = dev.newBufferWithLength_options_(max(nbytes, 16), Metal.MTLResourceStorageModeShared)
    if buf is None:
        raise MemoryError(f"Metal could not allocate {nbytes} bytes")
    length = buf.length()
    base = np.frombuffer(buf.contents().as_buffer(length), dtype=np.uint8).__array_interface__["data"][0]
    _register(base, length, buf)

    def deleter(ptr, size, _buf=buf, _base=base):  # closure keeps the MTLBuffer alive with the array
        _unregister(_base)

    arr = wp.array(ptr=base, dtype=dtype, shape=shape, device="cpu", deleter=deleter)
    if requires_grad:
        arr.requires_grad = True  # _alloc_grad below gives Metal arrays a Metal-backed, zeroed grad
    return arr


def zeros(shape, dtype=float, requires_grad=False) -> wp.array:
    arr = empty(shape, dtype)
    _np_view(arr).view(np.uint8)[...] = 0
    if requires_grad:
        arr.requires_grad = True
    return arr


def full(shape, value, dtype=float, requires_grad=False) -> wp.array:
    arr = empty(shape, dtype, requires_grad=requires_grad)
    scalar = getattr(dtype, "_wp_scalar_type_", None) or type_to_warp(dtype)
    v = np.asarray(value, dtype=wp.dtype_to_numpy(scalar))
    _np_view(arr)[...] = v
    return arr


def from_numpy(a, dtype=None, requires_grad=False) -> wp.array:
    a = np.asarray(a)
    if dtype is None:
        dtype = wp.dtype_from_numpy(a.dtype)
    length = getattr(dtype, "_length_", 1)
    shape = dtype._shape_ if hasattr(dtype, "_shape_") else None
    if length == 1:
        arr_shape = a.shape
    elif shape is not None and len(shape) == 2 and a.shape[-2:] == tuple(shape):
        arr_shape = a.shape[:-2]  # matrices given as (..., rows, cols)
    else:
        arr_shape = a.shape[:-1]  # vectors / transforms / flat matrices given as (..., length)
    arr = empty(arr_shape, dtype, requires_grad=requires_grad)
    _np_view(arr)[...] = a.reshape(_np_view(arr).shape)
    return arr


def clone(src, dtype=None, requires_grad=None) -> wp.array:
    """Copy a wp.array (any device) or numpy array into a new Metal-backed array.

    requires_grad defaults to the source's (a fresh zeroed grad; gradients are not copied)."""
    if isinstance(src, wp.array):
        rg = src.requires_grad if requires_grad is None else requires_grad
        return from_numpy(src.numpy(), dtype or src.dtype, requires_grad=rg)
    return from_numpy(src, dtype, requires_grad=bool(requires_grad))


def copy(dest: wp.array, src) -> None:
    """Copy src (wp.array or numpy) into dest elementwise. Between contiguous Metal arrays of the same
    size this is a GPU copy, ordered after earlier launches (async); otherwise it synchronizes first."""
    if isinstance(src, wp.array) and _gpu_copy(dest, src):
        return
    synchronize()
    data = src.numpy() if isinstance(src, wp.array) else np.asarray(src)
    view = _np_view(dest)
    view[...] = data.reshape(view.shape)


def is_metal_array(a) -> bool:
    return isinstance(a, wp.array) and a.ptr is not None and _lookup(a.ptr) is not None


_orig_alloc_grad = wp.array._alloc_grad


def _alloc_grad(self):
    """Metal arrays get a Metal-backed, zeroed gradient (Warp would allocate CPU memory the GPU can't see)."""
    if self.ptr is not None and is_metal_array(self) and self.is_contiguous:
        self._grad = zeros(self.shape, self.dtype)
        self.ctype = None  # re-create the C representation with the new grad pointer
        return
    return _orig_alloc_grad(self)


_alloc_grad.__wrapped__ = _orig_alloc_grad
wp.array._alloc_grad = _alloc_grad


# ---------------------------------------------------------------- compile cache
_libraries: dict[str, object] = {}  # sha of MSL source -> MTLLibrary (one per Warp module version)
# (id(kernel), adjoint, block_dim or None) -> (kernel, _Pipe); kernel kept alive so ids aren't reused
_pipelines: dict[tuple, tuple] = {}


class _Pipe:
    """A compiled kernel. Tile kernels are compiled per block_dim (WP_TILE_BLOCK_DIM is baked into the
    module) and carry the threadgroup arena size their launches must set."""

    __slots__ = ("pso", "msl", "tiled", "arena", "fx_bytes")

    def __init__(self, pso, msl, tiled, arena, fx_bytes=0):
        self.pso, self.msl, self.tiled, self.arena = pso, msl, tiled, arena
        self.fx_bytes = fx_bytes  # device scratch per thread for in-kernel wp.zeros/wp.empty arrays (codegen)


def _compile_options():
    """WARP_METAL_FAST_MATH=0 compiles kernels with Metal's precise math (default: Metal's fast math)."""
    opts = Metal.MTLCompileOptions.new()
    if os.environ.get("WARP_METAL_FAST_MATH", "1") == "0":
        opts.setFastMathEnabled_(False)
    return opts


def _pipeline(kernel, block_dim=256, adjoint: bool = False) -> _Pipe:
    """Forward pipelines come from a forward-only build of the kernel; the backward pipeline from a
    second build with enable_backward, made on the first adjoint launch. Non-tile kernels don't depend
    on block_dim: one variant each, stored under None."""
    for key in ((id(kernel), adjoint, None), (id(kernel), adjoint, block_dim)):
        hit = _pipelines.get(key)
        if hit is not None and hit[0] is kernel:
            return hit[1]
    cuda = cuda_source(kernel, backward=adjoint, block_dim=block_dim)
    msl, entries = to_msl(cuda, HEADER)
    suffix = "_cuda_kernel_backward" if adjoint else "_cuda_kernel_forward"
    name = next((n for n in entries if n.startswith(kernel.key + "_") and n.endswith(suffix)), None)
    if name is None:
        what = "backward kernel (is enable_backward=False set on it?)" if adjoint else "kernel"
        raise RuntimeError(f"{what} {kernel.key!r} not found in generated module (entries: {list(entries)})")
    digest = hashlib.sha1(msl.encode()).hexdigest()
    lib = _libraries.get(digest)
    if lib is None:
        lib, err = dev.newLibraryWithSource_options_error_(msl, _compile_options(), None)
        if lib is None:  # a struct parameter codegen made a reference can't bind at some call site: by value
            msl2, entries = to_msl(cuda, HEADER, struct_refs=False)
            if msl2 != msl:
                msl, digest = msl2, hashlib.sha1(msl2.encode()).hexdigest()
                lib = _libraries.get(digest)
                if lib is None:
                    lib, err = dev.newLibraryWithSource_options_error_(msl, _compile_options(), None)
        if lib is None:
            raise RuntimeError(f"MSL compile failed for kernel {kernel.key!r}:\n{err.localizedDescription()}")
        _libraries[digest] = lib
    pso, err = dev.newComputePipelineStateWithFunction_error_(lib.newFunctionWithName_(name), None)
    if pso is None:
        raise RuntimeError(f"pipeline creation failed for {kernel.key!r}: {err}")
    tiled = "_wp_smem [[threadgroup(0)]]" in msl
    arena = 0
    if tiled:
        limit = int(dev.maxThreadgroupMemoryLength())
        try:
            generated = msl.split(tiles.build_tile_header(), 1)[-1]  # the module's own code, headers excluded
            # tiles the matmul rewrite keeps out of threadgroup memory (codegen._register_accumulators)
            elided = sum(int(x) for x in re.findall(r"// wpm-elided-shared-bytes: (\d+)", generated))
            arena = tiles.arena_bytes(block_dim, kernel.adj.get_total_required_shared() - elided, limit,
                                      scratch=tiles.scratch_bytes(generated, block_dim))
        except RuntimeError as e:
            raise RuntimeError(f"kernel {kernel.key!r}: {e}. Use smaller tiles or a smaller block_dim.") from None
        if block_dim > int(pso.maxTotalThreadsPerThreadgroup()):
            raise RuntimeError(f"kernel {kernel.key!r}: block_dim={block_dim} exceeds this pipeline's limit of "
                               f"{pso.maxTotalThreadsPerThreadgroup()} threads per threadgroup")
    fx = re.search(r"// wpm-fixed-bytes-per-thread: (\d+)", msl)
    pipe = _Pipe(pso, msl, tiled, arena, int(fx.group(1)) if fx else 0)
    _pipelines[(id(kernel), adjoint, block_dim if tiled else None)] = (kernel, pipe)
    return pipe


# ---------------------------------------------------------------- argument packing
def _patch_ptr(ptr: int, used: dict) -> int:
    hit = _lookup(ptr)
    if hit is None:
        raise ValueError(
            "array is not backed by a Metal buffer; allocate it with warp_metal.empty()/zeros()/from_numpy() "
            "or copy it with warp_metal.clone()"
        )
    gpu, buf = hit
    used[id(buf)] = buf
    return gpu


def _patch(c, used: dict):
    """Return a copy of ctypes arg `c` with every array pointer rewritten to a GPU address.

    Warp caches array descriptors, so never mutate `c` in place.
    """
    if isinstance(c, array_t):
        out = array_t.from_buffer_copy(c)
        if out.data:
            out.data = _patch_ptr(out.data, used)
        if out.grad:  # gradients are only usable on the GPU if they are Metal-backed too
            hit = _lookup(out.grad)
            out.grad = _patch_ptr(out.grad, used) if hit else 0
        return out
    if isinstance(c, indexedarray_t):
        out = indexedarray_t.from_buffer_copy(c)
        out.data = _patch(c.data, used)
        for i in range(len(out.indices)):
            if out.indices[i]:
                out.indices[i] = _patch_ptr(out.indices[i], used)
        return out
    if isinstance(c, ctypes.Structure):
        out = type(c).from_buffer_copy(c)
        for name, ftype in getattr(type(c), "_fields_", ()):
            if isinstance(ftype, type) and issubclass(ftype, (ctypes.Structure, ctypes.Array)):
                v = getattr(c, name)
                pv = _patch(v, used)
                if pv is not v:
                    setattr(out, name, pv)
        return out
    if isinstance(c, ctypes.Array) and issubclass(getattr(type(c), "_type_", int), ctypes.Structure):
        out = type(c).from_buffer_copy(c)
        for i in range(len(c)):
            out[i] = _patch(c[i], used)
        return out
    return c


_SCALAR_FMT = {
    ctypes.c_float: "f", ctypes.c_double: "d", ctypes.c_bool: "?",
    ctypes.c_int8: "b", ctypes.c_uint8: "B", ctypes.c_int16: "h", ctypes.c_uint16: "H",
    ctypes.c_int32: "i", ctypes.c_uint32: "I", ctypes.c_int64: "q", ctypes.c_uint64: "Q",
}


class _Plan:
    """Per (kernel, launch ndim): pipeline, params struct layout and per-argument packers."""

    def __init__(self, kernel, pipe, values, slots):
        self.pipe = pipe
        self.pso = pso = pipe.pso
        self.max_tg = int(pso.maxTotalThreadsPerThreadgroup())
        cls = type("Params", (ctypes.Structure,), {"_fields_": [(n, type(c)) for n, c in values]})
        self.size = ctypes.sizeof(cls)
        self.fields = [(getattr(cls, n).offset, getattr(cls, n).size) for n, _ in values]
        self.kinds = []  # per kernel arg: ("array", key) | ("scalar", struct) | ("other", None)
        for (arg, _adj), (_, c) in zip(slots, values[1:]):
            t = arg.type
            if wp._src.types.is_array(t) and type(c) is array_t and wp._src.types.concrete_array_type(t) is wp.array:
                self.kinds.append(("array", (t.dtype, t.ndim)))
            elif type(c) in _SCALAR_FMT and getattr(t, "_type_", None) is type(c) and t not in (wp.float16, wp.bfloat16):
                self.kinds.append(("scalar", struct.Struct("<" + _SCALAR_FMT[type(c)])))
            else:
                self.kinds.append(("other", None))


_plans: dict[tuple, _Plan] = {}
_bounds_bytes: dict[tuple, tuple[bytes, int]] = {}


def _bounds(dim, kernel_dim=None):
    key = ((dim,) if isinstance(dim, (int, np.integer)) else tuple(dim), kernel_dim)
    hit = _bounds_bytes.get(key)
    if hit is None:
        dims = tuple(int(d) for d in key[0])
        if kernel_dim is not None and len(dims) > kernel_dim:
            # extra trailing dims (launch_tiled's block_dim) share coordinates, exactly as in Warp
            b = _build_launch_bounds_from_tuple(dims, kernel_dim)
        else:
            b = launch_bounds_t(dims)
        hit = (bytes(b), int(b.size), b)
        _bounds_bytes[key] = hit
    return hit


def _pack_array(kernel, arg, key, v, used):
    """Patched array_t bytes for wp.array `v`, cached on the array (ptr and grad identity checked)."""
    cache = v.__dict__.get("_wm_desc")
    if cache is not None:
        hit = cache.get(key)
        if hit is not None and hit[0] == v.ptr and hit[1] is v._grad:
            for buf in hit[3]:
                used[id(buf)] = buf
            return hit[2]
    else:
        cache = v._wm_desc = {}
    mine: dict[int, object] = {}
    c = _patch(pack_arg(kernel, arg.type, arg.label, v, "cpu"), mine)
    raw = bytes(c)
    cache[key] = (v.ptr, v._grad, raw, tuple(mine.values()))
    used.update(mine)
    return raw


# ---------------------------------------------------------------- opaque handles (geometry)
# Kernels reach hash grids, meshes and BVHs through a uint64 id (the GPU address of a descriptor),
# which argument packing can't see through. Owners register the buffers behind each id so launches
# that receive the id keep them resident (useResource) and alive until the work completes.
_handle_resources: dict[int, tuple] = {}


def register_handle(handle: int, buffers) -> None:
    _handle_resources[int(handle)] = tuple(buffers)


def unregister_handle(handle: int) -> None:
    _handle_resources.pop(int(handle), None)
    _resident_handles.pop(int(handle), None)


# id -> number of keep_resident calls not yet released. Reference-counted because independent owners share
# geometry (a simulation's collider meshes are also drawn by a renderer): with a plain set, one owner's release
# dropped the other's registration, and a kernel that then reached the mesh through an id table read
# non-resident memory and hung the GPU for good (synchronize() never returned).
_resident_handles: dict[int, int] = {}


def keep_resident(*objs) -> None:
    """Keep these geometry objects (or ids) resident for every launch. Needed when kernels receive their
    ids inside an array (a table of meshes): launches only see ids passed directly as arguments.
    Reference-counted: each call needs its own release_resident."""
    for o in objs:
        h = int(getattr(o, "id", o))
        _resident_handles[h] = _resident_handles.get(h, 0) + 1


def release_resident(*objs) -> None:
    """Undo one keep_resident per object. Releasing more often than kept is a no-op."""
    for o in objs:
        h = int(getattr(o, "id", o))
        n = _resident_handles.get(h, 0) - 1
        if n > 0:
            _resident_handles[h] = n
        else:
            _resident_handles.pop(h, None)


def resident_count(obj) -> int:
    """How many keep_resident calls on this object (or id) are outstanding."""
    return _resident_handles.get(int(getattr(obj, "id", obj)), 0)


# ---------------------------------------------------------------- command stream
_pre_encode_hooks: list = []  # called before anything is encoded (another queue's work to order after)
_sync_all_hooks: list = []  # called by synchronize_all(): wait for other queues writing shared memory


class _Stream:
    def __init__(self):
        self.cb = None  # open command buffer
        self.enc = None  # open compute encoder
        self.dispatches = 0  # in the open encoder
        self.resident: set[int] = set()  # buffers already useResource'd on the open encoder
        self.keep: list = []  # objects that must outlive the open command buffer
        self.inflight: list[tuple[object, list]] = []  # committed, not yet waited: (cb, keep)
        self.last_pso = None
        self.queue = queue  # where command buffers go; torch_interop may share PyTorch's (use_queue)

    @property
    def busy(self) -> bool:
        return self.cb is not None or bool(self.inflight)

    def encoder(self):
        for hook in _pre_encode_hooks:  # e.g. torch_interop: wait for torch's queue first
            hook()
        if self.enc is None:
            self.cb = self.queue.commandBuffer()
            self.enc = self.cb.computeCommandEncoder()  # serial dispatch type
            self.dispatches = 0
            self.resident = set()
            self.keep = []
            self.last_pso = None
        return self.enc

    def flush(self):
        """Commit the open command buffer without waiting."""
        if self.cb is None:
            return
        self.enc.endEncoding()
        self.cb.commit()
        self.inflight.append((self.cb, self.keep))
        self.cb = self.enc = None
        self.keep = []
        self.resident = set()
        self.dispatches = 0
        # reap finished buffers so `keep` lists don't pile up on long runs
        while self.inflight and self.inflight[0][0].status() == Metal.MTLCommandBufferStatusCompleted:
            self.inflight.pop(0)

    def wait(self):
        self.flush()
        errors = []
        for cb, _ in self.inflight:
            cb.waitUntilCompleted()
            if cb.error() is not None:
                errors.append(str(cb.error().localizedDescription()))
        self.inflight.clear()
        if errors:
            raise RuntimeError("Metal command buffer failed: " + "; ".join(errors))


_stream = _Stream()


def synchronize() -> None:
    """Commit pending launches and wait for all GPU work; raises on GPU errors."""
    if _stream.busy:
        _stream.wait()


def synchronize_all() -> None:
    """synchronize(), and first wait for any other queue writing the same memory (torch_interop).

    For host code (Warp's CPU BVH builder/refit) that reads buffers another queue may still be writing."""
    for hook in _sync_all_hooks:
        hook()
    synchronize()


def use_queue(q=None) -> None:
    """Encode future launches into command queue `q` (None: warp_metal's own). Waits for pending work first.

    Command buffers on one queue run in commit order, so sharing another library's queue (torch_interop
    shares PyTorch's) orders the two by committing, with no CPU wait."""
    synchronize()
    _stream.queue = queue if q is None else q


class _RawView:
    __slots__ = ("__array_interface__",)

    def __init__(self, iface):
        self.__array_interface__ = iface


def _np_view(arr: wp.array) -> np.ndarray:
    """numpy view of a CPU-addressable array without the sync hook (callers decide when to sync).

    Scalar-element arrays come back with the array's shape; vector/matrix elements add trailing dims."""
    return np.asarray(_RawView(_orig_array_interface.fget(arr)))


def launch(kernel, dim, inputs=(), outputs=(), block_dim=256, adj_inputs=(), adj_outputs=(), adjoint=False) -> None:
    """Enqueue `kernel` over `dim` (int or tuple of up to 4 ints) on the Metal GPU. Asynchronous.

    adjoint=True launches the backward kernel, as wp.launch(..., adjoint=True) does: the forward
    arguments, then one adjoint per argument (adj_inputs + adj_outputs; arrays' gradients, which must
    be Metal-backed; None for no gradient). Empty adj_inputs/adj_outputs mean "all None".
    """
    args = (*inputs, *outputs) if outputs else tuple(inputs)
    kargs = kernel.adj.args
    if len(args) != len(kargs):
        raise TypeError(f"kernel {kernel.key!r} takes {len(kargs)} arguments, got {len(args)}")
    if kernel.is_generic:  # typing.Any / generic params: pick the concrete overload like wp.launch does
        kernel = kernel._add_normalized_overload(kernel.infer_argument_types(list(args)))
        kargs = kernel.adj.args
    if adjoint:
        adj_args = (*adj_inputs, *adj_outputs)
        if not adj_args:
            adj_args = (None,) * len(kargs)
        if len(adj_args) != len(kargs):
            raise TypeError(f"adjoint launch of {kernel.key!r} needs {len(kargs)} adjoint arguments, got {len(adj_args)}")
        args = (*args, *adj_args)
        slots = _adjoint_slots(kernel)
    else:
        slots = _forward_slots(kernel)

    pipe = _pipeline(kernel, block_dim, adjoint)  # runs codegen first: it sets kernel.adj.kernel_dim
    dim_raw, n, bounds = _bounds(dim, kernel.adj.kernel_dim)
    if n == 0:
        return

    used: dict[int, object] = {}
    plan_key = (id(kernel), len(bounds.shape), adjoint, block_dim if pipe.tiled else None)
    plan = _plans.get(plan_key)
    if plan is None or plan.pipe is not pipe:
        # first launch: pack everything through Warp, then remember the layout
        values = [("dim", bounds)]
        for i, ((arg, adj), v) in enumerate(zip(slots, args)):
            values.append((f"a{i}", _patch(pack_arg(kernel, arg.type, arg.label, v, "cpu", adj), used)))
        plan = _Plan(kernel, pipe, values, slots)
        _plans[plan_key] = plan
        _pipelines_keepalive[id(kernel)] = kernel

    raw = bytearray(plan.size)
    off, size = plan.fields[0]
    raw[off:off + size] = dim_raw
    for (kind, info), (arg, adj), v, (off, size) in zip(plan.kinds, slots, args, plan.fields[1:]):
        if kind == "array" and type(v) is wp.array:
            b = _pack_array(kernel, arg, info, v, used)
        elif kind == "scalar" and type(v) in (float, int, bool):
            try:
                b = info.pack(v)
            except struct.error:
                b = bytes(pack_arg(kernel, arg.type, arg.label, v, "cpu", adj))
        else:
            b = bytes(_patch(pack_arg(kernel, arg.type, arg.label, v, "cpu", adj), used))
        raw[off:off + size] = b
    if _handle_resources:
        for h in _resident_handles:
            for buf in _handle_resources.get(h, ()):
                used[id(buf)] = buf
        for v in args:
            if type(v) is not int and type(v) is wp.uint64:
                v = int(v.value)
            if type(v) is int:
                bufs = _handle_resources.get(v)
                if bufs:
                    for buf in bufs:
                        used[id(buf)] = buf

    s = _stream
    enc = s.encoder()
    if s.dispatches:
        # dispatches reach memory through gpuAddress, invisible to Metal's hazard tracking: order them explicitly
        enc.memoryBarrierWithScope_(Metal.MTLBarrierScopeBuffers)
    if s.last_pso is not plan.pso:
        enc.setComputePipelineState_(plan.pso)
        s.last_pso = plan.pso
    if plan.size <= MAX_INLINE_PARAM_BYTES:
        enc.setBytes_length_atIndex_(raw, plan.size, 0)
    else:
        pbuf = dev.newBufferWithBytes_length_options_(bytes(raw), plan.size, Metal.MTLResourceStorageModeShared)
        enc.setBuffer_offset_atIndex_(pbuf, 0, 0)
        s.keep.append(pbuf)
    for key, buf in used.items():
        if key not in s.resident:
            enc.useResource_usage_(buf, _RW)
            s.resident.add(key)
            s.keep.append(buf)
    if pipe.fx_bytes:
        enc.setBuffer_offset_atIndex_(_fixed_scratch(s, n * pipe.fx_bytes), 0, 1)
    if pipe.tiled:
        # tile kernels cooperate across exactly block_dim threads, with the shared arena at threadgroup 0
        if n % block_dim:
            raise ValueError(f"tile kernel {kernel.key!r}: launch size {n} is not a multiple of block_dim={block_dim}; "
                             "use warp_metal.launch_tiled()")
        enc.setThreadgroupMemoryLength_atIndex_(pipe.arena, 0)
        tg = block_dim
    else:
        tg = block_dim if block_dim <= plan.max_tg else plan.max_tg
        if tg > n:
            tg = n
    enc.dispatchThreads_threadsPerThreadgroup_((n, 1, 1), (max(1, tg), 1, 1))
    s.dispatches += 1
    if s.dispatches >= AUTO_FLUSH_DISPATCHES:
        s.flush()


_scratch = [None]


def _fixed_scratch(s, nbytes: int):
    """The device buffer that backs in-kernel fixed arrays (codegen.FIXED_MARK), grown as needed.
    Launches on the stream are ordered by barriers, so one buffer serves them all."""
    buf = _scratch[0]
    if buf is None or buf.length() < nbytes:
        if buf is not None:
            s.keep.append(buf)  # an in-flight dispatch may still use it
        buf = dev.newBufferWithLength_options_(max(nbytes, 1 << 20), Metal.MTLResourceStorageModePrivate)
        _scratch[0] = buf
    return buf


def _forward_slots(kernel):
    return [(a, False) for a in kernel.adj.args]


def _adjoint_slots(kernel):
    """Backward entry params after `dim`: the forward args, then one adjoint per arg (Warp's order)."""
    return [(a, False) for a in kernel.adj.args] + [(a, True) for a in kernel.adj.args]


def launch_tiled(kernel, dim, inputs=(), outputs=(), block_dim=256) -> None:
    """Like wp.launch_tiled: each point of `dim` gets a block of `block_dim` cooperating threads."""
    dims = [dim] if isinstance(dim, (int, np.integer)) else list(dim)
    if len(dims) > 3:
        raise RuntimeError("launch_tiled() requires a grid with fewer than 4 dimensions")
    launch(kernel, [*dims, block_dim], inputs, outputs, block_dim=block_dim)


_RW = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite
_pipelines_keepalive: dict[int, object] = {}  # plan keys use id(kernel): keep kernels alive so ids aren't reused


# ---------------------------------------------------------------- GPU fills (async, stream-ordered)
_FILL_SRC = """
#include <metal_stdlib>
kernel void wm_fill(device uint* dst [[buffer(0)]], constant uint* pattern [[buffer(1)]],
                    constant uint2& nk [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < nk.x) dst[i] = pattern[i % nk.y];
}
kernel void wm_copy(device uint* dst [[buffer(0)]], device const uint* src [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
}
"""
_fill_pso = None
_copy_pso = None


def _fill_pipeline():
    global _fill_pso, _copy_pso
    if _fill_pso is None:
        lib, err = dev.newLibraryWithSource_options_error_(_FILL_SRC, Metal.MTLCompileOptions.new(), None)
        if lib is None:
            raise RuntimeError(str(err.localizedDescription()))
        _fill_pso, err = dev.newComputePipelineStateWithFunction_error_(lib.newFunctionWithName_("wm_fill"), None)
        _copy_pso, err = dev.newComputePipelineStateWithFunction_error_(lib.newFunctionWithName_("wm_copy"), None)
    return _fill_pso


def _buffer_at(ptr: int):
    """(MTLBuffer, byte offset) of a CPU pointer inside a live Metal allocation, else None."""
    if _lookup(ptr) is None:
        return None
    i = bisect.bisect_right(_bases, ptr) - 1
    return _allocs[_bases[i]][1], ptr - _bases[i]


def _gpu_copy(dest: wp.array, src: wp.array) -> bool:
    """Enqueue dest <- src for contiguous Metal arrays of equal byte size. False if not possible."""
    if dest.ptr is None or src.ptr is None or not (dest.is_contiguous and src.is_contiguous):
        return False
    nbytes = dest.size * type_size_in_bytes(dest.dtype)
    if nbytes != src.size * type_size_in_bytes(src.dtype) or nbytes % 4 or dest.ptr % 4 or src.ptr % 4:
        return False
    if nbytes == 0:
        return True
    d, sr = _buffer_at(dest.ptr), _buffer_at(src.ptr)
    if d is None or sr is None:
        return False
    _fill_pipeline()
    pso, n_words = _copy_pso, nbytes // 4
    s = _stream
    enc = s.encoder()
    if s.dispatches:
        enc.memoryBarrierWithScope_(Metal.MTLBarrierScopeBuffers)
    enc.setComputePipelineState_(pso)
    s.last_pso = pso
    enc.setBuffer_offset_atIndex_(d[0], d[1], 0)
    enc.setBuffer_offset_atIndex_(sr[0], sr[1], 1)
    enc.setBytes_length_atIndex_(struct.pack("<I", n_words), 4, 2)
    s.keep.extend((d[0], sr[0]))
    enc.dispatchThreads_threadsPerThreadgroup_((n_words, 1, 1), (min(256, n_words), 1, 1))
    s.dispatches += 1
    if s.dispatches >= AUTO_FLUSH_DISPATCHES:
        s.flush()
    return True


def _gpu_fill(arr: wp.array, pattern: bytes) -> bool:
    """Enqueue a fill of contiguous Metal array `arr` with the repeating byte `pattern`. False if not possible."""
    if arr.ptr is None or not arr.is_contiguous or arr.size == 0:
        return arr.size == 0 and arr.ptr is not None
    nbytes = arr.size * type_size_in_bytes(arr.dtype)
    hit = _lookup(arr.ptr)
    if hit is None or nbytes % 4 or len(pattern) % 4 or (arr.ptr % 4) or len(pattern) > 4096:
        return False
    i = bisect.bisect_right(_bases, arr.ptr) - 1
    offset = arr.ptr - _bases[i]
    buf = hit[1]
    n_words, k = nbytes // 4, len(pattern) // 4
    pso = _fill_pipeline()
    s = _stream
    enc = s.encoder()
    if s.dispatches:
        enc.memoryBarrierWithScope_(Metal.MTLBarrierScopeBuffers)
    enc.setComputePipelineState_(pso)
    s.last_pso = pso
    enc.setBuffer_offset_atIndex_(buf, offset, 0)
    enc.setBytes_length_atIndex_(pattern, len(pattern), 1)
    enc.setBytes_length_atIndex_(struct.pack("<II", n_words, k), 8, 2)
    s.keep.append(buf)
    tg = min(256, int(pso.maxTotalThreadsPerThreadgroup()), n_words)
    enc.dispatchThreads_threadsPerThreadgroup_((n_words, 1, 1), (tg, 1, 1))
    s.dispatches += 1
    if s.dispatches >= AUTO_FLUSH_DISPATCHES:
        s.flush()
    return True


def _value_bytes(value, dtype) -> bytes:
    scalar = getattr(dtype, "_wp_scalar_type_", None) or type_to_warp(dtype)
    one = np.zeros(1, dtype=wp.dtype_to_numpy(scalar))
    length = getattr(dtype, "_length_", 1)
    return np.broadcast_to(np.asarray(value, dtype=one.dtype).reshape(-1), (length,)).astype(one.dtype).tobytes()


_orig_zero = wp.array.zero_
_orig_fill = wp.array.fill_


def _zero_(self):
    """Metal arrays: zeroed on the GPU, ordered after earlier launches (async). Others: Warp's zero_."""
    if is_metal_array(self) and _gpu_fill(self, b"\0\0\0\0"):
        return
    if _stream.busy and is_metal_array(self):
        synchronize()
    return _orig_zero(self)


def _fill_(self, value):
    """Metal arrays: filled on the GPU, ordered after earlier launches (async). Others: Warp's fill_."""
    if is_metal_array(self):
        try:
            pattern = _value_bytes(value, self.dtype)
        except Exception:
            pattern = None
        if pattern is not None and _gpu_fill(self, pattern):
            return
        synchronize()
    return _orig_fill(self, value)


_zero_.__wrapped__ = _orig_zero
_fill_.__wrapped__ = _orig_fill
wp.array.zero_ = _zero_
wp.array.fill_ = _fill_


# ---------------------------------------------------------------- sync-on-read hooks
_orig_numpy = wp.array.numpy
_orig_list = wp.array.list


def _numpy(self, *args, **kwargs):
    if _stream.busy:
        synchronize()
    return _orig_numpy(self, *args, **kwargs)


def _list(self, *args, **kwargs):
    if _stream.busy:
        synchronize()
    return _orig_list(self, *args, **kwargs)


_numpy.__doc__ = _orig_numpy.__doc__
_list.__doc__ = _orig_list.__doc__
wp.array.numpy = _numpy
wp.array.list = _list

_orig_array_interface = wp.array.__dict__["__array_interface__"]


def _array_interface(self):
    if _stream.busy:
        synchronize()
    return _orig_array_interface.fget(self)


wp.array.__array_interface__ = property(_array_interface)


# ---------------------------------------------------------------- device="metal" integration
_installed: dict[str, object] = {}


def _is_metal(device) -> bool:
    return isinstance(device, str) and device == "metal"


def install() -> None:
    """Opt in to device="metal" in wp.launch, wp.zeros, wp.empty, wp.full, wp.zeros_like,
    wp.empty_like, wp.full_like, wp.clone and wp.from_numpy.

    Other devices fall through to Warp unchanged; a CPU wp.launch first synchronizes the GPU so
    CPU kernels never race Metal work on the same memory. wp.array(data, device="metal") is not
    patched (wp.array is also the kernel annotation type): use warp_metal.from_numpy().
    """
    if _installed:
        return
    import warp

    def patch(name, fn):
        _installed[name] = getattr(warp, name)
        setattr(warp, name, fn)

    o = dict((n, getattr(warp, n)) for n in
             ("launch", "launch_tiled", "zeros", "empty", "full", "zeros_like", "empty_like", "full_like", "clone",
              "from_numpy"))

    def launch_(kernel, dim, inputs=(), outputs=(), adj_inputs=(), adj_outputs=(), device=None, stream=None,
                adjoint=False, record_tape=True, record_cmd=False, max_blocks=0, block_dim=None):
        if _is_metal(device):
            if record_cmd or stream is not None:
                raise NotImplementedError("warp_metal: record_cmd and streams are not supported on Metal")
            bd = int(block_dim) if block_dim else 256
            launch(kernel, dim, inputs, outputs, block_dim=bd,
                   adj_inputs=adj_inputs, adj_outputs=adj_outputs, adjoint=adjoint)
            tape = wp._src.context.runtime.tape
            if tape is not None and record_tape and not adjoint:
                # Warp's Tape.record_launch resolves the device name, which "metal" isn't: record directly.
                # Tape.backward replays this entry through wp.launch(..., device="metal", adjoint=True).
                tape.launches.append([kernel, dim, max_blocks, list(inputs), list(outputs), "metal", bd, {}])
            return None
        synchronize()
        return o["launch"](kernel, dim, inputs, outputs, adj_inputs, adj_outputs, device=device, stream=stream,
                           adjoint=adjoint, record_tape=record_tape, record_cmd=record_cmd,
                           max_blocks=max_blocks, block_dim=block_dim)

    def launch_tiled_(kernel, dim=None, inputs=(), outputs=(), *args, device=None, block_dim=None, **kwargs):
        if _is_metal(device):
            if args or kwargs.get("adjoint"):
                raise NotImplementedError("warp_metal: adjoint launches are not supported")
            return launch_tiled(kernel, dim, inputs, outputs, block_dim=block_dim or 256)
        synchronize()
        return o["launch_tiled"](kernel, *args, dim=dim, inputs=inputs, outputs=outputs, device=device,
                                 block_dim=block_dim, **kwargs)

    def zeros_(shape=0, dtype=float, device=None, requires_grad=False, *a, **k):
        if _is_metal(device):
            return zeros(shape, dtype, requires_grad=requires_grad)
        return o["zeros"](shape, dtype, device, requires_grad, *a, **k)

    def empty_(shape=0, dtype=float, device=None, requires_grad=False, *a, **k):
        if _is_metal(device):
            return empty(shape, dtype, requires_grad=requires_grad)
        return o["empty"](shape, dtype, device, requires_grad, *a, **k)

    def full_(shape=0, value=0, dtype=None, device=None, requires_grad=False, *a, **k):
        if _is_metal(device):
            dt = dtype if dtype is not None else type(value) if not isinstance(value, int) else wp.int32
            return full(shape, value, dt, requires_grad=requires_grad)
        return o["full"](shape, value, dtype, device, requires_grad, *a, **k)

    def zeros_like_(src, device=None, requires_grad=None, *a, **k):
        if _is_metal(device):
            rg = src.requires_grad if requires_grad is None else requires_grad
            return zeros(src.shape, src.dtype, requires_grad=rg)
        return o["zeros_like"](src, device, requires_grad, *a, **k)

    def empty_like_(src, device=None, requires_grad=None, *a, **k):
        if _is_metal(device):
            rg = src.requires_grad if requires_grad is None else requires_grad
            return empty(src.shape, src.dtype, requires_grad=rg)
        return o["empty_like"](src, device, requires_grad, *a, **k)

    def full_like_(src, value, device=None, requires_grad=None, *a, **k):
        if _is_metal(device):
            rg = src.requires_grad if requires_grad is None else requires_grad
            return full(src.shape, value, src.dtype, requires_grad=rg)
        return o["full_like"](src, value, device, requires_grad, *a, **k)

    def clone_(src, device=None, requires_grad=None, *a, **k):
        if _is_metal(device):
            return clone(src, requires_grad=requires_grad)
        return o["clone"](src, device, requires_grad, *a, **k)

    def from_numpy_(arr, dtype=None, shape=None, device=None, requires_grad=False, *a, **k):
        if _is_metal(device):
            data = np.asarray(arr) if shape is None else np.asarray(arr).reshape(shape)
            return from_numpy(data, dtype, requires_grad=requires_grad)
        return o["from_numpy"](arr, dtype, shape, device, requires_grad, *a, **k)

    for name, fn in (("launch", launch_), ("launch_tiled", launch_tiled_), ("zeros", zeros_), ("empty", empty_), ("full", full_),
                     ("zeros_like", zeros_like_), ("empty_like", empty_like_), ("full_like", full_like_),
                     ("clone", clone_), ("from_numpy", from_numpy_)):
        fn.__wrapped__ = o[name]
        patch(name, fn)

    from . import geometry  # wp.HashGrid / wp.Mesh / wp.Bvh with device="metal"

    geometry._install(patch)


def uninstall() -> None:
    import warp

    for name, fn in _installed.items():
        setattr(warp, name, fn)
    _installed.clear()


def _live_allocations() -> int:
    """Number of live Metal allocations (for leak tests)."""
    return len(_allocs)
