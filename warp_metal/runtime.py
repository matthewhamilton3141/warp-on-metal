"""Metal runtime: device, zero-copy memory, kernel compile cache, launches.

Path: @wp.kernel -> Warp's own CUDA codegen -> codegen.to_msl -> Metal runtime compile
-> launch with args packed by Warp's own pack_arg. Arrays live in shared MTLBuffers that
Warp also sees as ordinary CPU arrays, so CPU and GPU touch the same memory, no copies.

Contract (public API, re-exported by warp_metal/__init__.py):
    empty(shape, dtype) -> wp.array      Warp CPU array backed by a shared MTLBuffer
    zeros(shape, dtype) -> wp.array
    from_numpy(a, dtype) -> wp.array
    launch(kernel, dim, inputs=(), outputs=(), block_dim=256)
    synchronize()                        wait for all launched work
"""

from __future__ import annotations

import ctypes
import pathlib

import Metal
import numpy as np
import warp as wp
from warp._src.context import pack_arg
from warp._src.types import launch_bounds_t

from . import headers
from .codegen import cuda_source, to_msl

HEADER = headers.build_header()

dev = Metal.MTLCreateSystemDefaultDevice()
queue = dev.newCommandQueue()

# ---------------------------------------------------------------- memory
_buffers: list[tuple[int, int, object]] = []  # (cpu_base, length, MTLBuffer)


def empty(shape, dtype) -> wp.array:
    """A Warp CPU array whose memory is a shared MTLBuffer (unified memory, zero-copy)."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    n = int(np.prod(shape)) * wp._src.types.type_size_in_bytes(dtype)
    buf = dev.newBufferWithLength_options_(max(n, 16), Metal.MTLResourceStorageModeShared)
    base = np.frombuffer(buf.contents().as_buffer(buf.length()), dtype=np.uint8).__array_interface__["data"][0]
    _buffers.append((base, buf.length(), buf))
    return wp.array(ptr=base, dtype=dtype, shape=shape, device="cpu")


def zeros(shape, dtype) -> wp.array:
    arr = empty(shape, dtype)
    arr.numpy().view(np.uint8)[...] = 0
    return arr


def from_numpy(a: np.ndarray, dtype) -> wp.array:
    shape = a.shape if getattr(dtype, "_length_", 1) == 1 else a.shape[:-1]
    arr = empty(shape, dtype)
    arr.numpy()[...] = a
    return arr


def _gpu_address(cpu_ptr: int):
    for base, length, buf in _buffers:
        if base <= cpu_ptr < base + length:
            return buf.gpuAddress() + (cpu_ptr - base), buf
    raise ValueError("array is not backed by a Metal buffer; allocate it with warp_metal.empty()")


# ---------------------------------------------------------------- launch
_cache: dict[int, tuple] = {}


def synchronize():
    """Launches are synchronous for now; kept so callers can be written against the async contract."""


def launch(kernel, dim, inputs=(), outputs=(), block_dim=256):
    inputs = list(inputs) + list(outputs)
    block = block_dim
    key = id(kernel)
    if key not in _cache:
        msl, kernels = to_msl(cuda_source(kernel), HEADER)
        name = next(n for n in kernels if n.startswith(kernel.key + "_"))
        opts = Metal.MTLCompileOptions.new()
        lib, err = dev.newLibraryWithSource_options_error_(msl, opts, None)
        if lib is None:
            raise RuntimeError(f"MSL compile failed:\n{err.localizedDescription()}\n---\n{msl}")
        pso, err = dev.newComputePipelineStateWithFunction_error_(lib.newFunctionWithName_(name), None)
        if pso is None:
            raise RuntimeError(str(err))
        _cache[key] = (pso, msl)
    pso, _ = _cache[key]

    # pack args with Warp's own host-side ctypes, then patch array pointers to GPU addresses
    bounds = launch_bounds_t(dim)
    values, used = [("dim", bounds)], []
    for arg, v in zip(kernel.adj.args, inputs):
        c = pack_arg(kernel, arg.type, arg.label, v, "cpu")
        if isinstance(c, wp._src.types.array_t) and c.data:
            c = type(c).from_buffer_copy(c)  # Warp caches the descriptor; don't patch it in place
            c.data, buf = _gpu_address(c.data)
            used.append(buf)
        values.append((arg.label, c))

    class Params(ctypes.Structure):
        _fields_ = [(n, type(c)) for n, c in values]

    p = Params(*[c for _, c in values])
    raw = bytes(p)

    cb = queue.commandBuffer()
    enc = cb.computeCommandEncoder()
    enc.setComputePipelineState_(pso)
    enc.setBytes_length_atIndex_(raw, len(raw), 0)
    for buf in used:
        enc.useResource_usage_(buf, Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite)
    n = bounds.size
    enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1), Metal.MTLSizeMake(min(block, n), 1, 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if cb.error():
        raise RuntimeError(str(cb.error()))
