"""Spike: run a Warp kernel on the Apple GPU.

Path: @wp.kernel -> Warp's own CUDA codegen -> rewrite to MSL -> Metal runtime compile
-> launch with args packed by Warp's own pack_arg. Arrays live in shared MTLBuffers that
Warp also sees as ordinary CPU arrays, so CPU and GPU touch the same memory, no copies.
"""

from __future__ import annotations

import ctypes
import pathlib
import re

import Metal
import numpy as np
import warp as wp
from warp._src.context import ModuleBuilder, pack_arg
from warp._src.types import launch_bounds_t

import os, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
if os.environ.get("WM_HAND_HEADER"):
    HEADER = (pathlib.Path(__file__).parent / "warp_metal.h").read_text()
else:
    import convert_headers
    HEADER = convert_headers.build_header()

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


def from_numpy(a: np.ndarray, dtype) -> wp.array:
    shape = a.shape if getattr(dtype, "_length_", 1) == 1 else a.shape[:-1]
    arr = empty(shape, dtype)
    arr.numpy()[...] = a
    return arr


def _gpu_address(cpu_ptr: int):
    for base, length, buf in _buffers:
        if base <= cpu_ptr < base + length:
            return buf.gpuAddress() + (cpu_ptr - base), buf
    raise ValueError("array is not backed by a Metal buffer; allocate it with warp_on_metal.empty()")


# ---------------------------------------------------------------- codegen
def cuda_source(kernel) -> str:
    mod = kernel.module
    opts = dict(mod.options)
    opts["enable_backward"] = False
    return ModuleBuilder(mod, opts, target="cuda").codegen("cuda")


KERNEL_RE = re.compile(r'extern "C" __global__ void (\w+_cuda_kernel_forward)\(\s*(.*?)\)\s*\{', re.S)
IDX_RE = re.compile(r"const size_t _idx = .*?;")
LOCAL_PTR_RE = re.compile(r"^(\s+)(wp::[^;=]*?)\* (var_\w+);", re.M)


GEN_REF_RE = re.compile(r"^(\s+[\w:<>, ]+?) & (\w+[,)])", re.M)     # generated `T & adj_x,` params
LOOP_START_RE = re.compile(r"^(\s*)start_(\w+):;", re.M)
ASSIGN_THREAD_PTR_RE = re.compile(r"^\s+(var_\w+) = &\(?var_", re.M)


def _rewrite_loops(src: str) -> str:
    """Warp emits loops as labels + goto; Metal forbids both. break/continue always target the innermost loop."""
    names = LOOP_START_RE.findall(src)
    for _, n in names:
        src = re.sub(rf"start_{n}:;", "while (true) {", src)
        src = re.sub(rf"goto start_{n};", "continue;", src)
        src = re.sub(rf"goto end_{n};", "break;", src)
        src = re.sub(rf"end_{n}:;", "}", src)
    return src


def to_msl(src: str) -> tuple[str, dict[str, list[str]]]:
    """Rewrite Warp's generated CUDA module into MSL. Returns (source, {kernel name: param names})."""
    src = src.replace('#include "builtin.h"', HEADER).replace('#include "deterministic.h"', "")
    kernels = {}

    def kernel_head(m):
        name, params = m.group(1), [p.strip() for p in m.group(2).split(",\n")]
        names = [p.split()[-1] for p in params]
        kernels[name] = names
        struct = f"struct {name}_params {{\n" + "".join(f"    {p};\n" for p in params) + "};\n"
        unpack = "".join(f"    {p} = _p.{n};\n" for p, n in zip(params, names))
        return (f"{struct}\nkernel void {name}(constant {name}_params& _p [[buffer(0)]],\n"
                f"    uint _tid [[thread_position_in_grid]])\n{{\n{unpack}")

    src = KERNEL_RE.sub(kernel_head, src)
    if not kernels:
        raise ValueError("no forward kernel found in generated source")
    src = IDX_RE.sub("const size_t _idx = _tid;", src)

    # local pointer declarations: element addresses live in device memory, `&local.field` in thread memory
    # (per function: var names repeat across functions)
    def qualify_fn(body: str) -> str:
        thread_ptrs = set(ASSIGN_THREAD_PTR_RE.findall(body))
        body = LOCAL_PTR_RE.sub(lambda m: f"{m.group(1)}{'thread' if m.group(3) in thread_ptrs else 'device'} {m.group(2)}* {m.group(3)};", body)
        for v in thread_ptrs:  # wp::load(T device*) has no thread overload; dereference directly
            body = re.sub(rf"wp::load\({v}\)", f"(*{v})", body)
        return body
    hdr_end = src.index(HEADER) + len(HEADER) if HEADER in src else 0
    src = src[:hdr_end] + "".join(qualify_fn(part) for part in re.split(r"(?m)(?<=^\}\n)", src[hdr_end:]))
    src = GEN_REF_RE.sub(r"\1 thread& \2", src)
    return _rewrite_loops(src), kernels


# ---------------------------------------------------------------- launch
_cache: dict[int, tuple] = {}


def launch(kernel, dim, inputs, block=256):
    key = id(kernel)
    if key not in _cache:
        msl, kernels = to_msl(cuda_source(kernel))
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
