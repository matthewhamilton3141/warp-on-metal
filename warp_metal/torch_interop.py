"""PyTorch interop: Warp kernels on the Metal GPU reading and writing torch "mps" tensors, zero-copy.

PyTorch's MPS allocator hands out shared-storage MTLBuffers (unified memory), and a tensor's storage
pointer is the id<MTLBuffer> itself. from_torch() registers that buffer with the runtime's allocation
registry and returns a Warp CPU array over the buffer's contents, exactly like a warp_metal.empty()
array, so wm.launch / wp.launch(device="metal") accept it with no copy.

enable() installs a TorchFunctionMode that orders torch's GPU work and warp_metal's launches lazily, at
each hand-off between the two (back-to-back work on one side is never interrupted). By default Warp
encodes into PyTorch's own command queue, reached through mps_bridge.mm (a small Objective-C++ library
compiled on first use against the installed torch), and a hand-off just commits the other side's pending
command buffer: one queue runs in commit order, so neither the CPU nor the GPU waits. Without the bridge
(enable(shared_queue=False), WARP_METAL_TORCH_SHARED_QUEUE=0, or a failed build) the two libraries keep
separate queues and each hand-off is a CPU wait:
  * a torch op while Metal launches are outstanding first waits for them (warp_metal.synchronize());
  * a Metal launch after torch ops first waits for torch (torch.mps.synchronize()).
Either way, torch calls that queue no GPU work (shapes, strides, pointers, views, empty allocations) are
not hand-offs, and runtime.synchronize_all() waits for both sides before host code reads shared memory.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import warnings
from pathlib import Path

import Metal
import numpy as np
import objc
import torch
import warp as wp
from torch.overrides import TorchFunctionMode

from . import runtime

_SCALARS = {
    torch.float32: wp.float32, torch.int32: wp.int32, torch.int64: wp.int64, torch.uint8: wp.uint8,
    torch.int8: wp.int8, torch.int16: wp.int16, torch.bool: wp.bool, torch.float16: wp.float16,
    torch.uint32: wp.uint32, torch.uint64: wp.uint64,
}

# id<MTLBuffer> address (the MPS storage pointer) -> (MTLBuffer, contents base address)
_buffers: dict[int, tuple[object, int]] = {}


def _contents_base(storage_ptr: int) -> int:
    hit = _buffers.get(storage_ptr)
    if hit is not None:
        return hit[1]
    buf = objc.objc_object(c_void_p=storage_ptr)  # retained: the buffer outlives torch's free list
    if buf.storageMode() != Metal.MTLStorageModeShared:
        raise ValueError("warp_metal.from_torch: the MPS tensor is not in a shared-storage MTLBuffer")
    length = int(buf.length())
    base = np.frombuffer(buf.contents().as_buffer(length), dtype=np.uint8).__array_interface__["data"][0]
    # torch sub-allocates from placement heaps, so a new buffer can alias memory an older, retained one
    # covered. Drop registrations that overlap this range before registering it.
    for old in [b for b in runtime._bases if b < base + length and b + runtime._allocs[b][0] > base]:
        runtime._unregister(old)
        for k in [k for k, (_, ob) in _buffers.items() if ob == old]:
            del _buffers[k]
    runtime._register(base, length, buf)
    _buffers[storage_ptr] = (buf, base)
    return base


def _warp_shape(t: torch.Tensor, dtype):
    """Warp shape and byte strides of `t` viewed as `dtype` elements (vector/matrix types eat trailing dims)."""
    shape, strides = list(t.shape), list(t.stride())
    vshape = getattr(dtype, "_shape_", None)
    if vshape is not None and getattr(dtype, "_wp_scalar_type_", None) is not None:
        n = len(vshape)
        if tuple(shape[-n:]) != tuple(vshape):
            if n == 2 and shape[-1:] == [vshape[0] * vshape[1]]:
                n = 1  # flattened matrix
            else:
                raise ValueError(f"warp_metal.from_torch: shape {tuple(t.shape)} does not end in {vshape}")
        shape, strides = shape[:-n], strides[:-n]
    if not shape:  # a single vector
        shape, strides = [1], [1]
    esize = t.element_size()
    return shape, [s * esize for s in strides]


def from_torch(t: torch.Tensor, dtype=None, requires_grad: bool = False) -> wp.array:
    """A Warp array over a torch tensor's memory (no copy). `t` must be on "mps", or a CPU tensor that
    lives inside a warp_metal allocation. `dtype` may be a vector/matrix type consuming trailing dims,
    as in wp.from_torch. The caller keeps `t` alive while launches using the array are in flight."""
    scalar = _SCALARS.get(t.dtype)
    if scalar is None:
        raise TypeError(f"warp_metal.from_torch: unsupported dtype {t.dtype}")
    if dtype is None:
        dtype = scalar
    shape, strides = _warp_shape(t, dtype)
    if t.numel() == 0:
        return wp.array(ptr=0, dtype=dtype, shape=tuple(shape), device="cpu")
    if t.device.type == "mps":
        storage = t.untyped_storage()
        base = _contents_base(storage.data_ptr())
        ptr = base + (t.data_ptr() - storage.data_ptr())
    elif t.device.type == "cpu":
        ptr = t.data_ptr()
        if runtime._lookup(ptr) is None:
            raise ValueError("warp_metal.from_torch: CPU tensor is not backed by a Metal buffer")
    else:
        raise ValueError(f"warp_metal.from_torch: unsupported device {t.device}")
    arr = wp.array(ptr=ptr, dtype=dtype, shape=tuple(shape), strides=tuple(strides),
                   device="cpu")
    if requires_grad:
        arr.requires_grad = True
    arr._wm_torch = t  # keeps the tensor (and its buffer) alive as long as the array
    return arr


# ---------------------------------------------------------------- ordering between the two queues
_torch_dirty = False  # torch has queued work since Warp last ordered itself after torch
_shared = None  # (bridge library, queue pointer) while Warp encodes into PyTorch's command queue


def _load_bridge():
    """The compiled mps_bridge.mm (ctypes), built on first use for the installed torch; None if it can't be."""
    src = Path(__file__).with_name("mps_bridge.mm")
    tdir = Path(torch.__file__).parent
    key = hashlib.sha1(src.read_bytes() + torch.__version__.encode() + str(tdir).encode()).hexdigest()[:12]
    cache = Path(os.environ.get("WARP_METAL_CACHE", Path.home() / "Library/Caches/warp_metal"))
    lib_path = cache / f"libwm_mps_bridge-{key}.dylib"
    try:
        if not lib_path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            tmp = lib_path.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run(
                ["xcrun", "clang++", "-std=c++20", "-ObjC++", "-fobjc-arc", "-O2", "-shared", "-fPIC",
                 f"-I{tdir / 'include'}", f"-I{tdir / 'include/torch/csrc/api/include'}", str(src),
                 f"-L{tdir / 'lib'}", "-ltorch_cpu", "-lc10", f"-Wl,-rpath,{tdir / 'lib'}",
                 "-framework", "Metal", "-framework", "Foundation", "-o", str(tmp)],
                check=True, capture_output=True, text=True)
            tmp.replace(lib_path)
        lib = ctypes.CDLL(str(lib_path))
    except (OSError, subprocess.CalledProcessError) as e:
        detail = getattr(e, "stderr", "") or str(e)
        warnings.warn("warp_metal.torch_interop: could not build the PyTorch queue bridge, so torch and Warp "
                      f"will be ordered by CPU waits (slower):\n{detail[-2000:]}", stacklevel=3)
        return None
    lib.wm_torch_queue.restype = ctypes.c_void_p
    lib.wm_torch_commit.restype = None
    return lib


def _on_shared_queue() -> bool:
    """Warp encodes into the queue torch is using right now (False if torch moved to another stream)."""
    return _shared is not None and _shared[0].wm_torch_queue() == _shared[1]


def _before_metal_encode():
    """Before Warp encodes: torch's queued work must come first."""
    global _torch_dirty
    if _torch_dirty:
        _torch_dirty = False
        if _on_shared_queue():
            _shared[0].wm_torch_commit()  # one queue runs in commit order: committing is enough
        else:
            torch.mps.synchronize()


def _wait_for_torch():
    """synchronize_all(): host code is about to read memory torch may still be writing."""
    global _torch_dirty
    if not _torch_dirty:
        return  # any torch work came before Warp's last command buffer, which synchronize() waits for
    _torch_dirty = False
    if _on_shared_queue():
        _shared[0].wm_torch_commit()
        fence = runtime._stream.queue.commandBuffer()  # runs after torch's work: wait on it
        fence.commit()
        fence.waitUntilCompleted()
    else:
        torch.mps.synchronize()


# Calls that queue no GPU work and read no element, so they need no ordering: a tensor's description
# (shape, strides, pointers), views of it, and uninitialised allocations. from_torch() alone makes six
# such calls per array; treating them as torch work cost a CPU wait on each queue every time.
_NO_GPU = frozenset(getattr(torch.Tensor, n) for n in (
    "data_ptr", "stride", "numel", "untyped_storage", "element_size", "is_contiguous", "__len__", "size",
    "dim", "ndimension", "nelement", "storage_offset", "get_device", "is_floating_point", "is_complex",
    "__hash__", "detach", "view", "view_as", "as_strided", "unbind", "unsqueeze", "squeeze", "select",
    "narrow", "expand", "expand_as", "permute", "transpose", "t", "split", "chunk", "unflatten", "movedim",
    "new_empty", "new_empty_strided",
)) | frozenset(getattr(torch, n) for n in (
    "unbind", "unsqueeze", "squeeze", "select", "narrow", "permute", "transpose", "t", "split", "chunk",
    "unflatten", "movedim", "empty", "empty_like", "empty_strided",
)) | {torch._C._set_grad_enabled}
# reshape / flatten of a contiguous tensor is always a view; of any other tensor it may copy
_VIEW_IF_CONTIGUOUS = frozenset((torch.Tensor.reshape, torch.reshape, torch.Tensor.flatten, torch.flatten))
# zeros while Warp work is outstanding: allocate empty and zero it on Warp's queue (see _zeros_on_warp)
_ZEROS = {torch.zeros: torch.empty, torch.zeros_like: torch.empty_like, torch.Tensor.new_zeros: torch.Tensor.new_empty}


def _basic_index(i) -> bool:
    """t[i] makes a view (no GPU work) for ints, slices, None and Ellipsis, alone or in a tuple."""
    if type(i) is tuple:
        return all(_basic_index(j) for j in i)
    if type(i) is slice:
        return all(type(b) in (int, type(None)) for b in (i.start, i.stop, i.step))
    return type(i) is int or i is None or i is Ellipsis


def _no_gpu(func, args) -> bool:
    if func in _NO_GPU or getattr(func, "__name__", None) == "__get__":  # properties: .shape, .dtype, .device, ...
        return True
    if func is torch.Tensor.__getitem__:
        return len(args) == 2 and _basic_index(args[1])
    if func in _VIEW_IF_CONTIGUOUS:
        return isinstance(args[0], torch.Tensor) and args[0].is_contiguous()
    return False


def _zeros_on_warp(func, args, kwargs):
    """torch.zeros & co. while Warp launches are in flight: an empty tensor zeroed on Warp's queue, so
    neither queue waits. Safe because torch's queue is idle whenever Warp is busy (any torch work would
    have waited for Warp first), and later torch reads of the tensor wait for Warp as usual.
    None if the tensor can't be filled that way (not on mps, or a size that isn't whole 4-byte words)."""
    t = _ZEROS[func](*args, **kwargs)
    if t.device.type != "mps" or not t.is_contiguous() or t.numel() * t.element_size() % 4:
        return None
    if t.numel() and not runtime._gpu_fill(from_torch(t.reshape(-1).view(torch.uint8)), b"\0\0\0\0"):
        return None
    return t


class _OrderMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        global _torch_dirty
        kwargs = kwargs or {}
        if _no_gpu(func, args):
            return func(*args, **kwargs)
        s = runtime._stream
        if s.busy:
            if _on_shared_queue():
                s.flush()  # commit Warp's pending work ahead of torch's on the shared queue; no wait
            else:
                if func in _ZEROS:
                    t = _zeros_on_warp(func, args, kwargs)
                    if t is not None:
                        return t
                runtime.synchronize()
        _torch_dirty = True
        return func(*args, **kwargs)


_mode: _OrderMode | None = None


def enable(shared_queue: bool = True) -> None:
    """Order torch MPS work and warp_metal launches against each other (see the module docstring).

    shared_queue: encode Warp's launches into PyTorch's own command queue (through mps_bridge.mm, compiled
    on first use), so a hand-off between the two commits instead of waiting. False, or a failed build,
    keeps separate queues ordered by CPU waits. WARP_METAL_TORCH_SHARED_QUEUE=0 also turns it off."""
    global _mode, _shared
    if _mode is not None:
        return
    if shared_queue and os.environ.get("WARP_METAL_TORCH_SHARED_QUEUE", "1") != "0":
        lib = _load_bridge()
        if lib is not None:
            torch.mps.synchronize()  # initialises torch's stream; nothing of torch's left in flight
            ptr = lib.wm_torch_queue()
            q = objc.objc_object(c_void_p=ptr)
            if q.device().registryID() == runtime.dev.registryID():
                runtime.use_queue(q)
                _shared = (lib, ptr)
    runtime._pre_encode_hooks.append(_before_metal_encode)
    runtime._sync_all_hooks.append(_wait_for_torch)
    _mode = _OrderMode()
    _mode.__enter__()


def disable() -> None:
    global _mode, _shared
    if _mode is None:
        return
    _mode.__exit__(None, None, None)
    _mode = None
    runtime._pre_encode_hooks.remove(_before_metal_encode)
    runtime._sync_all_hooks.remove(_wait_for_torch)
    if _shared is not None:
        torch.mps.synchronize()
        runtime.use_queue(None)  # waits for Warp's work, then back to warp_metal's own queue
        _shared = None
