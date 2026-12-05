"""Minimal Metal runtime helpers over PyObjC: compile MSL from a string, run a kernel."""
import Metal, numpy as np, ctypes

dev = Metal.MTLCreateSystemDefaultDevice()
queue = dev.newCommandQueue()

def compile(src, lang=None):
    opts = Metal.MTLCompileOptions.new()
    if lang: opts.setLanguageVersion_(lang)
    lib, err = dev.newLibraryWithSource_options_error_(src, opts, None)
    if lib is None:
        raise RuntimeError(str(err.localizedDescription()) if err else "compile failed")
    return lib

def buffer_from(arr):
    arr = np.ascontiguousarray(arr)
    return dev.newBufferWithBytes_length_options_(arr.tobytes(), arr.nbytes, Metal.MTLResourceStorageModeShared)

def read(buf, dtype, count):
    mv = buf.contents().as_buffer(buf.length())
    return np.frombuffer(mv, dtype=dtype, count=count).copy()
