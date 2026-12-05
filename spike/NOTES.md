# Spike: NVIDIA Warp on the Apple GPU (2026-12-05)

Goal: `@wp.kernel` code running on the M4 GPU via Metal. Warp is CPU-only on macOS.

## How it works
1. **Codegen is Warp's own.** `ModuleBuilder(module, opts, target="cuda").codegen("cuda")` runs on a
   Mac with no CUDA and emits the CUDA C++ Warp would hand to NVRTC.
2. **Warp's native headers are converted to MSL mechanically** (`convert_headers.py`):
   - Every `T&` and `T*` gets an explicit address space. Metal rejects unqualified ones.
     References are `thread`, pointers `device`, and in array.h a non-const `T&` is a `device` element.
   - libm calls map to `metal::`. `erf`, `erfinv` and `cbrt` get small implementations because Metal has none.
   - Declarations using fp64, half precision, inline PTX assembly, variadic views or `fixedarray_t`
     (inheritance) are dropped: 320 top-level declarations.
   - Metal atomics are injected in `metal_atomics.h`. Without them Warp's non-CUDA path is a racy `+=`.
   - Result: builtin + vec + mat + quat + spatial + array + range = ~14k lines, compiling clean.
3. **Generated kernels are rewritten** (`warp_on_metal.to_msl`):
   - Kernel params become one struct in `constant` memory.
   - The thread index becomes `thread_position_in_grid`.
   - Local pointers are `device` or `thread`, depending on whether they are element addresses or `&local`.
   - **goto loops become `while(true)`/`break`/`continue`**. Metal forbids goto and labels.
4. **Memory is zero-copy.** Arrays are Warp CPU arrays whose storage is a shared MTLBuffer.
   Descriptors are packed with Warp's own `pack_arg`, and data pointers are patched to `buffer.gpuAddress()`.

## Verified on the M4 (vs Warp's CPU backend)
| kernel | n | max err | Warp CPU | Metal |
|---|---|---|---|---|
| particle integrate (vec3, branch) | 1,000,003 × 120 steps | 3.1e-5 | 247 ms | 109 ms |
| batched FK, 7 joints (quat, transform, @wp.func, dynamic loop, mat33) | 262,144 | 1.5e-6 | 19.7 ms | 0.9 ms |
| atomic_add into one float | 1,000,000 | exact | — | — |

Run: `.venv/bin/python spike/test_integrate.py`, `.venv/bin/python spike/test_kernels.py`.
Debug one kernel's MSL: `.venv/bin/python spike/debug_compile.py <kernel name in spike/kernels.py>`.

## Not done yet
- `wp.launch(..., device="metal")`: currently a separate `wm.launch`.
- Async launches. Every launch waits; one command buffer per frame would cut the ~0.3 ms floor.
- Backward pass / `wp.Tape`. Adjoints are disabled.
- Tiles, meshes, BVH, hash grid, volumes, textures, fp16/fp64, `wp.fixedarray`, printf.
- A real Warp example or a Newton scene end to end. That's the X demo.
