# Porting CUDA to Metal — research notes (2026-12-05)

Context: M4 MacBook (16 GB, no NVIDIA GPU, no M5 neural accelerators). CUDA kernels
(theta's batched FK / DLS IK / GAE) run on Lambda. Goal: understand how to get CUDA
code running on the Mac GPU.

## TL;DR

1. **No official route exists.** Apple and NVIDIA ship nothing. Every CUDA→Metal tool
   is a community project at experimental or alpha stage.
2. **The programming models line up closely**, so a hand port of a typical compute
   kernel is mostly a renaming exercise. Block maps to threadgroup, warp (32) to
   simdgroup (32), `__shared__` to `threadgroup`, `__syncthreads` to
   `threadgroup_barrier`. The real work is in the gaps: no fp64, no `cp.async`,
   no grid-wide sync, no dynamic parallelism, a different memory model (unified),
   and different host APIs.
3. **The cheapest way to run a ported kernel from your existing stack is
   `torch.mps.compile_shader`.** You put the MSL source in a Python string and call
   it on MPS tensors, with no Xcode and no build step.
   Verified on this Mac (PyTorch 2.14.1, theta venv): see `examples/block_sum.py`.
4. **Automated translators are worth watching but not depending on.** CuMetal is the
   most serious (compiles `.cu` and PTX to metallib, with a CUDA runtime API on Metal).
   Its own notes say "compile counts are not runtime proof."
5. **LLM-assisted porting works but needs verification across sizes.** Metal-Sci
   (ICML 2026) found frontier models mishandle Metal syntax, and wins on one size
   often don't transfer to held-out sizes.

## 1. Concept mapping

| CUDA | Metal Shading Language (MSL) | Notes |
|---|---|---|
| `__global__ void k(...)` | `kernel void k(...)` | Args carry `[[buffer(i)]]` |
| `T* p` (global) | `device T* p` | Address space is mandatory |
| `const T* __restrict__` | `device const T*` | |
| scalar kernel arg | `constant T& x [[buffer(i)]]` | |
| `__constant__` | `constant` address space | |
| `__shared__ T s[N]` | `threadgroup T s[N]` (in the kernel body) | 32 KB per threadgroup on M-series |
| dynamic `extern __shared__` | `threadgroup T* s [[threadgroup(0)]]` + host `setThreadgroupMemoryLength` | |
| `threadIdx` | `[[thread_position_in_threadgroup]]` | |
| `blockIdx` | `[[threadgroup_position_in_grid]]` | |
| `blockDim` | `[[threads_per_threadgroup]]` | |
| `gridDim` | `[[threadgroups_per_grid]]` | |
| `blockIdx*blockDim+threadIdx` | `[[thread_position_in_grid]]` | Given to you directly |
| `threadIdx.x % 32`, `/ 32` | `[[thread_index_in_simdgroup]]`, `[[simdgroup_index_in_threadgroup]]` | |
| warp size 32 | `[[threads_per_simdgroup]]` = 32 | `thread_execution_width` is the deprecated alias |
| `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | Use `mem_device` if the barrier is meant to order global writes |
| `__syncwarp()` | `simdgroup_barrier(...)` | |
| `__shfl_sync / _down / _xor` | `simd_shuffle / simd_shuffle_down / simd_shuffle_xor` | |
| `__ballot_sync`, `__any_sync`, `__all_sync` | `simd_ballot`, `simd_any`, `simd_all` | |
| hand-rolled warp reduce / scan | `simd_sum`, `simd_max`, `simd_prefix_exclusive_sum` | Built in. Nicer than CUDA. |
| `atomicAdd(float*)` on global | `atomic_fetch_add_explicit(device atomic_float*, v, memory_order_relaxed)` | Verified on M4. Relaxed ordering only. |
| `atomicAdd` on shared float | threadgroup `atomic_float` add | Reportedly Metal 4.1+. Secondhand, check the spec. |
| `atomicCAS`, `atomicMax` (int) | `atomic_compare_exchange_weak_explicit`, `atomic_fetch_max_explicit` | |
| `double` | **not supported** | Verified: `'double' is not supported in Metal`. CuMetal emulates it (slow). |
| `__half`, `__nv_bfloat16` | `half`, `bfloat` | `bfloat` needs a recent MSL version |
| `wmma` / `mma.sync` (tensor cores) | `simdgroup_float8x8` + `simdgroup_multiply_accumulate` (M1–M4). On M5, Metal 4 `mpp::tensor_ops::matmul2d` (neural accelerators) | 8×8 tiles. Not the same shape as CUDA fragments. |
| `cp.async`, TMA, `__pipeline_*` | **none** | Restructure to load-then-barrier |
| cooperative groups grid sync | **none** | Split into separate dispatches |
| dynamic parallelism | **none** | Launch from the host |
| `printf` | shader logging via `os_log` (MSL 3.2 / macOS 15+) | |
| `__launch_bounds__(N)` | `[[max_total_threads_per_threadgroup(N)]]` | |

### Host side

| CUDA | Metal |
|---|---|
| `cudaMalloc` + `cudaMemcpy` | `MTLBuffer` with `storageModeShared`. Unified memory means no copies. |
| `k<<<grid, block, smem, stream>>>` | encoder `dispatchThreadgroups(grid, block)` or `dispatchThreads(total, block)` (non-uniform, so no tail check is needed) |
| stream | `MTLCommandQueue` / command buffer |
| `cudaDeviceSynchronize` | `commandBuffer.waitUntilCompleted()` (`torch.mps.synchronize()` from Python) |
| `nvcc` ahead of time | `xcrun metal` → `.metallib`, or compile from a source string at runtime (no Xcode needed, as glasswave already does) |
| cuBLAS / cuFFT | MPS / MPSGraph, MLX ops |
| Nsight | Xcode GPU frame capture / Metal System Trace |

## 2. Ways to do it, ranked for your situation

### A. Hand port, run via `torch.mps.compile_shader` (recommended to start)
- MSL in a Python string. `lib = torch.mps.compile_shader(src)`, then
  `lib.kernel(t1, t2, scalar, threads=N, group_size=256)` on MPS tensors.
- It fits theta's stack (PyTorch everywhere), and you can test it against the same
  PyTorch reference you use on Lambda.
- MetalSplat (MIT) did exactly this for gsplat: projection, rasterization and SH
  kernels in MSL, compiled through `compile_shader`. It's a good reference for a
  real port.
- Watch-out: the MPS framework itself refuses float64 tensors, so do fp64 reference
  checks on CPU.

### B. MLX `mx.fast.metal_kernel`
- Same idea in MLX. You write the kernel body only, and MLX generates the signature.
  `atomic_outputs=True` gives you `device atomic<T>` outputs.
- Zero-copy, lazy graph. Better than PyTorch MPS if you go all-in on Apple. MLX also
  has `mx.fast.cuda_kernel` going the other way, so one MLX program can carry both
  kernel flavours.

### C. Single source: Slang → CUDA + Metal
- Write once in Slang. It emits readable CUDA C++/PTX and MSL.
- Metal is labelled experimental for compute. Good if you want one source of truth
  for theta kernels, but it's another language to learn on top of CUDA.

### D. Automated CUDA→Metal translators (experimental)
| Project | What | State |
|---|---|---|
| **CuMetal** (Lulzx/cuda-metal) | `cumetalc`: `.cu`/PTX/LLVM IR → `.metallib`, CUDA runtime API on Metal, fp64 emulation | v0.5.0. All 11 of NVIDIA Warp's CUDA sources *compile*. vector_add ~0.74×, saxpy ~0.98× of native Metal. |
| cuda4mac (haj) | Kernel → MSL + runtime, cuBLAS → MPS | research |
| CUDA-M | Workflow on top of CuMetal | M1 examples |
| Telluda | PTX → Metal, Intel Macs | draft paper Dec 2026 |
| CudaGFX | CUDA → SPIR-V/MSL/WGSL/GLSL | "GPU execution not yet validated" |
| CUDAM, sillyCUDA | student / early | stale or toy |

Fine for "does this old CUDA code run on my Mac at all." Bad for learning: the point
of theta is that you understand the kernels (see defensible-projects).

### E. Other languages that already target Apple GPUs
- **Mojo**: Apple GPU support for M2–M5 via AIR. Most GPU puzzles run, and there are
  M5 MMA matmul/attention kernels.
- **Triton**: only third-party alpha backends (triton-msl, triton-metal). Nothing
  upstream.
- **NVIDIA Warp**: CPU-only on macOS, with no Metal backend planned (same wall you hit
  with Steel).

### F. LLM-assisted porting
- K-Search (Berkeley, Jul 2026): CUDA→MLX translation with "concept mapping tables"
  of CUDA primitives and their hard constraints on Metal. Results: about 0.97× of
  native MLX attention, and up to 20× on a Mamba scan versus the community version.
- KForge: feeds CUDA kernels as references when generating Metal.
- Metal-Sci (arXiv 2605.09708): frontier models mishandle Metal-specific syntax.
  An FFT kernel went from 2.95× in-distribution to 0.23× at a held-out size.
  **Lesson: always test ported kernels at several sizes, including non-multiples
  of the threadgroup size.**

## 3. Performance traps when porting

- **Threadgroup memory is 32 KB.** Asking for less can be *faster*, because more
  threadgroups then fit per core. CUDA tiles sized for 48–228 KB of shared memory
  must shrink.
- **Bandwidth-bound kernels don't win much.** The M4 has ~120 GB/s shared by CPU and
  GPU, against roughly 768 GB/s on an A6000. Elementwise or GAE-style kernels may
  only modestly beat the CPU.
- **Dispatch overhead.** Batch many dispatches into one command buffer. Triton-on-MPS
  projects report ~0.15 ms of copy overhead per launch when going through MPS tensors.
- **Matmul.** On M1–M4 use `simdgroup_matrix` 8×8. The Metal 4 `matmul2d` path is
  for M5 neural accelerators and doesn't apply to the M4.
- **Unified memory** removes cudaMemcpy entirely. Don't port copies; share buffers.
- **No fp64.** FK/IK in float32 is normal. Watch DLS IK conditioning (damping helps).

## 4. Verified locally

`examples/block_sum.py` is a CUDA-style block reduction (shared memory, warp
reduction, then `atomicAdd`) ported to MSL and run through `torch.mps.compile_shader`
on the M4:

```
n=        1  metal=0.0340449  torch=0.0340449  relerr=0.0e+00
n=     1000  metal=490.06     torch=490.06     relerr=4.2e-09
n=  1048576  metal=524133     torch=524133     relerr=3.5e-07
n= 16777223  metal=8.3891e+06 torch=8.38911e+06 relerr=1.7e-06
fp64 kernel rejected: 'double' is not supported in Metal
```

This confirms `simd_sum`, threadgroup arrays, device `atomic_float` add, non-uniform
dispatch (n not a multiple of 256), and the hard fp64 refusal.
Run it with `~/Documents/theta/.venv/bin/python examples/block_sum.py`.

## Sources
- MSL spec: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- Metal limits: https://developer.apple.com/metal/limits
- CUDA/Metal comparison table: https://www.github.com/xmartlabs/gpgpu-comparison
- PyTorch MPS / compile_shader: https://docs.pytorch.org/docs/main/mps.html
- MLX custom Metal kernels: https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html
- Slang: https://github.com/shader-slang/shader-slang.github.io/blob/main/features.md
- Metal 4 / MPP guide: https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf , WWDC26 330: https://developer.apple.com/videos/play/wwdc2026/330/
- CuMetal: https://github.com/Lulzx/cuda-metal/releases
- cuda4mac: https://github.com/haj/cuda4mac · CUDA-M: https://github.com/lalomorales22/CUDA-M · Telluda: https://github.com/Sompote/Telluda · CudaGFX: https://github.com/stampil/CudaGFX · CUDAM: https://github.com/MEHDI342/CUDAM
- Warp compatibility: https://nvidia.github.io/warp/latest/user_guide/compatibility.html
- Mojo on Apple GPUs: https://forum.modular.com/t/apple-silicon-gpu-support-in-mojo/2295 , https://www.llvm.org/devmtg/2026-04/slides/quick_talk/quick_talk_panchenko.pdf
- triton-msl: https://pypi.org/project/triton-msl/ · triton-metal: https://pypi.org/project/triton-metal/
- K-Search CUDA→MLX: https://bair.berkeley.edu/blog/2026/07/29/cuda-to-mlx-k-search/
- KForge: https://arxiv.org/abs/2511.13274v1
- Metal-Sci: https://arxiv.org/html/2605.09708
- ThunderMittens (ThunderKittens on MLX): https://hazyresearch.stanford.edu/blog/2024-11-28-tk-mlx
- MetalSplat: https://radiancefields.com/platforms/metalsplat-pytorch · gsplat-mps (AGPL): https://github.com/iffyloop/gsplat-mps
- Threadgroup memory / M1 microarch: https://arxiv.org/html/2603.27569 , https://github.com/philipturner/metal-benchmarks , https://developer.apple.com/forums/thread/780112
- Float atomics forum note: https://developer.apple.com/forums/thread/841598
