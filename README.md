# warp-on-metal

Run NVIDIA Warp kernels on Apple Silicon GPUs through Metal. Unofficial; not affiliated with NVIDIA. Warp itself is CPU-only on macOS.

The import name is `warp_metal`. The approach: let Warp generate its CUDA C++ as usual, convert that and Warp's native headers to Metal Shading Language, and launch the result on zero-copy `MTLBuffer`s. Kernels are written exactly as for CUDA, and every feature is tested against Warp's own CPU backend.

```python
import warp as wp, warp_metal as wm
x = wm.from_numpy(points, wp.vec3)          # Warp array backed by a shared MTLBuffer (zero-copy)
wm.launch(my_kernel, dim=n, inputs=[x, dt]) # same kernel you'd wp.launch on CUDA
wm.launch_tiled(tile_kernel, (gm, gn), [A, B, C], block_dim=128)
wm.synchronize()

wm.install()  # opt-in: wp.launch / wp.launch_tiled / wp.zeros / wp.Tape / wp.HashGrid / wp.Mesh with device="metal"
```

## What runs (2026-12-07, M4, all checked against Warp's CPU backend; 159 tests)

| Area | Status |
|---|---|
| **Kernel language** | scalar/vec/mat/quat/transform/spatial math, control flow, `@wp.func`, structs (incl. array fields), 1–4D launches and arrays, views, in-kernel arrays (`wp.zeros`/`wp.empty` inside kernels and functions), rand/noise, atomics, `svd3`/`eig3` |
| **Reverse mode** | backward kernels, `wp.Tape` record / `backward()` / `zero()`. Gradients match CPU to ~1e-6 (FK, particle rollouts, atomics, early returns, structs). Warp's differentiable fluid example optimises with the same losses as CPU |
| **Tiles** | load/store, elementwise and `tile_map`, reductions, scans, transpose/broadcast/view/reshape, atomics, `tile_matmul`, Cholesky, FFT, sort. Warp's CUDA-only `tile_nbody` and `tile_stream_compaction` examples run unmodified |
| **Geometry** | `wp.HashGrid` (GPU build: radix sort, O(points)), `wp.Mesh` and `wp.Bvh` (built and refit by Warp on the CPU, then mirrored to the GPU): point, ray and AABB queries; `keep_resident()` for kernels that reach meshes through an array of ids. Warp's SPH and DEM example kernels run unmodified |
| **Real code** | Newton's cloth example and its rigid-body quadruped example (XPBD joints and contacts, the full collision pipeline with GJK/MPR narrow phase) run unmodified with every kernel on the GPU. Warp's stable-fluid example runs unmodified. NVIDIA's NeDO neural cloth solver runs with its source untouched, PyTorch on MPS sharing GPU buffers with the Warp kernels (see below) |
| **Not supported** | fp64 data (Apple GPUs have none; fp64 locals run as fp32 with a warning), fp16/bf16 tiles, volumes, tile mesh/BVH queries, streams and graph capture |

## Speed (M4, 10-core GPU)

| Workload | Warp CPU | Metal | Speedup |
|---|---:|---:|---:|
| Newton cloth, 64×32 | 1,178 ms/frame | 33 ms/frame | 35× |
| Newton quadrupeds, 4,096 robots (53k bodies, 10 substeps) | 251 ms/frame | 47 ms/frame | 5.4× |
| Unitree G1 humanoids in Newton, 1,024 robots (31k bodies, 8 substeps) | 231 ms/frame | 34 ms/frame | 6.7× |
| Stable fluid, 256×128 (210 launches/frame) | 36 ms/frame | 6.6 ms/frame | 5.5× |
| Batched 7-joint FK, 16k envs | 1.9 ms | 0.067 ms | 28× |
| Batched 7-joint FK, 1M envs | 85 ms | 1.27 ms | 67× |
| Hash grid build, 100k points, 128³ grid | 0.68 ms | 0.23 ms | 3× |
| Hash grid build, 1M points, 128³ grid | 6.2 ms | 1.57 ms | 4× |

`tile_matmul`, 1024³ fp32 GEMM:

| Path | GFLOP/s |
|---|---:|
| Apple MPS (GPU, reference) | 3,215 |
| **warp-on-metal `tile_matmul`, 64×64×256 tiles** | **3,032** |
| warp-on-metal `tile_matmul`, 64×64×16 tiles | 2,932 |
| Accelerate (CPU, numpy) | 1,885 |
| Warp CPU `tile_matmul` | 42 |

Host cost per launch: 3.8 µs encode, 4.3 µs end to end.

## NeDO (neural cloth) on the M4

[NeDO](https://github.com/zhojyu/nedo) (Zhou, Zhou, Cao, Macklin, Chen) is PyTorch + Warp + Triton on CUDA. `demo/nedo_metal.py` runs it on the Mac GPU without editing its source: torch runs on `mps`, and NeDO's Warp kernels run on Metal over the same buffers through `warp_metal.torch_interop` (zero-copy; Warp encodes into PyTorch's own command queue, so a hand-off between the two is a commit, not a CPU wait). The CUDA-only parts are swapped at the boundary: its Triton spatial-hash kernels are re-written as Warp kernels, its fused Triton network falls back to NeDO's own PyTorch network, and CUDA graphs are off.

```sh
uv pip install --python .venv/bin/python torch scipy pyyaml trimesh
git clone https://github.com/zhojyu/nedo demo/out/nedo/nedo   # then unpack NeDO's nedo-examples.zip next to it
.venv/bin/python demo/nedo_metal.py --config examples/configs/franka.yaml --iterations 10 --output demo/out/nedo/runs/franka
.venv/bin/python demo/nedo_render.py demo/out/nedo/runs/franka --env concrete      # Warp ray tracer, on Metal
```

`--device cpu` runs the same code on torch's CPU and Warp's CPU backend. The franka shirt fold (13K triangles, 10,140 steps at 10 solver iterations) takes 24 min on the M4. It is far slower than NeDO's tuned CUDA path, which fuses the network in Triton and replays CUDA graphs. At NeDO's default 5 iterations the cloth shimmers slightly; this happens on CUDA too. `demo/nedo_franka.py` fits [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s Franka Panda (`franka_emika_panda/`, copied to `demo/out/nedo/menagerie/`; needs `mujoco`) to NeDO's arm, and `nedo_render.py --visual` draws it. Unofficial; not affiliated with NVIDIA or the NeDO authors.

## How the hard parts map

- **Address spaces.** Metal needs one on every pointer and reference. Pointers into arrays become `device`, tile arena pointers `threadgroup`, locals `thread`; each declaration is decided by what it is initialised from.
- **No `goto`, no recursion.** Warp's reverse-mode code jumps forward for early returns; these become a pending-jump flag. BVH traversal already uses an explicit stack.
- **Tiles.** Warp's CPU tile path (blocks as cooperating lanes) is converted, over a host-sized threadgroup arena. `tile_matmul` uses `simdgroup_float8x8` multiply-accumulate. When a loop only feeds `tile_load`s into `tile_matmul`, codegen reads the operands straight from device memory and keeps the accumulator in registers, in a generated struct whose fragments are named members: Metal won't keep an array of them in registers (890 vs 3,000 GFLOP/s). Those tiles then take no threadgroup memory, so more threadgroups fit per GPU core.
- **Undefined reads.** Warp declares every SSA local up front and a branch can leave one unassigned. Metal's optimiser treats reading it as UB and produced kernels that never finished, so locals are zero-initialised.

## Layout

| Path | Role |
|---|---|
| `warp_metal/headers.py` | Warp's native C++ headers → MSL (`build_header()`) |
| `warp_metal/codegen.py` | Warp's generated CUDA → MSL (`cuda_source`, `to_msl`) |
| `warp_metal/tiles.py` | tile headers → MSL, threadgroup arena, simdgroup matmul, sort |
| `warp_metal/geometry.py` | Metal-backed `HashGrid`, `Mesh`, `Bvh` |
| `warp_metal/torch_interop.py` | `from_torch` for `mps` tensors; orders torch's and warp_metal's GPU work, on PyTorch's own command queue via `mps_bridge.mm` |
| `warp_metal/runtime.py` | device, zero-copy memory, compile cache, `launch`, `launch_tiled`, Tape, `install()` |
| `warp_metal/metal_atomics.h` | Metal implementations of Warp's scalar atomics |
| `tests/` | pytest; every kernel checked against Warp's CPU backend |
| `bench/` | launch overhead, batched FK, tile matmul |
| `demo/` | Newton humanoids, quadrupeds and cloth, stable fluid: CPU vs GPU side by side → `demo/out/*.mp4`. `newton_metal.py` moves a Newton scene into Metal memory and routes its launches |
| `spike/` | the first proof of concept (`spike/NOTES.md`) |
| `RESEARCH.md` | CUDA → Metal research notes |

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test]"
.venv/bin/python -m pytest -q
```

`warp-lang` is pinned to the release the translator is tested against (1.20.0). Optional: `.[bench]` adds MPS for the reference GEMM number; install Newton for `demo/newton_cloth.py` and its coverage test (skipped without it).

Licensed under Apache-2.0 (see `LICENSE`), like Warp.

### Credits

The Orange Justice reference for `demo/orange_justice.py` is "[Orange justice](https://sketchfab.com/3d-models/orange-justice-31b3596641af4e238c1491c450cc6df5)" by [Coldary](https://sketchfab.com/Coldary), licensed [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/). Only its skeleton's motion is used, retargeted onto the Unitree G1; the model is not included in this repository.

NeDO, its checkpoint and example data, and MuJoCo Menagerie's Franka Panda model (Apache-2.0) are downloaded separately and not included here.
