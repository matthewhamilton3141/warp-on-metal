# warp-metal

Run NVIDIA Warp kernels on the Apple GPU via Metal. Warp is CPU-only on macOS.

```python
import warp as wp, warp_metal as wm
x = wm.from_numpy(points, wp.vec3)          # Warp array backed by a shared MTLBuffer (zero-copy)
wm.launch(my_kernel, dim=n, inputs=[x, dt]) # same kernel you'd wp.launch on CUDA
wm.synchronize()

wm.install()                                # opt-in: wp.launch(..., device="metal"), wp.zeros(..., device="metal")
```

## Status (2026-12-05, M4, all checked against Warp's CPU backend)
- **Language coverage:**
  - Supported: scalar/vec/mat/quat/transform/spatial math, control flow, `@wp.func`, structs (including array fields), 1–4D launches and arrays, views, rand/noise, atomics, `svd3`/`eig3`.
  - Not yet: hash grid, tiles, mesh/BVH, volumes, fp64 data (fp64 locals run as fp32 with a warning), backward/adjoints.
- **Real code:** Warp's stable-fluid example and Newton's `semi_implicit` particle/cloth kernels run unmodified. 26 Warp/Newton modules (190 kernels) compile, including Featherstone.
- **Speed:**
  - Batched 7-joint FK: 20× Warp CPU at 16k envs, 54× at 1M.
  - Stable fluid (210 launches/frame): 4.4×.
  - Host cost per launch: ~3.4 µs.

## Layout
| file | role |
|---|---|
| `warp_metal/headers.py` | Warp's native C++ headers → MSL (`build_header()`); `python -m warp_metal.headers` checks it |
| `warp_metal/metal_atomics.h` | Metal implementations of Warp's scalar atomics |
| `warp_metal/codegen.py` | Warp's generated CUDA → MSL (`cuda_source`, `to_msl`) |
| `warp_metal/runtime.py` | device, zero-copy memory, compile cache, `launch` |
| `tests/` | pytest, every kernel checked against Warp's CPU backend |
| `bench/` | launch overhead and batched-FK benchmarks |
| `demo/` | X demo: Warp's stable-fluid example, CPU vs M4 GPU side by side → `demo/out/fluid.mp4` |
| `spike/` | the first proof of concept, kept for reference (`spike/NOTES.md`) |
| `RESEARCH.md` | CUDA→Metal research notes |

Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python warp-lang numpy pyobjc-framework-Metal pytest`
Test: `.venv/bin/python -m pytest -q tests`
