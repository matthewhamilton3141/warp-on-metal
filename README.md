# warp-metal

Run NVIDIA Warp kernels on the Apple GPU via Metal. Warp is CPU-only on macOS.

```python
import warp as wp, warp_metal as wm
x = wm.from_numpy(points, wp.vec3)          # Warp array backed by a shared MTLBuffer (zero-copy)
wm.launch(my_kernel, dim=n, inputs=[x, dt]) # same kernel you'd wp.launch on CUDA
wm.synchronize()
```

## Layout
| file | role |
|---|---|
| `warp_metal/headers.py` | Warp's native C++ headers → MSL (`build_header()`); `python -m warp_metal.headers` checks it |
| `warp_metal/metal_atomics.h` | Metal implementations of Warp's scalar atomics |
| `warp_metal/codegen.py` | Warp's generated CUDA → MSL (`cuda_source`, `to_msl`) |
| `warp_metal/runtime.py` | device, zero-copy memory, compile cache, `launch` |
| `tests/` | pytest, every kernel checked against Warp's CPU backend |
| `spike/` | the first proof of concept, kept for reference (`spike/NOTES.md`) |
| `RESEARCH.md` | CUDA→Metal research notes |

Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python warp-lang numpy pyobjc-framework-Metal pytest`
Test: `.venv/bin/python -m pytest -q tests`
