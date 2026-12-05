# Demo: Warp's own fluid sim on a MacBook GPU

`demo/fluid.py` runs **NVIDIA Warp's stable-fluid example** (`warp.examples.core.example_fluid`) twice.
The left panel uses Warp's CPU backend. The right panel runs on the M4 GPU through `warp_metal`.
The six kernels (`init`, `integrate`, `divergence`, `pressure_solve`, `pressure_apply`, `advect`) are imported
from Warp's example **unmodified**. Only the launch target changes. The output is a headless,
black-and-white side-by-side MP4 with live ms/frame.

```
.venv/bin/python demo/fluid.py --frames 240     # → demo/out/fluid.mp4 (4 s @ 60 fps, ~2 min to render)
```
Needs `ffmpeg` (Homebrew) and `pillow` in the venv.

## The sim
- 256×128 grid of semi-Lagrangian smoke with a rotating emitter.
- Each frame: 2 substeps × (100 Jacobi pressure iterations + 5 other kernels) = **210 kernel launches per frame**.
- The schedule matches `Example.step()`. CUDA graph capture is replaced by plain launches.

## Measured on the M4 (240 frames, mean after warm-up)
| | ms / frame | FPS |
|---|---|---|
| Warp CPU | 19.6 | 51 |
| Warp on Metal (async launches, ~3.4 µs host cost per launch) | **4.5** | **222** |
| Warp on Metal, first async version | 8.5 | 118 |
| Warp on Metal, before async launches (one wait per launch) | 39.0 | 26 |

That's **4.4× Warp CPU** after the runtime cut per-launch overhead and `zero_()` became GPU-ordered.

- **Agreement:** max |Δdensity| is 2.3e-4 over the first 10 frames and 4.8e-4 at frame 240. Density is in [0, 1], and
  the difference is float rounding (FMA contraction on the GPU). It stays small rather than diverging. This
  sim is diffusive, not chaotic.
- **Launch overhead dominates:** each kernel touches only 32k cells. When I encoded the whole frame into one command buffer
  (a measurement script, not shipped), it came to 5.2 ms/frame. That result was bit-identical to the synchronous path,
  so the remaining ~3 ms is host-side encoding and packing per launch in Python. A bigger grid would widen
  the gap, but the grid size is a `wp.constant` inside Warp's example, so changing it means editing the example.

## Other candidates: what blocked them (exact MSL errors at the time)
Since fixed by COVERAGE: rand.h, `where`, the bare `fabs` (Newton semi_implicit kernels now compile and match CPU),
and XPBD's array parameters and local pointers. **Still open: the hash grid** (SPH, DEM, XPBD contacts), plus tiles, mesh, BVH and volumes.

| sim | why it's better for X | blocker | owner |
|---|---|---|---|
| `example_sph` (3D SPH fluid) | particles, very visual | `wp::rand_init` / `wp::randn` missing (rand.h not converted); `wp::hash_grid_query_f`, `hash_grid_query`, `hash_grid_query_next`, `hash_grid_point_id` missing (hashgrid.h header **and** a host-side grid build/upload) | COVERAGE (rand.h, hashgrid.h) + RUNTIME (HashGrid object on Metal) |
| `example_dem` (granular) | thousands of colliding grains | same hash grid gap, plus `no matching function for call to 'where'` at `wp::where(bool, vec3, vec3)`: only the array overload of `where` survived conversion, and the scalar template at builtin.h:1918 was dropped | COVERAGE |
| Newton `semi_implicit/kernels_particle` (cloth springs, triangles, bending, tets) | "Newton on a MacBook" | one error: unqualified `fabs(det)` in a Newton `@wp.func` (`use of undeclared identifier 'fabs'`). Newton 1.8.0 installs on macOS (in .venv now). Driving it also needs Newton's `Model`/`State` setup, which is plain arrays here | COVERAGE (map bare `fabs`/libm names in generated code) |
| Newton `xpbd/kernels` | robots + contacts | a `@wp.func` param emitted as `device wp::array_t<…> var_joint_axis` ("parameter may not be qualified with an address space"); local `wp::vec_t<3,float>* var_0;` and `bool* var_5;` left unqualified (LOCAL_PTR_RE only matches `wp::` types at one indent); hash grid | COVERAGE (codegen) |
| `example_fdtd_3d` | EM waves in 3D | `wp::where` (as above) and tiles (`tile_register_t`, `tile_layout_register_t`, `tile_shape_t`) | COVERAGE (tiles, large) |
| `example_wave`, `example_raymarch` | 3D wave surface; an SDF-rendered image | **compile OK today**. Not driven yet: wave renders a mesh surface, raymarch is an image rather than a sim | — |

Newton's broader feature use (files mentioning each): `wp.struct` 57, `float64` 139, `wp.tile` 41, `mesh_query` 15,
`bvh_query` 11, `hash_grid` 5. A full robot scene needs mesh/BVH and fp64-free paths.
