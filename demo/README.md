# Demos

## Orange Justice: 1,024 G1s trained by reinforcement learning on the M4

`demo/orange_justice.py` trains one neural network to dance the Orange Justice on a Unitree G1, then runs it on
1,024 robots. Nothing is scripted at run time: each G1 is a free body in Newton (XPBD, joint drives, contacts),
and the network sets its 29 joint targets 50 times a second from what the robot senses. Physics, observations
and rewards are Warp kernels on the M4 through warp-on-metal; the network trains with PyTorch on the same GPU.

```
.venv/bin/python demo/video_to_motion.py orange_justice.glb --name oj    # 3D animation (or a video) → demo/out/oj_motion.npz
.venv/bin/python demo/orange_justice.py preview                          # filmstrip of the reference, no physics
.venv/bin/python demo/orange_justice.py train                            # 300 iterations → demo/out/oj_policy.pt
.venv/bin/python demo/orange_justice.py train --resume                   # continue, in chunks
.venv/bin/python demo/orange_justice.py play                             # 1,024 robots → demo/out/orange_justice.mp4
```

- **Method:** PPO with DeepMimic-style imitation. Each step is rewarded for matching the reference's joint
  angles, joint speeds, hand/foot/elbow/knee positions, pelvis pose and spot on the floor. The policy's actions
  are corrections added to the reference's joint angles. Episodes start at a random point in the dance and end
  on a fall (pelvis below 0.45 m, tilt past 60°, or 0.6 m off its spot) or after 10 s.
- **Reference:** `demo/video_to_motion.py` retargets a skinned glTF/GLB animation (Unreal, Mixamo, 3ds Max
  Biped or Roblox R15 skeletons) or a video (MediaPipe pose) onto the G1 by matching limb directions. A 3D
  animation tracks much better: video pose estimation makes the wrists mostly noise.
- **Training:** 4,096 robots, 24 steps per iteration. About 5 hours on the M4 from scratch: 3.4 h on a
  video-based motion, then 1.3 h on the 3D animation (pose match 0.41 → 0.70; 0 of 1,024 fell in the final
  video).
- **Measured (M4, 4,096 robots):** one 20 ms control step takes 62 ms on the GPU vs 510 ms on Warp CPU (8.3×).
  Per iteration with the network update: 2.5 s vs 13.2 s, so about a day for the same training on the CPU.
- **Training safety:** runs stop and save if throughput falls below 40% for 5 iterations (a GPU shared with
  other apps once starved macOS's window server into a panic); a robot whose sim goes NaN counts as fallen and
  is reset (otherwise it poisons the shared observation normalizer); checkpoints keep Adam's state, because a
  fresh optimizer's first step on a trained policy has KL ~100 and costs ~400 iterations to recover.

## 1,024 Unitree G1 humanoids dancing and backflipping in Newton, on the M4 GPU

`demo/humanoids.py` loads the Unitree G1 from Newton's asset library and replicates it 1,024 times. Newton's
importer, XPBD solver, joint drives, collision pipeline and forward kinematics run unmodified, with every kernel
on the GPU, against a CPU copy of the same scene.

```
.venv/bin/python demo/humanoids.py       # → demo/out/humanoids.mp4 (23 s, ~7 min to make)
```
Needs `GitPython` and `trimesh` in the venv (Newton downloads the G1 and reads its meshes with them).

- **The performance is scripted.** A Warp kernel moves each robot's pelvis (a kinematic body) along a dance and
  backflip path and sets the joint targets. Newton simulates everything else: the limbs, joint drives and
  foot contacts. A backflip ripples out from the centre of the crowd every 4 s.
- **The video:** an aisle shot that pulls back over the crowd (played at simulation speed), the wall-clock race,
  then the third wave from an orbiting wide shot with the numbers over it.
- **Measured (M4):** 34 ms/frame on the GPU vs 231 ms on Warp CPU, 6.7× in the run that made the video
  (6.6× to 7.3× across runs: the M4's clocks move with heat).
- **Accuracy:** GPU and CPU agree to 0.07 mm until the first take-offs. From then on the contacts amplify
  float rounding (GPU atomics sum in a different order) and individual limbs differ by centimetres, sometimes
  25 cm for a moment, so the end card makes no agreement claim. Robots with identical inputs also differ on the
  GPU for the same reason: the joint-to-SIMD-lane layout repeats every 16 robots (lcm(30, 32) / 30).
- **Model settings that mattered:** 0.01 kg m² of armature on every body (the ankle and wrist links have
  ~1e-5, and XPBD blew up), drive damping 100 (at 20 a micron grew to 20 cm in half a second), and joint targets
  kept 0.15 rad inside every limit (a target at a limit made limit contact a coin flip), and shoulder pitch
  kept above -2.45 rad: its range spans most of a circle, and a fast swing past -pi wraps the joint angle to +pi,
  where the limit throws the arm sideways.
- **The renderer:** each G1 body's visual mesh is one wp.Mesh shared by every robot; a ray walks the grid of
  robots and queries each body's mesh in that body's frame.

## 4,096 robots: Newton's quadruped example on the M4 GPU

`demo/robots.py` builds **Newton's `basic_urdf` example** (XPBD solver, joints, contacts, the full collision
pipeline) with 4,096 robots, once on Warp's CPU backend and once with its arrays in Metal memory and its launches
on the GPU (`demo/newton_metal.py`). Newton's code is unmodified. The demo adds only a control input: a Warp kernel
writes hip and knee targets as a ripple spreading from the centre of the field.

```
.venv/bin/python demo/robots.py          # → demo/out/robots.mp4 (19.5 s, ~2.5 min to make)
```

- **The video:** a camera reveal played at simulation speed, then a wall-clock race where each panel shows the latest
  frame its backend had finished, then the numbers.
- **The renderer is Warp too:** an analytic ray tracer in the same file (capped cylinders, a walk over the grid of robots,
  shadow rays) runs on the M4 through warp_metal. A 1920×1080 frame, 2×2 supersampled, takes about 50 ms.
- **Measured (M4):** 47 ms/frame on the GPU vs 251 ms on Warp CPU, 5.4×. Positions agree within 0.7 mm over the
  frames both runs reach; contact counts are equal frame by frame (tests/test_newton.py).
- **What it took:** in-kernel arrays (Newton's polygon clipper re-wraps a local buffer's `.ptr` as another array:
  each thread gets a slice of a device scratch buffer), views kept as views when a scene moves to Metal
  (`rigid_contact_count` is `contact_counters[0:1]`), Newton's per-substep scratch arrays allocated in Metal memory,
  and stream-ordered GPU copies.
- **Where the GPU time goes:** about 23 ms of kernels per frame. The primitive narrow phase (0.9 ms per substep) and
  the joint solve lead; the rest of the 47 ms is per-launch overhead across ~180 launches.

## Warp's own fluid sim on a MacBook GPU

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
