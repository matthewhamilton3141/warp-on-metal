"""Same Warp kernel on Warp's CPU backend and on the M4 GPU via Metal; results must match."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
import warp as wp
wp.config.quiet = True
wp.init()
import warp_on_metal as wm

@wp.kernel
def integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), g: wp.vec3, dt: float):
    i = wp.tid()
    v[i] = v[i] + g * dt
    x[i] = x[i] + v[i] * dt
    if x[i][1] < 0.0:
        x[i] = wp.vec3(x[i][0], 0.0, x[i][2])
        v[i] = wp.vec3(v[i][0], -0.5 * v[i][1], v[i][2])

rng = np.random.default_rng(0)
for n in (1, 1000, 1_000_003):
    x0 = rng.random((n, 3), dtype=np.float32); v0 = rng.standard_normal((n, 3)).astype(np.float32)
    g, dt, steps = wp.vec3(0.0, -9.8, 0.0), 1.0 / 60.0, 120

    xc = wp.array(x0, dtype=wp.vec3, device="cpu"); vc = wp.array(v0, dtype=wp.vec3, device="cpu")
    t = time.perf_counter()
    for _ in range(steps): wp.launch(integrate, dim=n, inputs=[xc, vc, g, dt], device="cpu")
    t_cpu = time.perf_counter() - t

    xm = wm.from_numpy(x0, wp.vec3); vm = wm.from_numpy(v0, wp.vec3)
    wm.launch(integrate, n, [xm, vm, g, dt])  # compile + warm
    xm.numpy()[...] = x0; vm.numpy()[...] = v0
    t = time.perf_counter()
    for _ in range(steps): wm.launch(integrate, n, [xm, vm, g, dt])
    t_gpu = time.perf_counter() - t

    err = np.abs(xm.numpy() - xc.numpy()).max()
    print(f"n={n:>9}  max|gpu-cpu|={err:.2e}  cpu={t_cpu*1e3:8.1f} ms  metal={t_gpu*1e3:8.1f} ms  ({steps} steps)")
    assert err < 1e-4, err
print("PASS")
