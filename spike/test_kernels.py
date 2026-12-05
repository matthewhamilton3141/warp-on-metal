"""Warp kernels on the M4 GPU (via Metal) vs Warp's CPU backend."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
import warp as wp
wp.config.quiet = True
wp.init()
import warp_on_metal as wm
from kernels import batched_fk, atomic_sum

rng = np.random.default_rng(1)
ok = True

# --- batched forward kinematics: 7-joint arm, many envs
J = 7
axes_np = rng.standard_normal((J, 3)).astype(np.float32); axes_np /= np.linalg.norm(axes_np, axis=1, keepdims=True)
offs_np = (rng.standard_normal((J, 3)) * 0.2).astype(np.float32)
for n in (1, 4096, 262_144):
    q_np = rng.uniform(-np.pi, np.pi, (n, J)).astype(np.float32)
    def run(alloc, launch, sync=lambda: None):
        q, axes, offs = alloc(q_np, wp.float32), alloc(axes_np, wp.vec3), alloc(offs_np, wp.vec3)
        ee = alloc(np.zeros((n, 7), np.float32), wp.transform); Iw = alloc(np.zeros((n, 3, 3), np.float32), wp.mat33)
        launch(batched_fk, n, [q, axes, offs, ee, Iw])  # warm
        t = time.perf_counter()
        for _ in range(20): launch(batched_fk, n, [q, axes, offs, ee, Iw])
        sync(); return ee.numpy(), Iw.numpy(), (time.perf_counter() - t) / 20
    cpu_alloc = lambda a, dt: wp.array(a, dtype=dt, device="cpu")
    mtl_alloc = lambda a, dt: wm.from_numpy(a, dt) if dt in (wp.vec3,) or a.ndim == 1 else _mtl_nd(a, dt)
    def _mtl_nd(a, dt):
        if dt == wp.float32:
            arr = wm.empty(a.shape, dt); arr.numpy()[...] = a; return arr
        shape = a.shape[:-1] if dt in (wp.transform, wp.vec3) else a.shape[:-2]
        arr = wm.empty(shape, dt); arr.numpy()[...] = a; return arr
    ee_c, I_c, t_c = run(cpu_alloc, lambda k, d, i: wp.launch(k, dim=d, inputs=i, device="cpu"))
    ee_m, I_m, t_m = run(mtl_alloc, lambda k, d, i: wm.launch(k, d, i))
    e1, e2 = np.abs(ee_c - ee_m).max(), np.abs(I_c - I_m).max()
    print(f"FK      n={n:>7}  max err ee={e1:.1e} I={e2:.1e}   cpu={t_c*1e3:7.2f} ms  metal={t_m*1e3:7.2f} ms")
    ok &= e1 < 1e-4 and e2 < 1e-4

# --- atomics: everyone adds into out[0]
for n in (1000, 1_000_000):
    x_np = np.ones(n, np.float32)
    x = wm.empty(n, wp.float32); x.numpy()[...] = x_np
    out = wm.empty(1, wp.float32); out.numpy()[...] = 0
    wm.launch(atomic_sum, n, [x, out])
    got = out.numpy()[0]
    print(f"atomic  n={n:>7}  sum={got:.0f}  expected={n}  {'OK' if got == n else 'RACE'}")
    ok &= got == n
print("PASS" if ok else "FAIL")
