"""Batched forward kinematics (7-joint arm, tests/kernels.py): Warp CPU vs Warp on Metal.

Times exclude compilation; Metal times include a synchronize per iteration batch.
Run: .venv/bin/python bench/fk.py
"""
import time

import _common  # noqa: F401
import numpy as np
import warp as wp

import warp_metal as wm
from kernels import batched_fk

J, ITERS = 7, 20
rng = np.random.default_rng(0)
axes = rng.standard_normal((J, 3)).astype(np.float32)
axes /= np.linalg.norm(axes, axis=1, keepdims=True)
offs = (rng.standard_normal((J, 3)) * 0.2).astype(np.float32)


def run_cpu(n, q):
    args = [wp.array(q, dtype=float, device="cpu"), wp.array(axes, dtype=wp.vec3, device="cpu"),
            wp.array(offs, dtype=wp.vec3, device="cpu"), wp.zeros(n, dtype=wp.transform, device="cpu"),
            wp.zeros(n, dtype=wp.mat33, device="cpu")]
    wp.launch(batched_fk, dim=n, inputs=args, device="cpu")
    t = time.perf_counter()
    for _ in range(ITERS):
        wp.launch(batched_fk, dim=n, inputs=args, device="cpu")
    return (time.perf_counter() - t) / ITERS, args[3].numpy()


def run_metal(n, q):
    args = [wm.from_numpy(q, wp.float32), wm.from_numpy(axes, wp.vec3), wm.from_numpy(offs, wp.vec3),
            wm.zeros(n, wp.transform), wm.zeros(n, wp.mat33)]
    wm.launch(batched_fk, n, args); wm.synchronize()
    t = time.perf_counter()
    for _ in range(ITERS):
        wm.launch(batched_fk, n, args)
    wm.synchronize()
    return (time.perf_counter() - t) / ITERS, args[3].numpy()


if __name__ == "__main__":
    print("| envs | Warp CPU (ms) | Metal (ms) | speedup | max err |")
    print("|---:|---:|---:|---:|---:|")
    for n in (1, 64, 1024, 16384, 262144, 1048576):
        q = rng.uniform(-np.pi, np.pi, (n, J)).astype(np.float32)
        tc, ec = run_cpu(n, q)
        tm, em = run_metal(n, q)
        print(f"| {n} | {tc * 1e3:.3f} | {tm * 1e3:.3f} | {tc / tm:.1f}× | {np.abs(ec - em).max():.1e} |")
