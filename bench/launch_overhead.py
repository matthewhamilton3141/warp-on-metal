"""Per-launch overhead on the Metal backend: synchronous (wait after every launch) vs async (one sync at the end).

Run: .venv/bin/python bench/launch_overhead.py
"""
import time

import _common  # noqa: F401
import warp as wp

import warp_metal as wm


@wp.kernel
def add_one(x: wp.array(dtype=float)):
    i = wp.tid()
    x[i] = x[i] + 1.0


@wp.kernel
def advect_like(u0: wp.array2d(dtype=wp.vec2), u1: wp.array2d(dtype=wp.vec2), rho0: wp.array2d(dtype=float),
                rho1: wp.array2d(dtype=float), dt: float, decay: float):
    """Six arguments, 2D launch: the shape of Warp's stable-fluid kernels."""
    i, j = wp.tid()
    u1[i, j] = u0[i, j] * decay
    rho1[i, j] = rho0[i, j] + dt


def bench_encode(n_launch=5000, shape=(256, 128)):
    """Host-side cost only: time to enqueue launches (GPU runs behind)."""
    args = [wm.zeros(shape, wp.vec2), wm.zeros(shape, wp.vec2), wm.zeros(shape, wp.float32),
            wm.zeros(shape, wp.float32), 0.016, 0.5]
    wm.launch(advect_like, shape, args); wm.synchronize()
    t = time.perf_counter()
    for _ in range(n_launch):
        wm.launch(advect_like, shape, args)
    enc = time.perf_counter() - t
    wm.synchronize()
    return enc / n_launch * 1e6, (time.perf_counter() - t) / n_launch * 1e6


def bench(n_elems, n_launch, sync_each):
    x = wm.zeros(n_elems, wp.float32)
    wm.launch(add_one, n_elems, [x]); wm.synchronize()  # compile + warm
    t = time.perf_counter()
    for _ in range(n_launch):
        wm.launch(add_one, n_elems, [x])
        if sync_each:
            wm.synchronize()
    wm.synchronize()
    dt = time.perf_counter() - t
    assert float(x.numpy()[0]) == n_launch + 1
    return dt / n_launch * 1e6


if __name__ == "__main__":
    print("| dispatches | elems | sync each (µs/launch) | async (µs/launch) | speedup |")
    print("|---:|---:|---:|---:|---:|")
    for n_elems in (1024, 1 << 20):
        for n_launch in (1, 10, 100, 1000, 10000):
            s = bench(n_elems, n_launch, True)
            a = bench(n_elems, n_launch, False)
            print(f"| {n_launch} | {n_elems} | {s:.1f} | {a:.1f} | {s / a:.1f}× |")
    enc, total = bench_encode()
    print()
    print("Six-argument 2D kernel (stable-fluid shape, 256×128), 5000 async launches:")
    print(f"host encode {enc:.1f} µs/launch, end-to-end {total:.1f} µs/launch")
    print("(before the cached launch plan: ~14 µs/launch encode)")
