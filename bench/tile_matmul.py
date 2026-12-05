"""GEMM via wp.tile_matmul on Metal (simdgroup_matrix, or Warp's portable GEMM when K-tile % 8 != 0) vs numpy (Accelerate) and Warp CPU.

Run: .venv/bin/python bench/tile_matmul.py
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import warp as wp
wp.config.quiet = True
wp.init()
import warp_metal as wm


def make_gemm(TM, TN, TK):
    @wp.kernel(module="unique")
    def gemm(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float)):
        i, j = wp.tid()
        acc = wp.tile_zeros(shape=(TM, TN), dtype=float)
        for k in range(A.shape[1] // TK):
            a = wp.tile_load(A, shape=(TM, TK), offset=(i * TM, k * TK))
            b = wp.tile_load(B, shape=(TK, TN), offset=(k * TK, j * TN))
            wp.tile_matmul(a, b, acc)
        wp.tile_store(C, acc, offset=(i * TM, j * TN))
    return gemm


def bench(fn, sync, reps, trials=7):
    """Best of `trials` (the GPU may be shared with other work): mean time per call."""
    fn(); sync()
    best = float("inf")
    for _ in range(trials):
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        best = min(best, (time.perf_counter() - t) / reps)
    return best


rows = []
N = 1024
rng = np.random.default_rng(0)
A = rng.standard_normal((N, N)).astype(np.float32)
B = rng.standard_normal((N, N)).astype(np.float32)
ref = A @ B
flops = 2 * N ** 3
t_np = bench(lambda: A @ B, lambda: None, 20)
rows.append(("numpy (Accelerate, CPU)", "-", f"{np.abs(ref - A.astype(np.float64) @ B).max() / np.abs(ref).max():.1e}", t_np))
mA, mB, mC = wm.from_numpy(A, wp.float32), wm.from_numpy(B, wp.float32), wm.zeros((N, N), wp.float32)
ref64 = A.astype(np.float64) @ B.astype(np.float64)
# K-tile 4 is not a multiple of 8, so those take Warp's portable cooperative GEMM; the rest use simdgroup_matrix
for TM, TN, TK, bd in [(32, 32, 4, 128), (64, 64, 4, 256), (16, 16, 16, 64), (32, 32, 16, 128), (64, 64, 8, 256),
                       (64, 64, 16, 256), (64, 32, 32, 128)]:
    k = make_gemm(TM, TN, TK)
    mC = wm.zeros((N, N), wp.float32)
    t = bench(lambda: wm.launch_tiled(k, (N // TM, N // TN), [mA, mB, mC], block_dim=bd), wm.synchronize, 30, trials=5)
    err = np.abs(mC.numpy() - ref64).max() / np.abs(ref64).max()
    path = "portable" if TK % 8 else "simdgroup"
    rows.append((f"Metal tile_matmul {TM}x{TN}x{TK} ({path})", bd, f"{err:.1e}", t))
wp.config.enable_cpu_blocks = False
k = make_gemm(32, 32, 16)
cA, cB, cC = (wp.array(x, dtype=float, device="cpu") for x in (A, B, np.zeros_like(A)))
t = bench(lambda: wp.launch_tiled(k, dim=(N // 32, N // 32), inputs=[cA, cB, cC], block_dim=64, device="cpu"),
          lambda: None, 2, trials=2)
rows.append(("Warp CPU tile_matmul 32x32x16", 1, "-", t))

print(f"\nGEMM {N}x{N}x{N} fp32 on {wm.runtime.dev.name()}\n")
print("| path | block_dim | rel err | ms | GFLOP/s |\n|---|---:|---:|---:|---:|")
for name, bd, err, t in rows:
    print(f"| {name} | {bd} | {err} | {t*1e3:.2f} | {flops / t / 1e9:.1f} |")
