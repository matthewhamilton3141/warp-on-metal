"""Warp tile kernels (wp.tile_*, launch_tiled) on Metal vs Warp's CPU backend."""
import re

import numpy as np
import pytest
import warp as wp

import tile_kernels as tk
import warp_metal as wm
from warp_metal import runtime

rng = np.random.default_rng(7)


@pytest.fixture(autouse=True)
def cpu_blocks():
    """Reference CPU launches run tiles as real cooperative blocks (Warp otherwise uses block_dim=1 on
    CPU), so CPU and Metal execute the same block semantics."""
    old = wp.config.enable_cpu_blocks
    wp.config.enable_cpu_blocks = True
    yield
    wp.config.enable_cpu_blocks = old


def run_both(kernel, dim, cpu_args, block_dim):
    """Launch tiled on CPU and Metal; Metal args are clones of the CPU ones. Returns Metal arrays."""
    mtl_args = [wm.clone(a) if isinstance(a, wp.array) else a for a in cpu_args]
    wp.launch_tiled(kernel, dim=dim, inputs=cpu_args, block_dim=block_dim, device="cpu")
    wm.launch_tiled(kernel, dim, mtl_args, block_dim=block_dim)
    wm.synchronize()
    return mtl_args


def cpu(a, dtype=float):
    return wp.array(a, dtype=dtype, device="cpu")


def test_arena_at_threadgroup_zero():
    """tiles.py relies on Metal placing [[threadgroup(0)]] at threadgroup address 0 (helpers reach the
    shared arena from a null-based pointer). Guard that undocumented placement."""
    import Metal
    src = """#include <metal_stdlib>
using namespace metal;
inline uint lane(){ return __metal_get_simdgroup_index_in_threadgroup(uint()) * __metal_get_simdgroup_size(ushort())
                           + __metal_get_thread_index_in_simdgroup(uint()); }
inline threadgroup float* arena(){ return (threadgroup float*)((threadgroup char*)nullptr); }
inline void put(float v){ arena()[lane()] = v; }
inline float neighbour(){ threadgroup_barrier(mem_flags::mem_threadgroup); return arena()[(lane() + 1) % 64]; }
kernel void k(device float* o [[buffer(0)]], threadgroup char* smem [[threadgroup(0)]],
              uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]], uint id [[thread_position_in_grid]]) {
    if (id == 0xFFFFFFFFu) smem[0] = 0;
    put(float(g * 1000 + lane()));
    o[g * 64 + t] = (lane() == t) ? neighbour() : -1.0f;
}"""
    lib, err = runtime.dev.newLibraryWithSource_options_error_(src, Metal.MTLCompileOptions.new(), None)
    assert lib is not None, err
    pso, _ = runtime.dev.newComputePipelineStateWithFunction_error_(lib.newFunctionWithName_("k"), None)
    out = wm.zeros(256, wp.float32)
    runtime.synchronize()
    buf = runtime._lookup(out.ptr)[1]
    cb = runtime.queue.commandBuffer(); e = cb.computeCommandEncoder()
    e.setComputePipelineState_(pso); e.setBuffer_offset_atIndex_(buf, out.ptr - runtime._lookup(out.ptr)[0] + 0 if False else 0, 0)
    e.setThreadgroupMemoryLength_atIndex_(256, 0)
    e.dispatchThreadgroups_threadsPerThreadgroup_((4, 1, 1), (64, 1, 1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    exp = np.array([g * 1000 + (t + 1) % 64 for g in range(4) for t in range(64)], np.float32)
    np.testing.assert_array_equal(out.numpy(), exp)


@pytest.mark.parametrize("block_dim", [32, 64, 128])
def test_load_store_elementwise(block_dim):
    n = 8
    a = cpu(rng.standard_normal(n * tk.TILE).astype(np.float32))
    out = wp.zeros(n * tk.TILE, dtype=float, device="cpu")
    m = run_both(tk.tile_copy_scale, n, [a, out], block_dim)
    np.testing.assert_allclose(m[1].numpy(), out.numpy(), rtol=1e-6)
    np.testing.assert_allclose(out.numpy(), a.numpy() * 2 + 1, rtol=1e-6)


def test_create():
    n = 3
    outs = [wp.zeros(n * tk.TILE, dtype=float, device="cpu"), wp.zeros(n * tk.TILE, dtype=float, device="cpu"),
            wp.zeros(n * tk.TILE, dtype=int, device="cpu"), wp.zeros(n * tk.TILE, dtype=float, device="cpu")]
    m = run_both(tk.tile_create, n, outs, 64)
    for x, y in zip(m, outs):
        np.testing.assert_array_equal(x.numpy(), y.numpy())


def test_map():
    n = 5
    a = cpu(rng.standard_normal(n * tk.TILE).astype(np.float32))
    b = cpu(rng.standard_normal(n * tk.TILE).astype(np.float32))
    out = wp.zeros(n * tk.TILE, dtype=float, device="cpu")
    m = run_both(tk.tile_map_ops, n, [a, b, out], 64)
    np.testing.assert_allclose(m[2].numpy(), out.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("block_dim", [32, 64, 256])
def test_reductions(block_dim):
    n = 16
    a = cpu(rng.standard_normal(n * tk.TILE).astype(np.float32))
    s, mx, mn = (wp.zeros(n, dtype=float, device="cpu") for _ in range(3))
    m = run_both(tk.tile_reductions, n, [a, s, mx, mn], block_dim)
    np.testing.assert_allclose(m[1].numpy(), s.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(m[2].numpy(), mx.numpy())
    np.testing.assert_array_equal(m[3].numpy(), mn.numpy())
    np.testing.assert_allclose(s.numpy(), a.numpy().reshape(n, -1).sum(1), rtol=1e-5, atol=1e-5)


def test_custom_reduce():
    n = 4
    a = cpu(rng.uniform(0.9, 1.1, n * tk.TILE).astype(np.float32))
    out = wp.zeros(n, dtype=float, device="cpu")
    m = run_both(tk.tile_custom_reduce, n, [a, out], 64)
    np.testing.assert_allclose(m[1].numpy(), out.numpy(), rtol=1e-5)


def test_transpose_broadcast():
    gm, gn = 3, 2
    a = cpu(rng.standard_normal((gm * tk.TM, gn * tk.TN)).astype(np.float32))
    out_t = wp.zeros((gn * tk.TN, gm * tk.TM), dtype=float, device="cpu")
    out_b = wp.zeros((gm * tk.TM, gn * tk.TN), dtype=float, device="cpu")
    m = run_both(tk.tile_2d_ops, (gm, gn), [a, out_t, out_b], 64)
    np.testing.assert_array_equal(m[1].numpy(), out_t.numpy())
    np.testing.assert_allclose(m[2].numpy(), out_b.numpy(), rtol=1e-6)
    np.testing.assert_array_equal(out_t.numpy(), a.numpy().T)


@pytest.mark.parametrize("block_dim", [32, 64, 128])
def test_matmul(block_dim):
    M, N, K = 4 * tk.TM, 3 * tk.TN, 6 * tk.TK
    A = cpu(rng.standard_normal((M, K)).astype(np.float32))
    B = cpu(rng.standard_normal((K, N)).astype(np.float32))
    C = wp.zeros((M, N), dtype=float, device="cpu")
    m = run_both(tk.tile_matmul_k, (M // tk.TM, N // tk.TN), [A, B, C], block_dim)
    np.testing.assert_allclose(m[2].numpy(), A.numpy() @ B.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(m[2].numpy(), C.numpy(), rtol=1e-4, atol=1e-4)


def _gemm_kernel(TM, TN, TK, shift):
    @wp.kernel(module="unique")
    def gemm(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float)):
        i, j = wp.tid()
        acc = wp.tile_zeros(shape=(TM, TN), dtype=float)
        for k in range((A.shape[1] - shift) // TK):
            a = wp.tile_load(A, shape=(TM, TK), offset=(i * TM, k * TK + shift))
            b = wp.tile_load(B, shape=(TK, TN), offset=(k * TK, j * TN))
            wp.tile_matmul(a, b, acc)
        wp.tile_store(C, acc, offset=(i * TM, j * TN))
    return gemm


# Register-block shapes per simdgroup (wpm_mm_pick): 3x5 blocks of 8x8 (1x1 each), 8x8 blocks over 8
# simdgroups (2x4), one simdgroup doing all of a 4x8 grid (4x4, two rounds). shift=1 starts A's tiles one
# column in, so rows are not 16-byte aligned and loads take the scalar path instead of float4.
@pytest.mark.parametrize("TM,TN,TK,block_dim,shift", [(24, 40, 8, 64, 0), (64, 64, 16, 256, 0),
                                                      (32, 64, 16, 32, 0), (32, 32, 16, 128, 1)])
def test_matmul_register_blocks_and_alignment(TM, TN, TK, block_dim, shift):
    M, N, K = 2 * TM, 3 * TN, 4 * TK
    A = rng.standard_normal((M, K + shift)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    mA, mB, mC = wm.from_numpy(A, wp.float32), wm.from_numpy(B, wp.float32), wm.zeros((M, N), wp.float32)
    wm.launch_tiled(_gemm_kernel(TM, TN, TK, shift), (M // TM, N // TN), [mA, mB, mC], block_dim=block_dim)
    wm.synchronize()
    np.testing.assert_allclose(mC.numpy(), A[:, shift:] @ B, rtol=1e-4, atol=1e-4)


def test_tile_atomic_add():
    n = 32
    a = cpu(np.ones(n * tk.TILE, np.float32))
    out = wp.zeros(tk.TILE, dtype=float, device="cpu")
    m = run_both(tk.tile_atomic, n, [a, out], 64)
    np.testing.assert_array_equal(m[1].numpy(), np.full(tk.TILE, n, np.float32))


def test_scans():
    n = 4
    a = cpu(rng.standard_normal(n * tk.TILE).astype(np.float32))
    inc = wp.zeros(n * tk.TILE, dtype=float, device="cpu")
    exc = wp.zeros(n * tk.TILE, dtype=float, device="cpu")
    m = run_both(tk.tile_scans, n, [a, inc, exc], 64)
    np.testing.assert_allclose(m[1].numpy(), inc.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m[2].numpy(), exc.numpy(), rtol=1e-5, atol=1e-5)


def test_extract_assign():
    n = 3
    a = cpu(rng.standard_normal(n * tk.TILE).astype(np.float32))
    out = wp.zeros(n * tk.TILE, dtype=float, device="cpu")
    m = run_both(tk.tile_extract_assign, n, [a, out], 64)
    np.testing.assert_allclose(m[1].numpy(), out.numpy(), rtol=1e-6)


def test_tile_from_threads():
    n, bd = 4, 64
    out = wp.zeros(n * bd, dtype=float, device="cpu")
    m = wm.zeros(n * bd, wp.float32)
    wm.launch_tiled(tk.tile_from_threads, n, [m], block_dim=bd)
    wm.synchronize()
    np.testing.assert_array_equal(m.numpy(), np.array([i * 100 + l for i in range(n) for l in range(bd)], np.float32))


@pytest.mark.parametrize("block_dim", [32, 64])
def test_matmul_transpose_alpha_beta(block_dim):
    A = rng.standard_normal((tk.TK, tk.TM)).astype(np.float32)
    B = rng.standard_normal((tk.TK, tk.TN)).astype(np.float32)
    C0 = rng.standard_normal((tk.TM, tk.TN)).astype(np.float32)
    args = [cpu(A), cpu(B), wp.zeros((tk.TM, tk.TN), dtype=float, device="cpu"), cpu(C0),
            wp.zeros((tk.TM, tk.TN), dtype=float, device="cpu")]
    m = run_both(tk.tile_matmul_variants, 1, args, block_dim)
    np.testing.assert_allclose(m[2].numpy(), A.T @ B, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(m[3].numpy(), 2.0 * (A.T @ B) + 0.5 * C0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(m[4].numpy(), A.T @ B, rtol=1e-4, atol=1e-4)
    for x, y in zip(m[2:], args[2:]):
        np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=1e-4, atol=1e-4)


def test_install_routes_launch_tiled():
    a = wm.from_numpy(rng.standard_normal(2 * tk.TILE).astype(np.float32), wp.float32)
    out = wm.zeros(2 * tk.TILE, wp.float32)
    wm.install()
    try:
        wp.launch_tiled(tk.tile_copy_scale, dim=2, inputs=[a, out], block_dim=64, device="metal")
    finally:
        wm.uninstall()
    wm.synchronize()
    np.testing.assert_allclose(out.numpy(), a.numpy() * 2 + 1, rtol=1e-6)


# Register-resident accumulators (codegen._register_accumulators): which loops get the rewrite, and that
# rewritten or not, the result matches numpy.
RT, RK = 32, 16


@wp.kernel(module="unique")
def _acc_two_calls_break(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float), stop: int):
    i, j = wp.tid()
    acc = wp.tile_zeros(shape=(RT, RT), dtype=float)
    for k in range(A.shape[1] // RK):
        if k == stop:
            break
        a = wp.tile_load(A, shape=(RT, RK), offset=(i * RT, k * RK))
        b = wp.tile_load(B, shape=(RK, RT), offset=(k * RK, j * RT))
        wp.tile_matmul(a, b, acc)
        wp.tile_matmul(a, b, acc)
    wp.tile_store(C, acc, offset=(i * RT, j * RT))


@wp.kernel(module="unique")
def _acc_read_in_loop(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float), stop: int):
    i, j = wp.tid()
    acc = wp.tile_zeros(shape=(RT, RT), dtype=float)
    for k in range(A.shape[1] // RK):
        a = wp.tile_load(A, shape=(RT, RK), offset=(i * RT, k * RK))
        b = wp.tile_load(B, shape=(RK, RT), offset=(k * RK, j * RT))
        wp.tile_matmul(a, b, acc)
        if k == stop:
            wp.tile_store(C, acc, offset=(i * RT, j * RT))  # partial sum: C is read inside the loop


@wp.kernel(module="unique")
def _acc_alpha(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float), stop: int):
    i, j = wp.tid()
    acc = wp.tile_zeros(shape=(RT, RT), dtype=float)
    for k in range(A.shape[1] // RK):
        a = wp.tile_load(A, shape=(RT, RK), offset=(i * RT, k * RK))
        b = wp.tile_load(B, shape=(RK, RT), offset=(k * RK, j * RT))
        wp.tile_matmul(a, b, acc, alpha=0.5)
    wp.tile_store(C, acc, offset=(i * RT, j * RT))


@wp.kernel(module="unique")
def _acc_nested(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float), stop: int):
    i, j = wp.tid()
    acc = wp.tile_zeros(shape=(RT, RT), dtype=float)
    for k in range(A.shape[1] // (2 * RK)):
        for h in range(2):
            a = wp.tile_load(A, shape=(RT, RK), offset=(i * RT, (2 * k + h) * RK))
            b = wp.tile_load(B, shape=(RK, RT), offset=((2 * k + h) * RK, j * RT))
            wp.tile_matmul(a, b, acc)
    wp.tile_store(C, acc, offset=(i * RT, j * RT))


@pytest.mark.parametrize("kernel,rewritten,expect", [
    (_acc_two_calls_break, True, lambda A, B, s: 2 * A[:, :s * RK] @ B[:s * RK]),
    (_acc_read_in_loop, False, lambda A, B, s: A[:, :(s + 1) * RK] @ B[:(s + 1) * RK]),
    (_acc_alpha, False, lambda A, B, s: 0.5 * A @ B),
    (_acc_nested, True, lambda A, B, s: A @ B),
])
def test_matmul_register_accumulator(kernel, rewritten, expect):
    M, N, K, stop = 2 * RT, 3 * RT, 6 * RK, 3
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    mA, mB, mC = wm.from_numpy(A, wp.float32), wm.from_numpy(B, wp.float32), wm.zeros((M, N), wp.float32)
    wm.launch_tiled(kernel, (M // RT, N // RT), [mA, mB, mC, stop], block_dim=128)
    wm.synchronize()
    assert bool(re.search(r"\.mma(_g)?\(", runtime._pipeline(kernel, 128).msl)) == rewritten  # only rewritten kernels call .mma(
    np.testing.assert_allclose(mC.numpy(), expect(A, B, stop), rtol=1e-4, atol=1e-4)


# Direct matmul loops (codegen._register_accumulators "direct"/"fused"): operands straight from device
# memory, C never in threadgroup memory. Edge tiles take the per-simdgroup slot path.
def _gemm_ragged(TM, TN, TK):
    @wp.kernel(module="unique")
    def gemm(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float)):
        i, j = wp.tid()
        acc = wp.tile_zeros(shape=(TM, TN), dtype=float)
        for k in range((A.shape[1] + TK - 1) // TK):
            a = wp.tile_load(A, shape=(TM, TK), offset=(i * TM, k * TK))
            b = wp.tile_load(B, shape=(TK, TN), offset=(k * TK, j * TN))
            wp.tile_matmul(a, b, acc)
        wp.tile_store(C, acc, offset=(i * TM, j * TN))
    return gemm


@pytest.mark.parametrize("M,N,K,TM,TN,TK,bd", [(70, 52, 44, 32, 32, 16, 128), (64, 64, 1000, 64, 64, 64, 128),
                                               (9, 130, 17, 16, 64, 8, 64)])
def test_matmul_direct_partial_tiles(M, N, K, TM, TN, TK, bd):
    """Tiles hanging off the array: zero-padded loads, clipped stores (the slot path)."""
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    mA, mB, mC = wm.from_numpy(A, wp.float32), wm.from_numpy(B, wp.float32), wm.full((M, N), -7.0, wp.float32)
    k = _gemm_ragged(TM, TN, TK)
    wm.launch_tiled(k, (-(-M // TM), -(-N // TN)), [mA, mB, mC], block_dim=bd)
    wm.synchronize()
    assert ".store_global(" in runtime._pipeline(k, bd).msl  # the fused path, not Warp's
    np.testing.assert_allclose(mC.numpy(), A @ B, rtol=1e-4, atol=1e-3)


def test_matmul_direct_strided_operand():
    """A column-strided view of A can't be read as 8x8 fragments directly: every tile takes the slot path."""
    M, N, K, T = 64, 64, 64, 32
    A2 = rng.standard_normal((M, 2 * K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    mA2 = wm.from_numpy(A2, wp.float32)
    mA = mA2[:, ::2]
    assert mA.strides[1] == 8
    mB, mC = wm.from_numpy(B, wp.float32), wm.zeros((M, N), wp.float32)
    wm.launch_tiled(_gemm_ragged(T, T, 16), (M // T, N // T), [mA, mB, mC], block_dim=64)
    wm.synchronize()
    np.testing.assert_allclose(mC.numpy(), A2[:, ::2] @ B, rtol=1e-4, atol=1e-3)


def test_matmul_fused_arena_is_small():
    """The fused loop allocates no tiles: its arena is allocator slots plus edge-path scratch, not the
    24 KB of A, B and C a 64x64x16 GEMM would otherwise reserve (which costs GPU occupancy)."""
    k = _gemm_ragged(64, 64, 16)
    assert runtime._pipeline(k, 256).arena < 4096


def test_matmul_block_choice():
    from warp_metal.codegen import _mm_block
    assert _mm_block(8, 8, 8) == (4, 8, 1)    # 64x64 tile: two simdgroups of 4x8, six idle (measured fastest)
    assert _mm_block(4, 4, 2) == (4, 4, 1)    # 32x32
    assert _mm_block(8, 4, 2) == (4, 4, 1)    # 64x32: wide-or-square before tall
    assert _mm_block(3, 5, 2) == (1, 1, 8)    # 24x40: only 1x1 divides; 15 blocks over 2 simdgroups
