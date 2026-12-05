"""Tile kernels checked against Warp's CPU backend in test_tiles.py."""
import warp as wp

TILE = 64           # 1D tile length
TM, TN, TK = 16, 16, 8  # 2D tiles / matmul tiles


@wp.kernel
def tile_copy_scale(a: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=TILE, offset=i * TILE)
    t2 = t * 2.0 + wp.tile_ones(shape=TILE, dtype=float)
    wp.tile_store(out, t2, offset=i * TILE)


@wp.kernel
def tile_create(out_z: wp.array(dtype=float), out_o: wp.array(dtype=float), out_r: wp.array(dtype=int),
                out_f: wp.array(dtype=float)):
    i = wp.tid()
    wp.tile_store(out_z, wp.tile_zeros(shape=TILE, dtype=float), offset=i * TILE)
    wp.tile_store(out_o, wp.tile_ones(shape=TILE, dtype=float), offset=i * TILE)
    wp.tile_store(out_r, wp.tile_arange(TILE, dtype=int), offset=i * TILE)
    wp.tile_store(out_f, wp.tile_full(shape=TILE, value=3.5, dtype=float), offset=i * TILE)


@wp.func
def softplus(x: float):
    return wp.log(1.0 + wp.exp(x))


@wp.kernel
def tile_map_ops(a: wp.array(dtype=float), b: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    ta = wp.tile_load(a, shape=TILE, offset=i * TILE)
    tb = wp.tile_load(b, shape=TILE, offset=i * TILE)
    t = wp.tile_map(wp.sin, ta) + wp.tile_map(wp.mul, ta, tb) - tb / 3.0
    t = wp.tile_map(softplus, t)
    wp.tile_store(out, t, offset=i * TILE)


@wp.kernel
def tile_reductions(a: wp.array(dtype=float), s: wp.array(dtype=float), mx: wp.array(dtype=float),
                    mn: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=TILE, offset=i * TILE)
    wp.tile_store(s, wp.tile_sum(t), offset=i)
    wp.tile_store(mx, wp.tile_max(t), offset=i)
    wp.tile_store(mn, wp.tile_min(t), offset=i)


@wp.kernel
def tile_custom_reduce(a: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=TILE, offset=i * TILE)
    wp.tile_store(out, wp.tile_reduce(wp.mul, t), offset=i)


@wp.kernel
def tile_2d_ops(a: wp.array2d(dtype=float), out_t: wp.array2d(dtype=float), out_b: wp.array2d(dtype=float)):
    i, j = wp.tid()
    t = wp.tile_load(a, shape=(TM, TN), offset=(i * TM, j * TN))
    wp.tile_store(out_t, wp.tile_transpose(t), offset=(j * TN, i * TM))
    row = wp.tile_load(a, shape=(1, TN), offset=(i * TM, j * TN))
    wp.tile_store(out_b, t + wp.tile_broadcast(row, shape=(TM, TN)), offset=(i * TM, j * TN))


@wp.kernel
def tile_matmul_k(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C: wp.array2d(dtype=float)):
    i, j = wp.tid()
    acc = wp.tile_zeros(shape=(TM, TN), dtype=float)
    count = A.shape[1] // TK
    for k in range(count):
        a = wp.tile_load(A, shape=(TM, TK), offset=(i * TM, k * TK))
        b = wp.tile_load(B, shape=(TK, TN), offset=(k * TK, j * TN))
        wp.tile_matmul(a, b, acc)
    wp.tile_store(C, acc, offset=(i * TM, j * TN))


@wp.kernel
def tile_atomic(a: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=TILE, offset=i * TILE)
    wp.tile_atomic_add(out, t, offset=0)


@wp.kernel
def tile_scans(a: wp.array(dtype=float), inc: wp.array(dtype=float), exc: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=TILE, offset=i * TILE)
    wp.tile_store(inc, wp.tile_scan_inclusive(t), offset=i * TILE)
    wp.tile_store(exc, wp.tile_scan_exclusive(t), offset=i * TILE)


@wp.kernel
def tile_extract_assign(a: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=TILE, offset=i * TILE)
    first = t[0]
    last = t[TILE - 1]
    t2 = wp.tile_zeros(shape=TILE, dtype=float)
    t2[3] = first + last
    wp.tile_store(out, t2 + t, offset=i * TILE)


@wp.kernel
def tile_from_threads(out: wp.array(dtype=float)):
    i, lane = wp.tid()
    v = float(i * 100 + lane)
    t = wp.tile(v)
    wp.tile_store(out, t, offset=i * wp.block_dim())


@wp.kernel
def tile_matmul_variants(A: wp.array2d(dtype=float), B: wp.array2d(dtype=float), C_t: wp.array2d(dtype=float),
                         C_ab: wp.array2d(dtype=float), C_new: wp.array2d(dtype=float)):
    # A is (TK x TM): A^T @ B exercises a column-major operand (transpose view)
    a = wp.tile_load(A, shape=(TK, TM))
    b = wp.tile_load(B, shape=(TK, TN))
    c = wp.tile_zeros(shape=(TM, TN), dtype=float)
    wp.tile_matmul(wp.tile_transpose(a), b, c)
    wp.tile_store(C_t, c)
    # alpha != 1, beta != 1: not expressible as C += A*B, takes Warp's portable GEMM
    c2 = wp.tile_load(C_ab, shape=(TM, TN))
    wp.tile_matmul(wp.tile_transpose(a), b, c2, alpha=2.0, beta=0.5)
    wp.tile_store(C_ab, c2)
    # out = tile_matmul(a, b) form
    wp.tile_store(C_new, wp.tile_matmul(wp.tile_transpose(a), b))
