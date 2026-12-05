"""More tile ops, one Warp module per kernel so an unsupported op can't break the others."""
import warp as wp

T = 64
TM, TN = 16, 8
TMN = TM * TN


@wp.kernel(module="unique")
def k_sum_axis(a: wp.array2d(dtype=float), s0: wp.array2d(dtype=float), s1: wp.array2d(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=(TM, TN), offset=(i * TM, 0))
    wp.tile_store(s0, wp.tile_reshape(wp.tile_sum(t, axis=0), shape=(1, TN)), offset=(i, 0))
    wp.tile_store(s1, wp.tile_reshape(wp.tile_sum(t, axis=1), shape=(TM, 1)), offset=(i * TM, 0))


@wp.kernel(module="unique")
def k_argminmax(a: wp.array(dtype=float), amax: wp.array(dtype=int), amin: wp.array(dtype=int)):
    i = wp.tid()
    t = wp.tile_load(a, shape=T, offset=i * T)
    wp.tile_store(amax, wp.tile_argmax(t), offset=i)
    wp.tile_store(amin, wp.tile_argmin(t), offset=i)


@wp.kernel(module="unique")
def k_view_reshape_astype(a: wp.array2d(dtype=float), out_v: wp.array2d(dtype=float), out_r: wp.array(dtype=float),
                          out_i: wp.array2d(dtype=int)):
    i = wp.tid()
    t = wp.tile_load(a, shape=(TM, TN), offset=(i * TM, 0))
    v = wp.tile_view(t, offset=(4, 0), shape=(4, TN))
    wp.tile_store(out_v, v, offset=(i * 4, 0))
    wp.tile_store(out_r, wp.tile_reshape(t, shape=(TMN,)), offset=i * TMN)
    wp.tile_store(out_i, wp.tile_astype(t * 10.0, dtype=int), offset=(i * TM, 0))


@wp.kernel(module="unique")
def k_vec_tiles(a: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3), s: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    t = wp.tile_load(a, shape=T, offset=i * T)
    wp.tile_store(out, wp.tile_map(wp.normalize, t), offset=i * T)
    wp.tile_store(s, wp.tile_sum(t), offset=i)


@wp.kernel(module="unique")
def k_int_scan_max(a: wp.array(dtype=int), out: wp.array(dtype=int)):
    i = wp.tid()
    t = wp.tile_load(a, shape=T, offset=i * T)
    wp.tile_store(out, wp.tile_scan_max_inclusive(t), offset=i * T)


@wp.kernel(module="unique")
def k_sort(keys: wp.array(dtype=float), vals: wp.array(dtype=int)):
    i = wp.tid()
    k = wp.tile_load(keys, shape=T, offset=i * T, storage="shared")
    v = wp.tile_load(vals, shape=T, offset=i * T, storage="shared")
    wp.tile_sort(k, v)
    wp.tile_store(keys, k, offset=i * T)
    wp.tile_store(vals, v, offset=i * T)


@wp.kernel(module="unique")
def k_cholesky(a: wp.array2d(dtype=float), l: wp.array2d(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(a, shape=(8, 8), offset=(i * 8, 0))
    wp.tile_store(l, wp.tile_cholesky(t), offset=(i * 8, 0))


@wp.kernel(module="unique")
def k_fft(a: wp.array2d(dtype=wp.vec2), out: wp.array2d(dtype=wp.vec2)):
    i = wp.tid()
    t = wp.tile_load(a, shape=(1, 64), offset=(i, 0))
    wp.tile_fft(t)
    wp.tile_store(out, t, offset=(i, 0))


@wp.kernel(module="unique")
def k_sort48(keys: wp.array(dtype=int), vals: wp.array(dtype=float)):
    i = wp.tid()
    k = wp.tile_load(keys, shape=48, offset=i * 48, storage="shared")
    v = wp.tile_load(vals, shape=48, offset=i * 48, storage="shared")
    wp.tile_sort(k, v)
    wp.tile_store(keys, k, offset=i * 48)
    wp.tile_store(vals, v, offset=i * 48)
