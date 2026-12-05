"""More tile ops on Metal vs Warp's CPU backend (cooperative CPU blocks)."""
import numpy as np
import pytest
import warp as wp

import tile_kernels_extra as tk
import warp_metal as wm

rng = np.random.default_rng(11)


@pytest.fixture(autouse=True)
def cpu_blocks():
    old = wp.config.enable_cpu_blocks
    wp.config.enable_cpu_blocks = True
    yield
    wp.config.enable_cpu_blocks = old


def run_both(kernel, dim, cpu_args, block_dim=64):
    mtl_args = [wm.clone(a) if isinstance(a, wp.array) else a for a in cpu_args]
    wp.launch_tiled(kernel, dim=dim, inputs=cpu_args, block_dim=block_dim, device="cpu")
    wm.launch_tiled(kernel, dim, mtl_args, block_dim=block_dim)
    wm.synchronize()
    return mtl_args


def z(shape, dtype=float):
    return wp.zeros(shape, dtype=dtype, device="cpu")


def test_sum_axis():
    n = 3
    a = wp.array(rng.standard_normal((n * tk.TM, tk.TN)).astype(np.float32), dtype=float, device="cpu")
    s0, s1 = z((n, tk.TN)), z((n * tk.TM, 1))
    m = run_both(tk.k_sum_axis, n, [a, s0, s1])
    np.testing.assert_allclose(m[1].numpy(), s0.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m[2].numpy(), s1.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(s0.numpy(), a.numpy().reshape(n, tk.TM, tk.TN).sum(1), rtol=1e-5, atol=1e-5)


def test_argminmax():
    n = 6
    a = wp.array(rng.standard_normal(n * tk.T).astype(np.float32), dtype=float, device="cpu")
    amax, amin = z(n, int), z(n, int)
    m = run_both(tk.k_argminmax, n, [a, amax, amin])
    np.testing.assert_array_equal(m[1].numpy(), a.numpy().reshape(n, -1).argmax(1))
    np.testing.assert_array_equal(m[2].numpy(), a.numpy().reshape(n, -1).argmin(1))
    np.testing.assert_array_equal(m[1].numpy(), amax.numpy())


def test_view_reshape_astype():
    n = 2
    a = wp.array(rng.standard_normal((n * tk.TM, tk.TN)).astype(np.float32), dtype=float, device="cpu")
    out_v, out_r, out_i = z((n * 4, tk.TN)), z(n * tk.TMN), z((n * tk.TM, tk.TN), int)
    m = run_both(tk.k_view_reshape_astype, n, [a, out_v, out_r, out_i])
    for x, y in zip(m[1:], (out_v, out_r, out_i)):
        np.testing.assert_array_equal(x.numpy(), y.numpy())


def test_vec3_tiles():
    n = 4
    a = wp.array(rng.standard_normal((n * tk.T, 3)).astype(np.float32), dtype=wp.vec3, device="cpu")
    out, s = z(n * tk.T, wp.vec3), z(n, wp.vec3)
    m = run_both(tk.k_vec_tiles, n, [a, out, s])
    np.testing.assert_allclose(m[1].numpy(), out.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(m[2].numpy(), s.numpy(), rtol=1e-4, atol=1e-4)


def test_int_scan_max():
    n = 3
    a = wp.array(rng.integers(-100, 100, n * tk.T).astype(np.int32), dtype=int, device="cpu")
    out = z(n * tk.T, int)
    m = run_both(tk.k_int_scan_max, n, [a, out])
    np.testing.assert_array_equal(m[1].numpy(), out.numpy())
    np.testing.assert_array_equal(out.numpy(), np.maximum.accumulate(a.numpy().reshape(n, -1), axis=1).ravel())


def test_cholesky():
    n = 4
    mats = []
    for _ in range(n):
        x = rng.standard_normal((8, 8))
        mats.append(x @ x.T + 8 * np.eye(8))
    a = wp.array(np.concatenate(mats).astype(np.float32), dtype=float, device="cpu")
    l = z((n * 8, 8))
    m = run_both(tk.k_cholesky, n, [a, l], block_dim=32)
    np.testing.assert_allclose(m[1].numpy(), l.numpy(), rtol=1e-4, atol=1e-4)
    L0 = m[1].numpy()[:8]
    np.testing.assert_allclose(L0 @ L0.T, mats[0], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("block_dim", [32, 64])
def test_fft(block_dim):
    n = 3
    x = rng.standard_normal((n, 64, 2)).astype(np.float32)
    a = wp.array(x, dtype=wp.vec2, device="cpu")
    out = z((n, 64), wp.vec2)
    m = run_both(tk.k_fft, n, [a, out], block_dim=block_dim)
    np.testing.assert_allclose(m[1].numpy(), out.numpy(), rtol=1e-3, atol=1e-3)
    ref = np.fft.fft(x[..., 0] + 1j * x[..., 1], axis=1)
    np.testing.assert_allclose(m[1].numpy()[..., 0], ref.real, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("block_dim", [32, 64, 128])
def test_sort(block_dim):
    n = 5
    keys = rng.standard_normal(n * tk.T).astype(np.float32)
    keys[3] = keys[7]  # a duplicate key
    vals = np.arange(n * tk.T, dtype=np.int32)
    mk, mv = wm.from_numpy(keys, wp.float32), wm.from_numpy(vals, wp.int32)
    wm.launch_tiled(tk.k_sort, n, [mk, mv], block_dim=block_dim)
    wm.synchronize()
    k2, v2 = keys.reshape(n, -1), vals.reshape(n, -1)
    got_k, got_v = mk.numpy().reshape(n, -1), mv.numpy().reshape(n, -1)
    np.testing.assert_array_equal(got_k, np.sort(k2, axis=1))
    # values travel with their keys (bitonic is not stable, so check the pairing, not the order of ties)
    for r in range(n):
        np.testing.assert_array_equal(keys[got_v[r]], got_k[r])
        assert sorted(got_v[r]) == sorted(v2[r])


def test_sort_non_power_of_two_int_keys():
    n = 3
    keys = rng.integers(-1000, 1000, n * 48).astype(np.int32)
    vals = keys.astype(np.float32) * 0.5
    mk, mv = wm.from_numpy(keys, wp.int32), wm.from_numpy(vals, wp.float32)
    wm.launch_tiled(tk.k_sort48, n, [mk, mv], block_dim=32)
    wm.synchronize()
    np.testing.assert_array_equal(mk.numpy().reshape(n, -1), np.sort(keys.reshape(n, -1), axis=1))
    np.testing.assert_array_equal(mv.numpy(), mk.numpy().astype(np.float32) * 0.5)
