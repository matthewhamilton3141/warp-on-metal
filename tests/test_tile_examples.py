"""Warp's own tile examples, kernels imported unmodified, on Metal vs Warp's CPU backend."""
import importlib

import numpy as np
import pytest
import warp as wp

import warp_metal as wm


@pytest.fixture(autouse=True)
def cpu_blocks():
    """Reference CPU launches run tiles as real cooperative blocks (Warp otherwise uses block_dim=1 on
    CPU), so CPU and Metal execute the same block semantics."""
    old = wp.config.enable_cpu_blocks
    wp.config.enable_cpu_blocks = True
    yield
    wp.config.enable_cpu_blocks = old


def test_example_tile_nbody():
    ex = importlib.import_module("warp.examples.tile.example_tile_nbody")
    n, steps = 2048, 3
    rng = np.random.default_rng(42)
    pos = (rng.standard_normal((n, 3)) * 2.0).astype(np.float32)
    vel = (rng.standard_normal((n, 3)) * 0.1).astype(np.float32)

    def run(alloc, launch):
        p0, p1, v = alloc(pos), alloc(np.zeros_like(pos)), alloc(vel)
        for _ in range(steps):
            launch(ex.integrate_bodies_tiled, n, [p0, v, p1, n])
            p0, p1 = p1, p0
        return p0, v

    pc, vc = run(lambda a: wp.array(a, dtype=wp.vec3, device="cpu"),
                 lambda k, d, i: wp.launch(k, dim=d, inputs=i, block_dim=ex.TILE_SIZE, device="cpu"))
    pm, vm = run(lambda a: wm.from_numpy(a, wp.vec3),
                 lambda k, d, i: wm.launch(k, d, i, block_dim=ex.TILE_SIZE))
    wm.synchronize()
    np.testing.assert_allclose(vm.numpy(), vc.numpy(), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(pm.numpy(), pc.numpy(), rtol=1e-4, atol=1e-4)


def test_example_tile_stream_compaction():
    ex = importlib.import_module("warp.examples.tile.example_tile_stream_compaction")
    blocks, ts = 16, ex.TILE_SIZE
    rng = np.random.default_rng(3)
    valid = (rng.random(blocks * ts) < 0.4).astype(np.int32)
    data = rng.standard_normal(blocks * ts).astype(np.float32)

    def run(alloc, launch):
        args = [alloc(valid, wp.int32), alloc(data, wp.float32), alloc(np.zeros(1, np.int32), wp.int32),
                alloc(np.zeros(blocks * ts, np.float32), wp.float32)]
        launch(ex.stream_compaction_kernel, [blocks], args)
        return args

    c = run(lambda a, dt: wp.array(a, dtype=dt, device="cpu"),
            lambda k, d, i: wp.launch_tiled(k, dim=d, inputs=i, block_dim=ts, device="cpu"))
    m = run(lambda a, dt: wm.from_numpy(a, dt), lambda k, d, i: wm.launch_tiled(k, d, i, block_dim=ts))
    wm.synchronize()
    count = int(valid.sum())
    assert m[2].numpy()[0] == c[2].numpy()[0] == count
    # blocks reserve output ranges with an atomic, so block order differs between devices: compare as sets
    np.testing.assert_array_equal(np.sort(m[3].numpy()[:count]), np.sort(data[valid == 1]))
    np.testing.assert_array_equal(np.sort(c[3].numpy()[:count]), np.sort(data[valid == 1]))
