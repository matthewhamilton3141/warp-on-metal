"""Warp kernels on the Apple GPU (Metal) vs Warp's CPU backend."""
import numpy as np
import pytest
import warp as wp

import warp_metal as wm
from kernels import atomic_sum, batched_fk, integrate

rng = np.random.default_rng(1)


@pytest.mark.parametrize("n", [1, 1000, 1_000_003])
def test_integrate(n):
    x0 = rng.random((n, 3), dtype=np.float32)
    v0 = rng.standard_normal((n, 3)).astype(np.float32)
    g, dt = wp.vec3(0.0, -9.8, 0.0), 1.0 / 60.0
    xc, vc = wp.array(x0, dtype=wp.vec3, device="cpu"), wp.array(v0, dtype=wp.vec3, device="cpu")
    xm, vm = wm.from_numpy(x0, wp.vec3), wm.from_numpy(v0, wp.vec3)
    for _ in range(30):
        wp.launch(integrate, dim=n, inputs=[xc, vc, g, dt], device="cpu")
        wm.launch(integrate, n, [xm, vm, g, dt])
    wm.synchronize()
    np.testing.assert_allclose(xm.numpy(), xc.numpy(), atol=1e-4)


@pytest.mark.parametrize("n", [1, 4096, 65536])
def test_batched_fk(n):
    J = 7
    axes = rng.standard_normal((J, 3)).astype(np.float32)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    offs = (rng.standard_normal((J, 3)) * 0.2).astype(np.float32)
    q = rng.uniform(-np.pi, np.pi, (n, J)).astype(np.float32)

    cpu = [wp.array(q, dtype=float, device="cpu"), wp.array(axes, dtype=wp.vec3, device="cpu"),
           wp.array(offs, dtype=wp.vec3, device="cpu"), wp.zeros(n, dtype=wp.transform, device="cpu"),
           wp.zeros(n, dtype=wp.mat33, device="cpu")]
    mtl = [wm.from_numpy(q, wp.float32), wm.from_numpy(axes, wp.vec3), wm.from_numpy(offs, wp.vec3),
           wm.zeros(n, wp.transform), wm.zeros(n, wp.mat33)]
    wp.launch(batched_fk, dim=n, inputs=cpu, device="cpu")
    wm.launch(batched_fk, n, mtl)
    wm.synchronize()
    np.testing.assert_allclose(mtl[3].numpy(), cpu[3].numpy(), atol=1e-4)
    np.testing.assert_allclose(mtl[4].numpy(), cpu[4].numpy(), atol=1e-4)


@pytest.mark.parametrize("n", [1000, 1_000_000])
def test_atomic_add_is_atomic(n):
    x = wm.from_numpy(np.ones(n, np.float32), wp.float32)
    out = wm.zeros(1, wp.float32)
    wm.launch(atomic_sum, n, [x, out])
    wm.synchronize()
    assert out.numpy()[0] == n
