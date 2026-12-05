"""Warp spatial structures on Metal vs Warp's CPU backend: HashGrid (GPU build) and Warp's own
SPH / DEM example kernels, unmodified."""
import numpy as np
import pytest
import warp as wp
import warp.examples.core.example_dem as dem
import warp.examples.core.example_sph as sph

import warp_metal as wm
from warp_metal import geometry

rng = np.random.default_rng(7)


@wp.kernel
def count_neighbors(grid: wp.uint64, x: wp.array(dtype=wp.vec3), r: float,
                    count: wp.array(dtype=int), first: wp.array(dtype=int)):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    p = x[i]
    c = int(0)
    f = int(-1)
    for j in wp.hash_grid_query(grid, p, r):
        if wp.length(x[j] - p) <= r:
            c += 1
            if f < 0:
                f = j
    count[i] = c
    first[i] = f


@wp.kernel
def count_group_neighbors(grid: wp.uint64, x: wp.array(dtype=wp.vec3), g: wp.array(dtype=int), r: float,
                          count: wp.array(dtype=int)):
    i = wp.tid()
    c = int(0)
    for j in wp.hash_grid_query(grid, x[i], r, g[i]):
        if wp.length(x[j] - x[i]) <= r:
            c += 1
    count[i] = c


def _cpu(a, dtype):
    return wp.array(a, dtype=dtype, device="cpu")


@pytest.mark.parametrize("n,dim,r", [(1, 8, 0.1), (5000, 16, 0.1), (20000, 32, 0.05), (20000, 7, 0.3)])
def test_hash_grid_matches_cpu(n, dim, r):
    pts = (rng.random((n, 3)) * 2.0 - 0.5).astype(np.float32)  # negative coords exercise the wrap
    gc = wp.HashGrid(dim, dim, dim, device="cpu")
    xc = _cpu(pts, wp.vec3)
    gc.build(xc, r)
    cc, fc = wp.zeros(n, dtype=int, device="cpu"), wp.zeros(n, dtype=int, device="cpu")
    wp.launch(count_neighbors, n, [gc.id, xc, r, cc, fc], device="cpu")

    gm = geometry.HashGrid(dim, dim, dim)
    xm = wm.from_numpy(pts, wp.vec3)
    gm.build(xm, r)
    cm, fm = wm.zeros(n, wp.int32), wm.zeros(n, wp.int32)
    wm.launch(count_neighbors, n, [gm.id, xm, r, cm, fm])
    wm.synchronize()
    np.testing.assert_array_equal(cm.numpy(), cc.numpy())
    np.testing.assert_array_equal(fm.numpy(), fc.numpy())  # same neighbour order, so same float sums
    k = min(n, 1500)
    d = np.linalg.norm(pts[:k, None, :] - pts[None, :, :], axis=-1)
    np.testing.assert_array_equal(cm.numpy()[:k], (d <= r).sum(1))


def test_hash_grid_rebuild_grows_and_moves():
    g = geometry.HashGrid(16, 16, 16)
    for n in (10, 3000, 100, 8000):  # capacity grows, shrinks back, grows again
        pts = rng.random((n, 3)).astype(np.float32)
        xm = wm.from_numpy(pts, wp.vec3)
        g.build(xm, 0.08)
        c, f = wm.zeros(n, wp.int32), wm.zeros(n, wp.int32)
        wm.launch(count_neighbors, n, [g.id, xm, 0.08, c, f])
        wm.synchronize()
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1) if n <= 3000 else None
        if d is not None:
            np.testing.assert_array_equal(c.numpy(), (d <= 0.08).sum(1))
        else:
            assert c.numpy().min() >= 1  # every point finds itself


def test_hash_grid_grouped_matches_cpu():
    n, r = 6000, 0.1
    pts = rng.random((n, 3)).astype(np.float32)
    grp = rng.integers(-3, 4, n).astype(np.int32)  # negative group ids: keys use their bit pattern
    gc = wp.HashGrid(16, 16, 16, device="cpu")
    gc.build(_cpu(pts, wp.vec3), r, groups=_cpu(grp, wp.int32))
    cc = wp.zeros(n, dtype=int, device="cpu")
    wp.launch(count_group_neighbors, n, [gc.id, _cpu(pts, wp.vec3), _cpu(grp, wp.int32), r, cc], device="cpu")

    gm = geometry.HashGrid(16, 16, 16)
    xm, gpm = wm.from_numpy(pts, wp.vec3), wm.from_numpy(grp, wp.int32)
    gm.build(xm, r, groups=gpm)
    cm = wm.zeros(n, wp.int32)
    wm.launch(count_group_neighbors, n, [gm.id, xm, gpm, r, cm])
    wm.synchronize()
    np.testing.assert_array_equal(cm.numpy(), cc.numpy())


def test_install_routes_hash_grid():
    wm.install()
    try:
        g = wp.HashGrid(8, 8, 8, device="metal")
        assert isinstance(g, geometry.HashGrid)
        c = wp.HashGrid(8, 8, 8, device="cpu")
        assert isinstance(c, wp.HashGrid) and c.id  # CPU grids still go through Warp
    finally:
        wm.uninstall()
    assert wp.HashGrid.__module__.startswith("warp")


def _sph_state(n, sl, backend):
    x = wp.zeros(n, dtype=wp.vec3, device="cpu")
    wp.launch(sph.initialize_particles, n, [x, sl, 80.0, 80.0, 80.0], device="cpu")
    if backend == "cpu":
        return [x, wp.zeros(n, dtype=wp.vec3, device="cpu"), wp.zeros(n, dtype=float, device="cpu"),
                wp.zeros(n, dtype=wp.vec3, device="cpu")]
    return [wm.clone(x), wm.zeros(n, wp.vec3), wm.zeros(n, wp.float32), wm.zeros(n, wp.vec3)]


def test_warp_example_sph_kernels():
    """Warp's examples/core/example_sph.py kernels, unmodified, stepped on CPU and on Metal."""
    sl = 0.8
    n = int(80.0 * 20.0 * 20.0 / sl**3)
    mass = 0.01 * sl**3
    dens = (315.0 * mass) / (64.0 * np.pi * sl**9)
    pres = -(45.0 * mass) / (np.pi * sl**6)
    visc = (45.0 * 0.025 * mass) / (np.pi * sl**6)
    dt = 0.01 * sl
    gsize = int(80.0 / (4.0 * sl))

    def run(backend, steps):
        x, v, rho, a = _sph_state(n, sl, backend)
        if backend == "cpu":
            grid, launch = wp.HashGrid(gsize, gsize, gsize, device="cpu"), lambda k, i: wp.launch(k, n, i, device="cpu")
        else:
            grid, launch = geometry.HashGrid(gsize, gsize, gsize), lambda k, i: wm.launch(k, n, i)
        for _ in range(steps):
            grid.build(x, sl)
            launch(sph.compute_density, [grid.id, x, rho, dens, sl])
            launch(sph.get_acceleration, [grid.id, x, v, rho, a, 20, 1.0, -0.1, pres, visc, sl])
            launch(sph.apply_bounds, [x, v, -0.95, 80.0, 80.0, 80.0])
            launch(sph.kick, [v, a, dt])
            launch(sph.drift, [x, v, dt])
        wm.synchronize()
        return x.numpy(), rho.numpy()

    xc, rc = run("cpu", 20)
    xm, rm = run("metal", 20)
    np.testing.assert_allclose(rm, rc, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(xm, xc, atol=1e-4)


def test_warp_example_dem_kernels():
    """Warp's examples/core/example_dem.py kernels, unmodified, stepped on CPU and on Metal."""
    pts = dem.Example.particle_grid(None, 16, 32, 16, (0.0, 0.5, 0.0), 0.1, 0.1).astype(np.float32)
    n = len(pts)
    v0 = np.tile(np.array([0.0, 0.0, 15.0], np.float32), (n, 1))
    dt = 1.0 / 60.0 / 64

    def run(backend, frames, substeps):
        if backend == "cpu":
            x, v, f = _cpu(pts, wp.vec3), _cpu(v0, wp.vec3), wp.zeros(n, dtype=wp.vec3, device="cpu")
            grid, launch = wp.HashGrid(128, 128, 128, device="cpu"), lambda k, i: wp.launch(k, n, i, device="cpu")
        else:
            x, v, f = wm.from_numpy(pts, wp.vec3), wm.from_numpy(v0, wp.vec3), wm.zeros(n, wp.vec3)
            grid, launch = geometry.HashGrid(128, 128, 128), lambda k, i: wm.launch(k, n, i)
        for _ in range(frames):
            grid.build(x, 0.5)
            for _ in range(substeps):
                launch(dem.apply_forces, [grid.id, x, v, f, 0.1, 8000.0, 2.0, 1.0, 100000.0])
                launch(dem.integrate, [x, v, f, (0.0, -9.8, 0.0), dt, 64.0])
        wm.synchronize()
        return x.numpy()

    np.testing.assert_allclose(run("metal", 3, 16), run("cpu", 3, 16), atol=1e-4)
