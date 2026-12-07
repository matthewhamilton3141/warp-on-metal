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


def _metal_counts(g, pts, r):
    xm = wm.from_numpy(pts, wp.vec3)
    g.build(xm, r)
    c, f = wm.zeros(len(pts), wp.int32), wm.zeros(len(pts), wp.int32)
    wm.launch(count_neighbors, len(pts), [g.id, xm, r, c, f])
    wm.synchronize()
    return c.numpy(), f.numpy()


def _cpu_counts(dim, pts, r):
    gc = wp.HashGrid(dim, dim, dim, device="cpu")
    xc = _cpu(pts, wp.vec3)
    gc.build(xc, r)
    c, f = wp.zeros(len(pts), dtype=int, device="cpu"), wp.zeros(len(pts), dtype=int, device="cpu")
    wp.launch(count_neighbors, len(pts), [gc.id, xc, r, c, f], device="cpu")
    return c.numpy(), f.numpy()


def test_hash_grid_sorted_build_clears_previous_cells():
    """The O(points) build clears only the cells the previous build filled: points that move away, an
    empty rebuild, and grouped builds (the counting-sort path) in between must leave no stale cells."""
    dim, r = 24, 0.07
    g = geometry.HashGrid(dim, dim, dim)
    a = rng.random((4000, 3)).astype(np.float32)
    b = (rng.random((2500, 3)) * 0.3 + 0.6).astype(np.float32)  # a different region: old cells must empty
    for pts in (a, b):
        for got, want in zip(_metal_counts(g, pts, r), _cpu_counts(dim, pts, r)):
            np.testing.assert_array_equal(got, want)
    g.build(wm.empty(0, wp.vec3), r)  # empty rebuild, then query a's positions: nothing there
    xa = wm.from_numpy(a, wp.vec3)
    c = wm.zeros(len(a), wp.int32)
    wm.launch(count_group_free_neighbors, len(a), [g.id, xa, r, c])
    wm.synchronize()
    assert c.numpy().max() == 0
    grp = rng.integers(0, 3, len(a)).astype(np.int32)  # grouped (O(cells)) build, then sorted again
    g.build(xa, r, groups=wm.from_numpy(grp, wp.int32))
    for got, want in zip(_metal_counts(g, b, r), _cpu_counts(dim, b, r)):
        np.testing.assert_array_equal(got, want)


@wp.kernel
def count_group_free_neighbors(grid: wp.uint64, x: wp.array(dtype=wp.vec3), r: float, count: wp.array(dtype=int)):
    i = wp.tid()
    c = int(0)
    for j in wp.hash_grid_query(grid, x[i], r):
        c += 1
    count[i] = c


@pytest.mark.parametrize("dim", [1, 3, 257])
def test_hash_grid_radix_pass_counts(dim):
    """1 cell: one radix pass (odd: starts in the scratch buffers); 27 cells: one; 257^3 = 17M cells: four
    passes (even: starts in the final buffers)."""
    pts = rng.random((3000, 3)).astype(np.float32)
    g = geometry.HashGrid(dim, dim, dim)
    assert g._radix_passes == {1: 1, 3: 1, 257: 4}[dim]
    for got, want in zip(_metal_counts(g, pts, 0.05), _cpu_counts(dim, pts, 0.05)):
        np.testing.assert_array_equal(got, want)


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


# ---------------------------------------------------------------- Mesh / Bvh
def _sphere_mesh(n_lat=24, n_lon=48):
    """A closed UV sphere of radius 1 (consistent outward winding)."""
    verts = [(0.0, 0.0, 1.0)]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            verts.append((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
    verts.append((0.0, 0.0, -1.0))
    tris, ring = [], lambda i, j: 1 + (i - 1) * n_lon + (j % n_lon)
    for j in range(n_lon):
        tris.append((0, ring(1, j), ring(1, j + 1)))
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)
            tris += [(a, c, b), (b, c, d)]
    last = len(verts) - 1
    for j in range(n_lon):
        tris.append((last, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)))
    return np.array(verts, np.float32), np.array(tris, np.int32).reshape(-1)


@wp.kernel
def mesh_queries(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3),
                 closest: wp.array(dtype=wp.vec3), face: wp.array(dtype=int), sign: wp.array(dtype=float),
                 ray_t: wp.array(dtype=float), ray_face: wp.array(dtype=int), aabb_count: wp.array(dtype=int),
                 winding: wp.array(dtype=float)):
    i = wp.tid()
    p = q[i]
    r = wp.mesh_query_point_no_sign(mesh, p, 10.0)
    if r.result:
        closest[i] = wp.mesh_eval_position(mesh, r.face, r.u, r.v)
        face[i] = r.face
    s = wp.mesh_query_point(mesh, p, 10.0)
    if s.result:
        sign[i] = s.sign
    w = wp.mesh_query_point_sign_winding_number(mesh, p, 10.0, 2.0, 0.5)
    if w.result:
        winding[i] = w.sign
    h = wp.mesh_query_ray(mesh, p, dirs[i], 100.0)
    ray_t[i] = -1.0
    ray_face[i] = -1
    if h.result:
        ray_t[i] = h.t
        ray_face[i] = h.face
    c = int(0)
    fi = int(0)
    qa = wp.mesh_query_aabb(mesh, p - wp.vec3(0.3), p + wp.vec3(0.3))
    while wp.mesh_query_aabb_next(qa, fi):
        c += 1
    aabb_count[i] = c


def _run_mesh_queries(mesh_id, q, dirs, backend):
    n = len(q)
    if backend == "cpu":
        mk = lambda dt: wp.zeros(n, dtype=dt, device="cpu")
        arrs = [_cpu(q, wp.vec3), _cpu(dirs, wp.vec3), mk(wp.vec3), mk(int), mk(float), mk(float), mk(int), mk(int), mk(float)]
        wp.launch(mesh_queries, n, [mesh_id, *arrs], device="cpu")
    else:
        mk = lambda dt: wm.zeros(n, dt)
        arrs = [wm.from_numpy(q, wp.vec3), wm.from_numpy(dirs, wp.vec3), mk(wp.vec3), mk(wp.int32), mk(wp.float32),
                mk(wp.float32), mk(wp.int32), mk(wp.int32), mk(wp.float32)]
        wm.launch(mesh_queries, n, [mesh_id, *arrs])
        wm.synchronize()
    return [a.numpy() for a in arrs[2:]]


def test_mesh_queries_match_cpu():
    verts, idx = _sphere_mesh()
    n = 4000
    q = (rng.standard_normal((n, 3)) * 0.9).astype(np.float32)
    dirs = rng.standard_normal((n, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    cpu_mesh = wp.Mesh(points=_cpu(verts, wp.vec3), indices=_cpu(idx, wp.int32), support_winding_number=True)
    m = geometry.Mesh(points=wm.from_numpy(verts, wp.vec3), indices=wm.from_numpy(idx, wp.int32),
                      support_winding_number=True)
    c = _run_mesh_queries(cpu_mesh.id, q, dirs, "cpu")
    g = _run_mesh_queries(m.id, q, dirs, "metal")
    names = ["closest", "face", "sign", "ray_t", "ray_face", "aabb_count", "winding"]
    for name, a, b in zip(names, g, c):
        if name == "face":
            continue  # closest points on shared edges/vertices tie between faces; distances are checked below
        if name in ("ray_face", "aabb_count", "sign", "winding"):
            mism = np.mean(a != b)
            assert mism < 2e-3, f"{name}: {mism:.4f} of queries differ"  # ties between faces at shared edges
        elif name == "closest":  # near-ties pick a different but equally close point: compare distances
            np.testing.assert_allclose(np.linalg.norm(a - q, axis=1), np.linalg.norm(b - q, axis=1), atol=2e-5)
            assert np.mean(np.abs(a - b).max(1) > 1e-4) < 5e-3
        else:
            np.testing.assert_allclose(a, b, atol=1e-4, err_msg=name)
    inside = np.linalg.norm(q, axis=1) < 0.99
    assert np.all(g[2][inside] < 0) and np.all(g[2][np.linalg.norm(q, axis=1) > 1.01] > 0)


def test_mesh_refit_after_gpu_move():
    verts, idx = _sphere_mesh(8, 16)
    pts = wm.from_numpy(verts, wp.vec3)
    m = geometry.Mesh(points=pts, indices=wm.from_numpy(idx, wp.int32))
    pts.numpy()[...] = verts * 2.0  # move the surface (host write into shared memory)
    m.refit()
    q = np.array([[0.0, 0.0, 0.0]], np.float32)
    d = np.array([[1.0, 0.0, 0.0]], np.float32)
    out = _run_mesh_queries(m.id, q, d, "metal")
    assert abs(out[3][0] - 2.0) < 0.05  # the ray now hits the radius-2 sphere


def test_mesh_id_stable_across_refit():
    """Ids stored in tables (arrays of structs, keep_resident) must keep working after a refit."""
    verts, idx = _sphere_mesh(8, 16)
    pts = wm.from_numpy(verts, wp.vec3)
    m = geometry.Mesh(points=pts, indices=wm.from_numpy(idx, wp.int32))
    first, desc = m.id, m._desc
    pts.numpy()[...] = verts * 2.0
    m.refit()
    m.refit()
    assert m._desc is desc and m.id == first  # same descriptor buffer, rewritten in place
    out = _run_mesh_queries(first, np.zeros((1, 3), np.float32), np.array([[1.0, 0.0, 0.0]], np.float32), "metal")
    assert abs(out[3][0] - 2.0) < 0.05  # the old id sees the refit surface


@wp.kernel
def bvh_queries(bvh: wp.uint64, lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
                o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3),
                aabb_count: wp.array(dtype=int), ray_count: wp.array(dtype=int)):
    i = wp.tid()
    c = int(0)
    b = int(0)
    qa = wp.bvh_query_aabb(bvh, lo[i], hi[i])
    while wp.bvh_query_next(qa, b):
        c += 1
    aabb_count[i] = c
    r = int(0)
    qr = wp.bvh_query_ray(bvh, o[i], d[i])
    while wp.bvh_query_next(qr, b):
        r += 1
    ray_count[i] = r


def test_bvh_queries_match_cpu():
    nb, nq = 3000, 2000
    c = rng.random((nb, 3)).astype(np.float32)
    lowers, uppers = c - 0.02, c + 0.02
    qlo = rng.random((nq, 3)).astype(np.float32)
    qhi = qlo + 0.1
    o = rng.random((nq, 3)).astype(np.float32)
    d = rng.standard_normal((nq, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    cb = wp.Bvh(_cpu(lowers, wp.vec3), _cpu(uppers, wp.vec3))
    ca, cr = wp.zeros(nq, dtype=int, device="cpu"), wp.zeros(nq, dtype=int, device="cpu")
    wp.launch(bvh_queries, nq, [cb.id, _cpu(qlo, wp.vec3), _cpu(qhi, wp.vec3), _cpu(o, wp.vec3), _cpu(d, wp.vec3), ca, cr],
              device="cpu")

    mb = geometry.Bvh(wm.from_numpy(lowers, wp.vec3), wm.from_numpy(uppers, wp.vec3))
    ga, gr = wm.zeros(nq, wp.int32), wm.zeros(nq, wp.int32)
    wm.launch(bvh_queries, nq, [mb.id, wm.from_numpy(qlo, wp.vec3), wm.from_numpy(qhi, wp.vec3),
                                wm.from_numpy(o, wp.vec3), wm.from_numpy(d, wp.vec3), ga, gr])
    wm.synchronize()
    np.testing.assert_array_equal(ga.numpy(), ca.numpy())
    np.testing.assert_array_equal(gr.numpy(), cr.numpy())
    brute = ((lowers[None] <= qhi[:, None]) & (uppers[None] >= qlo[:, None])).all(-1).sum(1)
    np.testing.assert_array_equal(ga.numpy(), brute)


def test_install_routes_mesh_and_bvh():
    verts, idx = _sphere_mesh(6, 12)
    wm.install()
    try:
        m = wp.Mesh(points=wm.from_numpy(verts, wp.vec3), indices=wm.from_numpy(idx, wp.int32), device="metal")
        assert isinstance(m, geometry.Mesh)
        b = wp.Bvh(wm.from_numpy(verts, wp.vec3), wm.from_numpy(verts + 0.1, wp.vec3), device="metal")
        assert isinstance(b, geometry.Bvh)
        cm = wp.Mesh(points=_cpu(verts, wp.vec3), indices=_cpu(idx, wp.int32))
        assert isinstance(cm, wp.Mesh) and cm.id
    finally:
        wm.uninstall()


@wp.kernel
def ray_table(meshes: wp.array(dtype=wp.uint64), which: wp.array(dtype=int), o: wp.array(dtype=wp.vec3),
              d: wp.array(dtype=wp.vec3), t: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(meshes[which[i]], o[i], d[i], 100.0)
    t[i] = wp.where(q.result, q.t, -1.0)


@wp.kernel
def ray_one(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), t: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, o[i], d[i], 100.0)
    t[i] = wp.where(q.result, q.t, -1.0)


def _box_mesh(scale):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32) * scale
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32).reshape(-1)
    return v, f


def test_mesh_ids_in_an_array_need_keep_resident():
    """Kernels that find meshes through an array of ids (instanced rendering) can't be seen by argument
    packing; keep_resident makes their buffers resident for every launch. A wp.uint64 id argument works
    like an int one."""
    n = 64
    o = (rng.random((n, 3)) * 2 - 1).astype(np.float32) * 0.2 + np.array([0, 0, -5], np.float32)
    d = np.tile(np.array([0, 0, 1], np.float32), (n, 1))
    which = (np.arange(n) % 2).astype(np.int32)
    cpu_meshes = [wp.Mesh(wp.array(v, dtype=wp.vec3, device="cpu"), wp.array(f, dtype=int, device="cpu"))
                  for v, f in (_box_mesh(1.0), _box_mesh(2.0))]
    tc = wp.zeros(n, dtype=float, device="cpu")
    wp.launch(ray_table, n, [wp.array(np.array([m.id for m in cpu_meshes], np.uint64), dtype=wp.uint64, device="cpu"),
                             wp.array(which, dtype=int, device="cpu"), wp.array(o, dtype=wp.vec3, device="cpu"),
                             wp.array(d, dtype=wp.vec3, device="cpu"), tc], device="cpu")
    meshes = [geometry.Mesh(wm.from_numpy(v, wp.vec3), wm.from_numpy(f, wp.int32)) for v, f in (_box_mesh(1.0), _box_mesh(2.0))]
    wm.keep_resident(*meshes)
    try:
        tm = wm.zeros(n, wp.float32)
        wm.launch(ray_table, n, [wm.from_numpy(np.array([m.id for m in meshes], np.uint64), wp.uint64),
                                 wm.from_numpy(which, wp.int32), wm.from_numpy(o, wp.vec3), wm.from_numpy(d, wp.vec3), tm])
        wm.synchronize()
        np.testing.assert_allclose(tm.numpy(), tc.numpy(), atol=1e-5)
        assert (tm.numpy() > 0).all()
    finally:
        wm.runtime.release_resident(*meshes)
    t1 = wm.zeros(n, wp.float32)
    wm.launch(ray_one, n, [wp.uint64(meshes[1].id), wm.from_numpy(o, wp.vec3), wm.from_numpy(d, wp.vec3), t1])
    wm.synchronize()
    np.testing.assert_allclose(t1.numpy(), -2.0 - o[:, 2], atol=1e-4)  # up +z from z0 to the box face at z = -2
