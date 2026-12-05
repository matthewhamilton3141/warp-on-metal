"""Warp language coverage on Metal: every kernel in coverage_kernels.py runs on Warp's CPU backend and
on the Apple GPU with the same inputs, and every array (inputs and outputs) must match afterwards."""

import numpy as np
import pytest
import warp as wp

import coverage_kernels as ck
import warp_metal as wm

N = 257  # not a multiple of the threadgroup size


def rng():
    return np.random.default_rng(7)


def launch_both(kernel, dim, *args):
    """args: (numpy array, dtype) pairs become a CPU array and a Metal array; anything else is passed as is."""
    cpu, mtl = [], []
    for a in args:
        if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], np.ndarray):
            c = wp.array(a[0], dtype=a[1], device="cpu")
            m = wm.empty(c.shape, a[1])
            m.numpy()[...] = c.numpy()
            cpu.append(c)
            mtl.append(m)
        else:
            cpu.append(a)
            mtl.append(a)
    wp.launch(kernel, dim=dim, inputs=cpu, device="cpu")
    wm.launch(kernel, dim, mtl)
    wm.synchronize()
    return [(c.numpy(), m.numpy()) for c, m in zip(cpu, mtl) if isinstance(c, wp.array)]


def assert_match(pairs, rtol=1e-5, atol=1e-5):
    for k, (c, m) in enumerate(pairs):
        if np.issubdtype(c.dtype, np.floating):
            np.testing.assert_allclose(m, c, rtol=rtol, atol=atol, err_msg=f"array arg #{k}")
        else:
            np.testing.assert_array_equal(m, c, err_msg=f"array arg #{k}")


def f32(*shape, lo=-1.0, hi=1.0):
    return rng().uniform(lo, hi, shape).astype(np.float32)


def zeros(*shape, dtype=np.float32):
    return np.zeros(shape, dtype)


def unit_quats(n, seed=0):
    q = np.random.default_rng(seed).standard_normal((n, 4)).astype(np.float32)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ----------------------------------------------------------------------------- 1. scalars

def test_scalar_float():
    x = f32(N, lo=-2.0, hi=2.0)
    y = np.random.default_rng(3).uniform(0.1, 2.0, N).astype(np.float32)
    pairs = launch_both(ck.scalar_float, N, (x, float), (y, float), (zeros(N, 40), float))
    assert_match(pairs, rtol=2e-5, atol=2e-5)


def test_scalar_int():
    r = np.random.default_rng(4)
    x = r.integers(-50, 50, N).astype(np.int32)
    y = r.integers(1, 9, N).astype(np.int32) * r.choice([-1, 1], N).astype(np.int32)
    assert_match(launch_both(ck.scalar_int, N, (x, int), (y, int), (zeros(N, 17, dtype=np.int32), int)))


# ----------------------------------------------------------------------------- 2-5. vector/matrix/quat/spatial

def test_vec_ops():
    pairs = launch_both(ck.vec_ops, N, (f32(N, 3), wp.vec3), (f32(N, 3) * 0.5, wp.vec3), (f32(N, 4), wp.vec4),
                        (zeros(N, 8), float), (zeros(N, 9, 3), wp.vec3), (zeros(N, 4), wp.vec4),
                        (zeros(N, 2), wp.vec2), (zeros(N, 3, dtype=np.int32), wp.vec3i))
    assert_match(pairs)


def test_mat_ops():
    pairs = launch_both(ck.mat_ops, N, (f32(N, 3, 3), wp.mat33), (f32(N, 3), wp.vec3), (f32(N, 2, 2), wp.mat22),
                        (f32(N, 4, 4), wp.mat44), (zeros(N, 8, 3, 3), wp.mat33), (zeros(N, 4, 3), wp.vec3),
                        (zeros(N, 4), float), (zeros(N, 2, 2), wp.mat22), (zeros(N, 4, 4), wp.mat44))
    assert_match(pairs, rtol=1e-4, atol=1e-4)


def test_quat_ops():
    pairs = launch_both(ck.quat_ops, N, (unit_quats(N, 1), wp.quat), (unit_quats(N, 2), wp.quat),
                        (f32(N, 3), wp.vec3), (zeros(N, 8, 4), wp.quat), (zeros(N, 3, 3), wp.vec3),
                        (zeros(N, 3, 3), wp.mat33))
    assert_match(pairs, rtol=1e-4, atol=1e-4)


def test_transform_ops():
    pairs = launch_both(ck.transform_ops, N, (f32(N, 3), wp.vec3), (unit_quats(N, 3), wp.quat), (f32(N, 3), wp.vec3),
                        (zeros(N, 3, 7), wp.transform), (zeros(N, 4, 3), wp.vec3))
    assert_match(pairs, rtol=1e-4, atol=1e-4)


def test_spatial_ops():
    pairs = launch_both(ck.spatial_ops, N, (f32(N, 6), wp.spatial_vector), (f32(N, 6) * 2, wp.spatial_vector),
                        (f32(N, 3), wp.vec3), (unit_quats(N, 4), wp.quat),
                        (zeros(N, 6, 6), wp.spatial_vector), (zeros(N), float), (zeros(N, 2, 3), wp.vec3),
                        (zeros(N, 6, 6), wp.spatial_matrix))
    assert_match(pairs, rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------------------- 6-7. control flow, functions

def test_control_flow():
    n = np.arange(N, dtype=np.int32) % 13
    assert_match(launch_both(ck.control_flow, N, (n, int), (zeros(N, 7, dtype=np.int32), int)))


def test_functions():
    pairs = launch_both(ck.functions, N, (f32(N, lo=-2, hi=2), float), (f32(N, 3), wp.vec3), (zeros(N, 6), float))
    assert_match(pairs)


# ----------------------------------------------------------------------------- 8. launch shapes

def test_launch_2d():
    a = f32(37, 19)
    assert_match(launch_both(ck.launch_2d, (37, 19), (a, float), (zeros(37, 19), float)))


def test_launch_3d():
    a = f32(5, 7, 9)
    assert_match(launch_both(ck.launch_3d, (5, 7, 9), (a, float), (zeros(5, 7, 9), float)))


def test_launch_4d():
    assert_match(launch_both(ck.launch_4d, (2, 3, 4, 5), (zeros(2, 3, 4, 5, dtype=np.int32), int)))


# ----------------------------------------------------------------------------- 9. structs

def test_struct_arg():
    p = ck.Params()
    p.gain = 1.5
    p.offset = wp.vec3(0.1, -0.2, 0.3)
    p.count = 3
    p.rot = wp.mat33(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert_match(launch_both(ck.struct_arg, N, p, (f32(N, 3), wp.vec3), (zeros(N, 3), wp.vec3)))


def test_struct_local():
    assert_match(launch_both(ck.struct_local, N, (f32(N, 3), wp.vec3), (zeros(N, 3), wp.vec3)))


# ----------------------------------------------------------------------------- 10. constants, random, noise

def test_constants():
    assert_match(launch_both(ck.constants, N, (f32(N), float), (zeros(N, 3), wp.vec3)))


def test_random():
    # rand_init/randf/randi are integer hashes: bit-exact. randn goes through log/cos: tolerance.
    pairs = launch_both(ck.random, N, 1234, (zeros(N, 3), float), (zeros(N, dtype=np.int32), int))
    assert_match(pairs, rtol=1e-5, atol=1e-5)


def test_noise():
    pairs = launch_both(ck.noise, N, (f32(N, 3, lo=-4, hi=4), wp.vec3), (zeros(N, 2), float))
    assert_match(pairs, rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------------------- 11. atomics, small dtypes

def test_atomics_float():
    r = np.random.default_rng(5)
    x = r.uniform(-1, 1, 10_000).astype(np.float32)
    bins = r.integers(0, 8, 10_000).astype(np.int32)
    pairs = launch_both(ck.atomics_float, 10_000, (x, float), (bins, int), (zeros(8), float),
                        (np.full(8, 1e30, np.float32), float), (np.full(8, -1e30, np.float32), float), (zeros(8), float))
    assert_match(pairs, rtol=1e-4, atol=1e-3)  # float sums in a different order


def test_atomics_int():
    r = np.random.default_rng(6)
    x = r.integers(-1000, 1000, 10_000).astype(np.int32)
    bins = r.integers(0, 8, 10_000).astype(np.int32)
    pairs = launch_both(ck.atomics_int, 10_000, (x, int), (bins, int), (zeros(8, dtype=np.int32), int),
                        (np.full(8, 2**30, np.int32), int), (np.full(8, -2**30, np.int32), int))
    assert_match(pairs)


def test_atomics_vec():
    r = np.random.default_rng(8)
    x = r.uniform(-1, 1, (5000, 3)).astype(np.float32)
    bins = r.integers(0, 4, 5000).astype(np.int32)
    pairs = launch_both(ck.atomics_vec, 5000, (x, wp.vec3), (bins, int), (zeros(4, 3), wp.vec3), (zeros(4, 3), float))
    assert_match(pairs, rtol=1e-4, atol=1e-3)


def test_small_dtypes():
    a = np.arange(N, dtype=np.uint8)
    b = (np.arange(N, dtype=np.int64) - 100) * (1 << 33)
    pairs = launch_both(ck.small_dtypes, N, (a, wp.uint8), (b, wp.int64), (zeros(N, dtype=np.uint8), wp.uint8),
                        (zeros(N, dtype=np.int64), wp.int64))
    assert_match(pairs)


# ----------------------------------------------------------------------------- Newton (unmodified kernels)

def _cloth(n=12, seed=0):
    """A perturbed n x n cloth patch plus one particle above each quad, with springs, triangles, bending
    edges and tetrahedra built from the rest pose. Every force term is active."""
    r = np.random.default_rng(seed)
    g = np.array([[i * 0.1, 0.0, j * 0.1] for i in range(n) for j in range(n)], np.float32)
    idx = lambda i, j: i * n + j
    quads = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)) for i in range(n - 1) for j in range(n - 1)]
    tops = np.array([g[a] + [0.05, 0.1, 0.05] for a, _, _, _ in quads], np.float32)
    rest = np.concatenate([g, tops])
    springs = [(a, b) for a, b, c, d in quads] + [(a, d) for a, b, c, d in quads]
    tris = [(a, b, c) for a, b, c, d in quads] + [(a, c, d) for a, b, c, d in quads]
    bend = [(b, d, a, c) for a, b, c, d in quads]  # edge a-c shared by triangles (a,b,c) and (a,c,d)
    tets = [(a, b, d, len(g) + q) for q, (a, b, c, d) in enumerate(quads)]

    def inv2(t):
        p = rest[list(t)][:, [0, 2]]
        return np.linalg.inv(np.stack([p[1] - p[0], p[2] - p[0]], axis=1))

    def inv3(t):
        p = rest[list(t)]
        return np.linalg.inv(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=1))

    x = rest + r.normal(0, 0.01, rest.shape).astype(np.float32)
    v = r.normal(0, 0.1, rest.shape).astype(np.float32)
    s_idx = np.array(springs, np.int32)
    return dict(
        x=x, v=v,
        springs=s_idx.reshape(-1),
        spring_rest=np.linalg.norm(rest[s_idx[:, 0]] - rest[s_idx[:, 1]], axis=1).astype(np.float32),
        spring_ke=np.full(len(springs), 1e3, np.float32), spring_kd=np.full(len(springs), 1.0, np.float32),
        tris=np.array(tris, np.int32), tri_pose=np.array([inv2(t) for t in tris], np.float32),
        tri_act=np.zeros(len(tris), np.float32),
        tri_mat=np.tile(np.array([[1e3, 1e3, 1.0, 0.1, 0.1]], np.float32), (len(tris), 1)),
        bend=np.array(bend, np.int32), bend_rest=np.zeros(len(bend), np.float32),
        bend_props=np.tile(np.array([[10.0, 0.1]], np.float32), (len(bend), 1)),
        tets=np.array(tets, np.int32), tet_pose=np.array([inv3(t) for t in tets], np.float32),
        tet_act=np.zeros(len(tets), np.float32),
        tet_mat=np.tile(np.array([[1e3, 1e3, 1.0]], np.float32), (len(tets), 1)),
    )


def _assert_forces(pairs):
    c, m = pairs[-1]  # force accumulator: atomics sum in a different order on the GPU
    scale = float(np.abs(c).max())
    assert scale > 0
    np.testing.assert_allclose(m, c, rtol=1e-4, atol=1e-4 * scale)
    assert_match(pairs[:-1])  # inputs untouched


def test_newton_cloth_kernels():
    kp = pytest.importorskip("newton._src.solvers.semi_implicit.kernels_particle")
    d = _cloth()
    P = len(d["x"])
    xv = lambda: [(d["x"], wp.vec3), (d["v"], wp.vec3)]
    f = lambda: (zeros(P, 3), wp.vec3)
    _assert_forces(launch_both(kp.eval_spring, len(d["spring_rest"]), *xv(), (d["springs"], int),
                               (d["spring_rest"], float), (d["spring_ke"], float), (d["spring_kd"], float), f()))
    _assert_forces(launch_both(kp.eval_triangle, len(d["tris"]), *xv(), (d["tris"], int), (d["tri_pose"], wp.mat22),
                               (d["tri_act"], float), (d["tri_mat"], float), f()))
    _assert_forces(launch_both(kp.eval_bending, len(d["bend"]), *xv(), (d["bend"], int), (d["bend_rest"], float),
                               (d["bend_props"], float), f()))
    _assert_forces(launch_both(kp.eval_tetrahedra, len(d["tets"]), *xv(), (d["tets"], int), (d["tet_pose"], wp.mat33),
                               (d["tet_act"], float), (d["tet_mat"], float), f()))


# ----------------------------------------------------------------------------- 12. views, in-place components, svd, fp64

def test_row_views():
    assert_match(launch_both(ck.row_views, 37, (f32(37, 11), float), (zeros(37), float)))


def test_inplace_components():
    assert_match(launch_both(ck.inplace_components, N, (f32(N, 3), wp.vec3), (f32(N, 3, 3), wp.mat33)))


def test_decompositions():
    a = f32(N, 3, 3) + np.eye(3, dtype=np.float32)
    pairs = launch_both(ck.decompositions, N, (a, wp.mat33), (zeros(N, 2, 3, 3), wp.mat33), (zeros(N, 1, 3), wp.vec3),
                        (zeros(N, 1), float))
    assert_match(pairs, rtol=1e-3, atol=1e-3)  # iterative Jacobi sweeps: rounding differs slightly
    np.testing.assert_allclose(pairs[1][1][:, 0], a, atol=1e-3)  # and the SVD really reconstructs A


def test_fp64_locals_run_in_fp32():
    with pytest.warns(RuntimeWarning, match="fp64"):
        pairs = launch_both(ck.fp64_locals, N, (f32(N, lo=-2, hi=2), float), (zeros(N), float))
    assert_match(pairs, rtol=1e-5, atol=1e-4)


def test_fp64_arrays_are_refused():
    x = wm.empty(4, wp.float64)
    with pytest.raises(NotImplementedError, match="float64"):
        wm.launch(ck.fp64_param, 4, [x, wm.zeros(4, wp.float32)])
