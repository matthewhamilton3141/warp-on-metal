"""warp_metal runtime: async ordering, multi-dim launches, structs/views, memory, device integration.

Every kernel result is checked against Warp's CPU backend (or numpy where that is the same thing).
"""
import gc
import re

import numpy as np
import pytest
import warp as wp

import warp_metal as wm
from warp_metal import runtime as rt
from warp_metal.codegen import cuda_source, to_msl


# ---------------------------------------------------------------- kernels
@wp.kernel
def add_one(x: wp.array(dtype=float)):
    i = wp.tid()
    x[i] = x[i] + 1.0


@wp.kernel
def shift(src: wp.array(dtype=float), dst: wp.array(dtype=float)):
    i = wp.tid()
    n = src.shape[0]
    dst[i] = src[(i + 1) % n] + 1.0


@wp.kernel
def scale(x: wp.array(dtype=float), s: float):
    i = wp.tid()
    x[i] = x[i] * s


@wp.kernel
def scale2d(x: wp.array2d(dtype=float), s: float):
    i, j = wp.tid()
    x[i, j] = x[i, j] * s + float(i * 100 + j)


@wp.kernel
def tid2(out: wp.array2d(dtype=int)):
    i, j = wp.tid()
    out[i, j] = i * 1000 + j


@wp.kernel
def tid3(out: wp.array3d(dtype=int)):
    i, j, k = wp.tid()
    out[i, j, k] = i * 10000 + j * 100 + k


@wp.kernel
def tid4(out: wp.array4d(dtype=int)):
    i, j, k, l = wp.tid()
    out[i, j, k, l] = i * 1000000 + j * 10000 + k * 100 + l


@wp.struct
class Params:
    k: float
    offset: wp.vec3


@wp.struct
class State:
    pos: wp.array(dtype=wp.vec3)
    vel: wp.array(dtype=wp.vec3)
    params: Params


@wp.struct
class World:
    state: State
    mass: wp.array(dtype=float)


@wp.kernel
def step_state(s: State, dt: float):
    i = wp.tid()
    s.pos[i] = s.pos[i] + s.vel[i] * (dt * s.params.k) + s.params.offset


@wp.kernel
def step_world(w: World):
    i = wp.tid()
    w.state.pos[i] = w.state.pos[i] * w.mass[i]


@wp.func
def _state_drift(s: State, i: int) -> wp.vec3:  # reads only: codegen passes `s` by reference
    return s.vel[i] * s.params.k + s.params.offset


@wp.func
def _bump_k(s: State, dk: float) -> float:  # writes its own copy: must stay by value
    s.params.k = s.params.k + dk
    return s.params.k


@wp.kernel
def struct_param_refs(s: State, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    bumped = _bump_k(s, 10.0)
    out[i] = _state_drift(s, i) + wp.vec3(bumped, s.params.k, 0.0)


@wp.kernel
def gather_indexed(x: wp.indexedarray(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = x[i] * 2.0


rng = np.random.default_rng(7)


def cpu(a, dtype):
    return wp.array(a, dtype=dtype, device="cpu")


# ---------------------------------------------------------------- 1. async ordering
def test_dependent_chain_1000():
    n = 1 << 16
    x = wm.zeros(n, wp.float32)
    for _ in range(1000):  # crosses several auto-flush boundaries
        wm.launch(add_one, n, [x])
    wm.synchronize()
    assert (x.numpy() == 1000).all()


def test_ping_pong_between_buffers():
    n = 4099
    p, q = wm.zeros(n, wp.float32), wm.zeros(n, wp.float32)
    for k in range(301):
        wm.launch(shift, n, [p, q] if k % 2 == 0 else [q, p])
    wm.synchronize()
    assert (q.numpy() == 301).all()


def test_launch_is_async_and_numpy_syncs():
    n = 1 << 20
    x = wm.zeros(n, wp.float32)
    for _ in range(50):
        wm.launch(add_one, n, [x])
    assert rt._stream.busy  # nothing waited yet
    assert (x.numpy() == 50).all()  # .numpy() synchronizes first
    assert not rt._stream.busy


def test_list_and_asarray_sync():
    x = wm.zeros(8, wp.float32)
    wm.launch(add_one, 8, [x])
    assert x.list() == [1.0] * 8
    wm.launch(add_one, 8, [x])
    assert (np.asarray(x) == 2).all()


def test_empty_launch_and_double_sync():
    x = wm.zeros(4, wp.float32)
    wm.launch(add_one, 0, [x])
    wm.synchronize()
    wm.synchronize()
    assert (x.numpy() == 0).all()


def test_wrong_arg_count():
    with pytest.raises(TypeError):
        wm.launch(add_one, 4, [])


def test_non_metal_array_rejected():
    with pytest.raises(ValueError, match="not backed by a Metal buffer"):
        wm.launch(add_one, 4, [wp.zeros(4, dtype=float, device="cpu")])


# ---------------------------------------------------------------- 2. multi-dim launches
@pytest.mark.parametrize("block", [1, 64, 256, 1024])
def test_tid_2d(block):
    shape = (7, 13)
    m = wm.zeros(shape, wp.int32)
    c = wp.zeros(shape, dtype=int, device="cpu")
    wm.launch(tid2, shape, [m], block_dim=block)
    wp.launch(tid2, dim=shape, inputs=[c], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())


def test_tid_3d():
    shape = (3, 5, 7)
    m, c = wm.zeros(shape, wp.int32), wp.zeros(shape, dtype=int, device="cpu")
    wm.launch(tid3, shape, [m], block_dim=64)
    wp.launch(tid3, dim=shape, inputs=[c], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())


def test_tid_4d():
    shape = (2, 3, 5, 7)
    m, c = wm.zeros(shape, wp.int32), wp.zeros(shape, dtype=int, device="cpu")
    wm.launch(tid4, shape, [m], block_dim=32)
    wp.launch(tid4, dim=shape, inputs=[c], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())


def test_tid_2d_large_odd():
    shape = (1023, 517)
    m, c = wm.zeros(shape, wp.int32), wp.zeros(shape, dtype=int, device="cpu")
    wm.launch(tid2, list(shape), [m])  # list dims accepted like Warp
    wp.launch(tid2, dim=shape, inputs=[c], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())


# ---------------------------------------------------------------- 3. structs and views
def _state(alloc, pos, vel, k, off):
    s = State()
    s.pos, s.vel = alloc(pos, wp.vec3), alloc(vel, wp.vec3)
    s.params = Params()
    s.params.k, s.params.offset = k, wp.vec3(*off)
    return s


def test_struct_with_arrays_and_nested_struct():
    n = 1000
    pos, vel = rng.random((n, 3), dtype=np.float32), rng.random((n, 3), dtype=np.float32)
    sc, sm = _state(cpu, pos, vel, 2.0, (0.1, 0.2, 0.3)), _state(wm.from_numpy, pos, vel, 2.0, (0.1, 0.2, 0.3))
    for _ in range(3):
        wp.launch(step_state, dim=n, inputs=[sc, 0.5], device="cpu")
        wm.launch(step_state, n, [sm, 0.5])
    np.testing.assert_allclose(sm.pos.numpy(), sc.pos.numpy(), rtol=1e-6)


def test_struct_nested_with_arrays_two_levels():
    n = 257
    pos, vel, mass = rng.random((n, 3), dtype=np.float32), np.zeros((n, 3), np.float32), rng.random(n, dtype=np.float32)
    wc, wmw = World(), World()
    wc.state, wmw.state = _state(cpu, pos, vel, 1.0, (0, 0, 0)), _state(wm.from_numpy, pos, vel, 1.0, (0, 0, 0))
    wc.mass, wmw.mass = cpu(mass, float), wm.from_numpy(mass, wp.float32)
    wp.launch(step_world, dim=n, inputs=[wc], device="cpu")
    wm.launch(step_world, n, [wmw])
    np.testing.assert_allclose(wmw.state.pos.numpy(), wc.state.pos.numpy(), rtol=1e-6)


def test_struct_does_not_mutate_warp_descriptor():
    n = 16
    s = _state(wm.from_numpy, np.zeros((n, 3), np.float32), np.ones((n, 3), np.float32), 1.0, (0, 0, 0))
    before = s.pos.ptr
    wm.launch(step_state, n, [s, 1.0])
    wm.launch(step_state, n, [s, 1.0])  # second launch would fail if the cached ctype had GPU addresses
    assert s.pos.ptr == before
    assert (s.pos.numpy() == 2).all()


def test_struct_params_by_reference_only_when_read_only():
    n = 64
    pos, vel = rng.random((n, 3), dtype=np.float32), rng.random((n, 3), dtype=np.float32)
    sc, sm = _state(cpu, pos, vel, 2.0, (0.1, 0.2, 0.3)), _state(wm.from_numpy, pos, vel, 2.0, (0.1, 0.2, 0.3))
    oc, om = wp.zeros(n, dtype=wp.vec3, device="cpu"), wm.zeros(n, wp.vec3)
    wp.launch(struct_param_refs, dim=n, inputs=[sc, oc], device="cpu")
    wm.launch(struct_param_refs, n, [sm, om])
    np.testing.assert_allclose(om.numpy(), oc.numpy(), rtol=1e-6)
    # _bump_k changed its own copy (k + 10 = 12), not the caller's struct (k stays 2)
    np.testing.assert_allclose(om.numpy()[:, 0], vel[:, 0] * 2.0 + 0.1 + 12.0, rtol=1e-6)
    np.testing.assert_allclose(om.numpy()[:, 1], vel[:, 1] * 2.0 + 0.2 + 2.0, rtol=1e-6)
    msl, _ = to_msl(cuda_source(struct_param_refs), rt.HEADER)
    sig = lambda fn: re.search(rf" {fn}_\d+\(\n\s+(.*?),", msl).group(1)
    assert "thread&" in sig("_state_drift") and "thread&" not in sig("_bump_k")


@pytest.mark.parametrize("sl", [slice(1, None), slice(None, None, 2), slice(3, 50, 3), slice(None, -5)])
def test_1d_views(sl):
    base = rng.random(101).astype(np.float32)
    m = wm.from_numpy(base, wp.float32)
    c = cpu(base, float)
    wm.launch(scale, m[sl].shape[0], [m[sl], 3.0])
    wp.launch(scale, dim=c[sl].shape[0], inputs=[c[sl], 3.0], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())  # untouched elements stay untouched too


@pytest.mark.parametrize("sl", [(slice(1, 3), slice(2, None)), (slice(None), slice(None, None, 2)), (slice(None, None, 3), slice(1, -1))])
def test_2d_views(sl):
    base = rng.random((9, 11)).astype(np.float32)
    m, c = wm.from_numpy(base, wp.float32), cpu(base, float)
    vm, vc = m[sl], c[sl]
    wm.launch(scale2d, vm.shape, [vm, -2.0])
    wp.launch(scale2d, dim=vc.shape, inputs=[vc, -2.0], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())


def test_2d_column_and_row_views():
    base = rng.random((6, 5)).astype(np.float32)
    m, c = wm.from_numpy(base, wp.float32), cpu(base, float)
    for idx in ((slice(None), 1), (2, slice(None))):
        wm.launch(scale, m[idx].shape[0], [m[idx], 5.0])
        wp.launch(scale, dim=c[idx].shape[0], inputs=[c[idx], 5.0], device="cpu")
    np.testing.assert_array_equal(m.numpy(), c.numpy())


def test_indexed_array():
    data = rng.random(50).astype(np.float32)
    idx = np.array([3, 1, 49, 0, 7], np.int32)
    m = wp.indexedarray(wm.from_numpy(data, wp.float32), [wm.from_numpy(idx, wp.int32)])
    c = wp.indexedarray(cpu(data, float), [cpu(idx, wp.int32)])
    om, oc = wm.zeros(len(idx), wp.float32), wp.zeros(len(idx), dtype=float, device="cpu")
    wm.launch(gather_indexed, len(idx), [m, om])
    wp.launch(gather_indexed, dim=len(idx), inputs=[c, oc], device="cpu")
    np.testing.assert_array_equal(om.numpy(), oc.numpy())


# ---------------------------------------------------------------- 4. memory
def test_buffers_released_with_array():
    gc.collect()
    wm.synchronize()
    before = rt._live_allocations()
    arrs = [wm.zeros(1000, wp.float32) for _ in range(100)]
    assert rt._live_allocations() == before + 100
    del arrs
    gc.collect()
    assert rt._live_allocations() == before


def test_view_keeps_buffer_alive():
    parent = wm.from_numpy(np.arange(10, dtype=np.float32), wp.float32)
    view = parent[4:]
    del parent
    gc.collect()
    wm.launch(add_one, view.shape[0], [view])
    np.testing.assert_array_equal(view.numpy(), np.arange(4, 10) + 1)


def test_inflight_launch_survives_array_deletion():
    x = wm.zeros(1 << 20, wp.float32)
    for _ in range(20):
        wm.launch(add_one, x.shape[0], [x])
    del x
    gc.collect()
    wm.synchronize()  # must not fault: the stream holds the MTLBuffer until completion


def test_lookup_many_allocations():
    arrs = [wm.zeros(i + 1, wp.float32) for i in range(500)]
    for a in arrs[::37]:
        gpu, buf = rt._lookup(a.ptr)
        assert gpu == buf.gpuAddress()
        assert rt._lookup(a.ptr + a.shape[0] * 4 - 4) is not None


def test_full_clone_copy_and_shapes():
    f = wm.full((3, 4), 2.5, wp.float32)
    assert (f.numpy() == 2.5).all() and wm.is_metal_array(f)
    fv = wm.full(5, (1.0, 2.0, 3.0), wp.vec3)
    np.testing.assert_array_equal(fv.numpy(), np.tile([1, 2, 3], (5, 1)))
    fi = wm.full(4, 7, wp.int32)
    assert fi.numpy().tolist() == [7, 7, 7, 7]

    c = wp.array(rng.random((6, 3)).astype(np.float32), dtype=wp.vec3, device="cpu")
    m = wm.clone(c)
    assert wm.is_metal_array(m) and not wm.is_metal_array(c)
    np.testing.assert_array_equal(m.numpy(), c.numpy())

    mats = rng.random((4, 3, 3)).astype(np.float32)
    mm = wm.from_numpy(mats, wp.mat33)
    assert mm.shape == (4,)
    np.testing.assert_array_equal(mm.numpy(), mats)
    mm2 = wm.from_numpy(mats.reshape(4, 9), wp.mat33)
    np.testing.assert_array_equal(mm2.numpy(), mats)

    dst = wm.zeros(6, wp.vec3)
    wm.launch(add_one, 1, [wm.zeros(1, wp.float32)])  # pending work: copy must sync first
    wm.copy(dst, m)
    np.testing.assert_array_equal(dst.numpy(), c.numpy())


# ---------------------------------------------------------------- 5. device="metal"
def test_install_routes_device_metal():
    wm.install()
    try:
        x = wp.zeros(1000, dtype=float, device="metal")
        assert wm.is_metal_array(x)
        for _ in range(10):
            wp.launch(add_one, dim=1000, inputs=[x], device="metal")
        assert (x.numpy() == 10).all()

        y = wp.full(10, 3.0, dtype=float, device="metal")
        wp.launch(add_one, dim=10, inputs=[y], device="metal")
        wp.launch(add_one, dim=10, inputs=[y], device="cpu")  # CPU launch syncs the GPU first
        assert (y.numpy() == 5).all()

        z = wp.from_numpy(np.arange(6, dtype=np.float32), dtype=float, device="metal")
        assert wm.is_metal_array(z)
        assert wm.is_metal_array(wp.zeros_like(z, device="metal"))
        assert wm.is_metal_array(wp.clone(z, device="metal"))
        assert wm.is_metal_array(wp.empty(3, dtype=wp.vec3, device="metal"))

        c = wp.zeros(5, dtype=float, device="cpu")  # other devices untouched
        assert not wm.is_metal_array(c)
    finally:
        wm.uninstall()
    with pytest.raises(Exception):
        wp.zeros(3, dtype=float, device="metal")


# ---------------------------------------------------------------- 6. GPU fills
def test_zero_and_fill_are_stream_ordered():
    n = 1 << 16
    x = wm.zeros(n, wp.float32)
    for _ in range(5):
        wm.launch(add_one, n, [x])
    x.zero_()  # must land after the 5 launches...
    for _ in range(3):
        wm.launch(add_one, n, [x])  # ...and before these
    assert rt._stream.busy
    assert (x.numpy() == 3).all()
    x.fill_(2.5)
    wm.launch(add_one, n, [x])
    assert (x.numpy() == 3.5).all()


def test_fill_vector_and_view_fallback():
    v = wm.zeros(10, wp.vec3)
    v.fill_(wp.vec3(1.0, 2.0, 3.0))
    np.testing.assert_array_equal(v.numpy(), np.tile([1, 2, 3], (10, 1)))
    base = wm.from_numpy(np.arange(10, dtype=np.float32), wp.float32)
    base[::2].zero_()  # non-contiguous: falls back to the host path after syncing
    np.testing.assert_array_equal(base.numpy(), [0, 1, 0, 3, 0, 5, 0, 7, 0, 9])
    i = wm.zeros(7, wp.int32)
    i.fill_(-3)
    assert i.numpy().tolist() == [-3] * 7


# ---------------------------------------------------------------- in-kernel arrays (wp.zeros in kernels / funcs)
@wp.func
def _fx_push(buf: wp.array(dtype=wp.vec2), n: int, p: wp.vec2):
    buf[n] = p
    return n + 1


@wp.func
def _fx_sum_copy(b: wp.fixedarray(shape=(6,), dtype=wp.vec2)):
    # writes through a fixedarray parameter reach the caller's array, as on Warp's CPU backend
    s = float(0.0)
    for i in range(6):
        s += b[i][0]
        b[i] = wp.vec2(-100.0, -100.0)
    return s


@wp.func
def _fx_clip(seed: float):
    b = wp.zeros(shape=(10,), dtype=wp.vec2f)
    a = wp.array(ptr=b.ptr + wp.uint64(5 * 8), shape=(5,), dtype=wp.vec2f)  # aliases b[5:], as Newton's clipper does
    n = int(0)
    for i in range(4):
        n = _fx_push(b, n, wp.vec2(seed + float(i), 1.0))
    a[0] = wp.vec2(7.0, seed)
    s = float(0.0)
    for i in range(n):
        s += b[i][0]
    m = wp.empty(shape=(2, 3), dtype=float)  # 2-D, uninitialised: write before reading
    for i in range(2):
        for j in range(3):
            m[i, j] = float(i * 3 + j) * seed
    return s + b[5][0] + b[5][1] + m[1, 2]


@wp.kernel
def fixed_arrays(out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = _fx_clip(float(i))
    c = wp.zeros(shape=(6,), dtype=wp.vec2)
    for k in range(6):
        c[k] = wp.vec2(float(k), 0.0)
    out[i] += _fx_sum_copy(c) + c[5][0]  # the callee overwrote c: - 100


def test_in_kernel_arrays_match_cpu():
    n = 300
    oc = wp.zeros(n, dtype=float, device="cpu")
    wp.launch(fixed_arrays, n, [oc], device="cpu")
    om = wm.zeros(n, float)
    wm.launch(fixed_arrays, n, [om])
    wm.synchronize()
    np.testing.assert_allclose(om.numpy(), oc.numpy())


def test_gpu_copy_is_stream_ordered():
    a, b = wm.zeros(1000, float), wm.zeros(1000, float)
    wm.launch(add_one, 1000, [a])
    wm.copy(b, a)          # GPU copy, after add_one
    wm.launch(add_one, 1000, [a])
    wm.synchronize()
    np.testing.assert_array_equal(b.numpy(), 1.0)
    np.testing.assert_array_equal(a.numpy(), 2.0)
