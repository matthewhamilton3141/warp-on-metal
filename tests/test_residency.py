"""keep_resident is reference-counted: two owners of one mesh (a simulation that queries it through an id
table, a renderer that draws it) must not drop each other's registration. With the old set-based version the
renderer's release made the simulation's next mesh-table query read non-resident memory and hang the GPU."""

import numpy as np
import warp as wp

import warp_metal as wm
from warp_metal import geometry

wp.config.quiet = True


@wp.kernel
def closest_via_table(ids: wp.array(dtype=wp.uint64), p: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(ids[0], p[i], 10.0)
    out[i] = -1.0
    if q.result:
        out[i] = wp.length(wp.mesh_eval_position(ids[0], q.face, q.u, q.v) - p[i])


def _box():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32) - 0.5
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)
    return geometry.Mesh(points=wm.from_numpy(v, wp.vec3), indices=wm.from_numpy(f.ravel(), wp.int32))


def test_refcount():
    m = _box()
    assert wm.resident_count(m) == 0
    wm.keep_resident(m)            # owner 1 (simulation)
    wm.keep_resident(m)            # owner 2 (renderer)
    wm.release_resident(m)         # owner 2 done
    assert wm.resident_count(m) == 1
    wm.release_resident(m)
    wm.release_resident(m)         # over-release is a no-op
    assert wm.resident_count(m) == 0


def test_table_query_survives_other_owners_release():
    m = _box()
    ids = wm.from_numpy(np.array([m.id], np.uint64), wp.uint64)
    p = wm.from_numpy(np.array([[2.0, 0, 0], [0, 0, 3.0]], np.float32), wp.vec3)
    out = wm.zeros(2, wp.float32)
    wm.keep_resident(m)                                   # the simulation's registration
    wm.keep_resident(m); wm.release_resident(m)           # a renderer draws the same mesh
    wm.launch(closest_via_table, 2, [ids, p, out])
    wm.synchronize()
    np.testing.assert_allclose(out.numpy(), [1.5, 2.5], atol=1e-5)
    wm.release_resident(m)
