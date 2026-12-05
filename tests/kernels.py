import warp as wp

@wp.kernel
def integrate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), g: wp.vec3, dt: float):
    i = wp.tid()
    v[i] = v[i] + g * dt
    x[i] = x[i] + v[i] * dt
    if x[i][1] < 0.0:
        x[i] = wp.vec3(x[i][0], 0.0, x[i][2])
        v[i] = wp.vec3(v[i][0], -0.5 * v[i][1], v[i][2])


@wp.func
def joint_tf(axis: wp.vec3, offset: wp.vec3, q: float):
    return wp.transform(offset, wp.quat_from_axis_angle(axis, q))


@wp.kernel
def batched_fk(q: wp.array2d(dtype=float), axes: wp.array(dtype=wp.vec3), offsets: wp.array(dtype=wp.vec3),
               ee: wp.array(dtype=wp.transform), inertia_world: wp.array(dtype=wp.mat33)):
    env = wp.tid()
    X = wp.transform_identity()
    for j in range(axes.shape[0]):
        X = wp.transform_multiply(X, joint_tf(axes[j], offsets[j], q[env, j]))
    ee[env] = X
    R = wp.quat_to_matrix(wp.transform_get_rotation(X))
    I = wp.diag(wp.vec3(0.1, 0.2, 0.3))
    inertia_world[env] = R * I * wp.transpose(R)


@wp.kernel
def atomic_sum(x: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(out, 0, x[i])
