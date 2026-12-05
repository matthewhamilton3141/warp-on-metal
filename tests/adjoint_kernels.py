"""Kernels for reverse-mode (wp.Tape) tests: every gradient is checked Metal vs Warp CPU."""
import warp as wp

NJ = 7  # joints in the FK chain


# ---------------------------------------------------------------- forward kinematics
@wp.func
def joint_tf(axis: wp.vec3, offset: wp.vec3, q: float):
    return wp.transform(offset, wp.quat_from_axis_angle(axis, q))


@wp.kernel
def fk_static(q: wp.array2d(dtype=float), axes: wp.array(dtype=wp.vec3), offsets: wp.array(dtype=wp.vec3),
              ee: wp.array(dtype=wp.transform)):
    env = wp.tid()
    X = wp.transform_identity()
    for j in range(wp.static(NJ)):  # unrolled, so reverse mode is exact
        X = wp.transform_multiply(X, joint_tf(axes[j], offsets[j], q[env, j]))
    ee[env] = X


@wp.kernel
def ee_loss(ee: wp.array(dtype=wp.transform), target: wp.vec3, loss: wp.array(dtype=float)):
    i = wp.tid()
    d = wp.transform_get_translation(ee[i]) - target
    r = wp.transform_get_rotation(ee[i])
    wp.atomic_add(loss, 0, wp.dot(d, d) + r[0] * r[0])


# ---------------------------------------------------------------- particle rollout
@wp.kernel
def particle_step(x0: wp.array(dtype=wp.vec3), v0: wp.array(dtype=wp.vec3), g: wp.vec3, dt: float,
                  x1: wp.array(dtype=wp.vec3), v1: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    v = v0[i] + g * dt
    x = x0[i] + v * dt
    if x[1] < 0.0:  # ground bounce
        x = wp.vec3(x[0], 0.0, x[2])
        v = wp.vec3(v[0], -0.5 * v[1], v[2])
    x1[i] = x
    v1[i] = v


@wp.kernel
def position_loss(x: wp.array(dtype=wp.vec3), target: wp.vec3, loss: wp.array(dtype=float)):
    i = wp.tid()
    d = x[i] - target
    wp.atomic_add(loss, 0, wp.dot(d, d))


# ---------------------------------------------------------------- reduction
@wp.kernel
def square_sum(a: wp.array(dtype=float), loss: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(loss, 0, a[i] * a[i])


@wp.kernel
def vec_atomic_sum(a: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    wp.atomic_add(out, i % 4, a[i] * w[i])


# ---------------------------------------------------------------- control flow + functions
@wp.func
def early_return(x: float, y: float):
    if x > y:
        return x * y
    return wp.sin(x) + y


@wp.func
def return_in_loop(x: float, n: int):
    s = float(0.0)
    for i in range(n):
        if s > x:
            return s
        s = s + x * float(i)
    return s * 2.0


@wp.func
def while_walk(x: float, n: int):
    s = float(0.0)
    i = int(0)
    while i < n:
        i += 1
        if i == 2:
            continue
        s = s + wp.sin(x * float(i))
        if s > 1.5:
            break
    return s


@wp.kernel
def control_flow(a: wp.array(dtype=float), b: wp.array(dtype=wp.vec3), n: int, out: wp.array(dtype=float)):
    i = wp.tid()
    if a[i] < -1.5:
        return  # early kernel return
    s = float(0.0)
    for j in range(n):
        s += early_return(a[i], float(j)) * wp.length(b[i])
    if a[i] > 0.0:
        s += return_in_loop(a[i], 4)
    else:
        s += while_walk(a[i], 5)
    out[i] = s


# ---------------------------------------------------------------- struct argument
@wp.struct
class Params:
    w: wp.array(dtype=float)
    scale: float


@wp.kernel
def struct_kernel(p: Params, x: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = p.w[i] * x[i] * p.scale + wp.sin(p.w[i])
