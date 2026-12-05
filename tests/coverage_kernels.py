"""Kernels that exercise the Warp language surface. Each lives in its own Warp module
(module="unique") so one unsupported feature can't break compilation of the others.

Convention: inputs first, outputs last; tests compare every output against Warp's CPU backend.
"""

import warp as wp

K = dict(module="unique")

# ----------------------------------------------------------------------------- 1. scalar math


@wp.kernel(**K)
def scalar_float(x: wp.array(dtype=float), y: wp.array(dtype=float), out: wp.array2d(dtype=float)):
    i = wp.tid()
    a = x[i]
    b = y[i]
    out[i, 0] = wp.sin(a)
    out[i, 1] = wp.cos(a)
    out[i, 2] = wp.tan(a)
    out[i, 3] = wp.asin(wp.clamp(a, -1.0, 1.0))
    out[i, 4] = wp.acos(wp.clamp(a, -1.0, 1.0))
    out[i, 5] = wp.atan(a)
    out[i, 6] = wp.atan2(a, b)
    out[i, 7] = wp.exp(a)
    out[i, 8] = wp.log(wp.abs(a) + 0.1)
    out[i, 9] = wp.log2(wp.abs(a) + 0.1)
    out[i, 10] = wp.pow(wp.abs(a), b)
    out[i, 11] = wp.sqrt(wp.abs(a))
    out[i, 12] = wp.cbrt(a)
    out[i, 13] = wp.abs(a)
    out[i, 14] = wp.sign(a)
    out[i, 15] = wp.min(a, b)
    out[i, 16] = wp.max(a, b)
    out[i, 17] = wp.clamp(a, -0.5, 0.5)
    out[i, 18] = wp.floor(a)
    out[i, 19] = wp.ceil(a)
    out[i, 20] = wp.round(a)
    out[i, 21] = wp.trunc(a)
    out[i, 22] = wp.frac(a)
    out[i, 23] = wp.mod(a, 0.7)
    out[i, 24] = wp.erf(a)
    out[i, 25] = wp.sinh(a)
    out[i, 26] = wp.cosh(a)
    out[i, 27] = wp.tanh(a)
    out[i, 28] = wp.log10(wp.abs(a) + 0.1)
    out[i, 29] = wp.degrees(a)
    out[i, 30] = wp.radians(a)
    out[i, 31] = wp.lerp(a, b, 0.25)
    out[i, 32] = wp.smoothstep(-1.0, 1.0, a)
    out[i, 33] = a / (b + 3.0)
    out[i, 34] = -a * b + 1.5
    out[i, 35] = wp.where(a > b, a, b)
    out[i, 36] = wp.where(a > b, 1.0, -1.0)
    out[i, 37] = float(int(a * 10.0))
    out[i, 38] = wp.erfinv(wp.clamp(a, -0.9, 0.9))
    out[i, 39] = wp.pow(2.0, a)


@wp.kernel(**K)
def scalar_int(x: wp.array(dtype=int), y: wp.array(dtype=int), out: wp.array2d(dtype=int)):
    i = wp.tid()
    a = x[i]
    b = y[i]
    out[i, 0] = a // b
    out[i, 1] = a % b
    out[i, 2] = a & b
    out[i, 3] = a | b
    out[i, 4] = a ^ b
    out[i, 5] = a << 2
    out[i, 6] = a >> 1
    out[i, 7] = ~a
    out[i, 8] = wp.abs(a)
    out[i, 9] = wp.min(a, b)
    out[i, 10] = wp.max(a, b)
    out[i, 11] = wp.clamp(a, -5, 5)
    out[i, 12] = wp.sign(a)
    out[i, 13] = wp.where(a > b and b != 0, 1, 0)
    out[i, 14] = wp.where(a < 0 or b < 0, 7, 3)
    out[i, 15] = int(not (a == b))
    out[i, 16] = a * b - a + b


# ----------------------------------------------------------------------------- 2. vectors


@wp.kernel(**K)
def vec_ops(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), c: wp.array(dtype=wp.vec4),
            out_f: wp.array2d(dtype=float), out_v: wp.array2d(dtype=wp.vec3), out_v4: wp.array(dtype=wp.vec4),
            out_v2: wp.array(dtype=wp.vec2), out_i: wp.array(dtype=wp.vec3i)):
    i = wp.tid()
    u = a[i]
    v = b[i]
    out_f[i, 0] = wp.dot(u, v)
    out_f[i, 1] = wp.length(u)
    out_f[i, 2] = wp.length_sq(u)
    out_f[i, 3] = u[0] + u.y * 2.0 + u.z
    out_f[i, 4] = float(u == v)
    out_f[i, 5] = wp.max(u)
    out_f[i, 6] = wp.min(u)
    out_f[i, 7] = wp.dot(c[i], c[i])
    out_v[i, 0] = wp.cross(u, v)
    out_v[i, 1] = wp.normalize(u)
    out_v[i, 2] = u * 2.0 - v / 3.0
    out_v[i, 3] = wp.cw_mul(u, v)
    out_v[i, 4] = wp.cw_div(u, v + wp.vec3(5.0))
    out_v[i, 5] = -u
    out_v[i, 6] = wp.abs(u)
    out_v[i, 7] = wp.min(u, v)
    w = u
    w[1] = 10.0
    w.z += 1.0
    out_v[i, 8] = w
    out_v4[i] = c[i] * 0.5 + wp.vec4(1.0, 2.0, 3.0, 4.0)
    out_v2[i] = wp.vec2(u[0], v[1]) * 3.0
    out_i[i] = wp.vec3i(int(u[0] * 10.0), int(u[1] * 10.0), 3) * 2


# ----------------------------------------------------------------------------- 3. matrices


@wp.kernel(**K)
def mat_ops(m: wp.array(dtype=wp.mat33), v: wp.array(dtype=wp.vec3), m2: wp.array(dtype=wp.mat22),
            m4: wp.array(dtype=wp.mat44),
            out_m: wp.array2d(dtype=wp.mat33), out_v: wp.array2d(dtype=wp.vec3), out_f: wp.array2d(dtype=float),
            out_m2: wp.array(dtype=wp.mat22), out_m4: wp.array(dtype=wp.mat44)):
    i = wp.tid()
    A = m[i]
    x = v[i]
    out_m[i, 0] = A * wp.transpose(A)
    out_m[i, 1] = wp.inverse(A + wp.identity(n=3, dtype=float) * 3.0)
    out_m[i, 2] = wp.outer(x, x)
    out_m[i, 3] = wp.diag(x)
    out_m[i, 4] = wp.skew(x)
    out_m[i, 5] = A * 2.0 - wp.identity(n=3, dtype=float)
    B = A
    B[0, 1] = 5.0
    B[2] = wp.vec3(1.0, 2.0, 3.0)
    out_m[i, 6] = B
    out_m[i, 7] = wp.mat33(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, x[0])
    out_v[i, 0] = A * x
    out_v[i, 1] = x * A
    out_v[i, 2] = A[1]
    out_v[i, 3] = wp.get_diag(A)
    out_f[i, 0] = wp.determinant(A)
    out_f[i, 1] = wp.trace(A)
    out_f[i, 2] = A[0, 2]
    out_f[i, 3] = wp.ddot(A, A)
    out_m2[i] = wp.inverse(m2[i] + wp.identity(n=2, dtype=float) * 3.0) * m2[i]
    out_m4[i] = m4[i] * wp.transpose(m4[i]) + wp.inverse(m4[i] + wp.identity(n=4, dtype=float) * 4.0)


# ----------------------------------------------------------------------------- 4. quaternions + transforms


@wp.kernel(**K)
def quat_ops(q: wp.array(dtype=wp.quat), r: wp.array(dtype=wp.quat), v: wp.array(dtype=wp.vec3),
             out_q: wp.array2d(dtype=wp.quat), out_v: wp.array2d(dtype=wp.vec3), out_m: wp.array(dtype=wp.mat33)):
    i = wp.tid()
    a = wp.normalize(q[i])
    b = wp.normalize(r[i])
    x = v[i]
    out_q[i, 0] = a * b
    out_q[i, 1] = wp.quat_inverse(a)
    out_q[i, 2] = wp.normalize(q[i])
    out_q[i, 3] = wp.quat_from_matrix(wp.quat_to_matrix(a))
    out_q[i, 4] = wp.quat_slerp(a, b, 0.3)
    out_q[i, 5] = wp.quat_rpy(x[0], x[1], x[2])
    out_q[i, 6] = wp.quat_from_axis_angle(wp.normalize(x), 0.7)
    out_q[i, 7] = wp.quat_identity()
    out_v[i, 0] = wp.quat_rotate(a, x)
    out_v[i, 1] = wp.quat_rotate_inv(a, x)
    out_v[i, 2] = wp.vec3(a[0], a[1], a[2])
    out_m[i] = wp.quat_to_matrix(a)


@wp.kernel(**K)
def transform_ops(p: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat), v: wp.array(dtype=wp.vec3),
                  out_t: wp.array2d(dtype=wp.transform), out_v: wp.array2d(dtype=wp.vec3)):
    i = wp.tid()
    T = wp.transform(p[i], wp.normalize(q[i]))
    U = wp.transform(v[i], wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3))
    out_t[i, 0] = wp.transform_multiply(T, U)
    out_t[i, 1] = wp.transform_inverse(T)
    out_t[i, 2] = T * U
    out_v[i, 0] = wp.transform_point(T, v[i])
    out_v[i, 1] = wp.transform_vector(T, v[i])
    out_v[i, 2] = wp.transform_get_translation(T)
    out_v[i, 3] = wp.quat_rotate(wp.transform_get_rotation(T), v[i])


# ----------------------------------------------------------------------------- 5. spatial


@wp.kernel(**K)
def spatial_ops(a: wp.array(dtype=wp.spatial_vector), b: wp.array(dtype=wp.spatial_vector),
                p: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat),
                out_s: wp.array2d(dtype=wp.spatial_vector), out_f: wp.array(dtype=float),
                out_v: wp.array2d(dtype=wp.vec3), out_m: wp.array(dtype=wp.spatial_matrix)):
    i = wp.tid()
    x = a[i]
    y = b[i]
    T = wp.transform(p[i], wp.normalize(q[i]))
    out_s[i, 0] = wp.spatial_cross(x, y)
    out_s[i, 1] = wp.spatial_cross_dual(x, y)
    out_s[i, 2] = x * 2.0 + y
    out_s[i, 3] = wp.transform_twist(T, x)
    out_s[i, 4] = wp.transform_wrench(T, x)
    out_s[i, 5] = wp.spatial_vector(wp.spatial_top(x), wp.spatial_bottom(y))
    out_f[i] = wp.spatial_dot(x, y)
    out_v[i, 0] = wp.spatial_top(x)
    out_v[i, 1] = wp.spatial_bottom(x)
    out_m[i] = wp.spatial_adjoint(wp.quat_to_matrix(wp.normalize(q[i])), wp.skew(p[i]))


# ----------------------------------------------------------------------------- 6. control flow


@wp.kernel(**K)
def control_flow(n: wp.array(dtype=int), out: wp.array2d(dtype=int)):
    i = wp.tid()
    k = n[i]
    # while + break
    s = int(0)
    j = int(0)
    while j < 100:
        if j >= k:
            break
        s += j
        j += 1
    out[i, 0] = s
    # for + continue
    t = int(0)
    for m in range(k):
        if m % 2 == 0:
            continue
        t += m
    out[i, 1] = t
    # nested loops
    u = int(0)
    for a in range(k):
        for b in range(a):
            if b == 3:
                break
            u += a * b
    out[i, 2] = u
    # static unrolled loop
    w = int(0)
    for c in range(wp.static(4)):
        w += c * k
    out[i, 3] = w
    # negative step
    z = int(0)
    for d in range(k, 0, -2):
        z = z * 3 + d
    out[i, 4] = z
    # range(start, end)
    y = int(0)
    for e in range(2, k):
        y += e
    out[i, 5] = y
    # early return
    if k > 7:
        out[i, 6] = -1
        return
    out[i, 6] = k * 2


# ----------------------------------------------------------------------------- 7. functions


@wp.func
def two_returns(x: float):
    return x * 2.0, x + 1.0


@wp.func
def overloaded(x: float):
    return x * 3.0


@wp.func
def overloaded(x: wp.vec3):
    return wp.length(x)


@wp.func
def sum_array(a: wp.array(dtype=float), n: int):
    s = float(0.0)
    for i in range(n):
        s += a[i]
    return s


@wp.func
def clamp_or(x: float):
    if x > 1.0:
        return 1.0
    return x


@wp.kernel(**K)
def functions(x: wp.array(dtype=float), v: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=float)):
    i = wp.tid()
    a, b = two_returns(x[i])
    out[i, 0] = a
    out[i, 1] = b
    out[i, 2] = overloaded(x[i])
    out[i, 3] = overloaded(v[i])
    out[i, 4] = sum_array(x, 5)
    out[i, 5] = clamp_or(x[i])


# ----------------------------------------------------------------------------- 8. launch shapes


@wp.kernel(**K)
def launch_2d(a: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    i, j = wp.tid()
    out[i, j] = a[i, j] * float(i + 1) + float(j) + float(a.shape[1])


@wp.kernel(**K)
def launch_3d(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    out[i, j, k] = a[i, j, k] + float(i * 100 + j * 10 + k) + float(a.shape[2])


@wp.kernel(**K)
def launch_4d(out: wp.array4d(dtype=int)):
    i, j, k, l = wp.tid()
    out[i, j, k, l] = i * 1000 + j * 100 + k * 10 + l + out.shape[3]


# ----------------------------------------------------------------------------- 9. structs


@wp.struct
class Params:
    gain: float
    offset: wp.vec3
    count: int
    rot: wp.mat33


@wp.kernel(**K)
def struct_arg(p: Params, x: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = p.rot * (x[i] * p.gain) + p.offset * float(p.count)


@wp.struct
class Body:
    pos: wp.vec3
    mass: float


@wp.kernel(**K)
def struct_local(x: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    b = Body()
    b.pos = x[i]
    b.mass = 2.0
    b.pos = b.pos * b.mass
    out[i] = b.pos


# ----------------------------------------------------------------------------- 10. constants, random


SCALE = wp.constant(2.5)
AXIS = wp.constant(wp.vec3(0.0, 1.0, 0.0))


@wp.kernel(**K)
def constants(x: wp.array(dtype=float), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = AXIS * x[i] * SCALE


@wp.kernel(**K)
def random(seed: int, out_f: wp.array2d(dtype=float), out_i: wp.array(dtype=int)):
    i = wp.tid()
    state = wp.rand_init(seed, i)
    out_f[i, 0] = wp.randf(state)
    out_f[i, 1] = wp.randf(state, -2.0, 3.0)
    out_f[i, 2] = wp.randn(state)
    out_i[i] = wp.randi(state, 0, 100)


@wp.kernel(**K)
def noise(x: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=float)):
    i = wp.tid()
    state = wp.uint32(42)
    out[i, 0] = wp.noise(state, x[i])
    out[i, 1] = wp.pnoise(state, x[i], 4, 4, 4)


# ----------------------------------------------------------------------------- 11. atomics + dtypes


@wp.kernel(**K)
def atomics_float(x: wp.array(dtype=float), bins: wp.array(dtype=int), out: wp.array(dtype=float),
                  mn: wp.array(dtype=float), mx: wp.array(dtype=float), sub: wp.array(dtype=float)):
    i = wp.tid()
    wp.atomic_add(out, bins[i], x[i])
    wp.atomic_min(mn, bins[i], x[i])
    wp.atomic_max(mx, bins[i], x[i])
    wp.atomic_sub(sub, bins[i], x[i])


@wp.kernel(**K)
def atomics_int(x: wp.array(dtype=int), bins: wp.array(dtype=int), out: wp.array(dtype=int),
                mn: wp.array(dtype=int), mx: wp.array(dtype=int)):
    i = wp.tid()
    wp.atomic_add(out, bins[i], x[i])
    wp.atomic_min(mn, bins[i], x[i])
    wp.atomic_max(mx, bins[i], x[i])


@wp.kernel(**K)
def atomics_vec(x: wp.array(dtype=wp.vec3), bins: wp.array(dtype=int), out: wp.array(dtype=wp.vec3),
                out2d: wp.array2d(dtype=float)):
    i = wp.tid()
    wp.atomic_add(out, bins[i], x[i])
    out[bins[i]] += x[i] * 0.0  # += on arrays lowers to atomic_add in Warp
    wp.atomic_add(out2d, bins[i], i % 3, x[i][0])


@wp.kernel(**K)
def small_dtypes(a: wp.array(dtype=wp.uint8), b: wp.array(dtype=wp.int64), out_u: wp.array(dtype=wp.uint8),
                 out_l: wp.array(dtype=wp.int64)):
    i = wp.tid()
    out_u[i] = a[i] + wp.uint8(3)
    out_l[i] = b[i] * wp.int64(3) + wp.int64(i)


# ----------------------------------------------------------------------------- 12. views, in-place components, svd


@wp.kernel(**K)
def row_views(a: wp.array2d(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    row = a[i]  # 1D view of a 2D array
    s = float(0.0)
    for j in range(row.shape[0]):
        s += row[j] * float(j + 1)
    out[i] = s


@wp.kernel(**K)
def inplace_components(v: wp.array(dtype=wp.vec3), m: wp.array(dtype=wp.mat33)):
    i = wp.tid()
    v[i][1] = 7.0  # component store on an array element, in place
    v[i][2] += 1.0
    m[i][0, 2] = -3.0


@wp.kernel(**K)
def decompositions(a: wp.array(dtype=wp.mat33), out_m: wp.array2d(dtype=wp.mat33), out_v: wp.array2d(dtype=wp.vec3),
                   out_f: wp.array2d(dtype=float)):
    i = wp.tid()
    A = a[i]
    U = wp.mat33()
    sigma = wp.vec3()
    V = wp.mat33()
    wp.svd3(A, U, sigma, V)
    out_m[i, 0] = U * wp.diag(sigma) * wp.transpose(V)  # reconstruct A: decomposition-invariant
    S = A + wp.transpose(A)
    Q = wp.mat33()
    d = wp.vec3()
    wp.eig3(S, Q, d)
    out_m[i, 1] = Q * wp.diag(d) * wp.transpose(Q)  # reconstruct S
    p = wp.closest_point_edge_edge(A[0], A[1], A[2], A[0] + wp.vec3(0.3, 0.1, -0.2), 1e-6)
    out_v[i, 0] = p
    out_f[i, 0] = wp.determinant(A)


@wp.kernel(**K)
def fp64_locals(x: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    d = wp.float64(x[i]) * wp.float64(3.0)
    m = wp.mat33d(d, wp.float64(0.0), wp.float64(0.0), wp.float64(0.0), d, wp.float64(0.0),
                  wp.float64(0.0), wp.float64(0.0), d)
    out[i] = float(wp.determinant(m) + d)


@wp.kernel(**K)
def fp64_param(x: wp.array(dtype=wp.float64), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = float(x[i])
