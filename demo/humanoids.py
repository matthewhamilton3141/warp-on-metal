"""A crowd of Unitree G1 humanoids dancing and backflipping in NVIDIA Newton, Warp CPU vs the M4 GPU.

The G1 model and Newton (model import, XPBD solver, joints, collision pipeline, forward kinematics)
are unmodified; Newton's G1 example's drive settings are reused. The performance is scripted: a Warp
kernel moves each robot's pelvis (a kinematic body) along a dance and backflip path and sets the
joint targets. Newton simulates the rest: every joint drive, the limbs' dynamics and the feet's
contacts with the floor. A backflip ripples out from the centre of the crowd every few seconds.

Frames come from a ray tracer in this file, also Warp kernels on the M4: each G1 body's visual mesh is
one wp.Mesh shared by every robot, and rays move into each body's frame to query it.

    .venv/bin/python demo/humanoids.py                # 1024 robots → demo/out/humanoids.mp4
    .venv/bin/python demo/humanoids.py --still 2.6    # one frame at t = 2.6 s, GPU only
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, os.environ.get("WARP_METAL_ROOT", str(ROOT)))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.quiet = True
logging.getLogger("trimesh").setLevel(logging.CRITICAL)  # optional-scipy fallbacks while loading meshes

import newton  # noqa: E402
import newton.utils  # noqa: E402
from PIL import Image  # noqa: E402

import newton_metal as nm  # noqa: E402
import warp_metal as wm  # noqa: E402
from robots import _ease, _font, _lerp, _scrim, _text  # noqa: E402
from warp_metal import geometry  # noqa: E402

NQ = 36      # joint coordinates per G1: free base (7) + 29 revolute
NB = 30      # bodies per G1
NQ_C = wp.constant(NQ)
NB_C = wp.constant(NB)
FLIP_PERIOD = 4.0  # s between backflip waves
FLIP_DELAY = 0.09  # s per metre from the centre: how fast the wave travels

# joint coordinate indices (see the URDF's joint order)
L_HIP_P, L_HIP_R, L_KNEE, L_ANK_P = 7, 8, 10, 11
R_HIP_P, R_HIP_R, R_KNEE, R_ANK_P = 13, 14, 16, 17
WAIST_YAW, WAIST_PITCH = 19, 21
L_SH_P, L_SH_R, L_ELBOW = 22, 23, 25
R_SH_P, R_SH_R, R_ELBOW = 29, 30, 32


# ---------------------------------------------------------------- choreography (a Warp kernel)
@wp.func
def stand_height(a: float, table: wp.array(dtype=float)):
    """Pelvis height that puts the soles on the floor for a squat of a (hip -a, knee 2a, ankle -a)."""
    n = table.shape[0]
    x = wp.clamp(a / 2.2, 0.0, 1.0) * float(n - 1)
    i = wp.min(int(x), n - 2)
    f = x - float(i)
    return table[i] * (1.0 - f) + table[i + 1] * f - 0.015  # 1.5 cm short of full reach: feet stay pressed down


@wp.func
def smooth(e0: float, e1: float, x: float):
    u = wp.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@wp.func
def mix(a: float, b: float, u: float):
    return a + (b - a) * u


@wp.struct
class Pose:
    pos: wp.vec3
    rot: wp.quat
    squat: float      # legs: hip -squat, knee 2 squat, ankle -squat
    tuck: float       # 0..1 blend to the backflip tuck
    arm_p: float      # shoulder pitch, both arms (dance adds an alternating part)
    arm_alt: float    # alternating shoulder pitch: left +, right -
    arm_r: float      # shoulder roll outward
    elbow: float
    waist: float      # waist yaw


@wp.func
def flip_phase(t: float, delay: float):
    """Seconds since this robot's latest backflip started (-1 before the first), and seconds to the next."""
    if t < delay:
        return -1.0, delay - t
    s = wp.mod(t - delay, FLIP_PERIOD_C)
    return s, FLIP_PERIOD_C - s


FLIP_PERIOD_C = wp.constant(FLIP_PERIOD)


@wp.func
def pose_at(t: float, delay: float, table: wp.array(dtype=float)):
    g = 9.81
    C0 = 0.22          # squat down
    C = 0.36           # push off: legs extend, pelvis rises
    F = 0.78           # flight
    D = C + F + 0.75   # flip done
    v0 = 0.5 * g * F   # take-off speed for an F-second flight
    beat = 2.0 * wp.pi * 2.0 * t   # 2 Hz bounce
    sway = 2.0 * wp.pi * 1.0 * t   # 1 Hz twist
    s, to_next = flip_phase(t, delay)
    in_flip = s >= 0.0 and s < D
    # dance fades out 0.35 s around each flip
    e = float(0.0)
    if not in_flip:
        gap = to_next
        if s >= 0.0:
            gap = wp.min(to_next, s - D)
        e = smooth(0.0, 0.35, gap)
    a_dance = 0.30 + 0.18 * 0.5 * (1.0 - wp.cos(beat))
    p = Pose()
    p.squat = a_dance
    p.tuck = 0.0
    # raise the roof: hands pump overhead on the beat, alternating, elbows bent. Shoulder pitch stays above
    # -2.45: its range spans most of a circle, and a fast swing toward -pi overshoots past it, where the
    # joint angle wraps to +pi and the limit throws the arm sideways
    e = e * smooth(0.0, 0.6, t)  # ease the dance in from the rest pose
    p.arm_p = mix(-0.2, -1.9 - 0.3 * wp.sin(beat), e)
    p.arm_alt = 0.25 * e * wp.sin(beat * 0.5)
    p.arm_r = 0.25 + 0.30 * e
    p.elbow = mix(0.4, 0.9 + 0.5 * wp.sin(beat), e)
    p.waist = 0.45 * e * wp.sin(sway)
    yaw = 0.30 * e * wp.sin(sway)
    side = 0.05 * e * wp.sin(sway)
    pitch = float(0.0)
    z = stand_height(p.squat, table)
    if in_flip:
        if s < C0:  # sink and swing the arms back
            u = smooth(0.0, C0, s)
            p.squat = mix(a_dance, 1.05, u)
            p.arm_p = mix(-0.2, 0.9, u)
            p.elbow = 0.3
            z = stand_height(p.squat, table)
        elif s < C:  # drive up: legs extend, arms swing overhead
            u = smooth(C0, C, s)
            p.squat = mix(1.05, 0.08, u)
            p.arm_p = mix(0.9, -2.4, u)
            p.elbow = 0.2
            z = stand_height(p.squat, table) + 0.12 * u
        elif s < C + F:  # flight: a ballistic arc and one full turn backwards, tucked in the middle
            f = s - C
            u = f / F
            z = stand_height(0.08, table) + 0.12 + v0 * f - 0.5 * g * f * f
            pitch = -2.0 * wp.pi * (u * u * (3.0 - 2.0 * u) * 0.35 + u * 0.65)
            p.tuck = smooth(0.05, 0.30, u) * (1.0 - smooth(0.62, 0.86, u))
            p.squat = 0.15
            p.arm_p = mix(-2.4, -0.6, smooth(0.0, 0.3, u))
            p.arm_p = mix(p.arm_p, -1.5, smooth(0.65, 0.95, u))
            p.arm_r = mix(0.25, 1.2, smooth(0.6, 1.0, u))
            p.elbow = mix(0.2, 1.6, p.tuck)
        else:  # land: absorb, stand, arms out
            # sink fast, then ease back up slowly: the pelvis is scripted, so if it rose faster than the
            # legs straighten it would lift the feet off the floor (a hop)
            u = (s - (C + F)) / (D - (C + F))
            k = smooth(0.0, 0.15, u) * (1.0 - smooth(0.2, 1.0, u))
            p.squat = mix(0.15, a_dance, smooth(0.0, 1.0, u)) + 0.45 * k
            z = stand_height(p.squat, table) + 0.12 * (1.0 - smooth(C + F, C + F + 0.12, s))
            p.arm_p = mix(-1.5, -0.2, u)
            p.arm_r = mix(1.2, 0.25, u)
            p.elbow = 0.4
    qy = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), pitch)
    qz = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
    p.rot = qz * qy
    p.pos = wp.vec3(0.0, side, z)
    return p


@wp.kernel
def choreograph(t: float, grid: int, spacing: float, table: wp.array(dtype=float),
                lo: wp.array(dtype=float), hi: wp.array(dtype=float),
                joint_q: wp.array(dtype=float), joint_qd: wp.array(dtype=float), target: wp.array(dtype=float)):
    w = wp.tid()
    x = (float(w % grid) - 0.5 * float(grid - 1)) * spacing
    y = (float(w // grid) - 0.5 * float(grid - 1)) * spacing
    delay = FLIP_DELAY_C * wp.sqrt(x * x + y * y)
    p = pose_at(t, delay, table)
    # the pelvis is kinematic: its free-joint coordinates and velocity (finite difference) are prescribed
    h = 1.0e-3
    p2 = pose_at(t + h, delay, table)
    q = w * NQ_C
    joint_q[q + 0] = p.pos[0]
    joint_q[q + 1] = p.pos[1]
    joint_q[q + 2] = p.pos[2]
    joint_q[q + 3] = p.rot[0]
    joint_q[q + 4] = p.rot[1]
    joint_q[q + 5] = p.rot[2]
    joint_q[q + 6] = p.rot[3]
    v = (p2.pos - p.pos) / h
    dq = p2.rot * wp.quat_inverse(p.rot)
    om = wp.vec3(dq[0], dq[1], dq[2]) * (2.0 / h)
    if dq[3] < 0.0:
        om = -om
    d = w * (NQ_C - 1)
    for k in range(3):
        joint_qd[d + k] = v[k]
        joint_qd[d + 3 + k] = om[k]
    # joint targets
    a = p.squat
    hip = mix(-a, -2.3, p.tuck)
    knee = mix(2.0 * a, 2.4, p.tuck)
    ankle = mix(wp.max(-a, ANKLE_MIN_C), -0.2, p.tuck)
    for j in range(7, NQ_C):
        target[q + j] = 0.0
    target[q + L_HIP_P_C] = hip
    target[q + R_HIP_P_C] = hip
    target[q + L_KNEE_C] = knee
    target[q + R_KNEE_C] = knee
    target[q + L_ANK_P_C] = ankle
    target[q + R_ANK_P_C] = ankle
    target[q + L_HIP_R_C] = 0.05
    target[q + R_HIP_R_C] = -0.05
    target[q + WAIST_YAW_C] = p.waist
    target[q + L_SH_P_C] = p.arm_p + p.arm_alt
    target[q + R_SH_P_C] = p.arm_p - p.arm_alt
    target[q + L_SH_R_C] = p.arm_r
    target[q + R_SH_R_C] = -p.arm_r
    target[q + L_ELBOW_C] = p.elbow
    target[q + R_ELBOW_C] = p.elbow
    # never press a joint limit: a target at the limit makes contact with it a coin flip that float
    # rounding decides, and the limit's hard correction then sends the limb off differently
    for j in range(7, NQ_C):
        target[q + j] = wp.clamp(target[q + j], lo[j], hi[j])


FLIP_DELAY_C = wp.constant(FLIP_DELAY)
ANKLE_MIN = -0.7   # ankle pitch limit is -0.87
ANKLE_MIN_C = wp.constant(ANKLE_MIN)
LIMIT_MARGIN = 0.15
L_HIP_P_C, L_HIP_R_C, L_KNEE_C, L_ANK_P_C = (wp.constant(v) for v in (L_HIP_P, L_HIP_R, L_KNEE, L_ANK_P))
R_HIP_P_C, R_HIP_R_C, R_KNEE_C, R_ANK_P_C = (wp.constant(v) for v in (R_HIP_P, R_HIP_R, R_KNEE, R_ANK_P))
WAIST_YAW_C = wp.constant(WAIST_YAW)
L_SH_P_C, L_SH_R_C, L_ELBOW_C = (wp.constant(v) for v in (L_SH_P, L_SH_R, L_ELBOW))
R_SH_P_C, R_SH_R_C, R_ELBOW_C = (wp.constant(v) for v in (R_SH_P, R_SH_R, R_ELBOW))


# ---------------------------------------------------------------- model
def g1_builder():
    """One G1 with Newton's G1-example drive settings, the pelvis kinematic, collision as boxes."""
    path = pathlib.Path(newton.utils.download_asset("unitree_g1")) / "urdf" / "g1_29dof_rev_1_0.urdf"
    g1 = newton.ModelBuilder()
    g1.default_joint_cfg = newton.ModelBuilder.JointDofConfig(limit_ke=1.0e3, limit_kd=1.0e1, friction=1e-5)
    g1.default_shape_cfg.mu = 0.75
    g1.add_urdf(str(path), floating=True, collapse_fixed_joints=True, enable_self_collisions=False)
    assert g1.body_count == NB and g1.joint_coord_count == NQ, (g1.body_count, g1.joint_coord_count)
    for i in range(6, g1.joint_dof_count):
        g1.joint_target_ke[i] = float(os.environ.get("G1_KE", 2000.0))
        g1.joint_target_kd[i] = float(os.environ.get("G1_KD", 100.0))
        g1.joint_target_mode[i] = int(newton.JointTargetMode.POSITION)
    g1.body_flags[0] = int(newton.BodyFlags.KINEMATIC)
    # The G1's small links (ankles, wrists) have ~1e-5 kg m^2 of inertia, which XPBD can't hold under a
    # backflip's loads. Add armature to every body, as Newton's own quadruped example does for stability.
    for b in range(g1.body_count):
        g1.body_inertia[b] = wp.mat33(np.asarray(g1.body_inertia[b], np.float32).reshape(3, 3) + np.eye(3, dtype=np.float32) * float(os.environ.get("G1_ARM", 0.01)))
    visual = [(i, g1.shape_body[i], g1.shape_transform[i], g1.shape_scale[i], g1.shape_source[i])
              for i in range(g1.shape_count)
              if g1.shape_source[i] is not None and not (g1.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES))]
    _collision_boxes(g1)
    return g1, visual


def _collision_boxes(b):
    """Each collision mesh becomes the box around its vertices in its own frame (what Newton's G1 example
    gets from approximate_meshes("bounding_box"), whose convex hulls would need scipy)."""
    from newton._src.geometry.utils import compute_shape_radius
    for i in range(b.shape_count):
        if b.shape_type[i] != newton.GeoType.MESH or not (b.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)):
            continue
        v = np.asarray(b.shape_source[i].vertices, np.float32) * np.asarray(b.shape_scale[i], np.float32)
        lo, hi = v.min(0), v.max(0)
        half = np.maximum((hi - lo) / 2, 1e-3)
        b.shape_transform[i] = wp.transform_multiply(b.shape_transform[i], wp.transform(wp.vec3(*((lo + hi) / 2)), wp.quat_identity()))
        b.shape_type[i] = newton.GeoType.BOX
        b.shape_scale[i] = wp.vec3(*half)
        b.shape_source[i] = None
        b.shape_collision_radius[i] = compute_shape_radius(newton.GeoType.BOX, b.shape_scale[i], None)


def stand_table(g1, n=45):
    """Pelvis height over the squat angle a, measured with forward kinematics (soles at z = 0)."""
    m = g1.finalize(device="cpu")
    feet = [i for i in range(g1.shape_count) if g1.shape_body[i] in (6, 12)
            and (g1.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES))]
    out = []
    for a in np.linspace(0.0, 2.2, n):
        q = m.joint_q.numpy()
        q[:7] = [0, 0, 0, 0, 0, 0, 1]
        q[7:] = 0
        q[[L_HIP_P, R_HIP_P]] = -a
        q[[L_KNEE, R_KNEE]] = 2 * a
        q[[L_ANK_P, R_ANK_P]] = max(-a, ANKLE_MIN)
        s = m.state()
        newton.eval_fk(m, wp.array(q, dtype=float, device="cpu"), m.joint_qd, s)
        bq = s.body_q.numpy()
        lo = 0.0
        for i in feet:
            he = np.asarray(g1.shape_scale[i], np.float32)
            c = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T.astype(np.float32) * he
            c = _xform(bq[g1.shape_body[i]].astype(np.float32), _xform(np.asarray(g1.shape_transform[i], np.float32), c))
            lo = min(lo, float(c[:, 2].min()))
        out.append(-lo)
    return np.array(out, np.float32)


class Crowd:
    def __init__(self, n_robots, on_metal, spacing, fps=60, substeps=None, iterations=None):
        substeps = substeps or int(os.environ.get("G1_SUBSTEPS", 8))
        iterations = iterations or int(os.environ.get("G1_ITERS", 4))
        g1, self.visual = g1_builder()
        self.table_np = stand_table(g1)
        lo, hi = np.full(NQ, -1e3, np.float32), np.full(NQ, 1e3, np.float32)
        lo[7:] = np.asarray(g1.joint_limit_lower[6:], np.float32) + LIMIT_MARGIN  # revolute: coordinate = dof + 1
        hi[7:] = np.asarray(g1.joint_limit_upper[6:], np.float32) - LIMIT_MARGIN
        scene = newton.ModelBuilder()
        scene.replicate(g1, n_robots)
        scene.add_ground_plane()
        self.model = scene.finalize(device="cpu")
        self.grid, self.spacing, self.n = int(math.ceil(math.sqrt(n_robots))), spacing, n_robots
        self.frame_dt, self.substeps = 1.0 / fps, substeps
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=iterations)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        self.on_metal, self.t = on_metal, 0.0
        if on_metal:
            nm.to_metal(self, self.model, self.state_0, self.state_1, self.control, self.contacts,
                        self.collision_pipeline, self.solver)
            self.table = wm.from_numpy(self.table_np, wp.float32)
            self.lo, self.hi = wm.from_numpy(lo, wp.float32), wm.from_numpy(hi, wp.float32)
        else:
            self.table = wp.array(self.table_np, dtype=float, device="cpu")
            self.lo, self.hi = wp.array(lo, dtype=float, device="cpu"), wp.array(hi, dtype=float, device="cpu")
        self._pose(0.0)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)  # whole body at t=0

    def _pose(self, t):
        wp.launch(choreograph, self.n, [t, self.grid, self.spacing, self.table, self.lo, self.hi, self.state_0.joint_q,
                                        self.state_0.joint_qd, self.control.joint_target_q], device="cpu")

    def step(self):
        dt = self.frame_dt / self.substeps
        with nm.metal_allocations() if self.on_metal else _null():
            for k in range(self.substeps):
                self._pose(self.t + k * dt)
                newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0,
                               body_flag_filter=newton.BodyFlags.KINEMATIC)
                self.state_0.clear_forces()
                self.collision_pipeline.collide(self.state_0, self.contacts)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
                self.state_0, self.state_1 = self.state_1, self.state_0
        if self.on_metal:
            wm.synchronize()
        self.t += self.frame_dt

    def body_q(self):
        return self.state_0.body_q.numpy().copy()


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- ray tracer
@wp.kernel
def robot_boxes(body_q: wp.array(dtype=wp.transform), body_r: wp.array(dtype=float), grid: int, spacing: float,
                box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3), xf: wp.array(dtype=wp.transform)):
    """Per robot: its bounding box in the rendered layout; per body: its transform in that layout."""
    w = wp.tid()
    off = wp.vec3((float(w % grid) - 0.5 * float(grid - 1)) * spacing,
                  (float(w // grid) - 0.5 * float(grid - 1)) * spacing, 0.0)
    lo = wp.vec3(1.0e9, 1.0e9, 1.0e9)
    hi = wp.vec3(-1.0e9, -1.0e9, -1.0e9)
    for b in range(NB_C):
        X = body_q[w * NB_C + b]
        X = wp.transform(wp.transform_get_translation(X) + off, wp.transform_get_rotation(X))
        xf[w * NB_C + b] = X
        r = body_r[b]
        c = wp.transform_get_translation(X)
        lo = wp.min(lo, c - wp.vec3(r, r, r))
        hi = wp.max(hi, c + wp.vec3(r, r, r))
    box_lo[w] = lo
    box_hi[w] = hi


@wp.func
def slab(ro: wp.vec3, inv: wp.vec3, lo: wp.vec3, hi: wp.vec3, t_max: float):
    t0 = wp.cw_mul(lo - ro, inv)
    t1 = wp.cw_mul(hi - ro, inv)
    tn = wp.max(wp.max(wp.min(t0[0], t1[0]), wp.min(t0[1], t1[1])), wp.min(t0[2], t1[2]))
    tf = wp.min(wp.min(wp.max(t0[0], t1[0]), wp.max(t0[1], t1[1])), wp.max(t0[2], t1[2]))
    return tf >= wp.max(tn, 0.0) and tn < t_max


@wp.func
def safe_inv(d: wp.vec3):
    return wp.vec3(1.0 / wp.where(wp.abs(d[0]) > 1.0e-9, d[0], 1.0e-9),
                   1.0 / wp.where(wp.abs(d[1]) > 1.0e-9, d[1], 1.0e-9),
                   1.0 / wp.where(wp.abs(d[2]) > 1.0e-9, d[2], 1.0e-9))


@wp.func
def trace(ro: wp.vec3, rd: wp.vec3, t_max: float, any_hit: bool, grid: int, spacing: float,
          xf: wp.array(dtype=wp.transform), meshes: wp.array(dtype=wp.uint64),
          mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3),
          box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3)):
    """Walk the robot grid along the ray (Amanatides-Woo), testing each cell's robot and its neighbours'.
    A robot's bodies are tested in their own frames against their shared meshes."""
    half = 0.5 * float(grid) * spacing
    inv = safe_inv(rd)
    best = t_max
    best_n = wp.vec3(0.0, 0.0, 1.0)
    hit = int(-1)
    lo = wp.vec3(-half - spacing, -half - spacing, -0.2)
    hi = wp.vec3(half + spacing, half + spacing, 3.2)
    t0v = wp.cw_mul(lo - ro, inv)
    t1v = wp.cw_mul(hi - ro, inv)
    tn = wp.max(wp.max(wp.min(t0v[0], t1v[0]), wp.min(t0v[1], t1v[1])), wp.max(wp.min(t0v[2], t1v[2]), 0.0))
    tf = wp.min(wp.min(wp.max(t0v[0], t1v[0]), wp.max(t0v[1], t1v[1])), wp.min(wp.max(t0v[2], t1v[2]), t_max))
    if tn > tf:
        return best, best_n, hit
    p = ro + rd * tn
    cx = int(wp.floor((p[0] + half) / spacing))
    cy = int(wp.floor((p[1] + half) / spacing))
    sx = int(1)
    if rd[0] < 0.0:
        sx = -1
    sy = int(1)
    if rd[1] < 0.0:
        sy = -1
    nx = (float(cx + wp.max(sx, 0)) * spacing - half - ro[0]) * inv[0]
    ny = (float(cy + wp.max(sy, 0)) * spacing - half - ro[1]) * inv[1]
    dx = spacing * wp.abs(inv[0])
    dy = spacing * wp.abs(inv[1])
    t_cell = tn
    steps = int(0)
    while t_cell <= wp.min(tf, best) and steps < 4 * grid + 8:
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                gx = cx + ox
                gy = cy + oy
                if gx >= 0 and gx < grid and gy >= 0 and gy < grid:
                    w = gy * grid + gx
                    if slab(ro, inv, box_lo[w], box_hi[w], best):
                        for b in range(NB_C):
                            m = meshes[b]
                            if m != wp.uint64(0):
                                X = xf[w * NB_C + b]
                                Xi = wp.transform_inverse(X)
                                lro = wp.transform_point(Xi, ro)
                                lrd = wp.transform_vector(Xi, rd)
                                if slab(lro, safe_inv(lrd), mlo[b], mhi[b], best):
                                    q = wp.mesh_query_ray(m, lro, lrd, best)
                                    if q.result and q.t > 1.0e-4 and q.t < best:
                                        best = q.t
                                        best_n = wp.normalize(wp.transform_vector(X, q.normal))
                                        hit = w * NB_C + b
        if any_hit and hit >= 0:
            return best, best_n, hit
        if nx < ny:
            t_cell = nx
            nx += dx
            cx += sx
        else:
            t_cell = ny
            ny += dy
            cy += sy
        steps += 1
    return best, best_n, hit


@wp.kernel
def render(width: int, height: int, eye: wp.vec3, fwd: wp.vec3, right: wp.vec3, up: wp.vec3, focal: float,
           light: wp.vec3, grid: int, spacing: float, xf: wp.array(dtype=wp.transform), meshes: wp.array(dtype=wp.uint64),
           mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3),
           box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3), img: wp.array(dtype=float)):
    tid = wp.tid()
    px = tid % width
    py = tid // width
    u = (float(px) + 0.5 - 0.5 * float(width)) / focal
    v = (0.5 * float(height) - float(py) - 0.5) / focal
    rd = wp.normalize(fwd + right * u + up * v)
    t_ground = float(1.0e6)
    if rd[2] < -1.0e-6:
        t_ground = -eye[2] / rd[2]
    t, n, s = trace(eye, rd, t_ground, False, grid, spacing, xf, meshes, mlo, mhi, box_lo, box_hi)
    sky = 0.02 + 0.10 * wp.max(rd[2] + 0.15, 0.0)
    col = sky
    if s >= 0 or t_ground < 1.0e6:
        p = eye + rd * t
        albedo = float(0.11)
        spec = float(0.0)
        if s >= 0:
            if wp.dot(n, rd) > 0.0:
                n = -n
            albedo = 0.78
            h = wp.normalize(light - rd)
            spec = 0.30 * wp.pow(wp.max(wp.dot(n, h), 0.0), 48.0)
        else:
            n = wp.vec3(0.0, 0.0, 1.0)
            gx = wp.abs(p[0] - wp.round(p[0]))
            gy = wp.abs(p[1] - wp.round(p[1]))
            if wp.min(gx, gy) < 0.012:
                albedo = 0.16
        diff = wp.max(wp.dot(n, light), 0.0)
        if diff > 0.0:
            ts, ns, ss = trace(p + n * 2.0e-3, light, 1.0e6, True, grid, spacing, xf, meshes, mlo, mhi, box_lo, box_hi)
            if ss >= 0:
                diff = 0.0
                spec = 0.0
        amb = 0.20 + 0.10 * n[2]
        lit = albedo * (amb + 0.95 * diff) + spec
        fog = wp.exp(-0.012 * t)
        col = lit * fog + sky * (1.0 - fog)
    img[tid] = col


class Renderer:
    """Grayscale PIL frames of the crowd, 2x2 supersampled."""

    def __init__(self, crowd: Crowd, width, height, ss=2):
        self.grid, self.spacing, self.W, self.H, self.ss, self.n = crowd.grid, crowd.spacing, width, height, ss, crowd.n
        per_body: dict[int, tuple[list, list]] = {}
        for _, body, X, scale, mesh in crowd.visual:
            v = np.asarray(mesh.vertices, np.float32) * np.asarray(scale, np.float32)
            v = _xform(np.asarray(X, np.float32), v)
            pts, idx = per_body.setdefault(body, ([], []))
            base = sum(len(p) for p in pts)
            pts.append(v)
            idx.append(np.asarray(mesh.indices, np.int32).reshape(-1) + base)
        self._meshes, ids = [], np.zeros(NB, np.uint64)
        lo, hi, rad = np.zeros((NB, 3), np.float32), np.zeros((NB, 3), np.float32), np.zeros(NB, np.float32)
        for b, (pts, idx) in per_body.items():
            P = np.concatenate(pts)
            m = geometry.Mesh(wm.from_numpy(P, wp.vec3), wm.from_numpy(np.concatenate(idx), wp.int32))
            self._meshes.append(m)
            ids[b] = m.id
            lo[b], hi[b] = P.min(0) - 1e-3, P.max(0) + 1e-3
            rad[b] = np.linalg.norm(P, axis=1).max()
        self.meshes = wm.from_numpy(ids, wp.uint64)
        wm.keep_resident(*self._meshes)  # the kernels find the meshes through an array of ids
        self.mlo, self.mhi, self.body_r = wm.from_numpy(lo, wp.vec3), wm.from_numpy(hi, wp.vec3), wm.from_numpy(rad, wp.float32)
        self.body_q = wm.empty(crowd.n * NB, wp.transform)
        self.xf = wm.empty(crowd.n * NB, wp.transform)
        self.box_lo, self.box_hi = wm.empty(crowd.n, wp.vec3), wm.empty(crowd.n, wp.vec3)
        self.img = wm.empty(width * height * ss * ss, wp.float32)

    def __call__(self, body_q: np.ndarray, eye, target, fov=36.0, light=(-0.45, -0.35, 0.82)):
        W, H = self.W * self.ss, self.H * self.ss
        self.body_q.numpy()[...] = body_q
        wm.launch(robot_boxes, self.n, [self.body_q, self.body_r, self.grid, self.spacing, self.box_lo, self.box_hi, self.xf])
        eye = np.asarray(eye, np.float32)
        f = np.asarray(target, np.float32) - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        focal = 0.5 * H / math.tan(math.radians(fov) / 2)
        L = np.asarray(light, np.float32); L /= np.linalg.norm(L)
        wm.launch(render, W * H, [W, H, wp.vec3(*eye), wp.vec3(*f), wp.vec3(*r), wp.vec3(*u), focal, wp.vec3(*L),
                                  self.grid, self.spacing, self.xf, self.meshes, self.mlo, self.mhi,
                                  self.box_lo, self.box_hi, self.img])
        wm.synchronize()
        a = self.img.numpy().reshape(self.H, self.ss, self.W, self.ss).mean(axis=(1, 3))
        a = np.clip(a, 0.0, 1.0) ** (1 / 2.2)
        return Image.fromarray((a * 255 + 0.5).astype(np.uint8), "L")


def _xform(X, v):
    p, q = X[:3], X[3:]
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float32)
    return v @ R.T + p


# ---------------------------------------------------------------- video
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=1024)
    ap.add_argument("--spacing", type=float, default=1.7)
    ap.add_argument("--still", type=float, default=None, help="render one GPU frame at this sim time and exit")
    ap.add_argument("--cam", default="hero", choices=["hero", "close", "race"], help="camera for --still")
    ap.add_argument("--hero", type=float, default=8.0, help="seconds of the opening shot (played at sim speed)")
    ap.add_argument("--race", type=float, default=10.0, help="seconds of the wall-clock race")
    ap.add_argument("--ending", type=float, default=5.0, help="seconds of the closing shot (from sim t = 8 s: the third wave)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "demo" / "out" / "humanoids.mp4"))
    args = ap.parse_args()
    nm.route_launches()
    W, H, PW = 1920, 1080, 956

    gpu = Crowd(args.robots, True, args.spacing)
    E = gpu.grid * args.spacing
    close = ((0.0, -3.4, 1.5), (0.0, 1.0, 0.85))  # in the aisle between rows (robots sit at odd multiples of spacing/2)
    wide = ((0.62 * E, -0.48 * E, 0.26 * E), (-0.04 * E, 0.04 * E, 0.4))
    race_cam = ((9.0, -6.8, 3.4), (-0.6, 0.6, 0.6))
    print(f"{args.robots} G1 humanoids ({gpu.grid}x{gpu.grid}), {gpu.model.body_count} bodies, "
          f"{gpu.substeps} substeps per {1e3 * gpu.frame_dt:.1f} ms frame")

    if args.still is not None:
        rend = Renderer(gpu, W, H)
        for _ in range(int(round(args.still / gpu.frame_dt))):
            gpu.step()
        cam = {"hero": wide, "close": close, "race": race_cam}[args.cam]
        rend(gpu.body_q(), *cam)  # compiles
        t0 = time.perf_counter()
        img = rend(gpu.body_q(), *cam)
        print(f"render {1e3 * (time.perf_counter() - t0):.0f} ms")
        out = pathlib.Path(args.out).with_name(f"humanoids_still_{args.cam}_{args.still:.2f}.png")
        img.save(out)
        print("wrote", out)
        return

    dt = gpu.frame_dt
    # 1. timed GPU run (frame 0 compiles: untimed)
    gpu.step()
    g_t, t = [], 0.0
    while t < args.race:
        t0 = time.perf_counter(); gpu.step(); t += time.perf_counter() - t0
        g_t.append(t)
    g_t = np.array(g_t)
    ms_g = 1e3 * g_t[-1] / len(g_t)
    print(f"metal: {len(g_t)} frames in {g_t[-1]:.2f} s ({ms_g:.1f} ms/frame)")
    # 2. timed CPU run, keeping its frames
    cpu = Crowd(args.robots, False, args.spacing)
    cpu.step()
    c_frames, c_t, t = [cpu.body_q()], [], 0.0
    while t < args.race:
        t0 = time.perf_counter(); cpu.step(); t += time.perf_counter() - t0
        c_t.append(t); c_frames.append(cpu.body_q())
    c_t = np.array(c_t)
    ms_c = 1e3 * c_t[-1] / len(c_t)
    print(f"cpu:   {len(c_t)} frames in {c_t[-1]:.2f} s ({ms_c:.1f} ms/frame)   speedup {ms_c / ms_g:.1f}x")

    # 3. GPU replay: render what the video needs; compare with the CPU frames both runs reached
    replay = Crowd(args.robots, True, args.spacing)
    rend_full, rend_panel = Renderer(replay, W, H), Renderer(replay, PW, H)
    n_hero = int(args.hero * args.fps)
    hero_idx = {int(round(k / (args.fps * dt))): k for k in range(n_hero)}
    n_race = int(args.race * args.fps)
    race_g = [int(np.searchsorted(g_t, k / args.fps, side="right")) for k in range(n_race)]
    race_c = [int(np.searchsorted(c_t, k / args.fps, side="right")) for k in range(n_race)]
    n_end = int(args.ending * args.fps)
    end_t0 = 2 * FLIP_PERIOD  # the third backflip wave leaves the centre
    end_idx = {int(round((end_t0 + k / args.fps) / dt)): k for k in range(n_end)}
    need = set(hero_idx) | set(race_g) | set(range(len(c_frames))) | set(end_idx)
    frames_dir = pathlib.Path(args.out).with_suffix("")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    err = 0.0
    for i in range(max(need) + 1):
        replay.step()
        if i not in need:
            continue
        q = replay.body_q()
        if i < len(c_frames):
            err = max(err, float(np.abs(q - c_frames[i])[:, :3].max()))
        if i in hero_idx:
            k = hero_idx[i]
            x = _ease(k / max(n_hero - 1, 1))
            rend_full(q, _lerp(close[0], wide[0], x), _lerp(close[1], wide[1], x)).save(frames_dir / f"hero_{k:05d}.png")
        if i in end_idx:
            k = end_idx[i]
            x = k / max(n_end - 1, 1)
            ang = math.atan2(wide[0][1], wide[0][0]) + 0.28 * x   # a slow orbit around the crowd
            rad = math.hypot(wide[0][0], wide[0][1]) * (1.0 - 0.08 * x)
            eye = (rad * math.cos(ang), rad * math.sin(ang), wide[0][2] * (1.0 - 0.15 * x))
            rend_full(q, eye, wide[1]).save(frames_dir / f"end_{k:05d}.png")
        if i in race_g:
            rend_panel(q, *race_cam).save(frames_dir / f"g_{i:05d}.png")
    print(f"max |pos cpu - pos metal| over {len(c_frames)} common frames: {err:.2e} m")
    for i in sorted(set(race_c)):
        rend_panel(c_frames[i], *race_cam).save(frames_dir / f"c_{i:05d}.png")

    f_big, f_mid, f_small = _font(46, True), _font(30, True), _font(24)
    out_k = 0

    def emit(img):
        nonlocal out_k
        img.convert("RGB").save(frames_dir / f"v_{out_k:05d}.png")
        out_k += 1

    for k in range(n_hero):
        img = Image.open(frames_dir / f"hero_{k:05d}.png").convert("L")
        a = min(1.0, k / (0.6 * args.fps))
        img = _scrim(Image.eval(img, lambda v: int(v * a)))
        _text(img, (56, 48), f"{args.robots:,} Unitree G1 humanoids", f_big)
        _text(img, (56, 104), "NVIDIA Newton on an Apple M4 GPU", f_mid, 215)
        _text(img, (56, 148), "played at simulation speed", f_small, 160)
        emit(img)
    for k in range(n_race):
        canvas = Image.new("L", (W, H), 70)
        left = Image.open(frames_dir / f"c_{race_c[k]:05d}.png").convert("L")
        right = Image.open(frames_dir / f"g_{race_g[k]:05d}.png").convert("L")
        for img, title, ms, i, x0 in ((left, "Warp CPU", ms_c, race_c[k], 0), (right, "Apple M4 GPU", ms_g, race_g[k], W - PW)):
            img = _scrim(img, top=300, bottom=140, strength=0.94)
            _text(img, (40, 44), title, f_big)
            _text(img, (40, 100), f"{ms:.0f} ms per frame", f_mid, 215)
            _text(img, (40, 142), f"simulated {i * dt:.2f} s", f_mid, 235)
            canvas.paste(img, (x0, 0))
        _text(canvas, (W // 2, H - 40), f"wall clock {k / args.fps:4.1f} s", f_small, 230, "md")
        emit(canvas)
    # closing shot: the crowd mid-wave, the numbers over it, fade to black
    f_huge = _font(84, True)
    for k in range(n_end):
        img = _scrim(Image.open(frames_dir / f"end_{k:05d}.png").convert("L"), top=420, bottom=200, strength=0.85)
        img = _scrim(img, top=1, bottom=110, strength=0.9)  # a darker band behind the small print
        a_text = min(1.0, k / (0.5 * args.fps))                      # text fades in over 0.5 s
        fade = min(1.0, (n_end - 1 - k) / (1.0 * args.fps))          # all fades out over the last 1 s
        _text(img, (W // 2, 96), f"{ms_c / ms_g:.1f}x faster on a MacBook GPU", f_huge, int(255 * a_text), "ma")
        _text(img, (W // 2, 206), f"{args.robots:,} humanoids \u00b7 NVIDIA Newton \u00b7 Apple M4", f_mid, int(215 * a_text), "ma")
        _text(img, (W // 2, 272), "warp-on-metal", f_big, int(255 * a_text), "ma")
        _text(img, (W // 2, H - 44), "choreography scripted (pelvis path, joint targets); Newton simulates the bodies \u00b7 "
              "rendered by a ray tracer in Warp, also on the M4", f_small, int(185 * a_text), "md")
        emit(Image.eval(img, lambda v: int(v * fade)))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(frames_dir / "v_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", args.out], check=True)
    shutil.rmtree(frames_dir)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
