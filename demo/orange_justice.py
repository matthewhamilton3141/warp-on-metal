"""Unitree G1s learn the Orange Justice dance by reinforcement learning, trained on an Apple M4 GPU.

Nothing is scripted at run time. Each G1 is a free body under gravity in NVIDIA Newton (XPBD, joint
drives, contacts), and a neural network sets its 29 joint targets 50 times a second from what the
robot senses. The network learns by PPO to imitate a reference dance (DeepMimic-style motion
imitation): reward for matching the reference's joint angles, velocities, hand and foot positions and
pelvis pose, and an episode ends when the robot falls. The reference comes from a 3D animation of the
dance (or a video of it), retargeted onto the G1 by demo/video_to_motion.py.

Reference animation: "Orange justice" by Coldary (https://sketchfab.com/Coldary),
https://sketchfab.com/3d-models/orange-justice-31b3596641af4e238c1491c450cc6df5, licensed CC BY 4.0
(http://creativecommons.org/licenses/by/4.0/). Changed: only its skeleton's motion is used, retargeted onto
the Unitree G1's joint angles; the model itself is not included in this repository.

Every physics step, observation and reward runs in Warp kernels on the M4 through warp-on-metal; the
network trains with PyTorch on the same GPU (MPS).

    .venv/bin/python demo/video_to_motion.py orange_justice.glb --name oj   # → demo/out/oj_motion.npz
    .venv/bin/python demo/orange_justice.py preview          # filmstrip of the reference, no physics
    .venv/bin/python demo/orange_justice.py train            # → demo/out/oj_policy.pt
    .venv/bin/python demo/orange_justice.py play             # the trained crowd → demo/out/orange_justice.mp4
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, os.environ.get("WARP_METAL_ROOT", str(ROOT)))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.quiet = True
logging.getLogger("trimesh").setLevel(logging.CRITICAL)

import newton  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import humanoids as Hm  # noqa: E402
import newton_metal as nm  # noqa: E402
import warp_metal as wm  # noqa: E402

OUT = ROOT / "demo" / "out"
NQ, NB, ND = 36, 30, 29      # joint coordinates, bodies, actuated joints per G1
NREF = 240                   # reference samples per loop of the dance
MOTION = OUT / "oj_motion.npz"
# actuated joint j = joint coordinate j + 7
LHP, LHR, LHY, LK, LAP, LAR = 0, 1, 2, 3, 4, 5
RHP, RHR, RHY, RK, RAP, RAR = 6, 7, 8, 9, 10, 11
WY, WR, WP = 12, 13, 14
LSP, LSR, LSY, LE = 15, 16, 17, 18
RSP, RSR, RSY, RE = 22, 23, 24, 25
KEY_BODIES = [6, 12, 22, 29, 19, 26, 4, 10]   # feet, hands, elbows, knees


# ---------------------------------------------------------------- the reference dance
def load_motion(path=MOTION, smooth_s=0.03):
    """A looping G1 motion from demo/video_to_motion.py, resampled to NREF samples: joint angles, pelvis
    orientation and the loop's length in seconds."""
    d = np.load(path)
    q, rot, fps = d["q"].astype(np.float64), d["root_rot"].astype(np.float64), float(d["fps"])
    n = len(q)
    x = np.arange(NREF) * n / NREF
    i0 = np.floor(x).astype(int) % n
    i1 = (i0 + 1) % n
    f = (x - np.floor(x))[:, None]
    r1 = rot[i1] * np.sign(np.sum(rot[i0] * rot[i1], 1, keepdims=True))
    r = rot[i0] * (1 - f) + r1 * f
    qs = q[i0] * (1 - f) + q[i1] * f
    # pose estimation jitters from frame to frame: low-pass the loop (Gaussian, ~0.1 s, wrapping around)
    sigma = smooth_s * NREF / (n / fps)
    k = np.exp(-0.5 * (np.arange(-int(4 * sigma) - 1, int(4 * sigma) + 2) / sigma) ** 2)
    k /= k.sum()
    lp = lambda a: sum(w * np.roll(a, sh, 0) for sh, w in zip(range(-(len(k) // 2), len(k) // 2 + 1), k))  # noqa: E731
    qs, r = lp(qs), lp(r)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    return dict(q=qs.astype(np.float32), rot=r.astype(np.float32), period=n / fps, smooth_lp=lp)


def _quat_rotate(qt, v):
    x, y, z, w = qt
    u = np.array([x, y, z])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)


def g1_free():
    """One G1 for training: Newton's G1 with every body dynamic (nothing holds the pelvis)."""
    g1, visual = Hm.g1_builder()
    g1.body_flags[0] = int(newton.BodyFlags.DYNAMIC)
    for i in range(6, g1.joint_dof_count):
        g1.joint_target_ke[i] = float(os.environ.get("OJ_KE", 500.0))
        g1.joint_target_kd[i] = float(os.environ.get("OJ_KD", 10.0))
    return g1, visual


def _sole_height(g1, m, q):
    """Pelvis height that puts the lowest sole point at z = 0, and every body's transform, for joint coordinates q."""
    feet = [i for i in range(g1.shape_count) if g1.shape_body[i] in (6, 12)
            and (g1.shape_flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES))]
    s = m.state()
    newton.eval_fk(m, wp.array(q, dtype=float, device="cpu"), m.joint_qd, s)
    bq = s.body_q.numpy()
    lo = 0.0
    for i in feet:
        he = np.asarray(g1.shape_scale[i], np.float32)
        c = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T.astype(np.float32) * he
        c = Hm._xform(bq[g1.shape_body[i]].astype(np.float32), Hm._xform(np.asarray(g1.shape_transform[i], np.float32), c))
        lo = min(lo, float(c[:, 2].min()))
    return -lo, bq


def build_reference(g1, motion):
    """Tables over one loop: joint angles and velocities; the pelvis's position (feet centred on the spot),
    orientation, velocity, gravity in its frame and heading; key-body positions relative to the pelvis in
    its heading frame."""
    m = g1.finalize(device="cpu")
    q, rot, period = motion["q"], motion["rot"], motion["period"]
    dt = period / NREF
    qd = (np.roll(q, -1, 0) - np.roll(q, 1, 0)) / (2 * dt)
    root = np.zeros((NREF, 7), np.float32)
    keys = np.zeros((NREF, len(KEY_BODIES), 3), np.float32)
    grav, head = np.zeros((NREF, 3), np.float32), np.zeros((NREF, 2), np.float32)
    for i in range(NREF):
        full = np.zeros(NQ, np.float32)
        full[3:7], full[7:] = rot[i], q[i]
        z, bq = _sole_height(g1, m, full)
        mid = 0.5 * (bq[6, :2] + bq[12, :2])
        root[i, :2], root[i, 2], root[i, 3:] = -mid, z, rot[i]
        fwd = _quat_rotate(rot[i], np.array([1.0, 0.0, 0.0]))
        h = fwd[:2] / max(np.linalg.norm(fwd[:2]), 1e-6)
        head[i] = h
        rel = bq[KEY_BODIES, :3] - bq[0, :3]
        keys[i] = np.stack([h[0] * rel[:, 0] + h[1] * rel[:, 1], -h[1] * rel[:, 0] + h[0] * rel[:, 1], rel[:, 2]], 1)
        inv = np.array([-rot[i][0], -rot[i][1], -rot[i][2], rot[i][3]])
        grav[i] = _quat_rotate(inv, np.array([0.0, 0.0, -1.0]))
    root[:, :3] = motion["smooth_lp"](root[:, :3])   # the feet-centred spot jitters with the pose estimate too
    vel = np.zeros((NREF, 6), np.float32)
    vel[:, :3] = (np.roll(root[:, :3], -1, 0) - np.roll(root[:, :3], 1, 0)) / (2 * dt)
    for i in range(NREF):   # angular velocity from the quaternion's rate of change
        a, b = root[i - 1, 3:], root[(i + 1) % NREF, 3:]
        b = b * np.sign(np.dot(a, b))
        ax, ay, az, aw = -a[0], -a[1], -a[2], a[3]          # conj(a)
        bx, by, bz, bw = b
        dx = bw * ax + bx * aw + by * az - bz * ay           # b * conj(a)
        dy = bw * ay - bx * az + by * aw + bz * ax
        dz = bw * az + bx * ay - by * ax + bz * aw
        dw = bw * aw - bx * ax - by * ay - bz * az
        vel[i, 3:] = np.array([dx, dy, dz]) * (2.0 / (2 * dt)) * np.sign(dw if dw != 0 else 1.0)
    return dict(q=q, qd=qd.astype(np.float32), z=root[:, 2].copy(), root=root, vel=vel, grav=grav, head=head,
                keys=keys, period=period)


class _Layout:
    """What the renderer needs to know about a crowd."""

    def __init__(self, n, spacing, visual):
        self.n, self.spacing, self.visual = n, spacing, visual
        self.grid = int(math.ceil(math.sqrt(n)))


def preview(args):
    """Filmstrip of the reference over one cycle, posed by forward kinematics alone."""
    g1, visual = g1_free()
    ref = build_reference(g1, load_motion(args.motion))
    m = g1.finalize(device="cpu")
    r = Hm.Renderer(_Layout(1, 1.7, visual), 400, 480, ss=2)
    tiles = []
    for k in range(args.frames):
        i = int(k * NREF / args.frames)
        full = np.zeros(NQ, np.float32)
        full[:7], full[7:] = ref["root"][i], ref["q"][i]
        _, bq = _sole_height(g1, m, full)
        th = math.atan2(0.9, 3.2) + math.radians(args.view)   # + orbits to the robot's left, - to its right
        img = r(bq, (3.32 * math.cos(th), 3.32 * math.sin(th), 1.1), (0.0, 0.0, 0.75), fov=36)
        ImageDraw.Draw(img).text((8, 8), f"phase {i / NREF:.2f}", fill=255)
        tiles.append(img)
    sheet = Image.new("L", (400 * len(tiles), 480))
    for k, im in enumerate(tiles):
        sheet.paste(im, (400 * k, 0))
    OUT.mkdir(exist_ok=True)
    sheet.save(args.out or OUT / "oj_reference.png")
    print("wrote", args.out or OUT / "oj_reference.png")


# ---------------------------------------------------------------- the training environment (Warp kernels)
OBS = 103        # observation size, see `observe`
CTRL_DT = 0.02   # the policy acts at 50 Hz
NREF_C, ND_C, NQ_C, NB_C = (wp.constant(v) for v in (NREF, ND, NQ, NB))
NK_C = wp.constant(len(KEY_BODIES))


@wp.func
def ref_at(tab: wp.array(dtype=float), stride: int, phase: float, j: int):
    """Reference table value j at a cycle phase, linearly interpolated (the tables hold one cycle)."""
    x = (phase - wp.floor(phase)) * float(NREF_C)
    i0 = int(x)
    f = x - float(i0)
    i0 = i0 % NREF_C
    i1 = (i0 + 1) % NREF_C
    return tab[i0 * stride + j] * (1.0 - f) + tab[i1 * stride + j] * f


@wp.func
def home(w: int, grid: int, spacing: float):
    return wp.vec3((float(w % grid) - 0.5 * float(grid - 1)) * spacing, (float(w // grid) - 0.5 * float(grid - 1)) * spacing, 0.0)


@wp.kernel
def apply_action(period: float, scale: float, ref_q: wp.array(dtype=float), action: wp.array(dtype=float),
                 phase0: wp.array(dtype=float), steps: wp.array(dtype=int), lo: wp.array(dtype=float),
                 hi: wp.array(dtype=float), target: wp.array(dtype=float)):
    """Joint targets = the reference at the end of this control step + the policy's correction."""
    w = wp.tid()
    ph = phase0[w] + float(steps[w] + 1) * CTRL_DT_C / period
    for j in range(ND_C):
        t = ref_at(ref_q, ND_C, ph, j) + scale * action[w * ND_C + j]
        target[w * NQ_C + 7 + j] = wp.clamp(t, lo[j], hi[j])


@wp.kernel
def evaluate(grid: int, spacing: float, period: float, max_steps: int,
             ref_q: wp.array(dtype=float), ref_qd: wp.array(dtype=float), ref_z: wp.array(dtype=float),
             ref_keys: wp.array(dtype=float), key_bodies: wp.array(dtype=int), ref_root: wp.array(dtype=float),
             ref_grav: wp.array(dtype=float), ref_head: wp.array(dtype=float),
             body_q: wp.array(dtype=wp.transform), joint_q: wp.array(dtype=float), joint_qd: wp.array(dtype=float),
             phase0: wp.array(dtype=float), steps: wp.array(dtype=int),
             action: wp.array(dtype=float), last_action: wp.array(dtype=float),
             rew: wp.array(dtype=float), done: wp.array(dtype=int), terms: wp.array(dtype=float)):
    """DeepMimic-style imitation reward, and whether the episode ends (1: fell, 2: time limit)."""
    w = wp.tid()
    steps[w] = steps[w] + 1
    ph = phase0[w] + float(steps[w]) * CTRL_DT_C / period
    X = body_q[w * NB_C]
    p = wp.transform_get_translation(X)
    r = wp.transform_get_rotation(X)
    g = wp.quat_rotate_inv(r, wp.vec3(0.0, 0.0, -1.0))
    ep = float(0.0)
    ev = float(0.0)
    for j in range(ND_C):
        d = joint_q[w * NQ_C + 7 + j] - ref_at(ref_q, ND_C, ph, j)
        ep += d * d
        dv = joint_qd[w * (NQ_C - 1) + 6 + j] - ref_at(ref_qd, ND_C, ph, j)
        ev += dv * dv
    fwd = wp.quat_rotate(r, wp.vec3(1.0, 0.0, 0.0))
    qh = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -wp.atan2(fwd[1], fwd[0]))  # world -> heading frame
    ek = float(0.0)
    for k in range(NK_C):
        rel = wp.quat_rotate(qh, wp.transform_get_translation(body_q[w * NB_C + key_bodies[k]]) - p)
        ref = wp.vec3(ref_at(ref_keys, NK_C * 3, ph, 3 * k), ref_at(ref_keys, NK_C * 3, ph, 3 * k + 1),
                      ref_at(ref_keys, NK_C * 3, ph, 3 * k + 2))
        ek += wp.length_sq(rel - ref)
    dz = p[2] - ref_at(ref_z, 1, ph, 0)
    g_ref = wp.vec3(ref_at(ref_grav, 3, ph, 0), ref_at(ref_grav, 3, ph, 1), ref_at(ref_grav, 3, ph, 2))
    eg = wp.length_sq(g - g_ref)
    spot = home(w, grid, spacing) + wp.vec3(ref_at(ref_root, 7, ph, 0), ref_at(ref_root, 7, ph, 1), 0.0)
    exy = (p[0] - spot[0]) * (p[0] - spot[0]) + (p[1] - spot[1]) * (p[1] - spot[1])
    ea = float(0.0)
    for j in range(ND_C):
        da = action[w * ND_C + j] - last_action[w * ND_C + j]
        ea += da * da
        last_action[w * ND_C + j] = action[w * ND_C + j]
    r_pose = wp.exp(-2.0 * ep)
    r_vel = wp.exp(-0.01 * ev)
    r_key = wp.exp(-10.0 * ek)
    hr = wp.vec2(ref_at(ref_head, 2, ph, 0), ref_at(ref_head, 2, ph, 1))
    eh = 1.0 - (fwd[0] * hr[0] + fwd[1] * hr[1]) / wp.max(wp.sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1]) * wp.length(hr), 1.0e-6)
    r_root = wp.exp(-40.0 * dz * dz - 5.0 * eg - 4.0 * eh)
    r_xy = wp.exp(-5.0 * exy)
    rew[w] = 0.35 * r_pose + 0.1 * r_vel + 0.2 * r_key + 0.15 * r_root + 0.2 * r_xy - 0.005 * ea
    terms[w * 5 + 0] = r_pose
    terms[w * 5 + 1] = r_vel
    terms[w * 5 + 2] = r_key
    terms[w * 5 + 3] = r_root
    terms[w * 5 + 4] = r_xy
    d_ = int(0)
    if steps[w] >= max_steps:
        d_ = 2
    # fell, or wandered more than 0.6 m off its spot; written so a NaN state (a blown-up sim) also ends the
    # episode, since every comparison with NaN is false
    if not (p[2] >= 0.45 and g[2] <= -0.5 and exy <= 0.36):
        d_ = 1
    if wp.isnan(rew[w]):
        rew[w] = 0.0
        d_ = 1
    done[w] = d_


@wp.kernel
def reset(seed: int, fixed_phase: float, grid: int, spacing: float, ref_q: wp.array(dtype=float), ref_qd: wp.array(dtype=float),
          ref_root: wp.array(dtype=float), ref_vel: wp.array(dtype=float), done: wp.array(dtype=int), phase0: wp.array(dtype=float),
          steps: wp.array(dtype=int), last_action: wp.array(dtype=float),
          joint_q: wp.array(dtype=float), joint_qd: wp.array(dtype=float), mask: wp.array(dtype=int)):
    """Finished episodes restart at a random point of the dance, posed and moving as the reference is there."""
    w = wp.tid()
    mask[w] = 0
    if done[w] == 0:
        return
    rng = wp.rand_init(seed, w)
    ph = wp.randf(rng)
    if fixed_phase >= 0.0:
        ph = fixed_phase
    phase0[w] = ph
    steps[w] = 0
    h = home(w, grid, spacing)
    q = w * NQ_C
    joint_q[q + 0] = h[0] + ref_at(ref_root, 7, ph, 0)
    joint_q[q + 1] = h[1] + ref_at(ref_root, 7, ph, 1)
    joint_q[q + 2] = ref_at(ref_root, 7, ph, 2) + 0.01
    rq = wp.normalize(wp.quat(ref_at(ref_root, 7, ph, 3), ref_at(ref_root, 7, ph, 4), ref_at(ref_root, 7, ph, 5),
                              ref_at(ref_root, 7, ph, 6)))
    joint_q[q + 3] = rq[0]
    joint_q[q + 4] = rq[1]
    joint_q[q + 5] = rq[2]
    joint_q[q + 6] = rq[3]
    d = w * (NQ_C - 1)
    for k in range(6):
        joint_qd[d + k] = ref_at(ref_vel, 6, ph, k)
    for j in range(ND_C):
        joint_q[q + 7 + j] = ref_at(ref_q, ND_C, ph, j)
        joint_qd[d + 6 + j] = ref_at(ref_qd, ND_C, ph, j)
        last_action[w * ND_C + j] = 0.0
    mask[w] = 1


@wp.kernel
def mask_to_bool(m: wp.array(dtype=int), b: wp.array(dtype=wp.bool)):
    w = wp.tid()
    b[w] = m[w] != 0


@wp.kernel
def observe(grid: int, spacing: float, period: float, ref_q: wp.array(dtype=float), ref_root: wp.array(dtype=float),
            ref_head: wp.array(dtype=float), body_q: wp.array(dtype=wp.transform),
            body_qd: wp.array(dtype=wp.spatial_vector), joint_q: wp.array(dtype=float), joint_qd: wp.array(dtype=float),
            phase0: wp.array(dtype=float), steps: wp.array(dtype=int), last_action: wp.array(dtype=float),
            obs: wp.array(dtype=float)):
    """What the policy sees: pelvis height, tilt and velocities in its own frame, joint angles relative to the
    reference, joint speeds, its last action and where it is in the dance."""
    w = wp.tid()
    o = w * OBS_C
    ph = phase0[w] + float(steps[w]) * CTRL_DT_C / period
    X = body_q[w * NB_C]
    r = wp.transform_get_rotation(X)
    v = body_qd[w * NB_C]
    g = wp.quat_rotate_inv(r, wp.vec3(0.0, 0.0, -1.0))
    lin = wp.quat_rotate_inv(r, wp.vec3(v[0], v[1], v[2]))
    ang = wp.quat_rotate_inv(r, wp.vec3(v[3], v[4], v[5]))
    obs[o + 0] = wp.transform_get_translation(X)[2]
    for k in range(3):
        obs[o + 1 + k] = g[k]
        obs[o + 4 + k] = lin[k]
        obs[o + 7 + k] = 0.25 * ang[k]
    for j in range(ND_C):
        obs[o + 10 + j] = joint_q[w * NQ_C + 7 + j] - ref_at(ref_q, ND_C, ph, j)
        obs[o + 39 + j] = 0.1 * joint_qd[w * (NQ_C - 1) + 6 + j]
        obs[o + 68 + j] = last_action[w * ND_C + j]
    obs[o + 97] = wp.sin(2.0 * wp.pi * ph)
    obs[o + 98] = wp.cos(2.0 * wp.pi * ph)
    # which way it faces, and where its spot is, in its own heading frame
    fwd = wp.quat_rotate(r, wp.vec3(1.0, 0.0, 0.0))
    yaw = wp.atan2(fwd[1], fwd[0])
    yaw_ref = wp.atan2(ref_at(ref_head, 2, ph, 1), ref_at(ref_head, 2, ph, 0))
    obs[o + 99] = wp.sin(yaw - yaw_ref)
    obs[o + 100] = wp.cos(yaw - yaw_ref)
    off = home(w, grid, spacing) + wp.vec3(ref_at(ref_root, 7, ph, 0), ref_at(ref_root, 7, ph, 1), 0.0) - wp.transform_get_translation(X)
    off_h = wp.quat_rotate(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -yaw), wp.vec3(off[0], off[1], 0.0))
    obs[o + 101] = off_h[0]
    obs[o + 102] = off_h[1]


OBS_C = wp.constant(OBS)
CTRL_DT_C = wp.constant(CTRL_DT)


class DanceEnv:
    """n G1s on a grid, each an independent episode, everything on the M4."""

    def __init__(self, n, spacing=2.0, substeps=4, iterations=4, max_seconds=10.0, action_scale=0.25,
                 auto_reset=True, fixed_phase=-1.0, motion=MOTION):
        g1, self.visual = g1_free()
        ref = build_reference(g1, load_motion(motion))
        self.ref, self.period = ref, float(ref["period"])
        lo = np.asarray(g1.joint_limit_lower[6:], np.float32) + 0.1
        hi = np.asarray(g1.joint_limit_upper[6:], np.float32) - 0.1
        scene = newton.ModelBuilder()
        scene.replicate(g1, n)
        scene.add_ground_plane()
        self.model = scene.finalize(device="cpu")
        self.n, self.spacing, self.grid = n, spacing, int(math.ceil(math.sqrt(n)))
        self.substeps, self.max_steps, self.scale = substeps, int(max_seconds / CTRL_DT), action_scale
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=iterations)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        nm.to_metal(self, self.model, self.state_0, self.state_1, self.control, self.contacts,
                    self.collision_pipeline, self.solver)
        f = lambda a, t=wp.float32: wm.from_numpy(np.ascontiguousarray(a).reshape(-1), t)  # noqa: E731
        self.ref_q, self.ref_qd, self.ref_z, self.ref_keys = f(ref["q"]), f(ref["qd"]), f(ref["z"]), f(ref["keys"])
        self.ref_root, self.ref_vel, self.ref_grav, self.ref_head = f(ref["root"]), f(ref["vel"]), f(ref["grav"]), f(ref["head"])
        self.key_bodies = f(np.array(KEY_BODIES, np.int32), wp.int32)
        self.lo, self.hi = f(lo), f(hi)
        self.phase0, self.steps = wm.zeros(n, wp.float32), wm.zeros(n, wp.int32)
        self.action, self.last_action = wm.zeros(n * ND, wp.float32), wm.zeros(n * ND, wp.float32)
        self.rew, self.done, self.terms = wm.zeros(n, wp.float32), wm.zeros(n, wp.int32), wm.zeros(n * 5, wp.float32)
        self.mask_i, self.mask = wm.zeros(n, wp.int32), wm.zeros(n, wp.bool)
        self.obs = wm.zeros(n * OBS, wp.float32)
        self.seed, self.auto_reset, self.fixed_phase = 0, auto_reset, fixed_phase

    def _launch(self, k, args):
        wp.launch(k, self.n, args, device="cpu")   # route_launches sends it to the M4

    def _reset_done(self):
        s = self.state_0
        self.seed += 1
        self._launch(reset, [self.seed, self.fixed_phase, self.grid, self.spacing, self.ref_q, self.ref_qd, self.ref_root,
                             self.ref_vel, self.done,
                             self.phase0, self.steps, self.last_action, s.joint_q, s.joint_qd, self.mask_i])
        self._launch(mask_to_bool, [self.mask_i, self.mask])
        newton.eval_fk(self.model, s.joint_q, s.joint_qd, s, mask=self.mask)

    def _observe(self):
        s = self.state_0
        self._launch(observe, [self.grid, self.spacing, self.period, self.ref_q, self.ref_root, self.ref_head, s.body_q, s.body_qd, s.joint_q, s.joint_qd, self.phase0,
                               self.steps, self.last_action, self.obs])
        return self.obs.numpy().reshape(self.n, OBS).copy()

    def reset_all(self):
        with nm.metal_allocations():
            wm.copy(self.done, np.ones(self.n, np.int32))
            self._reset_done()
            obs = self._observe()
        wm.copy(self.done, np.zeros(self.n, np.int32))
        return obs

    def reset_where(self, which: np.ndarray):
        """Restart the episodes flagged in `which` (n,) and return fresh observations for every robot."""
        with nm.metal_allocations():
            wm.copy(self.done, which.astype(np.int32))
            self._reset_done()
            obs = self._observe()
        wm.copy(self.done, np.zeros(self.n, np.int32))
        return obs

    def step(self, actions: np.ndarray):
        """Apply actions (n, 29) for one 20 ms control step; returns obs, reward, done (0, 1 fell, 2 time limit)."""
        dt = CTRL_DT / self.substeps
        with nm.metal_allocations():
            wm.copy(self.action, actions.astype(np.float32))
            self._launch(apply_action, [self.period, self.scale, self.ref_q, self.action, self.phase0, self.steps,
                                        self.lo, self.hi, self.control.joint_target_q])
            for _ in range(self.substeps):
                self.state_0.clear_forces()
                self.collision_pipeline.collide(self.state_0, self.contacts)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, dt)
                self.state_0, self.state_1 = self.state_1, self.state_0
            s = self.state_0
            newton.eval_ik(self.model, s, s.joint_q, s.joint_qd)
            self._launch(evaluate, [self.grid, self.spacing, self.period, self.max_steps, self.ref_q, self.ref_qd,
                                    self.ref_z, self.ref_keys, self.key_bodies, self.ref_root, self.ref_grav,
                                    self.ref_head, s.body_q, s.joint_q, s.joint_qd,
                                    self.phase0, self.steps, self.action, self.last_action, self.rew, self.done,
                                    self.terms])
            rew, done = self.rew.numpy().copy(), self.done.numpy().copy()
            terms = self.terms.numpy().reshape(self.n, 5).copy()
            if self.auto_reset:
                self._reset_done()
            obs = self._observe()
        return obs, rew, done, terms

    def body_q(self):
        return self.state_0.body_q.numpy().copy()


# ---------------------------------------------------------------- PPO (PyTorch on the M4 via MPS)
def _torch():
    import torch
    return torch, torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_policy(torch, obs_dim, act_dim, init_std=0.8):
    nn = torch.nn

    def mlp(out):
        return nn.Sequential(nn.Linear(obs_dim, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                             nn.Linear(256, 128), nn.ELU(), nn.Linear(128, out))

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor, self.critic = mlp(act_dim), mlp(1)
            self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))
            self.register_buffer("mean", torch.zeros(obs_dim))
            self.register_buffer("var", torch.ones(obs_dim))
            self.register_buffer("count", torch.tensor(1e-4))

        def normalize(self, o, update=False):
            if update:
                bm, bv, bc = o.mean(0), o.var(0, unbiased=False), o.shape[0]
                d, tot = bm - self.mean, self.count + bc
                self.mean += d * bc / tot
                self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
                self.count = tot
            return ((o - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-5.0, 5.0)

    return ActorCritic()


def train(args):
    torch, dev = _torch()
    nm.route_launches()
    env = DanceEnv(args.envs, motion=args.motion)
    pol = make_policy(torch, OBS, ND).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    lr, T, N = args.lr, args.horizon, args.envs
    gamma, lam, clip, desired_kl = 0.99, 0.95, 0.2, 0.01
    out = pathlib.Path(args.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    start_it = 0
    if args.resume and out.exists():
        ck = torch.load(out, map_location=dev)
        pol.load_state_dict(ck["policy"])
        start_it = ck.get("iteration", 0)
        if "optim" in ck:
            opt.load_state_dict(ck["optim"])
            lr = ck.get("lr", lr)
        else:
            # no Adam moments saved: a fresh Adam's first steps move every weight by about lr, which at the
            # default rate wrecks a trained policy (KL ~100); start tiny and let the KL schedule raise it
            lr = 1e-5
        for gq in opt.param_groups:
            gq["lr"] = lr
        print("resumed from", out, "iteration", start_it)
    obs = env.reset_all()
    ep_len = np.zeros(N)
    finished = []
    t_start = time.time()
    log = open(out.with_suffix(".log"), "a")
    rates, slow, nan_rows = [], 0, 0
    for it in range(start_it, start_it + args.iters):
        t0 = time.time()
        b_obs = torch.zeros(T, N, OBS, device=dev)
        b_act = torch.zeros(T, N, ND, device=dev)
        b_mu = torch.zeros(T, N, ND, device=dev)
        std_old = pol.log_std.exp().detach().clone()
        b_logp, b_val, b_rew, b_done = (torch.zeros(T, N, device=dev) for _ in range(4))
        term_sum = np.zeros(5)
        with torch.no_grad():
            for t in range(T):
                o = pol.normalize(torch.from_numpy(obs).to(dev), update=True)
                mu = pol.actor(o)
                std = pol.log_std.exp()
                a = mu + std * torch.randn_like(mu)
                dist = torch.distributions.Normal(mu, std)
                b_obs[t], b_act[t], b_mu[t] = o, a, mu
                b_logp[t] = dist.log_prob(a).sum(-1)
                v = pol.critic(o).squeeze(-1)
                b_val[t] = v
                obs, rew, done, terms = env.step(a.clamp(-4.0, 4.0).cpu().numpy())
                terms = np.nan_to_num(terms)   # a robot the kernel caught blowing up still reports NaN terms
                bad = ~(np.isfinite(obs).all(1) & np.isfinite(rew))
                if bad.any():   # last line of defence: one NaN row would poison the shared normalizer
                    obs = np.nan_to_num(env.reset_where(bad))
                    rew, terms = np.nan_to_num(rew), np.nan_to_num(terms)
                    done = np.where(bad, 1, done)
                    nan_rows += int(bad.sum())
                term_sum += terms.mean(0)
                r = torch.from_numpy(rew).to(dev)
                timeout = torch.from_numpy((done == 2).astype(np.float32)).to(dev)
                b_rew[t] = r + gamma * v * timeout
                b_done[t] = torch.from_numpy((done != 0).astype(np.float32)).to(dev)
                ep_len += 1
                for i in np.nonzero(done)[0]:
                    finished.append(ep_len[i])
                    ep_len[i] = 0
            last_v = pol.critic(pol.normalize(torch.from_numpy(obs).to(dev))).squeeze(-1)
            adv = torch.zeros(T, N, device=dev)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = last_v if t == T - 1 else b_val[t + 1]
                nonterm = 1.0 - b_done[t]
                delta = b_rew[t] + gamma * nv * nonterm - b_val[t]
                gae = delta + gamma * lam * nonterm * gae
                adv[t] = gae
            ret = adv + b_val
        t_sim = time.time() - t0
        fo, fa, fmu, flp, fadv, fret = (x.reshape(T * N, *x.shape[2:]) for x in (b_obs, b_act, b_mu, b_logp, adv, ret))
        fadv = (fadv - fadv.mean()) / (fadv.std() + 1e-8)
        mb = T * N // args.minibatches
        kl_mean = 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(T * N, device=dev)
            for k in range(args.minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                mu = pol.actor(fo[idx])
                std = pol.log_std.exp()
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(fa[idx]).sum(-1)
                with torch.no_grad():
                    # KL(old || new) between diagonal Gaussians, summed over joints, averaged over the batch
                    kl = (torch.log(std / std_old) + (std_old ** 2 + (fmu[idx] - mu) ** 2) / (2 * std ** 2) - 0.5).sum(-1).mean().item()
                    kl_mean = kl
                    if kl > desired_kl * 2.0:
                        lr = max(1e-5, lr / 1.5)
                    elif kl < desired_kl / 2.0:
                        lr = min(1e-2, lr * 1.5)
                    for gq in opt.param_groups:
                        gq["lr"] = lr
                ratio = torch.exp(lp - flp[idx])
                s1 = ratio * fadv[idx]
                s2 = ratio.clamp(1 - clip, 1 + clip) * fadv[idx]
                v = pol.critic(fo[idx]).squeeze(-1)
                loss = -torch.min(s1, s2).mean() + (fret[idx] - v).pow(2).mean() - 0.002 * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
        dt_it = time.time() - t0
        mean_len = float(np.mean(finished[-200:])) * CTRL_DT if finished else 0.0
        tm = term_sum / T
        line = (f"it {it:5d}  {T * N / dt_it:7.0f} samples/s (sim {t_sim:.1f}s, update {dt_it - t_sim:.1f}s)  "
                f"reward {b_rew.mean().item():.3f}  episode {mean_len:5.2f}s  pose {tm[0]:.2f} vel {tm[1]:.2f} "
                f"key {tm[2]:.2f} root {tm[3]:.2f} xy {tm[4]:.2f}  std {pol.log_std.exp().mean().item():.2f}  "
                f"lr {lr:.1e} kl {kl_mean:.3f}  wall {(time.time() - t_start) / 60:.1f} min"
                + (f"  nan-reset {nan_rows}" if nan_rows else ""))
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        # stall guard: when something else takes the GPU, throughput collapses and macOS can starve
        # WindowServer into a watchdog panic; save and stop instead of fighting for it
        rates.append(T * N / dt_it)
        base = float(np.median(rates[1:21])) if len(rates) > 5 else None
        slow = slow + 1 if base and rates[-1] < 0.4 * base else 0
        if (it + 1) % 25 == 0 or it == start_it + args.iters - 1 or slow >= 5:
            torch.save({"policy": pol.state_dict(), "optim": opt.state_dict(), "lr": lr, "iteration": it + 1}, out)
        if slow >= 5:
            print(f"throughput fell to {rates[-1]:.0f} samples/s (baseline {base:.0f}): saved iteration {it + 1} "
                  "and stopped; resume with --resume", flush=True)
            break



def _load_policy(path):
    torch, dev = _torch()
    pol = make_policy(torch, OBS, ND).to(dev)
    ck = torch.load(path, map_location=dev)
    pol.load_state_dict(ck["policy"])
    pol.eval()
    return torch, dev, pol, ck.get("iteration", 0)


def rollout(args):
    """Run the trained policy (its mean action, no noise) and return the frames' body poses."""
    torch, dev, pol, iteration = _load_policy(args.policy)
    nm.route_launches()
    env = DanceEnv(args.robots, spacing=args.spacing, max_seconds=1e6, auto_reset=False, fixed_phase=0.0,
                   motion=getattr(args, "motion", MOTION))
    obs = env.reset_all()
    every = max(1, round(1.0 / (args.fps * CTRL_DT)))
    frames, fell, t_step = [env.body_q()], np.zeros(args.robots, bool), []
    steps = int(args.seconds / CTRL_DT)
    for k in range(steps):
        t0 = time.perf_counter()
        with torch.no_grad():
            a = pol.actor(pol.normalize(torch.from_numpy(obs).to(dev))).cpu().numpy()
        obs, rew, done, terms = env.step(a)
        t_step.append(time.perf_counter() - t0)
        fell |= done == 1
        if (k + 1) % every == 0:
            frames.append(env.body_q())
    ms = 1000 * float(np.median(t_step[5:]))
    print(f"{args.robots} robots, policy iteration {iteration}: {ms:.1f} ms per 20 ms control step "
          f"(network + physics), {fell.sum()} fell in {args.seconds:.0f} s")
    return env, frames, ms, int(fell.sum()), iteration


def play(args):
    import shutil
    import subprocess
    from robots import _ease, _font, _lerp, _scrim, _text
    env, frames, ms, n_fell, iteration = rollout(args)
    W, H = (960, 540) if args.draft else (1920, 1080)
    rend = Hm.Renderer(_Layout(args.robots, args.spacing, env.visual), W, H, ss=1 if args.draft else 2)
    half = 0.5 * (env.grid - 1) * args.spacing
    front = half + 0.0
    # cameras: robots face +x; the front row is at x = half
    close_a = ((front + 3.4, -2.6, 1.3), (front - 0.5, -1.2, 0.85))
    close_b = ((front + 3.4, 2.6, 1.3), (front - 0.5, 1.2, 0.85))
    E = max(8.0, 0.6 * half)
    wide = ((front + 0.85 * E, -0.55 * E, 0.42 * E), (-0.1 * half, 0.0, 0.3))
    frames_dir = OUT / "oj_frames"
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    f_big, f_mid, f_small, f_huge = _font(46, True), _font(30, True), _font(24), _font(84, True)
    if args.draft:
        f_big, f_mid, f_small, f_huge = _font(23, True), _font(15, True), _font(12), _font(42, True)
    sc = W / 1920
    n = len(frames)
    # close shot, pull back, then the end card: 30% of the video but at least 3.5 s, so it can be read
    t_pull = n - max(0.30 * n, 3.5 * args.fps)
    t_close = t_pull * 0.40 / 0.70
    g = env.grid
    homes = np.stack([((np.arange(args.robots) % g) - 0.5 * (g - 1)) * args.spacing,
                      ((np.arange(args.robots) // g) - 0.5 * (g - 1)) * args.spacing], 1).astype(np.float32)
    for i, bq in enumerate(frames):
        bq = bq.reshape(args.robots, NB, 7).copy()
        bq[:, :, :2] -= homes[:, None, :]   # the renderer places each robot at its grid spot itself
        bq = bq.reshape(-1, 7)
        if i < t_close:
            u = _ease(i / t_close)
            eye, tgt = _lerp(close_a[0], close_b[0], u), _lerp(close_a[1], close_b[1], u)
        else:
            u = _ease(min(1.0, (i - t_close) / (t_pull - t_close)))
            eye, tgt = _lerp(close_b[0], wide[0], u), _lerp(close_b[1], wide[1], u)
        img = rend(bq, eye, tgt, fov=36 if i < t_close else 36 + 4 * u)
        if i < t_pull:
            img = _scrim(img, top=int(250 * sc), bottom=1, strength=0.8)
            _text(img, (int(60 * sc), int(50 * sc)), f"{args.robots:,} Unitree G1s, each driven by a neural network", f_big, 255)
            _text(img, (int(60 * sc), int(112 * sc)), "trained by reinforcement learning on an Apple M4", f_mid, 225)
            _text(img, (int(60 * sc), int(160 * sc)), "nothing scripted: every robot balances itself under NVIDIA Newton physics", f_small, 200)
        else:
            k = i - t_pull
            m = n - t_pull
            a_text = min(1.0, k / (0.5 * args.fps))
            fade = min(1.0, (m - 1 - k) / (1.0 * args.fps))
            img = _scrim(img, top=int(420 * sc), bottom=int(160 * sc), strength=0.85)
            _text(img, (W // 2, int(96 * sc)), f"Trained PPO on Apple M4 in {args.train_time}", f_huge, int(255 * a_text), "ma")
            _text(img, (W // 2, int(206 * sc)), f"{args.cpu_time} on Warp's CPU backend · NVIDIA Newton · Warp",
                  f_mid, int(215 * a_text), "ma")
            _text(img, (W // 2, int(272 * sc)), "warp-on-metal", f_big, int(255 * a_text), "ma")
            _text(img, (W // 2, H - int(70 * sc)), "Imitating \u201cOrange justice\u201d by Coldary \u00b7 CC BY 4.0",
                  f_small, int(170 * a_text), "ma")
            img = Image.eval(img, lambda v, fade=fade: int(v * fade))
        img.save(frames_dir / f"f_{i:05d}.png")
        if i % 50 == 0:
            print(f"rendered {i}/{n}", flush=True)
    out = args.out or str(OUT / ("orange_justice_draft.mp4" if args.draft else "orange_justice.mp4"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(frames_dir / "f_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(frames_dir)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--view", type=float, default=0.0, help="orbit the camera by this many degrees (- = toward the robot's right)")
    p.add_argument("--motion", default=str(MOTION))
    p.add_argument("--out")
    p = sub.add_parser("train")
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iters", type=int, default=300, help="per run; continue with --resume")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default=str(OUT / "oj_policy.pt"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--motion", default=str(MOTION), help="reference motion from demo/video_to_motion.py")
    p = sub.add_parser("play")
    p.add_argument("--policy", default=str(OUT / "oj_policy.pt"))
    p.add_argument("--motion", default=str(MOTION))
    p.add_argument("--robots", type=int, default=1024)
    p.add_argument("--spacing", type=float, default=1.7)
    p.add_argument("--seconds", type=float, default=16.0)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--train-time", default="5 hours", help="for the end card")
    p.add_argument("--cpu-time", default="about a day", help="the same training on Warp's CPU backend, for the end card")
    p.add_argument("--draft", action="store_true", help="960x540, no supersampling")
    p.add_argument("--out")
    args = ap.parse_args()
    {"preview": preview, "train": train, "play": play}[args.cmd](args)


if __name__ == "__main__":
    main()
