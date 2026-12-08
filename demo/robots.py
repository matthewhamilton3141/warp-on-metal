"""Thousands of Newton's quadruped robots, Warp CPU vs the M4 GPU, rendered by a Warp ray tracer.

Newton's basic_urdf example (unmodified: its model, XPBD solver, collision pipeline and kernels) is
built twice with --world-count N. One copy runs on Warp's CPU backend; the other's arrays live in
Metal memory and its launches run on the GPU through warp_metal (demo/newton_metal.py). Every robot
is its own physics world; the demo adds only a control input, a wave of hip and knee targets
spreading from the centre of the field, written by a small Warp kernel. Both runs are timed in
wall-clock time and compared frame by frame.

The frames are rendered by a ray tracer in this file, also Warp kernels on the M4 GPU: analytic
capped cylinders, found by walking the grid of robots along each ray, with shadow rays.

    .venv/bin/python demo/robots.py                 # 4096 robots, video in demo/out/robots.mp4
    .venv/bin/python demo/robots.py --still 2.0     # one frame at t = 2 s, GPU only
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, os.environ.get("WARP_METAL_ROOT", str(ROOT)))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.quiet = True

import newton  # noqa: E402
import newton.viewer  # noqa: E402
from newton.examples.basic.example_basic_urdf import Example  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import newton_metal as nm  # noqa: E402
import warp_metal as wm  # noqa: E402

COORDS = 19   # joint coordinates per robot: free base (7) + 4 legs x (HAA, HFE, KFE)
SHAPES = 13   # cylinders per robot: body + 4 legs x 3


# ---------------------------------------------------------------- control input: a ripple of squats
@wp.kernel
def wave_targets(base: wp.array(dtype=float), target: wp.array(dtype=float), grid: int, spacing: float,
                 t: float, amp: float, omega: float, k: float):
    i = wp.tid()
    w = i // COORDS_C
    j = i % COORDS_C - 7
    v = base[i]
    if j >= 0 and j % 3 != 0:  # hip flexion and knee: bend deeper or straighten, by distance from the centre
        x = (float(w % grid) - 0.5 * float(grid - 1)) * spacing
        y = (float(w // grid) - 0.5 * float(grid - 1)) * spacing
        s = wp.sin(omega * t - k * wp.sqrt(x * x + y * y))
        v = v * (1.0 + amp * s)
    target[i] = v


COORDS_C = wp.constant(COORDS)


# ---------------------------------------------------------------- ray tracer (Warp kernels, run on Metal)
@wp.kernel
def robot_geometry(body_q: wp.array(dtype=wp.transform), shape_body: wp.array(dtype=int),
                   shape_x: wp.array(dtype=wp.transform), shape_scale: wp.array(dtype=wp.vec3),
                   grid: int, spacing: float,
                   seg_a: wp.array(dtype=wp.vec3), seg_b: wp.array(dtype=wp.vec3), seg_r: wp.array(dtype=float),
                   box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3)):
    """Per robot: its cylinders' end points and radii in the rendered layout, and their bounding box."""
    w = wp.tid()
    off = wp.vec3((float(w % grid) - 0.5 * float(grid - 1)) * spacing,
                  (float(w // grid) - 0.5 * float(grid - 1)) * spacing, 0.0)
    lo = wp.vec3(1.0e9, 1.0e9, 1.0e9)
    hi = wp.vec3(-1.0e9, -1.0e9, -1.0e9)
    for s in range(SHAPES_C):
        i = w * SHAPES_C + s
        X = wp.transform_multiply(body_q[shape_body[i]], shape_x[i])
        r = shape_scale[i][0]
        hh = shape_scale[i][1]
        a = wp.transform_point(X, wp.vec3(0.0, 0.0, -hh)) + off
        b = wp.transform_point(X, wp.vec3(0.0, 0.0, hh)) + off
        seg_a[i] = a
        seg_b[i] = b
        seg_r[i] = r
        pad = wp.vec3(r, r, r)
        lo = wp.min(lo, wp.min(a, b) - pad)
        hi = wp.max(hi, wp.max(a, b) + pad)
    box_lo[w] = lo
    box_hi[w] = hi


SHAPES_C = wp.constant(SHAPES)


@wp.func
def hit_cylinder(ro: wp.vec3, rd: wp.vec3, pa: wp.vec3, pb: wp.vec3, ra: float):
    """Nearest hit of a ray with a capped cylinder (Quilez): t (or -1) and the surface normal."""
    ba = pb - pa
    oc = ro - pa
    baba = wp.dot(ba, ba)
    bard = wp.dot(ba, rd)
    baoc = wp.dot(ba, oc)
    k2 = baba - bard * bard
    k1 = baba * wp.dot(oc, rd) - baoc * bard
    k0 = baba * wp.dot(oc, oc) - baoc * baoc - ra * ra * baba
    t_hit = float(-1.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(k2) > 1.0e-9:
        h = k1 * k1 - k2 * k0
        if h >= 0.0:
            h = wp.sqrt(h)
            t = (-k1 - h) / k2
            y = baoc + t * bard
            if y > 0.0 and y < baba and t > 0.0:
                t_hit = t
                n = (oc + t * rd - ba * (y / baba)) / ra
            elif wp.abs(bard) > 1.0e-9:
                cap = float(0.0)
                if y >= baba:
                    cap = baba
                t2 = (cap - baoc) / bard
                if t2 > 0.0 and wp.abs(k1 + k2 * t2) < h:
                    t_hit = t2
                    sgn = float(-1.0)
                    if y >= baba:
                        sgn = 1.0
                    n = ba * (sgn / wp.sqrt(baba))
    return t_hit, n


@wp.func
def hit_box(ro: wp.vec3, inv: wp.vec3, lo: wp.vec3, hi: wp.vec3, t_max: float):
    t0 = wp.cw_mul(lo - ro, inv)
    t1 = wp.cw_mul(hi - ro, inv)
    tn = wp.max(wp.max(wp.min(t0[0], t1[0]), wp.min(t0[1], t1[1])), wp.min(t0[2], t1[2]))
    tf = wp.min(wp.min(wp.max(t0[0], t1[0]), wp.max(t0[1], t1[1])), wp.max(t0[2], t1[2]))
    return tf >= wp.max(tn, 0.0) and tn < t_max


@wp.func
def trace(ro: wp.vec3, rd: wp.vec3, t_max: float, any_hit: bool, grid: int, spacing: float,
          seg_a: wp.array(dtype=wp.vec3), seg_b: wp.array(dtype=wp.vec3), seg_r: wp.array(dtype=float),
          box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3)):
    """Walk the robot grid cell by cell along the ray (Amanatides-Woo), testing each cell's robot and
    its 8 neighbours' (a robot can lean into the next cell). Returns (t, normal, shape) of the nearest
    hit, shape -1 for none."""
    half = 0.5 * float(grid) * spacing
    inv = wp.vec3(1.0 / wp.where(wp.abs(rd[0]) > 1.0e-9, rd[0], 1.0e-9),
                  1.0 / wp.where(wp.abs(rd[1]) > 1.0e-9, rd[1], 1.0e-9),
                  1.0 / wp.where(wp.abs(rd[2]) > 1.0e-9, rd[2], 1.0e-9))
    best = t_max
    best_n = wp.vec3(0.0, 0.0, 1.0)
    best_s = int(-1)
    # clip to the slab the robots occupy
    lo = wp.vec3(-half - spacing, -half - spacing, -0.2)
    hi = wp.vec3(half + spacing, half + spacing, 2.5)
    t0v = wp.cw_mul(lo - ro, inv)
    t1v = wp.cw_mul(hi - ro, inv)
    tn = wp.max(wp.max(wp.min(t0v[0], t1v[0]), wp.min(t0v[1], t1v[1])), wp.max(wp.min(t0v[2], t1v[2]), 0.0))
    tf = wp.min(wp.min(wp.max(t0v[0], t1v[0]), wp.max(t0v[1], t1v[1])), wp.min(wp.max(t0v[2], t1v[2]), t_max))
    if tn > tf:
        return best, best_n, best_s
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
                # each robot is tested once per cell walk: only from the cell nearest to it on this ray
                if gx >= 0 and gx < grid and gy >= 0 and gy < grid:
                    w = gy * grid + gx
                    if hit_box(ro, inv, box_lo[w], box_hi[w], best):
                        for s in range(SHAPES_C):
                            i = w * SHAPES_C + s
                            th, n = hit_cylinder(ro, rd, seg_a[i], seg_b[i], seg_r[i])
                            if th > 1.0e-4 and th < best:
                                best = th
                                best_n = n
                                best_s = i
        if any_hit and best_s >= 0:
            return best, best_n, best_s
        if nx < ny:
            t_cell = nx
            nx += dx
            cx += sx
        else:
            t_cell = ny
            ny += dy
            cy += sy
        steps += 1
    return best, best_n, best_s


@wp.kernel
def render(width: int, height: int, eye: wp.vec3, fwd: wp.vec3, right: wp.vec3, up: wp.vec3, focal: float,
           light: wp.vec3, grid: int, spacing: float,
           seg_a: wp.array(dtype=wp.vec3), seg_b: wp.array(dtype=wp.vec3), seg_r: wp.array(dtype=float),
           box_lo: wp.array(dtype=wp.vec3), box_hi: wp.array(dtype=wp.vec3), img: wp.array(dtype=float)):
    tid = wp.tid()
    px = tid % width
    py = tid // width
    u = (float(px) + 0.5 - 0.5 * float(width)) / focal
    v = (0.5 * float(height) - float(py) - 0.5) / focal
    rd = wp.normalize(fwd + right * u + up * v)
    # ground plane z = 0
    t_ground = float(1.0e6)
    if rd[2] < -1.0e-6:
        t_ground = -eye[2] / rd[2]
    t, n, s = trace(eye, rd, t_ground, False, grid, spacing, seg_a, seg_b, seg_r, box_lo, box_hi)
    sky = 0.02 + 0.10 * wp.max(rd[2] + 0.15, 0.0)
    col = sky
    if s >= 0 or t_ground < 1.0e6:
        p = eye + rd * t
        albedo = float(0.11)
        spec = float(0.0)
        if s >= 0:
            if wp.dot(n, rd) > 0.0:
                n = -n
            albedo = 0.80
            if s % SHAPES_C != 0:
                albedo = 0.55  # legs a little darker than the body
            h = wp.normalize(light - rd)
            spec = 0.35 * wp.pow(wp.max(wp.dot(n, h), 0.0), 40.0)
        else:
            n = wp.vec3(0.0, 0.0, 1.0)
            # faint 1 m floor grid
            gx = wp.abs(p[0] - wp.round(p[0]))
            gy = wp.abs(p[1] - wp.round(p[1]))
            if wp.min(gx, gy) < 0.012:
                albedo = 0.16
        diff = wp.max(wp.dot(n, light), 0.0)
        if diff > 0.0:
            ts, ns, ss = trace(p + n * 2.0e-3, light, 1.0e6, True, grid, spacing, seg_a, seg_b, seg_r, box_lo, box_hi)
            if ss >= 0:
                diff = 0.0
                spec = 0.0
        amb = 0.20 + 0.10 * n[2]
        lit = albedo * (amb + 0.95 * diff) + spec
        fog = wp.exp(-0.012 * t)
        col = lit * fog + sky * (1.0 - fog)
    img[tid] = col


class Renderer:
    """Renders a robot field to an 8-bit grayscale PIL image, 2x2 supersampled."""

    def __init__(self, model, grid, spacing, width, height, ss=2):
        n_worlds = model.body_count // SHAPES
        n = n_worlds * SHAPES
        self.grid, self.spacing, self.W, self.H, self.ss = grid, spacing, width, height, ss
        self.shape_body = wm.from_numpy(model.shape_body.numpy()[:n], wp.int32)
        self.shape_x = wm.from_numpy(model.shape_transform.numpy()[:n], wp.transform)
        self.shape_scale = wm.from_numpy(model.shape_scale.numpy()[:n], wp.vec3)
        self.seg_a, self.seg_b = wm.empty(n, wp.vec3), wm.empty(n, wp.vec3)
        self.seg_r = wm.empty(n, wp.float32)
        self.box_lo, self.box_hi = wm.empty(n_worlds, wp.vec3), wm.empty(n_worlds, wp.vec3)
        self.img = wm.empty(width * height * ss * ss, wp.float32)
        self.n_worlds = n_worlds
        self.body_q = wm.empty(model.body_count, wp.transform)

    def __call__(self, body_q: np.ndarray, eye, target, fov=38.0, light=(-0.45, -0.35, 0.82)):
        W, H = self.W * self.ss, self.H * self.ss
        self.body_q.numpy()[...] = body_q  # unified memory: write straight into the Metal buffer
        wm.launch(robot_geometry, self.n_worlds, [self.body_q, self.shape_body, self.shape_x, self.shape_scale,
                                                  self.grid, self.spacing, self.seg_a, self.seg_b, self.seg_r,
                                                  self.box_lo, self.box_hi])
        eye = np.asarray(eye, np.float32)
        f = np.asarray(target, np.float32) - eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        focal = 0.5 * H / math.tan(math.radians(fov) / 2)
        L = np.asarray(light, np.float32); L /= np.linalg.norm(L)
        wm.launch(render, W * H, [W, H, wp.vec3(*eye), wp.vec3(*f), wp.vec3(*r), wp.vec3(*u), focal, wp.vec3(*L),
                                  self.grid, self.spacing, self.seg_a, self.seg_b, self.seg_r,
                                  self.box_lo, self.box_hi, self.img])
        wm.synchronize()
        a = self.img.numpy().reshape(self.H, self.ss, self.W, self.ss).mean(axis=(1, 3))
        a = np.clip(a, 0.0, 1.0) ** (1 / 2.2)  # linear -> display
        return Image.fromarray((a * 255 + 0.5).astype(np.uint8), "L")


# ---------------------------------------------------------------- scene
class Field:
    """One copy of Newton's example plus the wave input. on_metal: arrays moved to Metal memory."""

    def __init__(self, n_robots, on_metal, wave):
        self.ex = Example(newton.viewer.ViewerNull(), types.SimpleNamespace(world_count=n_robots, solver="xpbd"))
        self.wave, self.on_metal, self.t = wave, on_metal, 0.0
        self.grid = int(math.ceil(math.sqrt(n_robots)))
        ex = self.ex
        if on_metal:
            nm.to_metal(ex, ex.model, ex.state_0, ex.state_1, ex.control, ex.contacts, ex.collision_pipeline,
                        ex.solver, ex.contact_state)
            nm.size_narrow_phase_for_gpu(ex.collision_pipeline)
        self.base = wp.clone(ex.control.joint_target_q) if not on_metal else wm.clone(ex.control.joint_target_q)
        self.dev = None if on_metal else "cpu"

    def step(self):
        ex, w = self.ex, self.wave
        wp.launch(wave_targets, self.base.shape[0], [self.base, ex.control.joint_target_q, self.grid, w["spacing"],
                                                     self.t, w["amp"], w["omega"], w["k"]], device="cpu")
        with nm.metal_allocations() if self.on_metal else contextlib.nullcontext():
            ex.simulate()
        if self.on_metal:
            wm.synchronize()
        self.t += ex.frame_dt

    def body_q(self):
        return self.ex.state_0.body_q.numpy().copy()


def _font(size, bold=False):
    for path in ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(path, size, index=1 if bold else 0)
        except OSError:
            continue
    return ImageFont.load_default()


def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _lerp(a, b, x):
    return tuple(p + (q - p) * x for p, q in zip(a, b))


def _scrim(img, top=230, bottom=120, strength=0.75):
    """Darken the top and bottom edges so captions stay readable over the robots."""
    a = np.asarray(img, np.float32)
    h = a.shape[0]
    ramp = np.ones(h, np.float32)
    ramp[:top] = 1 - strength * (1 - np.arange(top) / top) ** 1.5
    ramp[h - bottom:] = np.minimum(ramp[h - bottom:], 1 - strength * (np.arange(bottom) / bottom) ** 1.5)
    return Image.fromarray((a * ramp[:, None]).astype(np.uint8), "L")


def _text(img, xy, s, font, fill=255, anchor="la"):
    ImageDraw.Draw(img).text(xy, s, fill=fill, font=font, anchor=anchor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", type=int, default=4096)
    ap.add_argument("--spacing", type=float, default=1.3)
    ap.add_argument("--still", type=float, default=None, help="render one GPU frame at this sim time and exit")
    ap.add_argument("--hero", type=float, default=6.0, help="seconds of the opening shot (played at sim speed)")
    ap.add_argument("--race", type=float, default=10.0, help="seconds of the wall-clock race")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "demo" / "out" / "robots.mp4"))
    args = ap.parse_args()
    wave = dict(spacing=args.spacing, amp=0.55, omega=2 * math.pi * 0.9, k=0.45)
    nm.route_launches()
    W, H, PW = 1920, 1080, 956  # video, race panel width (2 panels + 8 px divider)

    gpu = Field(args.robots, True, wave)
    grid, dt = gpu.grid, gpu.ex.frame_dt
    E = grid * args.spacing
    race_cam = ((-5.2, -7.4, 3.6), (1.2, 1.6, 0.0))  # close on the centre, where the ripple starts
    hero_keys = [((-0.035 * E, -0.075 * E, 0.022 * E), (0.0, 0.0, 0.004 * E)),  # a few robots, close and low
                 ((-0.42 * E, -0.50 * E, 0.30 * E), (0.04 * E, 0.06 * E, 0.0))]   # the whole field
    n_bodies = gpu.ex.model.body_count
    print(f"{args.robots} robots ({grid}x{grid}), {n_bodies} bodies, {gpu.ex.sim_substeps} substeps per "
          f"{1e3 * dt:.0f} ms frame")

    if args.still is not None:
        rend = Renderer(gpu.ex.model, grid, args.spacing, W, H)
        for _ in range(int(round(args.still / dt))):
            gpu.step()
        img = rend(gpu.body_q(), *hero_keys[1])
        out = pathlib.Path(args.out).with_name(f"robots_still_{args.still:.1f}.png")
        img.save(out)
        print("wrote", out)
        return

    # 1. timed GPU run: wall-clock time at which each frame was done (nothing copied out). Frame 0
    # compiles the kernels (Newton builds some per pipeline, so a fresh copy would compile again): untimed.
    gpu.step()
    g_t, t = [], 0.0
    while t < args.race:
        t0 = time.perf_counter(); gpu.step(); t += time.perf_counter() - t0
        g_t.append(t)
    g_t = np.array(g_t)
    ms_g = 1e3 * g_t[-1] / len(g_t)
    print(f"metal: {len(g_t)} frames in {g_t[-1]:.2f} s ({ms_g:.1f} ms/frame)")

    # 2. timed CPU run over the same wall-clock budget, keeping its frames
    cpu = Field(args.robots, False, wave)
    cpu.step()
    c_frames, c_t, t = [cpu.body_q()], [], 0.0
    while t < args.race:
        t0 = time.perf_counter(); cpu.step(); t += time.perf_counter() - t0
        c_t.append(t); c_frames.append(cpu.body_q())
    c_t = np.array(c_t)
    ms_c = 1e3 * c_t[-1] / len(c_t)  # c_frames[i] is frame i; frame i >= 1 was done at c_t[i - 1]
    print(f"cpu:   {len(c_t)} frames in {c_t[-1]:.2f} s ({ms_c:.1f} ms/frame)   speedup {ms_c / ms_g:.1f}x")

    # 3. GPU replay: render the frames the video needs, compare with the CPU run on their common frames
    rend_full = Renderer(gpu.ex.model, grid, args.spacing, W, H)
    rend_panel = Renderer(gpu.ex.model, grid, args.spacing, PW, H)
    n_hero = int(args.hero * args.fps)
    hero_idx = {min(int(round(k / (args.fps * dt))), 10**9): k for k in range(n_hero)}
    n_race = int(args.race * args.fps)
    # latest frame each backend had finished k / fps seconds into its run (frame 0 is the warm-up)
    race_g = [int(np.searchsorted(g_t, k / args.fps, side="right")) for k in range(n_race)]
    race_c = [int(np.searchsorted(c_t, k / args.fps, side="right")) for k in range(n_race)]
    need = set(hero_idx) | set(race_g) | set(range(len(c_frames)))
    frames_dir = pathlib.Path(args.out).with_suffix("")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    hero_imgs, g_panels, err = {}, {}, 0.0
    replay = Field(args.robots, True, wave)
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
            eye, tgt = _lerp(hero_keys[0][0], hero_keys[1][0], x), _lerp(hero_keys[0][1], hero_keys[1][1], x)
            rend_full(q, eye, tgt).save(frames_dir / f"hero_{k:05d}.png")
        if i in race_g:
            rend_panel(q, *race_cam).save(frames_dir / f"g_{i:05d}.png")
    print(f"max |pos cpu - pos metal| over {len(c_frames)} common frames: {err:.2e} m")
    for i in sorted(set(race_c)):
        rend_panel(c_frames[i], *race_cam).save(frames_dir / f"c_{i:05d}.png")

    # 4. compose
    f_big, f_mid, f_small = _font(46, True), _font(30, True), _font(24)
    out_k = 0

    def emit(img):
        nonlocal out_k
        img.convert("RGB").save(frames_dir / f"v_{out_k:05d}.png")
        out_k += 1

    for k in range(n_hero):
        img = Image.open(frames_dir / f"hero_{k:05d}.png").convert("L")
        a = min(1.0, k / (0.6 * args.fps))  # fade in
        img = _scrim(Image.eval(img, lambda v: int(v * a)))
        _text(img, (56, 48), f"{args.robots:,} robots", f_big)
        _text(img, (56, 104), "NVIDIA Newton, unmodified, on an Apple M4 GPU", f_mid, 215)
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
    card = Image.new("L", (W, H), 8)
    lines = [(f"{args.robots:,} quadruped robots, {n_bodies:,} rigid bodies", f_big, 255),
             ("NVIDIA Newton, unmodified: XPBD solver, contacts, joints", f_mid, 200),
             (f"Apple M4 GPU {ms_g:.0f} ms per frame   vs   Warp CPU {ms_c:.0f} ms ({ms_c / ms_g:.1f}x)", f_mid, 200),
             (f"GPU and CPU agree within {1e3 * err:.1f} mm over the first {(len(c_frames) - 1) * dt:.2f} s", f_mid, 200),
             ("rendered by a ray tracer written in Warp, also on the M4", f_small, 150),
             ("warp-on-metal", f_big, 255)]
    y = H // 2 - 200
    for s, f, c in lines:
        _text(card, (W // 2, y), s, f, c, "ma")
        y += 80 if f is f_big else 62
    for _ in range(int(3.5 * args.fps)):
        emit(card)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(frames_dir / "v_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", args.out], check=True)
    shutil.rmtree(frames_dir)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
