"""Ray-trace a NeDO rollout (demo/nedo_metal.py output) on the Apple GPU with a Warp kernel.

    .venv/bin/python demo/nedo_render.py demo/out/nedo/runs/two-layers            # -> <run>/metal.mp4
    .venv/bin/python demo/nedo_render.py RUN --frames 0:60 --still 30              # quick look

Body + garments go into one wp.Mesh per frame (refit, not rebuilt); each pixel casts a primary ray, a shadow
ray and four ambient-occlusion rays through Warp's BVH (wp.mesh_query_ray), 2x2 supersampled, grayscale.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import warp_metal as wm  # noqa: E402
from warp_metal import geometry  # noqa: E402


@wp.func
def hash2(a: int, b: int):
    h = wp.uint32(a) * wp.uint32(747796405) + wp.uint32(2891336453)
    h = h ^ (wp.uint32(b) * wp.uint32(2654435769))
    h = ((h >> ((h >> wp.uint32(28)) + wp.uint32(4))) ^ h) * wp.uint32(277803737)
    h = (h >> wp.uint32(22)) ^ h
    h = h * wp.uint32(2246822519)
    h = h ^ (h >> wp.uint32(15))
    return float(h & wp.uint32(0xFFFFFF)) / 16777216.0


@wp.func
def any_hit(mesh: wp.uint64, ro: wp.vec3, rd: wp.vec3, t_max: float):
    q = wp.mesh_query_ray(mesh, ro, rd, t_max)
    return q.result


@wp.func
def vnoise(x: float, y: float):
    xi = int(wp.floor(x))
    yi = int(wp.floor(y))
    fx = x - wp.floor(x)
    fy = y - wp.floor(y)
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    a = hash2(xi, yi)
    b = hash2(xi + 1, yi)
    c = hash2(xi, yi + 1)
    d = hash2(xi + 1, yi + 1)
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy


@wp.func
def fbm(x: float, y: float):
    v = float(0.0)
    amp = float(0.5)
    for _k in range(5):
        v += amp * vnoise(x, y)
        x = x * 2.03 + 17.1
        y = y * 2.03 + 9.7
        amp *= 0.5
    return v


@wp.func
def line_mask(x: float, period: float, width: float):
    m = x / period - wp.floor(x / period)
    d = wp.min(m, 1.0 - m) * period
    return 1.0 - wp.clamp(d / width, 0.0, 1.0)


# env: 0 plain, 1 studio, 2 lab, 3 concrete, 4 showroom (dark, reflective floor)
@wp.func
def env_albedo(env: int, kind: int, p: wp.vec3, floor_y: float):
    if env == 2:
        if kind == 1:
            g = wp.max(line_mask(p[0], 0.6, 0.006), line_mask(p[2], 0.6, 0.006))
            return 0.60 - 0.18 * g + 0.04 * (vnoise(p[0] * 40.0, p[2] * 40.0) - 0.5)
        base = float(0.80)
        if p[1] - floor_y < 0.12:
            base = 0.50  # baseboard
        return base - 0.12 * line_mask(p[0] + p[2], 1.2, 0.004)
    if env == 3:
        su = p[0]
        sv = p[2]
        if kind == 2:
            su = p[0] + p[2]
            sv = p[1]
        n = fbm(su * 2.2 + 31.0, sv * 2.2 + 57.0)
        grain = vnoise(su * 140.0, sv * 140.0)
        if kind == 1:
            return 0.36 * (0.72 + 0.55 * n) + 0.05 * (grain - 0.5)
        return 0.48 * (0.75 + 0.45 * n) + 0.05 * (grain - 0.5)
    if env == 4:
        if kind == 1:
            return 0.07
        return 0.10
    return 0.82


@wp.kernel
def render(mesh: wp.uint64, normals: wp.array(dtype=wp.vec3), indices: wp.array(dtype=wp.int32),
           albedo: wp.array(dtype=float), width: int, height: int, eye: wp.vec3, fwd: wp.vec3, right: wp.vec3,
           up: wp.vec3, focal: float, light: wp.vec3, ground: float, use_ground: int, frame: int, n_body_faces: int,
           soft: float, env: int, wall_p: wp.vec3, wall_n: wp.vec3, use_wall: int, focus: wp.vec3, cloth_first: int,
           uvw: wp.array(dtype=wp.vec3), img: wp.array(dtype=float)):
    tid = wp.tid()
    px = tid % width
    py = tid // width
    u = (float(px) + 0.5 - 0.5 * float(width)) / focal
    v = (0.5 * float(height) - float(py) - 0.5) / focal
    rd = wp.normalize(fwd + right * u + up * v)
    t_ground = float(1.0e6)
    if use_ground != 0 and rd[1] < -1.0e-6:
        t_ground = (ground - eye[1]) / rd[1]
    t_wall = float(1.0e6)
    if use_wall != 0 and wp.dot(rd, wall_n) < -1.0e-6:
        tw = wp.dot(wall_p - eye, wall_n) / wp.dot(rd, wall_n)
        if tw > 0.0:
            t_wall = tw
    t_env = wp.min(t_ground, t_wall)
    q = wp.mesh_query_ray(mesh, eye, rd, t_env)
    sky = 0.93 - 0.10 * wp.max(rd[1], 0.0)
    if env == 4:
        sky = 0.05
    elif env == 3:
        sky = 0.70
    col = sky
    if q.result or t_env < 1.0e6:
        t = t_env
        n = wp.vec3(0.0, 1.0, 0.0)
        kind = int(1)  # 0 mesh, 1 floor, 2 wall
        if t_wall < t_ground:
            n = wall_n
            kind = 2
        g = n  # geometric normal: which side of the surface we are on, and where secondary rays start
        spec = float(0.0)
        a = float(0.0)
        face = int(-1)
        if q.result:
            kind = 0
            t = q.t
            f = q.face
            face = f
            g = wp.normalize(q.normal)
            if wp.dot(g, rd) > 0.0:  # two-sided: face the viewer (decided per triangle, not per smoothed normal)
                g = -g
            n = g  # the body (robot, table, avatar) is shaded flat, as its collision mesh is coarse
            if f >= n_body_faces:  # cloth: smooth normals, kept on the viewer's side of the triangle
                n0 = normals[indices[3 * f]]
                n1 = normals[indices[3 * f + 1]]
                n2 = normals[indices[3 * f + 2]]
                ns = n0 * q.u + n1 * q.v + n2 * (1.0 - q.u - q.v)
                if wp.length(ns) > 1.0e-8:
                    ns = wp.normalize(ns)
                    if wp.dot(ns, g) < 0.0:
                        ns = -ns
                    n = ns
            a = albedo[f]
        p = eye + rd * t
        if kind != 0:
            a = env_albedo(env, kind, p, ground)
            if env == 1 and use_wall != 0:  # studio cove: bend the shading normal where floor meets wall
                cove = 1.1
                if kind == 1:
                    dw = wp.dot(p - wall_p, wall_n)
                    s = wp.clamp(1.0 - dw / cove, 0.0, 1.0)
                    n = wp.normalize(wp.vec3(0.0, 1.0, 0.0) * (1.0 - s) + wall_n * s)
                else:
                    s = wp.clamp(1.0 - (p[1] - ground) / cove, 0.0, 1.0)
                    n = wp.normalize(wall_n * (1.0 - s) + wp.vec3(0.0, 1.0, 0.0) * s)
        eps = 1.0e-3 * wp.max(t, 1.0)
        cloth = kind == 0 and face >= cloth_first
        if cloth:  # fabric: soft tonal variation that moves with the cloth (rest-shape coordinates)
            w0 = uvw[indices[3 * face]] * q.u + uvw[indices[3 * face + 1]] * q.v + uvw[indices[3 * face + 2]] * (1.0 - q.u - q.v)
            mott = fbm(w0[0] * 9.0 + w0[1] * 5.0 + 3.1, w0[2] * 9.0 - w0[1] * 4.0 + 7.3)
            fine = vnoise(w0[0] * 70.0 + w0[1] * 45.0, w0[2] * 70.0 - w0[1] * 30.0)
            a = a * (0.90 + 0.16 * mott + 0.05 * (fine - 0.5))
        ndl = wp.dot(n, light)
        diff = wp.max(ndl, 0.0)
        if cloth:
            diff = wp.clamp((ndl + 0.35) / 1.35, 0.0, 1.0)  # light wraps around soft folds
        if diff > 0.0:  # soft shadow: rays toward a disc-shaped light of angular radius `soft`
            lt = wp.normalize(wp.cross(light, wp.vec3(0.31, 0.93, 0.17)))
            lb = wp.cross(light, lt)
            lit_frac = float(0.0)
            for k in range(6):
                r1 = hash2(tid + 104729, frame * 8 + k)
                r2 = hash2(tid + 1299709, frame * 8 + k)
                rr = soft * wp.sqrt(r1)
                ph = 6.2831853 * r2
                ldir = wp.normalize(light + lt * (rr * wp.cos(ph)) + lb * (rr * wp.sin(ph)))
                # a light below the triangle itself is blocked by it: no rays into the surface (terminator speckle)
                if wp.dot(g, ldir) > 0.0:
                    if not any_hit(mesh, p + g * eps, ldir, 1.0e3):
                        lit_frac += 1.0 / 6.0
            diff = diff * lit_frac
        if kind == 0 and not cloth and diff > 0.0:
            h = wp.normalize(light - rd)
            spec = 0.06 * wp.pow(wp.max(wp.dot(n, h), 0.0), 24.0)
        # cosine-weighted occlusion rays around the geometric normal, decorrelated per pixel and frame
        occ = float(0.0)
        ao_r = float(0.10)
        if cloth:
            ao_r = 0.06
        for k in range(6):
            r1 = hash2(tid, frame * 8 + k)
            r2 = hash2(tid + 7919, frame * 8 + k)
            phi = 6.2831853 * r1
            s2 = wp.sqrt(r2)
            tx = wp.normalize(wp.cross(g, wp.vec3(0.31, 0.93, 0.17)))
            ty = wp.cross(g, tx)
            d = wp.normalize(tx * (s2 * wp.cos(phi)) + ty * (s2 * wp.sin(phi)) + g * wp.sqrt(1.0 - r2))
            if any_hit(mesh, p + g * eps, d, ao_r):
                occ += 1.0 / 6.0
        amb = (0.42 + 0.12 * n[1]) * (1.0 - 0.75 * occ)
        lit = a * (amb + 0.62 * diff) + spec
        if cloth:  # fabric sheen: brighter at grazing view angles, no plastic highlight
            lit += a * 0.22 * wp.pow(1.0 - wp.abs(wp.dot(n, rd)), 3.0) * (1.0 - 0.6 * occ)
        if kind != 0 and env == 1:
            lit = a * (0.92 - 0.30 * occ) * (0.55 + 0.45 * diff / wp.max(wp.dot(n, light), 1.0e-3))  # soft, even cyc
        if kind != 0 and env == 4:  # showroom: a pool of light around the subject, dark beyond
            dxz = wp.vec3(p[0] - focus[0], 0.0, p[2] - focus[2])
            lit = lit * (0.35 + 2.6 * wp.exp(-wp.dot(dxz, dxz) / 0.9))
        if env == 4 and kind == 1:  # glossy floor: one mirror bounce, stronger at grazing angles
            rr2 = rd - 2.0 * wp.dot(rd, n) * n
            qr = wp.mesh_query_ray(mesh, p + n * eps, rr2, 1.0e3)
            refl = sky
            if qr.result:
                gr = wp.normalize(qr.normal)
                if wp.dot(gr, rr2) > 0.0:
                    gr = -gr
                refl = albedo[qr.face] * (0.30 + 0.62 * wp.max(wp.dot(gr, light), 0.0))
            kf = 0.35 + 0.45 * wp.pow(1.0 - wp.abs(rd[1]), 4.0)
            lit = lit * (1.0 - kf) + refl * kf
        fog_k = float(0.03)
        if env == 4:
            fog_k = 0.25
        fog = wp.exp(-fog_k * t)
        col = lit * fog + sky * (1.0 - fog)
    img[tid] = col


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(points)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Scene:
    """One mesh: body first, then the garments."""

    def __init__(self, data, body_albedo=0.42, cloth_albedo=None, part_albedo=None, hide_parts=(), visual=None):
        self.cloth, self.body = data["positions"], data["body_positions"]
        self.visual = visual  # posed replacement meshes (demo/nedo_franka.py), smooth-shaded, drawn after the body
        cloth_faces, body_faces = data["faces"].astype(np.int32), data["body_faces"].astype(np.int32)
        if part_albedo or hide_parts:
            from trimesh.geometry import faces_to_edges
            from trimesh.graph import connected_component_labels

            labels = connected_component_labels(faces_to_edges(body_faces))[body_faces[:, 0]]
            keep = ~np.isin(labels, list(hide_parts))
            body_faces, labels = body_faces[keep], labels[keep]
        comp = data["face_component_id"] if "face_component_id" in data else data["component_id"][cloth_faces[:, 0]]
        self.nb = self.body.shape[1]
        self.n_body_faces = len(body_faces)
        self.nv = 0 if visual is None else len(visual["local"])
        vis_faces = np.zeros((0, 3), np.int32) if visual is None else visual["faces"] + self.nb
        self.faces = np.concatenate([body_faces, vis_faces, cloth_faces + self.nb + self.nv]).astype(np.int32)
        shades = np.array([0.88, 0.66, 0.78, 0.58, 0.95], np.float32)  # garment layers by component
        if cloth_albedo is not None:
            shades = np.full_like(shades, cloth_albedo)
        body_alb = np.full(len(body_faces), body_albedo, np.float32)
        if part_albedo:  # per connected part of the body mesh, e.g. a robot's links vs its table
            for part, value in part_albedo.items():
                body_alb[labels == part] = value
        vis_alb = np.zeros(0, np.float32) if visual is None else np.clip(visual["shade"], 0.08, 0.9).astype(np.float32)
        alb = np.concatenate([body_alb, vis_alb, shades[np.asarray(comp) % len(shades)]])
        self.cloth_first = len(body_faces) + len(vis_faces)
        uvw = np.zeros_like(self.frame(0))
        uvw[self.nb + self.nv:] = self.cloth[0]  # rest-ish coordinates for the cloth texture
        self.uvw = wm.from_numpy(uvw, wp.vec3)
        self.points = wm.from_numpy(self.frame(0), wp.vec3)
        self.normals = wm.from_numpy(vertex_normals(self.frame(0), self.faces), wp.vec3)
        self.indices = wm.from_numpy(self.faces.reshape(-1), wp.int32)
        self.albedo = wm.from_numpy(alb, wp.float32)
        self.mesh = geometry.Mesh(self.points, self.indices)
        # Floor under the feet. Mocap roots drift in height, so the floor tracks the lowest body point,
        # capped at a running median (+-1.5 s) + 3 cm so leaps still leave the ground; lightly smoothed.
        lo = self.body[:, np.unique(body_faces), 1].min(1)  # visible body geometry only
        pad = np.pad(lo, 45, mode="edge")
        base = np.array([np.median(pad[i:i + 91]) for i in range(len(lo))])
        floor = np.minimum(lo, base + 0.03)
        pad = np.pad(floor, 3, mode="edge")
        self.ground = np.array([pad[i:i + 7].mean() for i in range(len(lo))]) - 2e-3

    def frame(self, i):
        parts = [self.body[i]]
        if self.visual is not None:
            M = self.visual["poses"][i][self.visual["owner"]]  # (nv, 4, 4)
            parts.append(np.einsum("nij,nj->ni", M[:, :3, :3], self.visual["local"]) + M[:, :3, 3])
        parts.append(self.cloth[i])
        return np.concatenate(parts).astype(np.float32)

    def set_frame(self, i):
        wm.synchronize()
        p = self.frame(i)
        self.points.numpy()[...] = p
        self.normals.numpy()[...] = vertex_normals(p, self.faces)
        self.mesh.refit()


ENVS = ("plain", "studio", "lab", "concrete", "showroom")


def look_at(eye, target):
    f = np.asarray(target, np.float32) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    return f, r, np.cross(r, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--size", type=int, nargs=2, default=(1080, 1080))
    ap.add_argument("--ss", type=int, default=2)
    ap.add_argument("--frames", default=":", help="slice, e.g. 0:300")
    ap.add_argument("--still", type=int, help="write one PNG of this frame and stop")
    ap.add_argument("--azimuth", type=float, default=140.0, help="degrees around +z (NeDO's camera axis)")
    ap.add_argument("--distance", type=float, default=4.2)
    ap.add_argument("--height", type=float, default=0.25, help="eye height above the body centre")
    ap.add_argument("--fov", type=float, default=30.0)
    ap.add_argument("--center", type=float, nargs=3, help="fixed look-at point (default: follow the body)")
    ap.add_argument("--ground", action="store_true", help="floor plane under the feet (motions on flat ground)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--body-albedo", type=float, default=0.42)
    ap.add_argument("--cloth-albedo", type=float, help="one shade for all garments (default: one per garment)")
    ap.add_argument("--part-albedo", nargs="*", help="shade per connected part of the body mesh: 'i=v' or 'i-j=v'")
    ap.add_argument("--env", choices=("plain", "studio", "lab", "concrete", "showroom"), default="plain")
    ap.add_argument("--wall", type=float, default=1.3, help="back wall distance behind the look-at point (0 = none)")
    ap.add_argument("--visual", action="store_true", help="draw <run>/franka_visual.npz (demo/nedo_franka.py) too")
    ap.add_argument("--hide-parts", nargs="*", type=int, default=[], help="body parts not to draw (e.g. a floor slab)")
    ap.add_argument("--light", type=float, nargs=3, default=(-0.35, 0.85, 0.55), help="direction toward the key light")
    ap.add_argument("--soft", type=float, default=0.12, help="angular radius of the key light (soft shadows)")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    wp.init()
    wm.install()
    data = np.load(args.run / "rollout.npz")
    parts = {}
    for spec in args.part_albedo or []:  # "9-16=0.2" or "17=0.15"
        ids, value = spec.split("=")
        lo, _, hi = ids.partition("-")
        for k in range(int(lo), int(hi or lo) + 1):
            parts[k] = float(value)
    visual = None
    if args.visual:
        v = np.load(args.run / "franka_visual.npz")
        visual = {k: v[k] for k in ("local", "owner", "faces", "shade", "poses")}
    scene = Scene(data, args.body_albedo, args.cloth_albedo, parts, args.hide_parts, visual)
    W, H, ss = args.size[0] * args.ss, args.size[1] * args.ss, args.ss
    img = wm.empty(W * H, wp.float32)
    light = np.array(args.light, np.float32)
    light /= np.linalg.norm(light)

    nframes = len(scene.body)
    frames = [args.still] if args.still is not None else list(range(nframes))[slice(*[
        int(x) if x else None for x in args.frames.split(":")])]
    # camera target: the body's bounding-box centre, smoothed over time
    centers = (scene.body.min(1) + scene.body.max(1)) * 0.5
    k = 45
    pad = np.pad(centers, ((k, k), (0, 0)), mode="edge")
    smooth = np.stack([pad[i:i + 2 * k + 1].mean(0) for i in range(nframes)])

    out_dir = args.run / "frames"
    out_dir.mkdir(exist_ok=True)
    az = math.radians(args.azimuth)
    t0 = time.time()
    for n, i in enumerate(frames):
        scene.set_frame(i)
        c = np.asarray(args.center, np.float32) if args.center else smooth[i]
        eye = c + np.array([math.sin(az) * args.distance, args.height, math.cos(az) * args.distance], np.float32)
        f, r, u = look_at(eye, c)
        fh = np.array([f[0], 0.0, f[2]], np.float32)
        fh /= max(np.linalg.norm(fh), 1e-6)
        use_wall = args.env != "plain" and args.wall > 0
        wall_p, wall_n = c + fh * args.wall, -fh
        focal = 0.5 * H / math.tan(math.radians(args.fov) / 2)
        wm.launch(render, W * H, [scene.mesh.id, scene.normals, scene.indices, scene.albedo, W, H, wp.vec3(*eye),
                                  wp.vec3(*f), wp.vec3(*r), wp.vec3(*u), focal, wp.vec3(*light), float(scene.ground[i]), int(args.ground), i, scene.n_body_faces, float(args.soft),
                                  ENVS.index(args.env), wp.vec3(*wall_p), wp.vec3(*wall_n), int(use_wall), wp.vec3(*c), scene.cloth_first,
                                  scene.uvw, img])
        wm.synchronize()
        a = img.numpy().reshape(args.size[1], ss, args.size[0], ss).mean(axis=(1, 3))
        a = np.clip(a, 0.0, 1.0) ** (1 / 2.2)
        frame = Image.fromarray((a * 255 + 0.5).astype(np.uint8), "L")
        if args.still is not None:
            path = args.output or args.run / f"still_{i:04d}.png"
            frame.save(path)
            print(path)
            return
        frame.save(out_dir / f"f_{n:05d}.png")
        if n % 30 == 0:
            print(f"frame {n}/{len(frames)}  {(time.time() - t0) / (n + 1) * 1000:.0f} ms/frame", flush=True)
    out = args.output or args.run / "metal.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(out_dir / "f_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)], check=True)
    print(out)


if __name__ == "__main__":
    main()
