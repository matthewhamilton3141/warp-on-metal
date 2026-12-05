"""Newton's hanging-cloth example, unmodified, on Warp CPU vs the M4 GPU, in wall-clock time.

Two copies of newton.examples cloth_hanging (semi-implicit solver) are built the normal way.
One copy's arrays are moved into Metal-backed memory (demo/newton_metal.py), and its wp.launch
calls are routed to warp_metal. Both are stepped and timed. Then the video plays them side by side
in real time: each panel shows the latest frame its backend had finished by that moment.

    .venv/bin/python demo/newton_cloth.py --frames 240
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import time
import types

import os  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
# WARP_METAL_ROOT=<checkout> runs the demo against another checkout's warp_metal (e.g. an agent worktree)
sys.path.insert(0, os.environ.get("WARP_METAL_ROOT", str(ROOT)))

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

wp.config.quiet = True

import newton  # noqa: E402
import newton.viewer  # noqa: E402
from newton.examples.cloth.example_cloth_hanging import Example  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import newton_metal as nm  # noqa: E402
import warp_metal as wm  # noqa: E402

W, H = 720, 720  # one panel


def _font(size):
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Camera:
    """Perspective camera, z up (Newton's convention)."""

    def __init__(self, eye, target, fov_deg=40.0):
        self.eye = np.asarray(eye, np.float32)
        f = np.asarray(target, np.float32) - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, [0.0, 0.0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        self.R = np.stack([r, u, f])  # rows: right, up, forward
        self.focal = 0.5 * H / np.tan(np.radians(fov_deg) / 2)

    def project(self, p):
        c = (p - self.eye) @ self.R.T
        z = np.maximum(c[:, 2], 1e-3)
        return np.stack([W / 2 + self.focal * c[:, 0] / z, H / 2 - self.focal * c[:, 1] / z], 1), c[:, 2]


LIGHT = np.array([0.4, -0.6, 0.7], np.float32) / np.linalg.norm([0.4, -0.6, 0.7])


def render(q, tris, cam, title, sub, fonts):
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    # ground grid
    for g in np.arange(-6, 6.01, 0.5):
        for a, b in (((g, -6, 0), (g, 6, 0)), ((-6, g, 0), (6, g, 0))):
            (pa, pb), _ = cam.project(np.array([a, b], np.float32))
            d.line([tuple(pa), tuple(pb)], fill=38, width=1)
    # cloth: painter's algorithm, two-sided Lambert shading
    v = q[tris]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = (60 + 195 * np.abs(n @ LIGHT)).astype(int)
    xy, depth = cam.project(v.reshape(-1, 3))
    xy = xy.reshape(-1, 3, 2); depth = depth.reshape(-1, 3).mean(1)
    for i in np.argsort(-depth):
        d.polygon([tuple(p) for p in xy[i]], fill=int(shade[i]))
    d.text((24, 20), title, fill=255, font=fonts[0])
    d.text((24, 56), sub, fill=170, font=fonts[1])
    return img


def build(args):
    return Example(newton.viewer.ViewerNull(), types.SimpleNamespace(solver="semi_implicit", width=args.width, height=args.height))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=240, help="sim frames on Metal (60 fps sim time)")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--height", type=int, default=32)
    ap.add_argument("--fps", type=int, default=30, help="video frame rate")
    ap.add_argument("--out", default=str(ROOT / "demo" / "out" / "newton_cloth.mp4"))
    args = ap.parse_args()

    cpu, gpu = build(args), build(args)
    moved = nm.to_metal(gpu, gpu.model, gpu.state_0, gpu.state_1, gpu.control, gpu.contacts,
                        gpu.collision_pipeline, gpu.solver)
    nm.route_launches()
    tris = gpu.model.tri_indices.numpy()
    print(f"cloth {args.width}x{args.height}: {gpu.model.particle_count} particles, {len(tris)} triangles, "
          f"{gpu.sim_substeps} substeps/frame; {len(moved)} arrays moved to Metal")

    # warm up both (kernel compiles), then reset state copies are not needed: the clock starts after warm-up
    gpu.simulate(); wm.synchronize(); cpu.simulate()

    def run(ex, n_frames, budget_s=None, sync=lambda: None):
        frames, t_done, t = [], [], 0.0
        for _ in range(n_frames):
            t0 = time.perf_counter(); ex.simulate(); sync(); t += time.perf_counter() - t0
            frames.append(ex.state_0.particle_q.numpy().copy()); t_done.append(t)
            if budget_s is not None and t >= budget_s:
                break
        return frames, np.array(t_done)

    g_frames, g_t = run(gpu, args.frames, sync=wm.synchronize)
    print(f"metal: {len(g_frames)} frames in {g_t[-1]:.2f} s  ({1e3 * g_t[-1] / len(g_frames):.1f} ms/frame)")
    c_frames, c_t = run(cpu, args.frames, budget_s=g_t[-1])
    print(f"cpu:   {len(c_frames)} frames in {c_t[-1]:.2f} s  ({1e3 * c_t[-1] / len(c_frames):.1f} ms/frame)")
    err = max(np.abs(a - b).max() for a, b in zip(c_frames, g_frames))
    print(f"max |q_cpu - q_metal| over the {len(c_frames)} common frames: {err:.2e} m")
    fallback = sorted(nm.cpu_only)
    if fallback:
        print("kernels still on CPU (need mesh/hash grid on Metal):", ", ".join(fallback))

    cam = Camera(eye=(9.0, -9.5, 5.5), target=(0.0, 0.0, 1.6))
    fonts = (_font(30), _font(22))
    ms_c, ms_g = 1e3 * c_t[-1] / len(c_frames), 1e3 * g_t[-1] / len(g_frames)
    frames_dir = pathlib.Path(args.out).with_suffix("")
    frames_dir.mkdir(parents=True, exist_ok=True)
    total = g_t[-1] + 1.0  # hold the end for a second
    n_video = int(total * args.fps)
    for k in range(n_video):
        t = k / args.fps
        ic = max(0, np.searchsorted(c_t, t, side="right") - 1)
        ig = max(0, np.searchsorted(g_t, t, side="right") - 1)
        left = render(c_frames[ic], tris, cam, "Newton on Warp CPU",
                      f"{ms_c:.0f} ms / frame   ·   sim t = {(ic + 1) / 60:.2f} s", fonts)
        right = render(g_frames[ig], tris, cam, "Newton on Metal (M4 GPU)",
                       f"{ms_g:.0f} ms / frame   ·   sim t = {(ig + 1) / 60:.2f} s", fonts)
        canvas = Image.new("L", (2 * W + 8, H), 90)
        canvas.paste(left, (0, 0)); canvas.paste(right, (W + 8, 0))
        ImageDraw.Draw(canvas).text((W - 40, H - 44), f"wall clock {t:5.2f} s", fill=200, font=fonts[1])
        canvas.convert("RGB").save(frames_dir / f"{k:05d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(frames_dir / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", args.out], check=True)
    shutil.rmtree(frames_dir)
    print(f"speedup {ms_c / ms_g:.1f}x   wrote {args.out}")


if __name__ == "__main__":
    main()
