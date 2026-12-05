"""Warp's own stable-fluid example, stepped on Warp's CPU backend and on the M4 GPU via warp_metal.

The kernels are imported unmodified from warp.examples.core.example_fluid. This file only
replays the example's Example.step() schedule twice: once with wp.launch(device="cpu") and
once with warp_metal.launch on arrays backed by shared MTLBuffers. Frames are rendered headlessly
(PIL) side by side and encoded to demo/out/fluid.mp4 with ffmpeg.

    .venv/bin/python demo/fluid.py --frames 240
"""

from __future__ import annotations

import argparse
import math
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import warp as wp  # noqa: E402

wp.config.quiet = True
wp.init()

import warp.examples.core.example_fluid as ex  # noqa: E402  (Warp's example, kernels used as-is)

import warp_metal as wm  # noqa: E402

SHAPE = (int(ex.grid_width), int(ex.grid_height))


class CpuBackend:
    name = "Warp CPU"

    def zeros(self, dtype):
        return wp.zeros(SHAPE, dtype=dtype, device="cpu")

    def launch(self, kernel, inputs):
        wp.launch(kernel, dim=SHAPE, inputs=inputs, device="cpu")

    def sync(self):
        pass


class MetalBackend:
    name = "Warp on Metal (M4 GPU)"

    def zeros(self, dtype):
        return wm.zeros(SHAPE, dtype)

    def launch(self, kernel, inputs):
        wm.launch(kernel, SHAPE, inputs)

    def sync(self):
        wm.synchronize()


class Fluid:
    """Mirror of example_fluid.Example.step(), with the launch target swapped in."""

    def __init__(self, backend, substeps=2, iterations=100, fps=60):
        self.b = backend
        self.frame_dt = 1.0 / fps
        self.substeps = substeps
        self.iterations = iterations
        self.sim_dt = self.frame_dt / substeps
        self.sim_time = 0.0
        self.u0, self.u1 = backend.zeros(wp.vec2), backend.zeros(wp.vec2)
        self.rho0, self.rho1 = backend.zeros(float), backend.zeros(float)
        self.p0, self.p1 = backend.zeros(float), backend.zeros(float)
        self.div = backend.zeros(float)

    def step(self):
        b, dt = self.b, self.sim_dt
        for _ in range(self.substeps):
            speed = 400.0
            angle = math.sin(self.sim_time * 4.0) * 1.5
            vel = wp.vec2(math.cos(angle) * speed, math.sin(angle) * speed)

            b.launch(ex.init, [self.rho0, self.u0, 5, vel])
            b.launch(ex.integrate, [self.u0, self.rho0, dt])
            b.launch(ex.divergence, [self.u0, self.div])

            self.p0.zero_()
            self.p1.zero_()
            for _ in range(self.iterations):
                b.launch(ex.pressure_solve, [self.p0, self.p1, self.div])
                self.p0, self.p1 = self.p1, self.p0

            b.launch(ex.pressure_apply, [self.p0, self.u0])
            b.launch(ex.advect, [self.u0, self.u1, self.rho0, self.rho1, dt])
            self.u0, self.u1 = self.u1, self.u0
            self.rho0, self.rho1 = self.rho1, self.rho0
            self.sim_time += dt
        b.sync()

    def density(self):
        return self.rho0.numpy()


# ------------------------------------------------------------------ rendering
def _font(size):
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def panel(rho, label, ms, scale):
    """Density field as white smoke on black, origin lower-left like the example's imshow."""
    img = np.clip(rho.T[::-1], 0.0, 1.0)  # (x, y) -> rows = y, flipped so y grows up
    img = (np.sqrt(img) * 255).astype(np.uint8)
    im = Image.fromarray(img, "L").resize((SHAPE[0] * scale, SHAPE[1] * scale), Image.BILINEAR).convert("RGB")
    head = Image.new("RGB", (im.width, 64), (0, 0, 0))
    d = ImageDraw.Draw(head)
    d.text((16, 10), label, fill=(255, 255, 255), font=_font(22))
    d.text((16, 38), f"{ms:6.1f} ms / frame   ({1000.0 / ms:5.1f} FPS)", fill=(170, 170, 170), font=_font(16))
    out = Image.new("RGB", (im.width, im.height + head.height))
    out.paste(head, (0, 0))
    out.paste(im, (0, head.height))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=100, help="Jacobi pressure iterations (example uses 100)")
    ap.add_argument("--out", default=str(ROOT / "demo" / "out" / "fluid.mp4"))
    args = ap.parse_args()

    cpu, mtl = Fluid(CpuBackend(), iterations=args.iterations), Fluid(MetalBackend(), iterations=args.iterations)
    mtl.step(); cpu.step()  # compile / warm both, then restart from zero state
    cpu, mtl = Fluid(CpuBackend(), iterations=args.iterations), Fluid(MetalBackend(), iterations=args.iterations)

    frames_dir = pathlib.Path(args.out).with_suffix("")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    t_cpu, t_mtl, errs = [], [], []
    for f in range(args.frames):
        t = time.perf_counter(); cpu.step(); t_cpu.append((time.perf_counter() - t) * 1e3)
        t = time.perf_counter(); mtl.step(); t_mtl.append((time.perf_counter() - t) * 1e3)
        a, b = cpu.density(), mtl.density()
        errs.append(float(np.abs(a - b).max()))
        # running mean over the last 30 frames keeps the overlay readable
        mc, mm = np.mean(t_cpu[-30:]), np.mean(t_mtl[-30:])
        frame = Image.new("RGB", (SHAPE[0] * args.scale * 2 + 8, SHAPE[1] * args.scale + 64), (40, 40, 40))
        frame.paste(panel(a, CpuBackend.name, mc, args.scale), (0, 0))
        frame.paste(panel(b, MetalBackend.name, mm, args.scale), (SHAPE[0] * args.scale + 8, 0))
        frame.save(frames_dir / f"{f:05d}.png")
        if f % 30 == 0:
            print(f"frame {f:4d}  cpu {t_cpu[-1]:7.1f} ms  metal {t_mtl[-1]:7.1f} ms  max|Δρ| {errs[-1]:.2e}", flush=True)

    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "60", "-i", str(frames_dir / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", args.out], check=True)
    shutil.rmtree(frames_dir)

    e = np.array(errs)
    print(f"\ngrid {SHAPE[0]}x{SHAPE[1]}, {args.iterations} Jacobi iters x 2 substeps = {2 * (args.iterations + 5)} launches/frame")
    print(f"mean ms/frame   cpu {np.mean(t_cpu[5:]):.1f}   metal {np.mean(t_mtl[5:]):.1f}   speedup {np.mean(t_cpu[5:]) / np.mean(t_mtl[5:]):.2f}x")
    print(f"max|Δρ| first 10 frames {e[:10].max():.2e}, frame 60 {e[min(60, len(e) - 1)]:.2e}, last {e[-1]:.2e}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
