"""Caption + end card over rendered NeDO frames (demo/nedo_render.py output), then encode the video.

    .venv/bin/python demo/nedo_card.py demo/out/nedo/runs/franka --metal-time "10 min" --cpu-time "1 h 10 min"
    .venv/bin/python demo/nedo_card.py RUN ... --still 300        # one captioned frame, for checking
    .venv/bin/python demo/nedo_card.py RUN --metal-time "24 min" --frames 0:970 --seconds 5 --card-seconds 3
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robots import _ease, _font, _text  # noqa: E402


def wash(img, amount):
    """Fade toward the page colour (the scenes are light, so the end card sits on a lightened frame)."""
    a = np.asarray(img, np.float32)
    return Image.fromarray((a + (246.0 - a) * amount).astype(np.uint8), "L")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--metal-time", required=True, help="wall time of the simulation on the M4, e.g. '10 min'")
    ap.add_argument("--cpu-time", help="the same simulation on Warp's CPU backend (line omitted if unset)")
    ap.add_argument("--title", default="NeDO, NVIDIA's new neural cloth solver, on an Apple M4")
    ap.add_argument("--line2", default="its Warp kernels run unmodified on the Mac GPU through warp-on-metal")
    ap.add_argument("--line3", default="a Franka arm folds a shirt: 13K cloth triangles, 10,140 implicit steps, "
                                       "no penetration")
    ap.add_argument("--card-seconds", type=float, default=4.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--frames", default=":", help="slice of rendered frames to use, e.g. 0:970")
    ap.add_argument("--seconds", type=float,
                    help="fit the slice into this many seconds; each output frame blends the frames it covers")
    ap.add_argument("--shutter", type=float, default=0.0, help="with --seconds: fraction of each bin to blend")
    ap.add_argument("--still", type=int)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    src = sorted((args.run / "frames").glob("f_*.png"))
    src = src[slice(*[int(x) if x else None for x in args.frames.split(":")])]
    groups = [[p] for p in src]
    if args.seconds:  # speed up: bin the frames, average each bin (a shutter), so fast motion stays smooth
        edges = np.linspace(0, len(src), int(round(args.seconds * args.fps)) + 1).round().astype(int)
        # shutter: the fraction of each bin blended around its middle (0 = one sharp frame; the saved
        # frames are 1/30 s apart, so wide shutters show stepped copies of fast motion, not smooth blur)
        def bin_frames(a, b):
            k = max(1, int(round((b - a) * args.shutter)))
            s0 = a + (b - a - k) // 2
            return src[s0:s0 + k]
        groups = [bin_frames(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    W, H = Image.open(src[0]).size
    sc = W / 1920
    f_huge, f_big, f_mid, f_small = _font(int(84 * sc), True), _font(int(46 * sc), True), _font(int(30 * sc), True), \
        _font(int(24 * sc))
    hold = int(args.card_seconds * args.fps)
    n = len(groups) + hold  # the end card holds on the last frame
    out_dir = args.run / "card"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir()
    indices = [args.still] if args.still is not None else range(n)
    for i in indices:
        g = groups[min(i, len(groups) - 1)]
        if len(g) == 1 or i >= len(groups):
            img = Image.open(g[-1]).convert("L")
        else:
            img = Image.fromarray(np.mean([np.asarray(Image.open(p).convert("L"), np.float32) for p in g], 0)
                                  .round().astype(np.uint8), "L")
        if i < len(groups):
            _text(img, (int(60 * sc), int(50 * sc)), args.title, f_big, 20)
            if args.line2:
                _text(img, (int(60 * sc), int(112 * sc)), args.line2, f_mid, 60)
            if args.line3:
                _text(img, (int(60 * sc), int(160 * sc)), args.line3, f_small, 90)
        else:
            k = i - len(groups)
            a = _ease(k / (0.6 * args.fps))
            img = wash(img, 0.82 * a)
            ink = lambda v: int(246 - (246 - v) * a)  # noqa: E731  fade text in from the page colour
            _text(img, (W // 2, int(H * 0.30)), f"Simulated on Apple M4 in {args.metal_time}", f_huge, ink(15), "ma")
            _text(img, (W // 2, int(H * 0.30 + 120 * sc)),
                  (f"{args.cpu_time} on Warp's CPU backend · " if args.cpu_time else "") + "NeDO · NVIDIA Warp",
                  f_mid, ink(70), "ma")
            _text(img, (W // 2, int(H * 0.30 + 186 * sc)), "warp-on-metal", f_big, ink(15), "ma")
            _text(img, (W // 2, H - int(76 * sc)),
                  "NeDO by Zhou, Zhou, Cao, Macklin, Chen · github.com/zhojyu/nedo · "
                  "Franka Panda model: MuJoCo Menagerie", f_small, ink(110), "ma")
            _text(img, (W // 2, H - int(36 * sc)), "unofficial Metal port, not affiliated with NVIDIA",
                  f_small, ink(110), "ma")
        if args.still is not None:
            path = args.output or args.run / f"card_still_{i}.png"
            img.save(path)
            print(path)
            return
        img.save(out_dir / f"f_{i:05d}.png")
    out = args.output or args.run / "nedo_metal.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(out_dir / "f_%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)],
                   check=True)
    shutil.rmtree(out_dir)
    print(out)


if __name__ == "__main__":
    main()
