"""Side by side of two rendered NeDO runs (demo/nedo_render.py frames), for demo/nedo_card.py to caption.

    .venv/bin/python demo/nedo_sbs.py LEFT_RUN RIGHT_RUN OUT_RUN --left-frames 0:970:2 --right-frames : \
        --left-label "Apple M4 · warp-on-metal" --right-label "RTX A6000 · NeDO's own CUDA code"

Writes OUT_RUN/frames/f_%05d.png: each frame is cropped to the action, the pair sits under a light band
that holds the caption and the two labels.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robots import _font, _text  # noqa: E402

PAGE = 246


def frames(run: Path, sl: str) -> list[Path]:
    src = sorted((run / "frames").glob("f_*.png"))
    return src[slice(*[int(x) if x else None for x in sl.split(":")])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--left-frames", default=":")
    ap.add_argument("--right-frames", default=":")
    ap.add_argument("--left-label", required=True)
    ap.add_argument("--right-label", required=True)
    ap.add_argument("--crop", type=int, nargs=4, default=(560, 40, 1720, 980), help="x0 y0 x1 y1 of each frame")
    ap.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    args = ap.parse_args()

    L, R = frames(args.left, args.left_frames), frames(args.right, args.right_frames)
    n = min(len(L), len(R))
    if len(L) != len(R):
        print(f"warning: {len(L)} left vs {len(R)} right frames, using {n}")
    W, H = args.size
    x0, y0, x1, y1 = args.crop
    pw = W // 2
    ph = round((y1 - y0) * pw / (x1 - x0))
    top = H - ph
    font = _font(30, True)
    out = args.out / "frames"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for i in range(n):
        img = Image.new("L", (W, H), PAGE)
        for k, p in enumerate((L[i], R[i])):
            img.paste(Image.open(p).convert("L").crop((x0, y0, x1, y1)).resize((pw, ph), Image.LANCZOS), (k * pw, top))
        img.paste(PAGE, (pw - 4, top, pw + 4, H))  # a thin gap between the two
        for k, label in enumerate((args.left_label, args.right_label)):
            _text(img, (k * pw + pw // 2, top - 46), label, font, 40, "ma")
        img.save(out / f"f_{i:05d}.png")
    print(out, n, "frames")


if __name__ == "__main__":
    main()
