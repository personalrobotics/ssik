"""Encode web/hero.mjs's frames as the README clip and its still.

    node web/hero.mjs <page url> <frames dir>
    python scripts/encode_hero.py <frames dir> <out dir>

Writes <out dir>/hero.webp (animated, looping, with a short crossfade wherever
one arm hands over to the next) and <out dir>/hero.jpg (the first frame, for
readers who prefer reduced motion). Needs Pillow and libwebp's img2webp.
docs/figures/README.md records how the committed clip was made.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

WIDTH = 1024
QUALITY, KMAX = 70, 8
FADE = 0.4  # seconds of crossfade where one arm hands over to the next


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--quality", type=int, default=QUALITY)
    args = ap.parse_args()
    rec = json.loads((args.frames / "frames.json").read_text())
    frames = rec["frames"]
    fade = round(FADE * rec["fps"])
    args.out.mkdir(parents=True, exist_ok=True)

    def load(f):  # scaled once, from the recorded frame
        with Image.open(args.frames / f["file"]) as im:
            h = round(WIDTH * im.height / im.width)
            return im.convert("RGB").resize((WIDTH, h), Image.LANCZOS)

    cmd = ["img2webp", "-loop", "0", "-lossy", "-q", str(args.quality), "-m", "6"]
    cmd += ["-kmax", str(KMAX)]
    total, n = 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:

        def emit(im, ms):
            nonlocal total, n
            path = Path(tmp) / f"{n:04d}.png"
            im.save(path)
            cmd.extend(["-d", str(round(ms)), str(path)])
            total, n = total + ms, n + 1

        first = load(frames[0])
        first.save(args.out / "hero.jpg", quality=88)
        for i, f in enumerate(frames):
            im = first if i == 0 else load(f)
            emit(im, f["ms"])
            # Where the arm changes (and where the clip loops back to the first
            # arm), blend this arm's last frame into the next arm's first.
            after = frames[(i + 1) % len(frames)]
            if after["arm"] != f["arm"]:
                nxt = first if i + 1 == len(frames) else load(after)
                for k in range(1, fade + 1):
                    emit(Image.blend(im, nxt, k / (fade + 1)), f["ms"])
        subprocess.run([*cmd, "-o", str(args.out / "hero.webp")], check=True, capture_output=True)
    print(f"{n} frames, {total / 1000:.1f} s")
    for name in ("hero.webp", "hero.jpg"):
        print(f"{name}: {(args.out / name).stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
