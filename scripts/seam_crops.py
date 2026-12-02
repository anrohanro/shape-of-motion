"""Joint close-ups: hard vs soft boundary blending, same edit, same frames.

For each edit, picks the frames where the hard version tears the seam the most (from
<edit>_seam.json), crops a square around the seam (median pixel of the seam Gaussians)
from the edited half of each clip, and tiles hard | soft per frame.

Usage: python scripts/seam_crops.py --dirs outputs/turtle_fixed/videos/blend_hard \
         outputs/turtle_fixed/videos/blend_soft --names hard soft --out seams_turtle.png
"""

import json
import os.path as osp
from dataclasses import dataclass

import imageio.v3 as iio
import numpy as np
import tyro
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Args:
    dirs: tuple[str, ...]
    names: tuple[str, ...]
    out: str
    edits: tuple[str, ...] = ()
    n_frames: int = 3
    crop: float = 0.32  # crop side as a fraction of the shorter image side
    tile: int = 220


def label(im, text):
    im = Image.fromarray(im)
    d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    except OSError:
        f = ImageFont.load_default()
    x0, y0, x1, y1 = d.textbbox((4, 3), text, font=f)
    d.rectangle((x0 - 3, y0 - 2, x1 + 3, y1 + 2), fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 255), font=f)
    return np.asarray(im)


def main(a: Args):
    import glob
    edits = a.edits or tuple(sorted(osp.basename(p)[:-10] for p in glob.glob(f"{a.dirs[0]}/*_seam.json")))
    rows = []
    for e in edits:
        s0 = json.load(open(f"{a.dirs[0]}/{e}_seam.json"))
        torn = np.array(s0["per_frame_torn"])
        frames = s0["frames"]
        px = {int(t): (u, v) for t, u, v in s0["seam_px"]}
        best = [frames[i] for i in np.argsort(-torn)[: a.n_frames] if frames[i] in px]
        vids = [iio.imread(f"{d}/{e}.mp4") for d in a.dirs]
        H, W2 = vids[0].shape[1:3]
        W = W2 // 2
        side = int(a.crop * min(H, W))
        cells = []
        for t in sorted(best):
            u, v = px[t]
            x0 = int(np.clip(u - side / 2, 0, W - side))
            y0 = int(np.clip(v - side / 2, 0, H - side))
            for name, vid in zip(a.names, vids):
                c = vid[t, y0:y0 + side, W + x0:W + x0 + side]
                c = np.asarray(Image.fromarray(c).resize((a.tile, a.tile), Image.LANCZOS))
                cells.append(label(c, f"{name} t={t}"))
        row = np.concatenate(cells, 1)
        rows.append(label(row, e.replace("_", " ")) if False else row)
        print(f"{e}: frames {sorted(best)}")
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    iio.imwrite(a.out, np.concatenate(rows, 0))
    print(f"wrote {a.out} (rows: {', '.join(edits)})")


if __name__ == "__main__":
    main(tyro.cli(Args))
