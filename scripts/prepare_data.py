"""Make the frames (and, for the CG videos, the masks) of yoga2 / turtle / car from their source clips.

  yoga2   crop 400x432 at (x=440, y=20) of the 1280x720 source, 10 fps -> 300 frames.
          Masks are drawn by hand afterwards with preproc/mask_app.py (Segment Anything + tracking).
  turtle  every frame of the 858x488 render; mask = pixels brighter than the black background;
          then crop [144:488, 92:812] -> 720x344, 189 frames.
  car     every frame of the 678x604 render; mask = coloured pixels or pixels that differ from a
          smooth (degree-4 polynomial) model of the grey vignette background; then keep every 2nd
          frame and crop [52:604, 64:568] -> 504x552, 123 frames.

Writes <root>/videos/<seq>.mp4, <root>/images/<seq>/%05d.png and (turtle, car) <root>/masks/<seq>/%05d.png.

Usage:
  python scripts/prepare_data.py yoga2  --src /path/to/yoga2_source.mp4 --root $SOM_DATA/yoga2
  python scripts/prepare_data.py turtle --src /path/to/turtle.mp4        --root $SOM_DATA/turtle
  python scripts/prepare_data.py car    --src /path/to/car.mp4           --root $SOM_DATA/car
"""

import argparse
import glob
import os
import os.path as osp
import shutil
import subprocess

import cv2
import imageio.v2 as iio
import numpy as np
from scipy import ndimage as ndi


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def extract(video, img_dir, vf=None):
    os.makedirs(img_dir, exist_ok=True)
    ffmpeg("-i", video, *(["-vf", vf] if vf else []), "-start_number", "1", f"{img_dir}/%05d.png")
    return sorted(glob.glob(f"{img_dir}/*.png"))


def keep_large(m, min_size):
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    sz = ndi.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.where(sz >= min_size)[0])


def turtle_masks(files, mask_dir):
    os.makedirs(mask_dir, exist_ok=True)
    for f in files:
        im = iio.imread(f)
        m = (im.astype(int).max(-1) > 28).astype(np.uint8)  # background is (near) black
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        m = keep_large(m, 400)
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        iio.imwrite(f"{mask_dir}/{osp.basename(f)}", (m * 255).astype(np.uint8))


def car_masks(files, mask_dir):
    os.makedirs(mask_dir, exist_ok=True)
    ims = np.stack([iio.imread(f) for f in files]).astype(np.float32)
    T, H, W, _ = ims.shape
    sat = ims.max(-1) - ims.min(-1)
    gray = ims.mean(-1)
    # smooth background model fitted to grey pixels far (60 px) from the coloured car, every 5th frame
    yy, xx = np.mgrid[0:H, 0:W]
    xn, yn = (xx / W - 0.5) * 2, (yy / H - 0.5) * 2
    Fz = np.stack([xn ** i * yn ** j for i in range(5) for j in range(5 - i)], -1).reshape(-1, 15)
    A, b = [], []
    for t in range(0, T, 5):
        col = cv2.dilate((sat[t] > 25).astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
        idx = np.flatnonzero(((~col) & (sat[t] < 4)).ravel())[::7]
        A.append(Fz[idx])
        b.append(gray[t].ravel()[idx])
    coef, *_ = np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)
    B = (Fz @ coef).reshape(H, W)
    for t, f in enumerate(files):
        m = (sat[t] > 25) | (np.abs(gray[t] - B) > 10)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        m = keep_large(m, 500)
        iio.imwrite(f"{mask_dir}/{osp.basename(f)}", (m * 255).astype(np.uint8))


def crop_subsample(root, seq, box, step=1):
    """Crop images and masks to box=(y0, y1, x0, x1), keep every `step`-th frame, renumber from 1."""
    y0, y1, x0, x1 = box
    for d in ("images", "masks"):
        src = f"{root}/{d}/{seq}"
        tmp = f"{src}_tmp"
        os.makedirs(tmp)
        for i, f in enumerate(sorted(glob.glob(f"{src}/*.png"))[::step]):
            iio.imwrite(f"{tmp}/{i + 1:05d}.png", iio.imread(f)[y0:y1, x0:x1])
        shutil.rmtree(src)
        os.rename(tmp, src)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", choices=["yoga2", "turtle", "car"])
    ap.add_argument("--src", required=True, help="source clip (see README)")
    ap.add_argument("--root", required=True, help="data root of this video, e.g. $SOM_DATA/turtle")
    a = ap.parse_args()
    seq, root = a.video, a.root
    img_dir = f"{root}/images/{seq}"
    if osp.exists(img_dir):
        raise SystemExit(f"{img_dir} exists; remove it first")
    os.makedirs(f"{root}/videos", exist_ok=True)
    if seq == "yoga2":
        ffmpeg("-i", a.src, "-vf", "crop=400:432:440:20", "-c:v", "libx264", "-crf", "12",
               "-pix_fmt", "yuv420p", "-an", f"{root}/videos/yoga2.mp4")
        files = extract(f"{root}/videos/yoga2.mp4", img_dir, "fps=10")
        print(f"{len(files)} frames in {img_dir}; now draw the masks with preproc/mask_app.py")
        return
    shutil.copy(a.src, f"{root}/videos/{seq}.mp4")
    files = extract(f"{root}/videos/{seq}.mp4", img_dir)
    if seq == "turtle":
        turtle_masks(files, f"{root}/masks/{seq}")
        crop_subsample(root, seq, (144, 488, 92, 812))
    else:
        car_masks(files, f"{root}/masks/{seq}")
        crop_subsample(root, seq, (52, 604, 64, 568), step=2)
    n = len(glob.glob(f"{img_dir}/*.png"))
    print(f"{n} frames + masks in {root}/{{images,masks}}/{seq}, size {iio.imread(f'{img_dir}/00001.png').shape}")


if __name__ == "__main__":
    main()
