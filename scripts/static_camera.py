"""Camera file for a video shot from a fixed camera (turtle, car), plus a depth sanity check.

DROID-SLAM fails on the textureless CG backgrounds, and the camera does not move anyway, so the
camera file used by training (<root>/droid_recon.npy) gets identity poses and the median UniDepth
intrinsics. Run after the depth step of preprocessing.

  python scripts/static_camera.py --root $SOM_DATA/turtle --seq turtle            # write the file
  python scripts/static_camera.py --root $SOM_DATA/yoga2 --seq yoga2 --check-only # only the depth check

Depth check: the aligned Depth Anything depth must be a positive multiple of the raw relative depth.
If it is inverted in more than 10% of frames the script exits with code 1 (do not train on it).
"""

import argparse
import glob
import json
import sys

import imageio.v2 as iio
import numpy as np


def check_depth(root, seq):
    sc = []
    for f in sorted(glob.glob(f"{root}/depth_anything/{seq}/*.png")):
        n = f.split("/")[-1][:-4]
        m = iio.imread(f) / 65535.0
        a = np.load(f"{root}/aligned_depth_anything/{seq}/{n}.npy")
        v = a != 0
        sc.append(np.polyfit(m[v], a[v], 1)[0])
    sc = np.array(sc)
    bad = (sc <= 0).mean()
    print(f"depth check: inverted aligned depth in {(sc <= 0).sum()}/{len(sc)} frames ({bad:.0%}); "
          f"scale p10/p50/p90 = {np.percentile(sc, [10, 50, 90]).round(3)}")
    return bad <= 0.10


def static_camera(root, seq):
    K = np.array(list(json.load(open(f"{root}/unidepth_intrins/{seq}.json")).values()))
    fx, fy, cx, cy = np.median(K, 0)
    H, W = iio.imread(sorted(glob.glob(f"{root}/images/{seq}/*.png"))[0]).shape[:2]
    N = len(K)
    np.save(f"{root}/droid_recon.npy", {
        "traj_c2w": np.tile(np.eye(4), (N, 1, 1)), "intrinsics": np.array([fx, fy, cx, cy]),
        "img_shape": np.array([H, W]), "tstamps": np.arange(N, dtype=float)})
    print(f"static camera: {N} frames, fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} (image {W}x{H}) "
          f"-> {root}/droid_recon.npy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    ok = check_depth(a.root, a.seq)
    if not a.check_only:
        static_camera(a.root, a.seq)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
