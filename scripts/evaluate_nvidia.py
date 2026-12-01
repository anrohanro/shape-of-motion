"""Novel-view evaluation for NVIDIA Dynamic Scenes runs (e.g. Skating).

Compares the held-out renders that training writes to <run>/results/rgb/
(cameras 1-3, rendered at the last validation) with the ground-truth images,
in three regions:
  full    : covisible pixels (what training logs as val/psnr)
  dynamic : covisible pixels inside the dataset's held-out dynamic masks
            (masks/val), i.e. the moving actor; training logs NaN here
            because it looks for track_anything masks of the val views
  static  : covisible pixels outside the dynamic mask
Metrics are the masked mPSNR / mSSIM / mLPIPS used elsewhere in the repo.

Usage:
  python scripts/evaluate_nvidia.py --data-dir data/Skating \
      --runs outputs/skating_v1 outputs/skating_tv0.1_joint
"""

import glob
import json
import os.path as osp
import sys
from dataclasses import dataclass

import imageio.v2 as iio
import numpy as np
import torch
import tyro
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from flow3d.metrics import mLPIPS, mPSNR, mSSIM  # noqa: E402


@dataclass
class Args:
    data_dir: str
    runs: tuple[str, ...]
    factor: int = 2
    mask_thresh: int = 127


def load(path):
    return torch.from_numpy(iio.imread(path)).float()


def main(args: Args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = json.load(open(osp.join(args.data_dir, "splits", "val.json")))["frame_names"]
    regions = ("full", "dynamic", "static")
    cams = sorted({f.split("_")[0] for f in frames})
    report = {}
    for run in args.runs:
        rdir = osp.join(run, "results", "rgb")
        missing = [f for f in frames if not osp.exists(osp.join(rdir, f"{f}.png"))]
        assert not missing, f"{run}: {len(missing)} val renders missing, e.g. {missing[:3]}"
        mets = {(reg, c): (mPSNR().to(device), mSSIM().to(device), mLPIPS().to(device))
                for reg in regions for c in cams + ["all"]}
        dyn_frac = []
        for f in tqdm(frames, desc=osp.basename(run), leave=False):
            gt = load(osp.join(args.data_dir, f"rgb/{args.factor}x/{f}.png"))[..., :3] / 255.0
            pr = load(osp.join(rdir, f"{f}.png"))[..., :3] / 255.0
            assert gt.shape == pr.shape, f"{f}: render {pr.shape} vs gt {gt.shape}"
            cov = load(osp.join(args.data_dir, f"covisible/{args.factor}x/val/{f}.png")) > 127
            if cov.ndim == 3:
                cov = cov[..., 0]
            dm = load(osp.join(args.data_dir, f"masks/val/{f}.png"))
            dyn = (dm.amax(-1) if dm.ndim == 3 else dm) > args.mask_thresh
            masks = {"full": cov, "dynamic": cov & dyn, "static": cov & ~dyn}
            dyn_frac.append(float(dyn.float().mean()))
            gt, pr = gt[None].to(device), pr[None].to(device)
            for reg, m in masks.items():
                if m.sum() == 0:
                    continue
                m = m[None].float().to(device)
                for c in (f.split("_")[0], "all"):
                    for met in mets[(reg, c)]:
                        met.update(pr, gt, m)
        report[run] = {
            f"{reg}/{c}": {n: float(met.compute()) for n, met in zip(("psnr", "ssim", "lpips"), mets[(reg, c)])}
            for reg in regions for c in cams + ["all"]
        }
        report[run]["dynamic_pixel_fraction"] = float(np.mean(dyn_frac))

    names = [osp.basename(r.rstrip("/")) for r in args.runs]
    w = max(len(n) for n in names) + 2
    for reg in regions:
        print(f"\n[{reg}]  (all val cameras {', '.join(cams)})")
        print(f"{'run':<{w}} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8}")
        for r, n in zip(args.runs, names):
            m = report[r][f"{reg}/all"]
            print(f"{n:<{w}} {m['psnr']:8.3f} {m['ssim']:8.4f} {m['lpips']:8.4f}")
    print("\n[per camera PSNR: full / dynamic]")
    for r, n in zip(args.runs, names):
        print(f"{n:<{w}} " + "  ".join(
            f"cam{c}: {report[r][f'full/{c}']['psnr']:.2f} / {report[r][f'dynamic/{c}']['psnr']:.2f}" for c in cams))
    print(f"\ndynamic pixels: {report[args.runs[0]]['dynamic_pixel_fraction']:.1%} of each image")
    for r in args.runs:
        with open(osp.join(r, "eval_nvidia.json"), "w") as fh:
            json.dump(report[r], fh, indent=2)
    print("wrote eval_nvidia.json in each run dir")


if __name__ == "__main__":
    main(tyro.cli(Args))
