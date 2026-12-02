"""Rigidity metrics of trained models on a fixed set of motion bones.

For every model the same bones are used (labels given per model; for models with a
different Gaussian set, transfer them first with scripts/transfer_bones.py).

Metrics, over opaque visible fg Gaussians:
  * stretch: for each kNN neighbour pair (k=8 on the time-mean position), the std/mean of
    their distance over the frames where both are visible (>= 10 frames). 0 = the pair
    keeps its distance (rigid). Reported separately for pairs inside one bone and pairs
    that cross a bone boundary (joints are allowed to stretch).
  * rigid-fit error: fit one rigid motion per bone (Kabsch <-> rest positions, 3 iters);
    RMS point residual as a fraction of the object size (robust extent at frame 0).
    Also the same with the whole object as one bone, for reference.

Usage:
  python scripts/rigidity_metrics.py --video yoga2 --out outputs/report_metrics/rigidity_yoga2.json \
      --runs ours@400=outputs/yoga2_ours/checkpoints/epoch_0400.ckpt:outputs/yoga2_ours/videos/unify_epoch_0400/labels.npz \
             fixed@500=outputs/yoga2_fixed/checkpoints/epoch_0500.ckpt:outputs/yoga2_ours/videos/unify_epoch_0400/labels.npz
"""

import json
import os
import os.path as osp
import sys
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from flow3d.motion_bones import fg_trajectories, fit, robust_extent  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402


@dataclass
class Args:
    video: str
    out: str
    runs: tuple[str, ...]  # name=ckpt:labels
    k: int = 8
    min_frames: int = 10
    fit_iters: int = 3


def stretch(Y, vis, lab, k, min_frames):
    Xm = Y.mean(1).cpu().numpy()
    _, nb = NearestNeighbors(n_neighbors=k + 1).fit(Xm).kneighbors(Xm)
    i = np.repeat(np.arange(len(Xm)), k)
    j = nb[:, 1:].reshape(-1)
    keep = i < j
    i, j = i[keep], j[keep]
    V = torch.from_numpy(vis[i] & vis[j]).cuda().float()
    ok = (V.sum(1) >= min_frames).cpu().numpy()
    d = (Y[torch.from_numpy(i).cuda()] - Y[torch.from_numpy(j).cuda()]).norm(dim=-1)
    n = V.sum(1).clamp(min=1)
    mu = (d * V).sum(1) / n
    sd = (((d - mu[:, None]) ** 2 * V).sum(1) / n).sqrt()
    cv = (sd / mu.clamp(min=1e-8)).cpu().numpy()[ok]
    same = (lab[i] == lab[j])[ok]

    def s(x):
        return {"pairs": int(len(x)), "median": float(np.median(x)), "mean": float(np.mean(x)),
                "frac_gt_10pct": float(np.mean(x > 0.1)), "frac_gt_20pct": float(np.mean(x > 0.2))}
    return {"within_bone": s(cv[same]), "across_bone": s(cv[~same]), "all": s(cv)}


def rigid_fit(Y, W, lab, iters):
    size = robust_extent(Y[:, 0])
    _, _, one = fit(Y, W, iters)
    per, res = {}, []
    for b in np.unique(lab):
        s = torch.from_numpy(np.where(lab == b)[0]).cuda()
        _, _, r = fit(Y[s], W[s], iters)
        res.append(r)
        per[int(b)] = {"points": int(len(s)), "rms_frac": float(r.pow(2).mean().sqrt()) / size}
    allr = torch.cat(res)
    return {"all_bones_rms_frac": float(allr.pow(2).mean().sqrt()) / size,
            "one_bone_rms_frac": float(one.pow(2).mean().sqrt()) / size,
            "object_size": size, "per_bone": per}


def main(a: Args):
    torch.set_grad_enabled(False)
    out = {"video": a.video, "runs": {}}
    for spec in a.runs:
        name, rest = spec.split("=", 1)
        ckpt, labels = rest.split(":", 1)
        z = np.load(labels)
        idx, lab, vis = z["opaque_idx"], z["opaque_labels"], z["visible"]
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = SceneModel.init_from_state_dict(ck["model"]).cuda()
        Y = fg_trajectories(model, torch.from_numpy(idx).cuda())
        r = {"ckpt": ckpt, "labels": labels, "opaque_points": int(len(idx)),
             "bones": int(len(np.unique(lab))),
             "stretch": stretch(Y, vis, lab, a.k, a.min_frames),
             "rigid_fit": rigid_fit(Y, torch.from_numpy(vis).float().cuda(), lab, a.fit_iters)}
        out["runs"][name] = r
        st, rf = r["stretch"], r["rigid_fit"]
        print(f"{a.video:7s} {name:12s} bones {r['bones']:3d}  stretch within {st['within_bone']['median']:.3f}"
              f"  across {st['across_bone']['median']:.3f}  rigid-fit {rf['all_bones_rms_frac']*100:.1f}%"
              f"  (1 bone {rf['one_bone_rms_frac']*100:.1f}%)", flush=True)
        del model, Y, ck
        torch.cuda.empty_cache()
    os.makedirs(osp.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(tyro.cli(Args))
