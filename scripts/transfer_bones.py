"""Copy bone labels from one trained model to another model of the same video.

Both models live in the same world frame (same data, cameras and scene normalisation), so
every Gaussian of the target takes the bone of the nearest labelled opaque Gaussian of the
source, distance measured over the trajectory (positions at 10 frames). Bone ids are kept,
so the same --parts / edits of novel_motion.py apply. Visibility of the target's opaque
Gaussians is recomputed with its own rendered depth.

Usage:
  python scripts/transfer_bones.py --src-ckpt outputs/turtle_fixed/checkpoints/epoch_0500.ckpt \
      --src-labels outputs/turtle_ours/videos/unify_epoch_0400/labels.npz \
      --dst-ckpt outputs/turtle_baseline/checkpoints/epoch_0500.ckpt \
      --img-wh 720 344 --out outputs/turtle_baseline/videos/transfer_bones/labels.npz
"""

import os
import os.path as osp
import sys
from dataclasses import dataclass

import numpy as np
import torch
import tyro
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from flow3d.motion_bones import MotionBoneParams, robust_extent, visibility_from_model  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402


@dataclass
class Args:
    src_ckpt: str
    src_labels: str
    dst_ckpt: str
    img_wh: tuple[int, int]
    out: str
    opaque_thresh: float = 0.5


def load(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = SceneModel.init_from_state_dict(ck["model"]).cuda()
    m.training = False
    return m


@torch.no_grad()
def main(a: Args):
    src, dst = load(a.src_ckpt), load(a.dst_ckpt)
    z = np.load(a.src_labels)
    T = src.num_frames
    ts = torch.linspace(0, T - 1, 10).round().long().cuda()
    s_idx = torch.from_numpy(z["opaque_idx"]).long().cuda()
    s_tr, _ = src.compute_poses_fg(ts, s_idx)
    d_tr, _ = dst.compute_poses_fg(ts)
    nn = NearestNeighbors(n_neighbors=1).fit(s_tr.reshape(len(s_idx), -1).cpu().numpy())
    dist, j = nn.kneighbors(d_tr.reshape(d_tr.shape[0], -1).cpu().numpy())
    all_lab = z["opaque_labels"][j[:, 0]]
    op = torch.where(dst.fg.get_opacities().reshape(-1) > a.opaque_thresh)[0]
    X, _ = dst.compute_poses_fg(torch.arange(T).cuda(), op)
    size = robust_extent(X[:, 0])
    vis = visibility_from_model(dst, X, tuple(a.img_wh), MotionBoneParams().vis_tol * size)
    os.makedirs(osp.dirname(a.out), exist_ok=True)
    np.savez(a.out, opaque_idx=op.cpu().numpy(), opaque_labels=all_lab[op.cpu().numpy()],
             all_labels=all_lab, visible=vis.bool().cpu().numpy())
    n = np.bincount(all_lab[op.cpu().numpy()], minlength=int(z["opaque_labels"].max()) + 1)
    print(f"transferred {len(all_lab)} Gaussians ({len(op)} opaque); median match distance "
          f"{np.median(dist) / np.sqrt(10) / size:.3%} of object size; opaque per bone {n.tolist()}")


if __name__ == "__main__":
    main(tyro.cli(Args))
