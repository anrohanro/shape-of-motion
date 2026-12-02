"""Offline test: find bones from how the Gaussians actually move.

Weight-based bones (connected components of the kNN graph with ||dw||_1 <= tau)
chain parts that move differently (torso -> hip -> legs) whenever the weights
change gradually. Here a bone is instead a set of points that ONE rigid motion
explains over the video, and that stays spatially connected over time:

  0. Visibility: an opaque Gaussian is visible in frame t if it projects inside
     the image and is not behind the rendered depth there. Hidden Gaussians are
     unconstrained by the video and drift, so fits only use visible frames.
  1. Rigid fit of a segment: rest position p_i per point and one rigid motion
     (R_t, t_t) per frame, alternating weighted Kabsch <-> p_i update, weights =
     visibility. Residual = RMS over visible frames of |R_t p_i + t_t - x_i(t)|,
     relative to the person size.
  2. If the residual is too large, split the segment in two (several initial
     splits; then alternate fitting one motion per half <-> assigning each point
     to the motion that explains it best, smoothed over spatial neighbours).
     Keep the best split if it clearly lowers the residual. Repeat.
  3. Connectivity: inside each bone, link two neighbouring points only if they
     stay close in most frames; each connected piece becomes its own bone
     (separates e.g. left / right legs that move the same way), specks smaller
     than min_points join the neighbouring bone they touch most.
  4. Gaussians that are transparent or rarely visible take the label of the
     nearest labelled Gaussian.

Nothing is trained or changed; it reads a checkpoint and writes a report plus a
bone video (same style as render_bones.py).

Usage:
  python scripts/split_bones_by_motion.py --work-dir outputs/yoga2_ours \
      --ckpt outputs/yoga2_ours/checkpoints/epoch_0500.ckpt
"""

import json
import os
import os.path as osp
import sys
from dataclasses import dataclass, field

import numpy as np
import torch
import tyro
import yaml
from loguru import logger as guru
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from flow3d.configs import PriorConfig  # noqa: E402
from flow3d.data import get_train_val_datasets  # noqa: E402
from flow3d.relational_prior import RelationalPrior, robust_extent  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402
from flow3d.motion_bones import (  # noqa: E402
    connectivity_split,
    fg_trajectories,
    fit,
    point_residual,
    seg_score,
    unify_bones,
)
from render_bones import render_labels  # noqa: E402
from render_train_videos import guess_data_cls  # noqa: E402


@dataclass
class Args:
    work_dir: str
    ckpt: str | None = None  # default <work_dir>/checkpoints/last.ckpt
    data_type: str | None = None
    out_name: str | None = None  # default motion_bones_<ckpt name>
    opaque_thresh: float = 0.5
    # --- visibility
    use_vis: bool = True
    vis_tol: float = 0.1  # depth tolerance, fraction of person size (~half body thickness:
    # ~half of the opaque points count as visible per frame, as for a solid body)
    min_vis_frames: int = 10  # points visible in fewer frames are labelled at the end
    # --- how bones are found
    # "unify" (MotionSplicer-style, bottom-up): over-segment into many small patches that
    #   stay together over time, then repeatedly merge the adjacent pair whose RELATIVE
    #   motion is smallest, until every remaining pair moves differently.
    # "split" (top-down): start from one bone and split the worst one in two.
    mode: str = "unify"
    num_patches: int = 120  # initial over-segmentation
    min_patch: int = 15  # smaller patches join their nearest patch
    seed: int = 0  # k-means initialisation of the patches
    # merge two adjacent groups while the EXTRA error from sharing one rigid motion
    # (worse of the two, own noise removed) is < merge_factor x noise floor
    # (median patch residual);
    # merge_thresh > 0 overrides with an absolute value (fraction of person size)
    merge_factor: float = 1.0
    merge_thresh: float = 0.0
    adj_links: int = 5  # links needed for two groups to count as neighbours
    adj_factor: float = 3.0  # a link counts if within adj_factor x median link length
    adj_frac: float = 0.5  # ... in at least this fraction of frames
    min_bone: int = 30  # final groups smaller than this join their best neighbour
    # --- motion split
    # stop splitting a bone once its RMS residual is below this fraction of person size
    res_thresh: float = 0.02
    # accept a split only if it lowers the residual to < gain x parent residual
    gain: float = 0.8
    min_points: int = 60  # opaque points per bone (each side of a split)
    max_bones: int = 20
    em_iters: int = 12
    fit_iters: int = 3  # Kabsch <-> rest-position alternations
    smooth_k: int = 10  # spatial neighbours for label smoothing
    # --- connectivity over time
    connectivity: bool = True
    link_k: int = 10  # candidate links: k nearest (frame of most visibility)
    link_factor: float = 2.0  # "close" = within link_factor x median link length
    link_frac: float = 0.8  # ... in at least this fraction of frames
    stills: tuple[int, ...] = (0, 75, 150, 225)
    render: bool = True
    # weight-based bones to compare against (same as training)
    prior: PriorConfig = field(default_factory=PriorConfig)


@torch.no_grad()
def visibility(model, video_view, X: torch.Tensor, tol: float) -> torch.Tensor:
    """(n, T) bool: point inside the image and not behind the rendered depth."""
    device = X.device
    V = torch.zeros(X.shape[:2], dtype=torch.bool, device=device)
    for batch in DataLoader(video_view, batch_size=1):
        t, w2c, K, img = (batch[k][0].to(device) for k in ("ts", "w2cs", "Ks", "imgs"))
        t = int(t)
        H, W = img.shape[:2]
        r = model.render(t, w2c[None], K[None], (W, H), return_depth=True)
        depth = r["depth"][0, ..., 0]  # (H, W)
        xc = X[:, t] @ w2c[:3, :3].T + w2c[:3, 3]
        z = xc[:, 2]
        uv = xc @ K.T
        u = (uv[:, 0] / uv[:, 2].clamp_min(1e-6)).round().long()
        v = (uv[:, 1] / uv[:, 2].clamp_min(1e-6)).round().long()
        inside = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = torch.full_like(z, -1.0)
        d[inside] = depth[v[inside], u[inside]]
        V[:, t] = inside & (z <= d + tol)
    return V


def smooth(labels: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
    """Majority vote of each point's spatial neighbours (2 labels: 0/1)."""
    return (labels[nbr].float().mean(-1) > 0.5).long()


def try_split(Y, w, a: Args):
    """Best 2-way split of a segment into two rigid parts, or None."""
    n = Y.shape[0]
    if n < 2 * a.min_points:
        return None
    ref = int(w.sum(0).argmax())
    p0 = Y[:, ref]
    nbr = torch.cdist(p0, p0).topk(min(a.smooth_k, n), largest=False).indices
    inits = []
    pc = torch.linalg.svd(p0 - p0.mean(0), full_matrices=False).Vh
    for k in range(3):  # spatial principal axes, split at the median
        s = (p0 - p0.mean(0)) @ pc[k]
        inits.append((s > s.median()).long())
    D = (Y - Y[:, ref:ref + 1]).reshape(n, -1)  # displacement trajectories
    D = D - D.mean(0)
    u = torch.linalg.svd(D, full_matrices=False).U[:, 0]
    inits.append((u > u.median()).long())
    _, _, r1 = fit(Y, w, a.fit_iters)  # worst-explained half vs the rest
    inits.append((r1 > r1.median()).long())

    best = None
    for lab in inits:
        for _ in range(a.em_iters):
            if min(int((lab == 0).sum()), int((lab == 1).sum())) < a.min_points:
                break
            res = []
            for k in (0, 1):
                m = lab == k
                R, t, _ = fit(Y[m], w[m], a.fit_iters)
                res.append(point_residual(Y, w, R, t))
            new = smooth((res[1] < res[0]).long(), nbr)
            if torch.equal(new, lab):
                break
            lab = new
        if min(int((lab == 0).sum()), int((lab == 1).sum())) < a.min_points:
            continue
        r = torch.zeros(n, device=Y.device)
        for k in (0, 1):
            m = lab == k
            r[m] = fit(Y[m], w[m], a.fit_iters)[2]
        sc = seg_score(r)
        if best is None or sc < best[0]:
            best = (sc, lab.clone())
    return best


@torch.no_grad()
def main(a: Args):
    device = torch.device("cuda")
    ckpt_path = a.ckpt or f"{a.work_dir}/checkpoints/last.ckpt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = ck.get("epoch", "?")
    out_name = a.out_name or f"motion_bones_{osp.splitext(osp.basename(ckpt_path))[0]}"
    out = osp.join(a.work_dir, "videos", out_name)
    os.makedirs(out, exist_ok=True)
    model = SceneModel.init_from_state_dict(ck["model"]).to(device)
    model.training = False
    with open(f"{a.work_dir}/cfg.yaml") as f:
        train_cfg = yaml.safe_load(f)
    model.use_2dgs = train_cfg.get("use_2dgs", False)
    data = train_cfg["data"]
    data_cls = guess_data_cls(data, a.data_type)
    data = {k: v for k, v in data.items() if k in data_cls.__dataclass_fields__}
    data["load_from_cache"] = True
    _, video_view, _, _ = get_train_val_datasets(data_cls(**data), load_val=False)

    op = model.fg.get_opacities().reshape(-1)
    opaque = torch.nonzero(op > a.opaque_thresh).squeeze(-1)
    X = fg_trajectories(model, opaque)  # (n_opaque, T, 3)
    p0_all = model.compute_poses_fg(torch.zeros(1, dtype=torch.long, device=device))[0][:, 0]
    size = robust_extent(X[:, 0])
    T = X.shape[1]
    if a.use_vis:
        V = visibility(model, video_view, X, a.vis_tol * size)
    else:
        V = torch.ones(X.shape[:2], dtype=torch.bool, device=device)
    nvis = V.sum(1)
    good = nvis >= a.min_vis_frames
    guru.info(f"epoch {epoch}: {p0_all.shape[0]} fg, {X.shape[0]} opaque, T={T}, "
              f"person size {size:.4f}; visible frames per point: median {int(nvis.median())}, "
              f"{int(good.sum())} points visible in >= {a.min_vis_frames} frames")
    Xg, Wg = X[good], V[good].float()

    # ---- weight-based bones (as in training) and their rigidity, for comparison
    prior = RelationalPrior(a.prior, model.num_frames)
    prior._maybe_rebuild_knn(model, epoch=0)
    wb = prior.rebuild_bones(model)
    wlab = wb.labels[opaque][good]
    w_rows = []
    for b in torch.nonzero(wb.valid).squeeze(-1).tolist():
        m = wlab == b
        if int(m.sum()) < a.min_points:
            continue
        w_rows.append((int(m.sum()), seg_score(fit(Xg[m], Wg[m], a.fit_iters)[2]) / size))
    w_rows.sort(reverse=True)

    # ---- motion-based bones
    one_body = seg_score(fit(Xg, Wg, a.fit_iters)[2]) / size
    log = [f"start: whole person residual {one_body:.3f}"]
    if a.mode == "unify":
        lab = unify_bones(Xg, Wg, a, size, log)
        n_motion = int(lab.max()) + 1
    else:
        segs = [torch.arange(Xg.shape[0], device=device)]
        scores = [one_body]
        frozen = [False]
        while len(segs) < a.max_bones:
            cand = [i for i in range(len(segs)) if not frozen[i] and scores[i] > a.res_thresh]
            if not cand:
                break
            i = max(cand, key=lambda j: scores[j] * len(segs[j]))
            s = segs[i]
            res = try_split(Xg[s], Wg[s], a)
            if res is None or res[0] / size > a.gain * scores[i]:
                frozen[i] = True
                log.append(f"keep segment {i} ({len(s)} pts, residual {scores[i]:.3f}): no split "
                           f"helps" + ("" if res is None else f" (best {res[0] / size:.3f})"))
                continue
            kids = [s[res[1] == k] for k in (0, 1)]
            ks = [seg_score(fit(Xg[k_], Wg[k_], a.fit_iters)[2]) / size for k_ in kids]
            log.append(f"split segment {i} ({len(s)} pts, residual {scores[i]:.3f}) -> "
                       f"{len(kids[0])} pts ({ks[0]:.3f}) + {len(kids[1])} pts ({ks[1]:.3f})")
            segs[i], scores[i], frozen[i] = kids[0], ks[0], False
            segs.append(kids[1]); scores.append(ks[1]); frozen.append(False)
        n_motion = len(segs)
        lab = torch.empty(Xg.shape[0], dtype=torch.long, device=device)
        for k, s in enumerate(segs):
            lab[s] = k

    # ---- connectivity over time
    if a.connectivity:
        lab = connectivity_split(Xg, Wg, lab, a, log)
    nb_final = int(lab.max()) + 1
    scores = [seg_score(fit(Xg[lab == k], Wg[lab == k], a.fit_iters)[2]) / size
              for k in range(nb_final)]
    sizes_op = np.array([int((lab == k).sum()) for k in range(nb_final)])

    # ---- every fg Gaussian -> label of the nearest labelled Gaussian at frame 0
    tree = cKDTree(Xg[:, 0].cpu().numpy())
    _, nn = tree.query(p0_all.cpu().numpy(), k=1)
    all_lab = lab.cpu().numpy()[nn]
    all_lab[opaque[good].cpu().numpy()] = lab.cpu().numpy()

    total = float(np.sqrt(sum(sc ** 2 * n for sc, n in zip(scores, sizes_op)) / sizes_op.sum()))
    lines = [
        f"checkpoint {ckpt_path} (epoch {epoch})",
        f"opaque Gaussians {X.shape[0]} ({int(good.sum())} visible in >= {a.min_vis_frames} "
        f"frames; median visible frames {int(nvis.median())}/{T}); person size {size:.4f}",
        "residual = RMS rigid-fit error over visible frames / person size (0 = perfectly rigid)"
        if a.use_vis else "residual = RMS rigid-fit error over all frames / person size",
        "",
        f"WEIGHT-based bones (tau={a.prior.bone_tau}, training): {int(wb.valid.sum())} valid; "
        "largest by opaque points:",
        *[f"  {n:6d} pts  residual {r:.3f}" for n, r in w_rows[:12]],
        "",
        f"whole person as one rigid body: residual {one_body:.3f}",
        f"MOTION split: {n_motion} bones; after connectivity: {nb_final} bones "
        f"(overall residual {total:.3f})",
    ]
    order = np.argsort(-sizes_op)
    for k in order:
        lines.append(f"  bone {k:2d}: {sizes_op[k]:6d} opaque pts  residual {scores[k]:.3f}")
    lines += ["", "log:", *["  " + x for x in log]]
    report = "\n".join(lines)
    print(report)
    with open(osp.join(out, "report.txt"), "w") as f:
        f.write(report + "\n")
    np.savez(osp.join(out, "labels.npz"), opaque_idx=opaque[good].cpu().numpy(),
             opaque_labels=lab.cpu().numpy(), all_labels=all_lab,
             visible=Wg.bool().cpu().numpy())
    with open(osp.join(out, "bones.json"), "w") as f:
        json.dump({"epoch": epoch, "num_motion_bones": n_motion, "num_bones": nb_final,
                   "overall_residual": total, "one_body_residual": one_body,
                   "bones": [{"opaque_points": int(sizes_op[k]), "residual": scores[k]}
                             for k in order],
                   "weight_bones": [{"opaque_points": n, "residual": r} for n, r in w_rows]},
                  f, indent=1)

    if a.render:
        sizes_all = np.bincount(all_lab, minlength=nb_final)
        render_labels(model, video_view, all_lab, sizes_all, np.ones(nb_final, bool), out,
                      a.stills, f"epoch {epoch} | {nb_final} bones",
                      f"motion bones={n_motion} connected bones={nb_final} "
                      f"vis={a.use_vis} mode={a.mode}")


if __name__ == "__main__":
    main(tyro.cli(Args))
