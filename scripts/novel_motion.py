"""Part-level novel motion from a trained run + its bones (MotionSplicer-style edits).

Each bone b gets a rigid transform T_b(t) per frame (weighted Kabsch on its opaque,
visible members). Bones form a tree rooted at the torso (largest bone), linked by
spatial contact. A bone's motion relative to its parent, L_b(t) = T_parent(t)^-1 T_b(t),
is replayed on its own timeline tau_b(t):

    G_root(t) = T_root(tau_root(t))
    G_b(t)    = G_parent(t) L_b(tau_b(t))
    x_i'(t)   = G_b(t) T_b(tau_b(t))^-1 x_i(tau_b(t))      for every Gaussian i in bone b

With tau_b(t) = t for every bone this is exactly the captured motion. Because children
follow their parent's *edited* pose, an edited limb stays attached at its joint.

Edits (tau per bone):
  freeze_<part>   part keeps its frame-F pose relative to its parent
  delay_<part>    part replays its relative motion D frames late (echo)
  isolate_<part>  whole body frozen at frame F, only <part> moves (relative to the body)

Writes <work_dir>/videos/novel_motion/<edit>.mp4 (captured | edited, labelled).
Usage:
  python scripts/novel_motion.py --work-dir outputs/yoga2_fixed \
      --ckpt outputs/yoga2_fixed/checkpoints/epoch_0500.ckpt \
      --labels outputs/yoga2_ours/videos/unify_epoch_0400/labels.npz \
      --parts head=1 arm=3 --edits freeze_head isolate_arm delay_arm
"""

import json
import os
import os.path as osp
import sys
from dataclasses import dataclass

import imageio as iio
import numpy as np
import roma
import torch
import tyro
import yaml
from loguru import logger as guru
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from flow3d.data import get_train_val_datasets  # noqa: E402
from flow3d.motion_bones import fg_trajectories, fit, robust_extent  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402
from flow3d.vis.utils import make_video_divisble  # noqa: E402
from render_train_videos import guess_data_cls  # noqa: E402
from render_bones import DISTINCT  # noqa: E402


@dataclass
class Args:
    work_dir: str
    labels: str
    ckpt: str | None = None
    data_type: str | None = None
    # semantic names for bones, e.g. head=1 arm=3 legs=4
    parts: tuple[str, ...] = ()
    edits: tuple[str, ...] = ("freeze_head",)
    freeze_frame: int = 0
    delay: int = 40
    # delay wraps around the clip ((t - delay) mod T) instead of holding frame 0 (periodic motion)
    delay_wrap: bool = False
    speed: float = 2.0  # speed_<part>: part (and its children) replay at this speed, looping
    out_name: str = "novel_motion"
    # also save the rendered fg silhouettes (alpha > 0.5) of both halves: <edit>_masks.npz
    save_masks: bool = False
    # how Gaussians follow bones: "hard" = each Gaussian moves with exactly its own bone;
    # "soft" = blend weights from its neighbours' bones (one-hot labels averaged blend_iters times
    # over the k trajectory neighbours), so boundary Gaussians move partway between bones
    # (MotionSplicer-style soft skinning, only near boundaries). Identical when nothing is edited.
    blend: str = "hard"
    blend_iters: int = 2
    blend_topk: int = 4
    # seam metrics per edit -> <edit>_seam.json (seam gap / torn pairs, stretch across and
    # inside bones, floaters, identity check, seam pixel position per frame)
    seam_stats: bool = False
    seam_every: int = 3
    # majority vote of bone labels over k nearest neighbours (trajectory space), iterations
    smooth_iters: int = 3
    # bones with fewer opaque Gaussians than this are merged into their nearest big ancestor
    # (a rigid fit on a handful of points jitters and throws its children around); 0 = off
    min_bone_points: int = 0
    smooth_k: int = 16
    fps: float = 0.0  # 0: dataset fps
    no_captions: bool = False  # clean clips (no burnt-in text), e.g. for demo videos


def draw(frame, texts):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    size = max(14, frame.shape[0] // 24)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for x, text in texts:
        x0, y0, x1, y1 = d.textbbox((x, 4), text, font=font)
        d.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0))
        d.text((x, 4), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def to44(R, t):
    M = torch.eye(4, device=R.device).repeat(*R.shape[:-2], 1, 1)
    M[..., :3, :3] = R
    M[..., :3, 3] = t
    return M


def bone_tree(Xm, lab, root, k=10):
    """Parent of every bone: maximum spanning tree of kNN contact counts, from root."""
    nb = int(lab.max()) + 1
    _, nn = NearestNeighbors(n_neighbors=k + 1).fit(Xm).kneighbors(Xm)
    a = np.repeat(lab, k)
    b = lab[nn[:, 1:].reshape(-1)]
    C = np.zeros((nb, nb), int)
    np.add.at(C, (a[a != b], b[a != b]), 1)
    C = C + C.T
    parent = {root: None}
    while len(parent) < nb:
        best = None
        for p in parent:
            for c in range(nb):
                if c not in parent and C[p, c] > 0 and (best is None or C[p, c] > best[0]):
                    best = (C[p, c], p, c)
        if best is None:  # disconnected bones hang off the root
            for c in range(nb):
                parent.setdefault(c, root)
            break
        parent[best[2]] = best[1]
    return parent, C


@torch.no_grad()
def smooth_labels(model, lab, nb, k, iters):
    """Clean speckled bone boundaries: each Gaussian takes the majority bone of its k
    nearest neighbours, where distance is over its trajectory (10 frames)."""
    T = model.num_frames
    ts = torch.linspace(0, T - 1, 10).round().long().to(lab.device)
    m, _ = model.compute_poses_fg(ts)
    F = m.reshape(m.shape[0], -1).cpu().numpy()
    _, nn = NearestNeighbors(n_neighbors=k).fit(F).kneighbors(F)
    nn = torch.from_numpy(nn).to(lab.device)
    for i in range(iters):
        votes = torch.zeros(lab.shape[0], nb, device=lab.device)
        votes.scatter_add_(1, lab[nn], torch.ones_like(nn, dtype=torch.float))
        new = votes.argmax(1)
        guru.info(f"label smoothing iter {i}: {(new != lab).sum().item()} relabelled")
        lab = new
    return lab, nn


@torch.no_grad()
def main(a: Args):
    dev = torch.device("cuda")
    with open(f"{a.work_dir}/cfg.yaml") as f:
        cfg = yaml.safe_load(f)
    data = cfg["data"]
    data_cls = guess_data_cls(data, a.data_type)
    data = {k: v for k, v in data.items() if k in data_cls.__dataclass_fields__}
    data["load_from_cache"] = True
    _, view, _, _ = get_train_val_datasets(data_cls(**data), load_val=False)

    ck = torch.load(a.ckpt or f"{a.work_dir}/checkpoints/last.ckpt", map_location="cpu",
                    weights_only=False)
    model = SceneModel.init_from_state_dict(ck["model"]).to(dev)
    model.training = False
    T = model.num_frames

    z = np.load(a.labels)
    all_lab = torch.from_numpy(z["all_labels"]).long().to(dev)
    assert all_lab.shape[0] == model.num_fg_gaussians, "labels from a different model"
    oidx = torch.from_numpy(z["opaque_idx"]).long().to(dev)
    olab = z["opaque_labels"]
    W = torch.from_numpy(z["visible"]).float().to(dev)
    nb = int(all_lab.max()) + 1
    all_lab, knn_all = smooth_labels(model, all_lab, nb, a.smooth_k, a.smooth_iters)
    names = dict(p.split("=") for p in a.parts)
    part = {k: int(v) for k, v in names.items()}

    # ---- per-bone rigid transforms T_b(t) (4x4, world)
    Y = fg_trajectories(model, oidx)  # (n, T, 3)
    if a.min_bone_points > 0:
        root0 = int(np.bincount(olab).argmax())
        par0, _ = bone_tree(Y.mean(1).cpu().numpy(), olab, root0)
        n0 = np.bincount(olab, minlength=nb)

        def big_ancestor(b):
            while b != root0 and n0[b] < a.min_bone_points:
                p = par0.get(b)
                b = root0 if p is None else p
            return b

        remap = np.array([big_ancestor(b) for b in range(nb)])
        olab = remap[olab]
        all_lab = torch.from_numpy(remap).to(dev)[all_lab]
        used = np.unique(olab)
        cid = -np.ones(nb, dtype=np.int64)
        cid[used] = np.arange(len(used))
        guru.info(f"merged {nb - len(used)} bones with < {a.min_bone_points} opaque points: "
                  + ", ".join(f"{b}->{remap[b]}" for b in range(nb) if remap[b] != b))
        olab = cid[olab]
        all_lab = torch.from_numpy(cid).to(dev)[all_lab]
        part = {k: int(cid[remap[v]]) for k, v in part.items()}
        nb = len(used)
    Tb = torch.zeros(nb, T, 4, 4, device=dev)
    for b in range(nb):
        s = torch.from_numpy(np.where(olab == b)[0]).to(dev)
        R, t, r = fit(Y[s], W[s], 3)
        Tb[b] = to44(R, t)
    Tinv = torch.linalg.inv(Tb)
    root = int(np.bincount(olab).argmax())
    parent, C = bone_tree(Y.mean(1).cpu().numpy(), olab, root)
    order = [root]  # parents before children
    while len(order) < nb:
        order += [c for c, p in parent.items() if p in order and c not in order]
    Lb = {b: Tinv[parent[b]] @ Tb[b] for b in range(nb) if parent[b] is not None}
    inv_names = {v: k for k, v in part.items()}
    guru.info("bone tree: " + ", ".join(
        f"{inv_names.get(b, b)}<-{inv_names.get(parent[b], parent[b])}"
        for b in order if parent[b] is not None))

    # ---- time remaps
    def chain(b):  # b and all its descendants
        out, todo = [], [b]
        while todo:
            c = todo.pop()
            out.append(c)
            todo += [k for k, p in parent.items() if p == c]
        return out

    def taus(edit, t):
        kind, name = edit.split("_", 1)
        tgt = part[name]
        tau = {b: t for b in range(nb)}
        if kind == "freeze":  # the part and everything attached below it
            for c in chain(tgt):
                tau[c] = a.freeze_frame
        elif kind == "delay":
            for c in chain(tgt):
                tau[c] = (t - a.delay) % T if a.delay_wrap else max(0, t - a.delay)
        elif kind == "speed":
            for c in chain(tgt):
                tau[c] = int(round(t * a.speed)) % T
        elif kind == "isolate":
            moving = set(chain(tgt))
            tau = {b: (t if b in moving else a.freeze_frame) for b in range(nb)}
        else:
            raise ValueError(edit)
        return tau

    def captions(edit):
        kind, name = edit.split("_", 1)
        name = name.replace("_", " ")
        return {"freeze": f"novel: {name} frozen (relative to body)",
                "delay": f"novel: {name} delayed {a.delay} frames",
                "speed": f"novel: {name} at {a.speed:g}x speed",
                "isolate": f"novel: only the {name} moves"}[kind]

    bg_m, bg_q = model.compute_poses_bg() if model.has_bg else (None, None)

    # ---- blend weights (soft) or one bone per Gaussian (hard)
    N = all_lab.shape[0]
    if a.blend == "soft":
        k = knn_all.shape[1]
        rows = torch.arange(N, device=dev).repeat_interleave(k)
        A = torch.sparse_coo_tensor(torch.stack([rows, knn_all.reshape(-1)]),
                                    torch.full((N * k,), 1.0 / k, device=dev), (N, N)).coalesce()
        Wb = torch.nn.functional.one_hot(all_lab, nb).float()
        for _ in range(a.blend_iters):
            Wb = torch.sparse.mm(A, Wb)
        blend_w, blend_idx = Wb.topk(min(a.blend_topk, nb), dim=1)
        blend_w = blend_w / blend_w.sum(1, keepdim=True)
        mixed = (blend_w[:, 0] < 0.999).float().mean().item()
        guru.info(f"soft blending: {mixed:.1%} of Gaussians get mixed bone weights "
                  f"({a.blend_iters} x {k}-neighbour averaging)")
        del Wb, A
    elif a.blend == "hard":
        blend_idx, blend_w = all_lab[:, None], torch.ones(N, 1, device=dev)
    else:
        raise ValueError(a.blend)

    # ---- seam metrics
    lab_o = all_lab[oidx]
    size = float(robust_extent(Y[:, 0]))
    if a.seam_stats:
        ts10 = torch.linspace(0, T - 1, 10).round().long().to(dev)
        Fo = Y[:, ts10].reshape(len(oidx), -1).cpu().numpy()
        _, nnp = NearestNeighbors(n_neighbors=9).fit(Fo).kneighbors(Fo)
        pi = np.repeat(np.arange(len(oidx)), 8)
        pj = nnp[:, 1:].reshape(-1)
        keep = pi < pj
        pi, pj = torch.from_numpy(pi[keep]).to(dev), torch.from_numpy(pj[keep]).to(dev)
        cross = lab_o[pi] != lab_o[pj]

    def seam_stats(edit):
        from scipy.spatial import cKDTree
        frames = list(range(0, T, a.seam_every))
        edited = set()
        for t in frames:
            tau = taus(edit, t)
            edited |= {b for b in range(nb) if tau[b] != t}
        inE = torch.zeros(nb, dtype=torch.bool, device=dev)
        inE[list(edited)] = True
        seam = cross & (inE[lab_o[pi]] ^ inE[lab_o[pj]])
        within = ~cross
        de, do, fl_e, fl_o, px = [], [], [], [], []
        for t in frames:
            P = edited_pose(edit, t, fg_only=True)[0][oidx]
            O = Y[:, t]
            de.append((P[pi] - P[pj]).norm(dim=-1))
            do.append((O[pi] - O[pj]).norm(dim=-1))
            dn_o = cKDTree(O.cpu().numpy()).query(O.cpu().numpy(), k=2)[0][:, 1]
            dn_e = cKDTree(P.cpu().numpy()).query(P.cpu().numpy(), k=2)[0][:, 1]
            thr = 5 * np.median(dn_o)
            fl_o.append(int((dn_o > thr).sum()))
            fl_e.append(int((dn_e > thr).sum()))
            ends = torch.cat([pi[seam], pj[seam]]).unique()
            if len(ends):
                w2c, K = model.w2cs[t], model.Ks[t]
                xc = P[ends] @ w2c[:3, :3].T + w2c[:3, 3]
                uv = xc @ K.T
                uv = uv[:, :2] / uv[:, 2:].clamp_min(1e-6)
                px.append([t, float(uv[:, 0].median()), float(uv[:, 1].median())])
        de, do = torch.stack(de), torch.stack(do)  # (F, pairs)

        def stretch(d, sel):
            d = d[:, sel]
            cv = d.std(0) / d.mean(0).clamp_min(1e-8)
            return float(cv.median()), float((cv > 0.2).float().mean())

        gap = (de - do)[:, seam] / size
        per_frame_torn = (gap > 0.02).float().mean(1).cpu().numpy().tolist() if seam.any() else []
        P = edited_pose(None, T // 2, fg_only=True)[0][oidx]
        res = {
            "blend": a.blend, "edited_bones": sorted(edited), "seam_pairs": int(seam.sum()),
            "seam_gap_median": float(gap.median()) if seam.any() else 0.0,
            "seam_gap_p90": float(gap.quantile(0.9)) if seam.any() else 0.0,
            "seam_torn_pct": float((gap > 0.02).float().mean()) if seam.any() else 0.0,
            "seam_stretch_edited": stretch(de, seam), "seam_stretch_captured": stretch(do, seam),
            "within_stretch_edited": stretch(de, within), "within_stretch_captured": stretch(do, within),
            "floaters_edited": float(np.mean(fl_e)), "floaters_captured": float(np.mean(fl_o)),
            "identity_max_err": float((P - Y[:, T // 2]).norm(dim=-1).max() / size),
            "seam_px": px, "per_frame_torn": per_frame_torn, "frames": frames, "size": size,
        }
        guru.info(f"{edit} [{a.blend}]: seam gap median {res['seam_gap_median']:.4f} "
                  f"torn {res['seam_torn_pct']:.1%} seam stretch {res['seam_stretch_edited'][0]:.3f} "
                  f"(captured {res['seam_stretch_captured'][0]:.3f}) within {res['within_stretch_edited'][0]:.3f} "
                  f"floaters {res['floaters_edited']:.1f} (captured {res['floaters_captured']:.1f}) "
                  f"identity {res['identity_max_err']:.1e}")
        return res

    def edited_pose(edit, t, fg_only=False):
        tau = {b: t for b in range(nb)} if edit is None else taus(edit, t)
        G = {}
        for b in order:
            if parent[b] is None:
                G[b] = Tb[b, tau[b]]
            else:
                G[b] = G[parent[b]] @ Lb[b][tau[b]]
        M = torch.stack([G[b] @ Tinv[b, tau[b]] for b in range(nb)])  # (nb,4,4)
        uniq = sorted(set(tau.values()))
        m_all, q_all = model.compute_poses_fg(torch.tensor(uniq, device=dev))
        tcol = torch.tensor([uniq.index(tau[b]) for b in range(nb)], device=dev)
        ar = torch.arange(all_lab.shape[0], device=dev)
        m = torch.zeros(all_lab.shape[0], 3, device=dev)
        q = torch.zeros(all_lab.shape[0], 4, device=dev)
        for k in range(blend_idx.shape[1]):  # hard: one slot with weight 1
            b = blend_idx[:, k]
            mk, qk = m_all[ar, tcol[b]], q_all[ar, tcol[b]]  # each bone's own clock
            Mk = M[b]
            pk = torch.einsum("nij,nj->ni", Mk[:, :3, :3], mk) + Mk[:, :3, 3]
            rq = roma.rotmat_to_unitquat(Mk[:, :3, :3])  # xyzw
            qk = roma.quat_xyzw_to_wxyz(roma.quat_product(rq, roma.quat_wxyz_to_xyzw(qk)))
            if k == 0:
                qref = qk
            else:  # same hemisphere before averaging quaternions
                qk = qk * torch.sign((qk * qref).sum(-1, keepdim=True) + 1e-12)
            w = blend_w[:, k:k + 1]
            m += w * pk
            q += w * qk
        q = torch.nn.functional.normalize(q, dim=-1)
        if fg_only:
            return m, q
        if bg_m is not None:
            m, q = torch.cat([m, bg_m]), torch.cat([q, bg_q])
        return m, q

    out = osp.join(a.work_dir, "videos", a.out_name)
    os.makedirs(out, exist_ok=True)
    batches = [{k: v[0].to(dev) for k, v in bt.items() if torch.is_tensor(v)}
               for bt in DataLoader(view, batch_size=1)]
    fps = a.fps or getattr(view.dataset, "fps", 15.0)
    for edit in a.edits:
        frames, masks_c, masks_e = [], [], []
        for bt in batches:
            t, w2c, K, img = int(bt["ts"]), bt["w2cs"], bt["Ks"], bt["imgs"]
            wh = img.shape[-2::-1]
            ro = model.render(t, w2c[None], K[None], wh, return_mask=a.save_masks)
            m, q = edited_pose(edit, t)
            rn = model.render(t, w2c[None], K[None], wh, means=m, quats=q, return_mask=a.save_masks)
            orig, new = ro["img"][0], rn["img"][0]
            if a.save_masks:
                masks_c.append((ro["mask"][0, ..., 0] > 0.5).cpu().numpy())
                masks_e.append((rn["mask"][0, ..., 0] > 0.5).cpu().numpy())
            f = (torch.cat([orig, new], 1).clamp(0, 1) * 255).byte().cpu().numpy()
            frames.append(f if a.no_captions else
                          draw(f, [(6, "captured motion"), (f.shape[1] // 2 + 6, captions(edit))]))
        iio.mimwrite(osp.join(out, f"{edit}.mp4"), make_video_divisble(np.stack(frames)), fps=fps)
        if a.save_masks:
            np.savez_compressed(osp.join(out, f"{edit}_masks.npz"),
                                captured=np.stack(masks_c), edited=np.stack(masks_e))
        guru.info(f"wrote {out}/{edit}.mp4")
        if a.seam_stats:
            json.dump(seam_stats(edit), open(osp.join(out, f"{edit}_seam.json"), "w"), indent=1)

    # identity check: no edit must reproduce the captured motion exactly
    t = T // 2
    G = {}
    for b in order:
        G[b] = Tb[b, t] if parent[b] is None else G[parent[b]] @ Lb[b][t]
    M = torch.stack([G[b] @ Tinv[b, t] for b in range(nb)])
    err = (M - torch.eye(4, device=dev)).abs().max().item()
    guru.info(f"identity check (no edit): max |G_b T_b^-1 - I| = {err:.2e}")


if __name__ == "__main__":
    main(tyro.cli(Args))
