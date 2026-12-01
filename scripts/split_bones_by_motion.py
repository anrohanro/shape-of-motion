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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from flow3d.configs import PriorConfig  # noqa: E402
from flow3d.data import get_train_val_datasets  # noqa: E402
from flow3d.relational_prior import RelationalPrior, robust_extent  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402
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


def fg_trajectories(model: SceneModel, inds: torch.Tensor | None = None,
                    chunk: int = 32) -> torch.Tensor:
    """(n, T, 3) world positions of the fg Gaussians `inds` (default all)."""
    T = model.num_frames
    outs = []
    for s in range(0, T, chunk):
        ts = torch.arange(s, min(s + chunk, T), device=model.fg.params["means"].device)
        m, _ = model.compute_poses_fg(ts, inds)
        outs.append(m)
    return torch.cat(outs, dim=1)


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


def kabsch_w(P: torch.Tensor, Y: torch.Tensor, w: torch.Tensor):
    """Per frame: rigid (R_t, t_t) minimising sum_i w_it |R_t P_i + t_t - Y_it|^2.
    P (n,3) rest positions, Y (n,T,3), w (n,T). Returns R (T,3,3), t (T,3)."""
    w = w + 1e-4  # every frame stays well-posed
    ws = w.sum(0)  # (T,)
    cp = torch.einsum("nt,nc->tc", w, P) / ws[:, None]
    cy = torch.einsum("nt,ntc->tc", w, Y) / ws[:, None]
    Pc = P[:, None] - cp[None]
    Yc = Y - cy[None]
    H = torch.einsum("nt,ntc,ntd->tcd", w, Pc, Yc)
    U, _, Vh = torch.linalg.svd(H.double())
    d = torch.sign(torch.linalg.det(Vh.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = (Vh.transpose(1, 2) @ D @ U.transpose(1, 2)).float()
    t = cy - torch.einsum("tcd,td->tc", R, cp)
    return R, t


def rest_positions(Y, w, R, t):
    """Best rest position per point given the motion: weighted mean of R_t^T (y - t_t)."""
    back = torch.einsum("tdc,ntd->ntc", R, Y - t[None])  # R^T (y - t)
    ww = w + 1e-6
    return (ww[..., None] * back).sum(1) / ww.sum(1, keepdim=True)


def point_residual(Y, w, R, t):
    """Per-point RMS (over visible frames) error of the best-fitting rest position."""
    P = rest_positions(Y, w, R, t)
    pred = torch.einsum("tcd,nd->ntc", R, P) + t[None]
    e2 = (pred - Y).pow(2).sum(-1)
    ww = w + 1e-6
    return ((ww * e2).sum(1) / ww.sum(1)).sqrt()


def fit(Y, w, iters):
    """Rigid motion of a set of points: alternate Kabsch <-> rest positions."""
    ref = int(w.sum(0).argmax())
    P = Y[:, ref].clone()
    for _ in range(iters):
        R, t = kabsch_w(P, Y, w)
        P = rest_positions(Y, w, R, t)
    return R, t, point_residual(Y, w, R, t)


def seg_score(r: torch.Tensor) -> float:
    return float(r.pow(2).mean().sqrt())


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


def stay_links(Y, w, a: Args, factor: float | None = None, min_frac: float | None = None):
    """kNN links (at the most-visible frame) and whether each stays close over time."""
    n = Y.shape[0]
    ref = int(w.sum(0).argmax())
    p = Y[:, ref].cpu().numpy()
    _, nb = cKDTree(p).query(p, k=a.link_k + 1)
    i = np.repeat(np.arange(n), a.link_k)
    j = nb[:, 1:].reshape(-1)
    keep = i < j
    i, j = i[keep], j[keep]
    ii, jj = torch.from_numpy(i).to(Y.device), torch.from_numpy(j).to(Y.device)
    d = (Y[ii] - Y[jj]).norm(dim=-1)  # (E, T) link length over time
    both = (w[ii] > 0) & (w[jj] > 0)
    use = torch.where(both.sum(1, keepdim=True) >= a.min_vis_frames, both,
                      torch.ones_like(both))  # rarely co-visible: judge on all frames
    d_ref = d[:, ref].median()
    factor = a.link_factor if factor is None else factor
    min_frac = a.link_frac if min_frac is None else min_frac
    close = (d <= factor * d_ref) & use
    frac = close.sum(1) / use.sum(1).clamp_min(1)
    return i, j, (frac >= min_frac).cpu().numpy(), nb, p, float(d_ref)


def kmeans(F: torch.Tensor, k: int, iters: int = 30, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = F[torch.randperm(F.shape[0], generator=g)[:k].to(F.device)].clone()
    for _ in range(iters):
        lab = torch.cdist(F, C).argmin(1)
        for c in range(k):
            m = lab == c
            if m.any():
                C[c] = F[m].mean(0)
    return torch.cdist(F, C).argmin(1)


def unify_bones(Y, w, a: Args, size: float, log):
    """MotionSplicer-style part discovery: over-segment, then unify by relative motion."""
    n, T = Y.shape[:2]
    # -- over-segmentation: k-means on (sub-sampled) trajectories, so a patch is a set of
    #    points that stay together over the whole video (left/right limbs that ever come
    #    apart cannot share a patch)
    step = max(1, T // 30)
    lab = kmeans(Y[:, ::step].reshape(n, -1), min(a.num_patches, n // a.min_patch),
                 seed=a.seed).cpu().numpy()
    # neighbours for unification: links that are close in at least adj_frac of frames
    i, j, stays, nb, p, _ = stay_links(Y, w, a, a.adj_factor, a.adj_frac)
    for _ in range(5):  # tiny patches -> most common neighbouring patch
        sz = np.bincount(lab, minlength=lab.max() + 1)
        tiny = np.nonzero(sz[lab] < a.min_patch)[0]
        if len(tiny) == 0:
            break
        for r in tiny:
            row = lab[nb[r, 1:]]
            row = row[sz[row] >= a.min_patch]
            if len(row):
                lab[r] = np.bincount(row).argmax()
    groups = {int(g): torch.from_numpy(np.nonzero(lab == g)[0]).to(Y.device)
              for g in np.unique(lab)}

    def rms(r):
        return float(r.pow(2).mean().sqrt()) / size

    own = {g: rms(fit(Y[idx], w[idx], a.fit_iters)[2]) for g, idx in groups.items()}
    noise = float(np.median(list(own.values())))
    thresh = a.merge_thresh if a.merge_thresh > 0 else a.merge_factor * noise
    log.append(f"unify: {len(groups)} patches (noise floor = median patch residual "
               f"{noise:.3f}); merge while relative-motion cost < {thresh:.3f}")

    # adjacency = number of links that stay close over time between two groups
    adj: dict[int, dict[int, int]] = {g: {} for g in groups}
    ok = stays & (lab[i] != lab[j])
    for x, y in zip(lab[i[ok]], lab[j[ok]]):
        x, y = int(x), int(y)
        adj[x][y] = adj[x].get(y, 0) + 1
        adj[y][x] = adj[y].get(x, 0) + 1

    def cost(ga, gb):
        """Relative motion of two groups: fit ONE rigid motion to both, then the RMS
        error of the worse-explained group (so a small part next to a big one is not
        swallowed just because it barely changes the big one's error)."""
        ia, ib = groups[ga], groups[gb]
        idx = torch.cat([ia, ib])
        R, t, _ = fit(Y[idx], w[idx], a.fit_iters)
        r = point_residual(Y[idx], w[idx], R, t)
        ja, jb = rms(r[: len(ia)]), rms(r[len(ia):])
        # extra error caused by sharing one motion (each group's own noise removed)
        ea = max(ja * ja - own[ga] ** 2, 0.0) ** 0.5
        eb = max(jb * jb - own[gb] ** 2, 0.0) ** 0.5
        return max(ea, eb)

    cache = {}
    for x in adj:
        for y, c in adj[x].items():
            if x < y and c >= a.adj_links:
                cache[(x, y)] = cost(x, y)
    nxt = max(groups) + 1
    merges = []
    while cache:
        (x, y), c = min(cache.items(), key=lambda kv: kv[1])
        if c >= thresh:
            break
        merges.append((len(groups[x]), len(groups[y]), c))
        groups[nxt] = torch.cat([groups.pop(x), groups.pop(y)])
        own[nxt] = rms(fit(Y[groups[nxt]], w[groups[nxt]], a.fit_iters)[2])
        nbrs = {}
        for g in (x, y):
            for z, cnt in adj.pop(g).items():
                if z in (x, y):
                    continue
                nbrs[z] = nbrs.get(z, 0) + cnt
                adj[z].pop(g, None)
        adj[nxt] = nbrs
        for z, cnt in nbrs.items():
            adj[z][nxt] = cnt
        cache = {k: v for k, v in cache.items() if x not in k and y not in k}
        for z, cnt in nbrs.items():
            if cnt >= a.adj_links:
                cache[(min(z, nxt), max(z, nxt))] = cost(z, nxt)
        nxt += 1
    stop = min(cache.values()) if cache else float("nan")
    log.append(f"unify: {len(merges)} merges -> {len(groups)} groups; cheapest remaining "
               f"pair costs {stop:.3f}")
    log.append("  last merges (sizes, cost): " + ", ".join(
        f"{p_}+{q_}:{c_:.3f}" for p_, q_, c_ in merges[-8:]))
    rem = sorted(cache.values())[:10]
    log.append("  cheapest remaining costs: " + ", ".join(f"{c_:.3f}" for c_ in rem))

    # small leftovers join the neighbour they move most like
    while True:
        small = [g for g in groups if len(groups[g]) < a.min_bone]
        cands = [(g, z) for g in small for z, cnt in adj[g].items() if cnt > 0]
        if not cands:
            break
        g, z = min(cands, key=lambda gz: cost(*gz))
        groups[z] = torch.cat([groups[z], groups.pop(g)])
        for y_, cnt in adj.pop(g).items():
            if y_ == z:
                continue
            adj[z][y_] = adj[z].get(y_, 0) + cnt
            adj[y_][z] = adj[y_].get(z, 0) + cnt
            adj[y_].pop(g, None)
        adj[z].pop(g, None)
    out = torch.empty(n, dtype=torch.long, device=Y.device)
    for k, g in enumerate(sorted(groups, key=lambda g: -len(groups[g]))):
        out[groups[g]] = k
    return out


def connectivity_split(Y, w, labels, a: Args, log):
    """Split every bone into pieces that stay connected over time; merge specks."""
    n = Y.shape[0]
    i, j, stays, nb, p, d_ref = stay_links(Y, w, a)
    lab = labels.cpu().numpy()
    same = lab[i] == lab[j]
    log.append(f"connectivity: {len(i)} candidate links, {stays.mean():.0%} stay close "
               f"(within {a.link_factor} x {d_ref:.4f} in >= {a.link_frac:.0%} of frames)")
    e = stays & same
    A = coo_matrix((np.ones(e.sum()), (i[e], j[e])), shape=(n, n))
    _, comp = connected_components(A, directed=False)
    sizes = np.bincount(comp)
    # Connectivity only ever SPLITS a motion bone: each bone keeps its own points.
    new = np.full(n, -1)
    nxt = 0
    for b in np.unique(lab):
        mem = np.nonzero(lab == b)[0]
        big_c = [c for c in np.unique(comp[mem]) if sizes[c] >= a.min_points]
        if len(big_c) <= 1:  # nothing (or one piece) is clearly separate: keep whole
            new[mem] = nxt
            nxt += 1
            continue
        cid = {c: nxt + k for k, c in enumerate(big_c)}
        for c, k in cid.items():
            new[mem[comp[mem] == c]] = k
        nxt += len(big_c)
        # specks of this bone -> the piece of the SAME bone their neighbours belong to
        for _ in range(50):
            todo = mem[new[mem] < 0]
            if len(todo) == 0:
                break
            changed = False
            for r in todo:
                row = new[nb[r, 1:]]
                row = row[(row >= 0) & (lab[nb[r, 1:]] == b)]
                if len(row):
                    new[r] = np.bincount(row).argmax()
                    changed = True
            if not changed:
                break
        left = mem[new[mem] < 0]
        if len(left):  # no labelled same-bone neighbour: nearest piece of this bone
            done = mem[new[mem] >= 0]
            _, q = cKDTree(p[done]).query(p[left], k=1)
            new[left] = new[done][q]
        sz = sorted([int((new == k).sum()) for k in cid.values()], reverse=True)
        log.append(f"  motion bone {b} -> {len(big_c)} connected pieces {sz}")
    return torch.from_numpy(new).to(Y.device)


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
