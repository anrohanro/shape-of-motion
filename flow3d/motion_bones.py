"""Motion-based bone discovery (shared by training and scripts/split_bones_by_motion.py).

A bone is a set of opaque fg Gaussians that ONE rigid motion explains over the video
and that stay together over time. Bottom-up, after MotionSplicer (Min et al.):
  1. over-segment the opaque Gaussians into small patches (k-means on trajectories),
  2. repeatedly unify the adjacent pair whose relative motion is smallest
     (extra rigid-fit error from sharing one motion, each group's own noise removed),
     until every adjacent pair moves differently (cost >= merge_factor x noise floor),
  3. split each bone into pieces that stay spatially connected over time,
  4. transparent / rarely visible Gaussians take the bone of the nearest labelled one.
Fits only use the frames in which a Gaussian is visible (not occluded).

Functions take a parameter object `a` with the attributes listed in MotionBoneParams.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def robust_extent(x: torch.Tensor, q: float = 0.9) -> float:
    """Length scale of a point set: q-quantile distance to the median point."""
    c = x.median(dim=0).values
    return max(torch.quantile((x - c).norm(dim=-1), q).item(), 1e-6)


@dataclass
class MotionBoneParams:
    opaque_thresh: float = 0.5
    vis_tol: float = 0.1  # depth tolerance, fraction of person size
    min_vis_frames: int = 10
    num_patches: int = 120
    min_patch: int = 15
    seed: int = 0
    merge_factor: float = 2.0
    merge_thresh: float = 0.0
    min_merge_thresh: float = 0.01  # fraction of person size
    adj_links: int = 5
    adj_factor: float = 3.0
    adj_frac: float = 0.5
    min_bone: int = 30
    fit_iters: int = 3
    connectivity: bool = True
    min_points: int = 60  # connectivity: smallest piece that becomes its own bone
    link_k: int = 10
    link_factor: float = 2.0
    link_frac: float = 0.8


def fg_trajectories(model, inds: torch.Tensor | None = None,
                    chunk: int = 32) -> torch.Tensor:
    """(n, T, 3) world positions of the fg Gaussians `inds` (default all)."""
    T = model.num_frames
    outs = []
    for s in range(0, T, chunk):
        ts = torch.arange(s, min(s + chunk, T), device=model.fg.params["means"].device)
        m, _ = model.compute_poses_fg(ts, inds)
        outs.append(m)
    return torch.cat(outs, dim=1)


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


def stay_links(Y, w, a, factor: float | None = None, min_frac: float | None = None):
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


def unify_bones(Y, w, a, size: float, log):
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
    # absolute floor: on (near) noise-free motion the noise floor is ~0 and nothing
    # would ever merge; real reconstructions sit far above it (yoga2: noise 0.056)
    thresh = max(thresh, getattr(a, "min_merge_thresh", 0.01))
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


def connectivity_split(Y, w, labels, a, log):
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
def visibility_from_model(model, X: torch.Tensor, img_wh, tol: float,
                          chunk: int = 1) -> torch.Tensor:
    """(n, T) bool visibility using the model's own cameras (model.Ks / model.w2cs):
    inside the image and not behind the rendered depth (+ tol)."""
    T = X.shape[1]
    W, H = img_wh
    V = torch.zeros(X.shape[:2], dtype=torch.bool, device=X.device)
    for t in range(T):
        w2c, K = model.w2cs[t], model.Ks[t]
        r = model.render(t, w2c[None], K[None], (W, H), return_depth=True)
        depth = r["depth"][0, ..., 0]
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


@dataclass
class MotionBoneResult:
    labels: torch.Tensor  # (N,) bone per fg Gaussian
    num_bones: int
    member_idx: torch.Tensor  # (n,) fg indices of the opaque, visible Gaussians used
    member_labels: torch.Tensor  # (n,) their bones
    log: list


@torch.no_grad()
def discover_motion_bones(model, a, img_wh=None) -> MotionBoneResult:
    """Full pipeline on a SceneModel. img_wh=None: treat every frame as visible."""
    device = model.fg.params["means"].device
    op = model.fg.get_opacities().reshape(-1)
    opaque = torch.nonzero(op > a.opaque_thresh).squeeze(-1)
    if opaque.numel() < 2 * a.min_bone:  # too few opaque points: everything is one bone
        opaque = torch.arange(op.shape[0], device=device)
    X = fg_trajectories(model, opaque)
    size = robust_extent(X[:, 0])
    if img_wh is not None:
        V = visibility_from_model(model, X, img_wh, a.vis_tol * size)
    else:
        V = torch.ones(X.shape[:2], dtype=torch.bool, device=device)
    good = V.sum(1) >= min(a.min_vis_frames, X.shape[1])
    if good.sum() < 2 * a.min_bone:
        good = torch.ones_like(good)
    Xg, Wg = X[good], V[good].float()
    log = []
    lab = unify_bones(Xg, Wg, a, size, log)
    if a.connectivity:
        lab = connectivity_split(Xg, Wg, lab, a, log)
    nb = int(lab.max()) + 1
    member = opaque[good]
    p0 = model.compute_poses_fg(torch.zeros(1, dtype=torch.long, device=device))[0][:, 0]
    _, nn = cKDTree(Xg[:, 0].cpu().numpy()).query(p0.cpu().numpy(), k=1)
    labels = lab[torch.from_numpy(nn).to(device)]
    labels[member] = lab
    return MotionBoneResult(labels, nb, member, lab, log)

