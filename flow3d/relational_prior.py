"""Relational motion priors for Shape of Motion.

Level 1: Charbonnier (smoothed L1) total variation on the motion weights of
         neighbouring Gaussians (kNN graph on canonical means).
Level 2: bones = connected components of near-equal weights; a closed-form
         joint residual between adjacent bones, plus a hinge term.

Nothing here owns an ``nn.Parameter``: every prior is a pure function of the
existing scene parameters, so optimizers and checkpoints are unaffected. The
stateful ``RelationalPrior`` only caches graph structure (kNN edges, bone
labels), which is recomputed whenever Gaussians are densified / culled.

See docs: "Relational Motion Priors for Shape of Motion", sections 4-6.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger as guru
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import Tensor

from flow3d.motion_bones import MotionBoneParams, discover_motion_bones

# Joint classes (doc section 6 table).
JOINT_RIGID, JOINT_SLIDE, JOINT_HINGE, JOINT_BALL, JOINT_NONE = range(5)
JOINT_NAMES = ["rigid", "slide", "hinge", "ball", "none"]
STATIC = -1  # partner index used for "bone touches the static background"


# --------------------------------------------------------------------------- #
# Graph construction
# --------------------------------------------------------------------------- #
def build_knn_edges(
    means: Tensor, k: int, max_dist_factor: float = 3.0
) -> tuple[Tensor, float]:
    """Undirected kNN graph on points.

    Returns
        edges: (E, 2) int64 on means.device, unique, i < j.
        med:   median kNN distance (float, scene units).
    Exact duplicate points (created by densify "dup") are handled: self-pairs
    are removed by index, not by dropping the first neighbour column.
    """
    device = means.device
    x = means.detach().float().cpu().numpy()
    n = x.shape[0]
    k_eff = min(k, n - 1)
    if k_eff < 1:
        return torch.zeros(0, 2, dtype=torch.long, device=device), 0.0
    tree = cKDTree(x)
    d, idx = tree.query(x, k=k_eff + 1)
    rows = np.repeat(np.arange(n), k_eff + 1)
    d, idx = d.reshape(-1), idx.reshape(-1)
    keep = idx != rows
    rows, idx, d = rows[keep], idx[keep], d[keep]
    med = float(np.median(d)) if d.size else 0.0
    if med > 0 and max_dist_factor > 0:
        keep = d <= max_dist_factor * med
        rows, idx = rows[keep], idx[keep]
    a = np.minimum(rows, idx).astype(np.int64)
    b = np.maximum(rows, idx).astype(np.int64)
    key = np.unique(a * n + b)
    edges = np.stack([key // n, key % n], axis=1)
    return torch.from_numpy(edges).to(device), med


def robust_extent(means: Tensor, q: float = 0.9) -> float:
    """Length scale of a point set: q-quantile distance to the median point."""
    m = means.detach().float()
    if m.shape[0] == 0:
        return 1.0
    c = m.median(dim=0).values
    r = torch.quantile((m - c).norm(dim=-1), q).item()
    return max(r, 1e-6)


# --------------------------------------------------------------------------- #
# Level 1
# --------------------------------------------------------------------------- #
def charbonnier_tv(w: Tensor, edges: Tensor, eps: float = 1e-3) -> Tensor:
    """mean_e sum_b (sqrt((w_ib - w_jb)^2 + eps^2) - eps); exactly 0 iff equal."""
    if edges.numel() == 0:
        return w.sum() * 0.0
    diff = w[edges[:, 0]] - w[edges[:, 1]]
    return (torch.sqrt(diff * diff + eps * eps) - eps).sum(-1).mean()


# --------------------------------------------------------------------------- #
# Bones
# --------------------------------------------------------------------------- #
@dataclass
class Bones:
    labels: Tensor  # (N,) int64, bone id per Gaussian
    num_bones: int
    sizes: Tensor  # (M,) int64
    valid: Tensor  # (M,) bool, size >= n_min (eligible for joints)
    boundary: Tensor  # (N,) bool, has at least one cut kNN edge
    pairs: Tensor  # (P, 2) int64, (a, b); b == STATIC for background
    pair_counts: Tensor  # (P,) int64, crossing kNN edges / contact Gaussians
    centers: Tensor  # (P, 3) canonical boundary centroid c_ab


def _absorb_small(
    labels: np.ndarray, ei: np.ndarray, ej: np.ndarray, n_min: int, max_iter: int = 20
) -> np.ndarray:
    """Merge components smaller than n_min into the neighbour sharing most edges.

    All small components are resolved simultaneously: each small component
    points at its best neighbour, and components of that "merge graph" are
    fused. Every small node has exactly one outgoing edge and large nodes none,
    so a fused group contains at most one large component (no large-large
    merges), and mutual small-small choices (cycles) are fused, not swapped.
    """
    for _ in range(max_iter):
        _, labels = np.unique(labels, return_inverse=True)
        c = labels.max() + 1
        sizes = np.bincount(labels, minlength=c)
        small = sizes < n_min
        if not small.any():
            break
        la, lb = labels[ei], labels[ej]
        cross = la != lb
        la, lb = la[cross], lb[cross]
        # Both directions: a small component may sit on either end of an edge.
        src = np.concatenate([la, lb])
        dst = np.concatenate([lb, la])
        sel = small[src]
        src, dst = src[sel], dst[sel]
        if src.size == 0:
            break  # remaining small components are isolated
        key, cnt = np.unique(src * c + dst, return_counts=True)
        s, d = key // c, key % c
        order = np.lexsort((-cnt, s))  # by src, then count descending
        s, d = s[order], d[order]
        first = np.ones_like(s, dtype=bool)
        first[1:] = s[1:] != s[:-1]
        s, d = s[first], d[first]
        g = coo_matrix((np.ones_like(s), (s, d)), shape=(c, c))
        _, comp = connected_components(g, directed=False)
        labels = comp[labels]
    _, labels = np.unique(labels, return_inverse=True)
    return labels


@torch.no_grad()
def extract_bones(
    w: Tensor,
    edges: Tensor,
    means: Tensor,
    tau: float,
    n_min: int,
    m_adj: int,
) -> Bones:
    """Bones = connected components of kNN edges with ||w_i - w_j||_1 <= tau."""
    n = w.shape[0]
    e = edges.cpu().numpy()
    ei, ej = e[:, 0], e[:, 1]
    l1 = (w[edges[:, 0]] - w[edges[:, 1]]).abs().sum(-1).cpu().numpy()
    keep = l1 <= tau
    g = coo_matrix((np.ones(keep.sum()), (ei[keep], ej[keep])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    labels = _absorb_small(labels, ei, ej, n_min)
    m = int(labels.max()) + 1 if n > 0 else 0
    sizes = np.bincount(labels, minlength=m)
    return bones_from_labels(labels, sizes >= n_min, edges, means, m_adj)


@torch.no_grad()
def bones_from_labels(
    labels: np.ndarray, valid: np.ndarray, edges: Tensor, means: Tensor, m_adj: int
) -> Bones:
    """Bones structure (sizes, boundary, adjacent valid pairs, boundary centroids)
    from given per-Gaussian labels and a per-bone validity mask."""
    device = means.device
    n = labels.shape[0]
    m = int(labels.max()) + 1 if n > 0 else 0
    sizes = np.bincount(labels, minlength=m)
    e = edges.cpu().numpy()
    ei, ej = e[:, 0], e[:, 1]
    la, lb = labels[ei], labels[ej]
    cut = la != lb
    boundary = np.zeros(n, dtype=bool)
    boundary[ei[cut]] = True
    boundary[ej[cut]] = True

    # Adjacency between valid bones with >= m_adj crossing edges.
    sel = cut & valid[la] & valid[lb]
    a = np.minimum(la[sel], lb[sel])
    b = np.maximum(la[sel], lb[sel])
    key, inv, cnt = np.unique(a * m + b, return_inverse=True, return_counts=True)
    ok = cnt >= m_adj
    pa, pb = key[ok] // max(m, 1), key[ok] % max(m, 1)
    # Boundary centroid c_ab: mean canonical position of crossing-edge endpoints.
    mu = means.detach().float().cpu().numpy()
    mid = 0.5 * (mu[ei[sel]] + mu[ej[sel]])
    sums = np.zeros((key.size, 3))
    np.add.at(sums, inv, mid)
    centers = (sums / cnt[:, None])[ok]

    return Bones(
        labels=torch.from_numpy(labels.astype(np.int64)).to(device),
        num_bones=m,
        sizes=torch.from_numpy(sizes.astype(np.int64)).to(device),
        valid=torch.from_numpy(valid).to(device),
        boundary=torch.from_numpy(boundary).to(device),
        pairs=torch.from_numpy(np.stack([pa, pb], 1).astype(np.int64)).to(device),
        pair_counts=torch.from_numpy(cnt[ok].astype(np.int64)).to(device),
        centers=torch.from_numpy(centers.astype(np.float32)).to(device),
    )


@torch.no_grad()
def static_contacts(
    bones: Bones,
    traj: Tensor,
    means: Tensor,
    bg_tree: cKDTree,
    contact_dist: float,
    m_adj: int,
    min_frac: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Bones persistently touching the static background.

    traj: (N, S, 3) world positions of the fg Gaussians at S sampled frames.
    A bone touches the background at a frame if >= m_adj of its Gaussians are
    within contact_dist of a background Gaussian; it is a static-contact bone
    if that holds on >= min_frac of the sampled frames.
    Returns (bone ids (Q,), contact counts (Q,), canonical centroids (Q, 3)).
    """
    device = traj.device
    n, s, _ = traj.shape
    pts = traj.reshape(-1, 3).float().cpu().numpy()
    d, _ = bg_tree.query(pts, k=1, distance_upper_bound=contact_dist)
    touch = torch.from_numpy(np.isfinite(d).reshape(n, s)).to(device)  # (N, S)
    m = bones.num_bones
    per_frame = torch.zeros(m, s, dtype=torch.long, device=device)
    per_frame.index_add_(0, bones.labels, touch.long())
    frac = (per_frame >= m_adj).float().mean(dim=1)
    is_contact = (frac >= min_frac) & bones.valid
    ids = torch.nonzero(is_contact).squeeze(-1)
    touch_any = touch.float().mean(dim=1) >= min_frac  # (N,)
    counts, cents = [], []
    for a in ids.tolist():
        sel = (bones.labels == a) & touch_any
        if sel.sum() == 0:
            sel = bones.labels == a
        counts.append(int(sel.sum()))
        cents.append(means[sel].float().mean(0))
    if len(cents) == 0:
        return ids, torch.zeros(0, dtype=torch.long, device=device), torch.zeros(
            0, 3, device=device
        )
    return ids, torch.tensor(counts, device=device), torch.stack(cents)


def bone_mean_weights(w: Tensor, labels: Tensor, num_bones: int) -> Tensor:
    """wbar_a = mean of member weights (differentiable)."""
    sums = torch.zeros(num_bones, w.shape[1], device=w.device, dtype=w.dtype)
    sums = sums.index_add(0, labels, w)
    cnt = torch.bincount(labels, minlength=num_bones).clamp_min(1).to(w.dtype)
    return sums / cnt[:, None]


def bone_consistency(
    w: Tensor, labels: Tensor, num_bones: int, eps: float = 1e-3
) -> tuple[Tensor, Tensor]:
    """Same weights within each bone: mean_i sum_b sqrt(d^2+eps^2) - eps with
    d = w_i - stopgrad(wbar_bone(i)).

    Gaussians sharing one weight vector get the identical blended SE(3), so a
    bone with zero spread moves exactly rigidly. The bone mean is a fixed
    target (stop-grad): every member is pulled towards the current consensus,
    with no fan-in gradient through the mean. Returns (loss, mean L1 spread).
    """
    wbar = bone_mean_weights(w.detach(), labels, num_bones)
    d = w - wbar[labels]
    loss = (torch.sqrt(d * d + eps * eps) - eps).sum(-1).mean()
    spread = d.detach().abs().sum(-1).mean()
    return loss, spread


# --------------------------------------------------------------------------- #
# Motion bones: stability across rebuilds, within-bone rigidity
# --------------------------------------------------------------------------- #
def match_bones(
    prev_idx: np.ndarray, prev_lab: np.ndarray, new_idx: np.ndarray, new_lab: np.ndarray,
    num_new: int, iou_min: float,
) -> tuple[float, np.ndarray]:
    """Compare two bone labelings of (partly) the same Gaussians.

    Returns (adjusted Rand index on the common Gaussians, (num_new,) bool: new bone
    has a previous bone with IoU >= iou_min on the common Gaussians)."""
    from sklearn.metrics import adjusted_rand_score

    common, ip, inew = np.intersect1d(prev_idx, new_idx, return_indices=True)
    matched = np.zeros(num_new, dtype=bool)
    if common.size < 2:
        return 0.0, matched
    x, y = prev_lab[ip], new_lab[inew]
    ari = float(adjusted_rand_score(x, y))
    for b in np.unique(y):
        mb = y == b
        best = max(((mb & (x == c)).sum() / (mb | (x == c)).sum()) for c in np.unique(x[mb]))
        matched[b] = best >= iou_min
    return ari, matched


@torch.no_grad()
def same_bone_pairs(means: Tensor, idx: Tensor, labels: Tensor, k: int) -> Tensor:
    """(P, 2) fg-index pairs: k nearest neighbours (canonical means) among `idx`
    that share a bone label."""
    if idx.numel() < 2:
        return torch.zeros(0, 2, dtype=torch.long, device=means.device)
    p = means[idx].detach().float().cpu().numpy()
    kk = min(k + 1, idx.numel())
    _, nb = cKDTree(p).query(p, k=kk)
    i = np.repeat(np.arange(len(p)), kk - 1)
    j = nb[:, 1:].reshape(-1)
    lab = labels[idx].cpu().numpy()
    keep = (i < j) & (lab[i] == lab[j])
    pairs = np.stack([i[keep], j[keep]], 1)
    return idx[torch.from_numpy(pairs).to(idx.device)]


def rigidity_loss(
    model, pairs: Tensor, num_frames: int, n_frames: int, eps: float
) -> tuple[Tensor, Tensor]:
    """Within-bone distance preservation over randomly sampled frames.

    rel_ij(t) = (d_ij(t) - mean_t d_ij) / stopgrad(mean_t d_ij); loss = mean
    Charbonnier(rel). Differentiable w.r.t. means, motion bases and motion weights.
    Returns (loss, mean |rel|)."""
    device = pairs.device
    ts = torch.randint(0, num_frames, (max(n_frames, 2),), device=device)
    uniq, inv = torch.unique(pairs.reshape(-1), return_inverse=True)
    x, _ = model.compute_poses_fg(ts, uniq)  # (U, S, 3)
    x = x[inv.reshape(-1, 2)]  # (P, 2, S, 3)
    d = (x[:, 0] - x[:, 1]).norm(dim=-1)  # (P, S)
    m = d.mean(1, keepdim=True)
    rel = (d - m) / m.detach().clamp_min(1e-9)
    loss = (torch.sqrt(rel * rel + eps * eps) - eps).mean()
    return loss, rel.detach().abs().mean()


# --------------------------------------------------------------------------- #
# Level 2: joints
# --------------------------------------------------------------------------- #
@dataclass
class JointSolution:
    res: Tensor  # (P,) mean_t ||M_t p* + u_t||^2 (differentiable, float32)
    p: Tensor  # (P, 3) joint position (canonical), detached
    evals: Tensor  # (P, 3) ascending eigenvalues of H0 / T, detached
    n1: Tensor  # (P, 3) eigenvector of smallest eigenvalue, detached
    hinge: Tensor  # (P,) Rayleigh quotient n1^T (H0/T) n1 (differentiable)


def solve_joint(
    Ra: Tensor, ta: Tensor, Rb: Tensor, tb: Tensor, c: Tensor, beta: float
) -> JointSolution:
    """Closed-form joint between bone pairs (doc Prop. 6.1 / 6.2).

    Ra, Rb: (P, T, 3, 3); ta, tb: (P, T, 3); c: (P, 3) prior joint location.
    Minimises f(p) = sum_t ||M_t p + u_t||^2 with M_t = Ra - Rb, u_t = ta - tb.
    In the eigenbasis H0 = V diag(l) V^T (H0 = sum_t M_t^T M_t, g = sum M^T u):
      * determined directions (l_k > beta): exact least squares z_k = -(V^T g)_k / l_k
      * near-null directions (l_k <= beta, e.g. the hinge axis, or all three
        for a rigid pair): ridge toward c, z_k = (-(V^T g)_k + beta (V^T c)_k) / (l_k + beta)
    The ridge acts only where f does not determine p, so grad_p f = 0 on the
    determined subspace and the envelope gradient (p* held constant in the
    backward pass) carries no spurious spring force toward c. Done in
    float64; p* and the eigenvector are detached.
    """
    T = Ra.shape[1]
    M = Ra - Rb  # (P, T, 3, 3)
    u = ta - tb  # (P, T, 3)
    with torch.no_grad():
        Md, ud = M.double(), u.double()
        H0 = torch.einsum("ptji,ptjk->pik", Md, Md)
        g = torch.einsum("ptji,ptj->pi", Md, ud)
        lam, V = torch.linalg.eigh(H0)  # ascending
        b = -torch.einsum("pji,pj->pi", V, g)  # V^T (-g)
        cc = torch.einsum("pji,pj->pi", V, c.double())  # V^T c
        det = lam > beta
        z = torch.where(
            det, b / lam.clamp_min(1e-300), (b + beta * cc) / (lam + beta)
        )
        p = torch.einsum("pij,pj->pi", V, z)
        evals, n1 = lam / T, V[..., 0]
        p, evals, n1 = p.to(M.dtype), evals.to(M.dtype), n1.to(M.dtype)
    r = torch.einsum("ptij,pj->pti", M, p) + u
    res = (r * r).sum(-1).mean(-1)
    Mn = torch.einsum("ptij,pj->pti", M, n1)
    hinge = (Mn * Mn).sum(-1).mean(-1)
    return JointSolution(res=res, p=p, evals=evals, n1=n1, hinge=hinge)


def geman_mcclure(x: Tensor, c: float) -> Tensor:
    return x / (x + c * c)


@torch.no_grad()
def classify_joint(
    evals: Tensor, res_n: Tensor, rot_eps: float, res_eps: float, hinge_ratio: float
) -> Tensor:
    """Doc section 6 table. evals: (P,3) ascending eigenvalues of H0/T
    (unitless); res_n: (P,) residual normalised by scale^2."""
    l1, l2, l3 = evals[:, 0], evals[:, 1], evals[:, 2]
    small_res = res_n < res_eps
    no_rot = l3 < rot_eps
    out = torch.full_like(l1, JOINT_NONE, dtype=torch.long)
    out[~small_res & no_rot] = JOINT_SLIDE
    ball = small_res & ~no_rot
    out[ball] = JOINT_BALL
    hinge = ball & (l1 < hinge_ratio * l2)
    out[hinge] = JOINT_HINGE
    out[small_res & no_rot] = JOINT_RIGID
    return out


@torch.no_grad()
def merge_score(Ra: Tensor, ta: Tensor, traj_b: Tensor, diam_b: float) -> float:
    """Doc Prop. 5.1: b's points seen from a's frame should be constant.

    Ra (T,3,3), ta (T,3), traj_b (n,T,3) world trajectories.
    Score = max_t median_i ||xt_i(t) - median_t xt_i|| / diam_b
    (the temporal median is used as reference instead of one frame t0, for
    robustness). < ~0.01-0.02 means b is rigidly attached to a.
    """
    xt = torch.einsum("tji,ntj->nti", Ra, traj_b - ta[None])  # R^T (x - t)
    ref = xt.median(dim=1, keepdim=True).values
    dev = (xt - ref).norm(dim=-1)  # (n, T)
    return float(dev.median(dim=0).values.max() / max(diam_b, 1e-9))


# --------------------------------------------------------------------------- #
# Stateful wrapper used by the trainer
# --------------------------------------------------------------------------- #
class RelationalPrior:
    def __init__(self, cfg, num_frames: int):
        self.cfg = cfg
        self.num_frames = num_frames
        self.edges: Tensor | None = None
        self.knn_med = 0.0
        self.fg_scale = 1.0
        self.last_knn_epoch = -(10**9)
        self.bones: Bones | None = None
        self.last_bone_epoch = -(10**9)
        self.dirty = True
        self.bones_dirty = True
        self._warned_no_contact = False
        # Set by the trainer: densify/cull stop at this global step.
        self.stop_control_steps = 0
        # Set by the trainer: (W, H) of training images (motion-bone visibility).
        self.img_wh = None
        # Motion-bone state.
        self.mb_prev = None  # (member_idx np, member_labels np) of the previous rebuild
        self.member_mask: Tensor | None = None  # (N,) Gaussians used for bone means
        self.rigid_pairs: Tensor | None = None
        self.enforcing = False  # motion bones: stable enough to enforce
        self.bone_ari = float("nan")

    @property
    def use_tv(self) -> bool:
        return self.cfg.w_tv > 0

    @property
    def use_joints(self) -> bool:
        return self.cfg.w_joint > 0 or self.cfg.w_hinge > 0

    @property
    def use_bone(self) -> bool:
        return self.cfg.w_bone > 0

    @property
    def use_rigid(self) -> bool:
        return self.cfg.w_rigid > 0

    @property
    def motion_bones(self) -> bool:
        return self.cfg.bone_source == "motion"

    @property
    def enabled(self) -> bool:
        return self.use_tv or self.use_joints or self.use_bone or self.use_rigid

    def _mb_params(self) -> MotionBoneParams:
        c = self.cfg
        return MotionBoneParams(
            opaque_thresh=c.mb_opaque_thresh, vis_tol=c.mb_vis_tol,
            min_vis_frames=c.mb_min_vis_frames, num_patches=c.mb_num_patches,
            merge_factor=c.mb_merge_factor, min_bone=c.mb_min_bone, seed=c.mb_seed,
        )

    def mark_dirty(self):
        """Call after any op that reorders / resizes fg Gaussians."""
        self.dirty = True
        self.bones_dirty = True
        self.mb_prev = None  # Gaussian indices changed: old labels can't be compared

    # ---------------------------------------------------------------- graph
    def _maybe_rebuild_knn(self, model, epoch: int):
        n = model.num_fg_gaussians
        reason = None
        if self.edges is None:
            reason = "init"
        elif self.dirty:
            reason = "densify/cull"
        elif self.edges.numel() > 0 and int(self.edges.max()) >= n:
            reason = "stale-index guard"
        elif epoch - self.last_knn_epoch >= self.cfg.knn_every_epochs:
            reason = "periodic"
        if reason is None:
            return
        means = model.fg.params["means"]
        self.edges, self.knn_med = build_knn_edges(
            means, self.cfg.tv_k, self.cfg.tv_max_dist_factor
        )
        self.fg_scale = robust_extent(means)
        self.last_knn_epoch = epoch
        self.dirty = False
        if reason != "periodic":
            # Indices changed (init / densify / cull / guard). A periodic
            # rebuild keeps Gaussian indices, so bones follow their own
            # bone_every_epochs schedule.
            self.bones_dirty = True
        guru.info(
            f"[prior] rebuilt kNN graph ({reason}): N={n} E={self.edges.shape[0]} "
            f"med_dist={self.knn_med:.4g} fg_scale={self.fg_scale:.4g}"
        )

    def _bg_kdtree(self, model) -> cKDTree | None:
        """Fresh tree each call: bg means keep training, so a tree cached by
        count would go stale. Only called from rebuild_bones (rare)."""
        if not model.has_bg:
            return None
        bg = model.bg.params["means"].detach().float().cpu().numpy()
        return cKDTree(bg)

    @torch.no_grad()
    def _motion_bones(self, model, epoch: int) -> Bones:
        """Motion-based bones + stability w.r.t. the previous rebuild."""
        cfg = self.cfg
        means = model.fg.params["means"]
        if cfg.bone_labels_file:
            return self._fixed_bones(model, epoch)
        res = discover_motion_bones(model, self._mb_params(), self.img_wh)
        idx = res.member_idx.cpu().numpy()
        lab = res.member_labels.cpu().numpy()
        n_mem = np.bincount(lab, minlength=res.num_bones)
        if self.mb_prev is not None:
            self.bone_ari, matched = match_bones(
                *self.mb_prev, idx, lab, res.num_bones, cfg.stable_iou
            )
        else:
            self.bone_ari, matched = float("nan"), np.zeros(res.num_bones, dtype=bool)
        self.mb_prev = (idx, lab)
        stable = matched & (n_mem >= cfg.stable_min_points)
        if not self.enforcing and (
            (np.isfinite(self.bone_ari) and self.bone_ari >= cfg.stable_ari)
            or epoch >= cfg.enforce_fallback_epoch
        ):
            self.enforcing = True
            guru.info(
                f"[prior] motion bones: start enforcing at epoch {epoch} "
                f"(ARI vs previous rebuild {self.bone_ari:.2f})"
            )
        labels = res.labels.cpu().numpy()
        bones = bones_from_labels(labels, stable, self.edges, means, cfg.adj_min_edges)
        member = torch.zeros(labels.shape[0], dtype=torch.bool, device=means.device)
        member[res.member_idx] = True
        self.member_mask = member
        in_stable = res.member_idx[bones.valid[res.member_labels]]
        self.rigid_pairs = same_bone_pairs(means, in_stable, bones.labels, cfg.rigid_k)
        guru.info(
            f"[prior] motion bones (epoch {epoch}): {res.num_bones} bones, "
            f"{int(stable.sum())} stable, opaque members {len(idx)} "
            f"sizes={sorted(n_mem.tolist(), reverse=True)[:10]} "
            f"ARI={self.bone_ari:.2f} enforcing={self.enforcing} "
            f"rigid_pairs={self.rigid_pairs.shape[0]}"
        )
        return bones

    @torch.no_grad()
    def _fixed_bones(self, model, epoch: int) -> Bones:
        """Bones loaded from cfg.bone_labels_file (fixed partition, enforced at once).
        Only the rigid neighbour pairs are recomputed (positions move a little)."""
        cfg = self.cfg
        means = model.fg.params["means"]
        z = np.load(cfg.bone_labels_file)
        labels = z["all_labels"]
        if labels.shape[0] != means.shape[0]:
            raise RuntimeError(
                f"[prior] {cfg.bone_labels_file} has {labels.shape[0]} labels but the "
                f"model has {means.shape[0]} fg Gaussians (different checkpoint?)"
            )
        idx = torch.from_numpy(z["opaque_idx"]).long().to(means.device)
        lab = torch.from_numpy(z["opaque_labels"]).long().to(means.device)
        n_mem = np.bincount(z["opaque_labels"], minlength=int(labels.max()) + 1)
        stable = n_mem >= cfg.stable_min_points
        self.enforcing, self.bone_ari = True, 1.0
        bones = bones_from_labels(labels, stable, self.edges, means, cfg.adj_min_edges)
        member = torch.zeros(labels.shape[0], dtype=torch.bool, device=means.device)
        member[idx] = True
        self.member_mask = member
        in_stable = idx[bones.valid[lab]]
        self.rigid_pairs = same_bone_pairs(means, in_stable, bones.labels, cfg.rigid_k)
        guru.info(
            f"[prior] fixed motion bones (epoch {epoch}) from {cfg.bone_labels_file}: "
            f"{len(n_mem)} bones, {int(stable.sum())} enforced, opaque members "
            f"{len(idx)} sizes={sorted(n_mem.tolist(), reverse=True)[:12]} "
            f"rigid_pairs={self.rigid_pairs.shape[0]}"
        )
        return bones

    @torch.no_grad()
    def rebuild_bones(self, model, epoch: int = 0) -> Bones:
        cfg = self.cfg
        w = model.fg.get_coefs()
        means = model.fg.params["means"]
        if self.motion_bones:
            bones = self._motion_bones(model, epoch)
        else:
            bones = extract_bones(
                w, self.edges, means, cfg.bone_tau, cfg.bone_n_min, cfg.adj_min_edges
            )
            if cfg.bone_opaque_only:
                op = model.fg.get_opacities().reshape(-1) > cfg.mb_opaque_thresh
                self.member_mask = op
            else:
                self.member_mask = None
        if cfg.static_contact and model.has_bg and bones.num_bones > 0:
            T = self.num_frames
            ts = torch.linspace(0, T - 1, steps=min(cfg.contact_frames, T))
            ts = ts.round().long().unique().to(means.device)
            traj, _ = model.compute_poses_fg(ts)  # (N, S, 3)
            ids, cnts, cents = static_contacts(
                bones,
                traj,
                means,
                self._bg_kdtree(model),
                cfg.contact_dist_factor * self.knn_med,
                cfg.adj_min_edges,
            )
            if ids.numel() > 0:
                st = torch.stack([ids, torch.full_like(ids, STATIC)], dim=1)
                bones.pairs = torch.cat([bones.pairs, st], 0)
                bones.pair_counts = torch.cat([bones.pair_counts, cnts], 0)
                bones.centers = torch.cat([bones.centers, cents.float()], 0)
            elif not self._warned_no_contact:
                self._warned_no_contact = True
                guru.warning(
                    "[prior] static_contact is on but no bone touches the "
                    "background (contact radius "
                    f"{cfg.contact_dist_factor * self.knn_med:.4g}); no static "
                    "joints this scene. Static pivots inside the fg mask are "
                    "still handled as fg-fg joints."
                )
        return bones

    def _maybe_rebuild_bones(self, model, epoch: int, global_step: int | None):
        due = epoch - self.last_bone_epoch >= self.cfg.bone_every_epochs
        stale = (
            self.bones is not None
            and self.bones.labels.shape[0] != model.num_fg_gaussians
        )
        if not (self.bones is None or self.bones_dirty or due or stale):
            return
        if global_step is not None and global_step < self.stop_control_steps:
            guru.warning(
                "[prior] extracting bones while densify/cull is still active; "
                "they will be re-extracted after every control step"
            )
        self.bones = self.rebuild_bones(model, epoch)
        self.last_bone_epoch = epoch
        self.bones_dirty = False
        b = self.bones
        n_static = int((b.pairs[:, 1] == STATIC).sum()) if b.pairs.numel() else 0
        guru.info(
            f"[prior] bones: M={b.num_bones} valid={int(b.valid.sum())} "
            f"pairs={b.pairs.shape[0]} (static={n_static}) "
            f"largest={b.sizes.sort(descending=True).values[:8].tolist()}"
        )

    # ----------------------------------------------------------------- loss
    def joint_terms(self, model) -> tuple[JointSolution, Tensor, Tensor]:
        """Returns (solution, normalised residual, joint class) for all pairs."""
        cfg = self.cfg
        b = self.bones
        T = self.num_frames
        w = model.fg.get_coefs()
        if self.member_mask is not None:  # opaque members only
            wbar = bone_mean_weights(w[self.member_mask], b.labels[self.member_mask],
                                     b.num_bones)
        else:
            wbar = bone_mean_weights(w, b.labels, b.num_bones)
        ts = torch.arange(T, device=w.device)
        tf = model.motion_bases.compute_transforms(ts, wbar)  # (M, T, 3, 4)
        R, t = tf[..., :3], tf[..., 3]
        ia, ib = b.pairs[:, 0], b.pairs[:, 1]
        static = ib == STATIC
        Ra, ta = R[ia], t[ia]
        ib_safe = ib.clamp_min(0)
        Rb, tb = R[ib_safe], t[ib_safe]
        if static.any():
            # Static background: "point p of bone a stays fixed in world",
            # min_{p,q} mean_t ||R_a(t) p + t_a(t) - q||^2. Eliminating q
            # (q* = Rbar p + tbar) gives the same 3x3 solve with the partner
            # transform replaced by the temporal mean (Rbar, tbar). It does
            # not assume canonical == world, has no privileged frame, and
            # keeps the hinge null space: (R_t - Rbar) n = 0 iff all R_t share
            # the axis. Eigenvalues are ~half those of a moving-pair hinge.
            Rs = Ra.mean(dim=1, keepdim=True).expand_as(Ra)
            tsr = ta.mean(dim=1, keepdim=True).expand_as(ta)
            m = static[:, None, None, None]
            Rb = torch.where(m, Rs, Rb)
            tb = torch.where(static[:, None, None], tsr, tb)
        beta = cfg.beta_rel * T
        sol = solve_joint(Ra, ta, Rb, tb, b.centers, beta)
        res_n = sol.res / (self.fg_scale**2)
        cls = classify_joint(
            sol.evals, res_n.detach(), cfg.rot_eps, cfg.res_eps, cfg.hinge_ratio
        )
        return sol, res_n, cls

    def loss(
        self, model, epoch: int, global_step: int | None = None
    ) -> tuple[Tensor, dict]:
        cfg = self.cfg
        device = model.fg.params["means"].device
        total = torch.zeros((), device=device)
        stats: dict = {}
        want_tv = self.use_tv and epoch >= cfg.tv_start_epoch
        want_joint = self.use_joints and epoch >= cfg.joint_start_epoch
        want_bone = self.use_bone and epoch >= cfg.bone_start_epoch
        want_rigid = self.use_rigid and epoch >= cfg.bone_start_epoch
        if not (want_tv or want_joint or want_bone or want_rigid):
            return total, stats

        self._maybe_rebuild_knn(model, epoch)
        stats["train/prior_num_edges"] = float(self.edges.shape[0])

        if want_joint or want_bone or want_rigid:
            self._maybe_rebuild_bones(model, epoch, global_step)
            stats["train/num_bones"] = float(self.bones.num_bones)
            stats["train/num_valid_bones"] = float(self.bones.valid.sum())
            stats["train/num_joint_pairs"] = float(self.bones.pairs.shape[0])
            if self.motion_bones:
                stats["train/bone_ari"] = self.bone_ari
                stats["train/bones_enforcing"] = float(self.enforcing)
                if not self.enforcing:  # observe only: bones found, nothing enforced
                    want_joint = want_bone = want_rigid = False

        if want_tv:
            edges = self.edges
            if (cfg.tv_cut_at_bones and self.bones is not None
                    and self.bones.labels.shape[0] == model.num_fg_gaussians
                    and (self.enforcing or not self.motion_bones)):
                lab = self.bones.labels
                edges = edges[lab[edges[:, 0]] == lab[edges[:, 1]]]
                stats["train/tv_edges_kept"] = float(edges.shape[0])
            tv = charbonnier_tv(model.fg.get_coefs(), edges, cfg.tv_eps)
            total = total + cfg.w_tv * tv
            stats["train/tv_loss"] = tv.item()

        if want_bone:
            w = model.fg.get_coefs()
            lab = self.bones.labels
            sel = self.bones.valid[lab] if self.motion_bones else torch.ones_like(lab, dtype=torch.bool)
            if self.member_mask is not None:
                sel = sel & self.member_mask
            if sel.any():
                bl, spread = bone_consistency(w[sel], lab[sel], self.bones.num_bones,
                                              cfg.bone_eps)
                total = total + cfg.w_bone * bl
                stats["train/bone_loss"] = bl.item()
                stats["train/bone_spread_l1"] = spread.item()

        if want_rigid and self.rigid_pairs is not None and self.rigid_pairs.shape[0] > 0:
            rl, rel = rigidity_loss(model, self.rigid_pairs, self.num_frames,
                                    cfg.rigid_frames, cfg.rigid_eps)
            total = total + cfg.w_rigid * rl
            stats["train/rigid_loss"] = rl.item()
            stats["train/rigid_rel_stretch"] = rel.item()

        if want_joint:
            if self.bones.pairs.shape[0] > 0:
                sol, res_n, cls = self.joint_terms(model)
                jl = geman_mcclure(res_n, cfg.gm_c).mean()
                total = total + cfg.w_joint * jl
                stats["train/joint_loss"] = jl.item()
                is_h = cls == JOINT_HINGE
                if cfg.w_hinge > 0 and is_h.any():
                    hl = sol.hinge[is_h].mean()
                    total = total + cfg.w_hinge * hl
                    stats["train/hinge_loss"] = hl.item()
                for k, name in enumerate(JOINT_NAMES):
                    stats[f"train/joints_{name}"] = float((cls == k).sum())
        return total, stats
