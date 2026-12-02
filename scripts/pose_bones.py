"""Interactive skeleton posing of a trained Shape of Motion run (browser viewer).

Pick a bone (dropdown, or click its joint sphere) and drag the rotation gizmo: the bone
rotates about its joint and every bone below it in the tree follows (forward kinematics).
Pose edits are kept while you scrub / play time, so the captured motion plays with your
pose on top.

  A_root = Tr(c_root) R_root Tr(-c_root)                 (root rotates about its centroid)
  A_b    = A_parent(b) Tr(j_b) R_b Tr(-j_b)               (j_b = joint of b with its parent at t)
  x_i'   = A_b x_i(t)        for every Gaussian i of bone b

Usage (then open http://localhost:8891 ; over ssh forward the port first):
  python scripts/pose_bones.py --work-dir outputs/yoga2_fixed \
      --ckpt outputs/yoga2_fixed/checkpoints/epoch_0500.ckpt \
      --labels outputs/yoga2_ours/videos/unify_epoch_0400/labels.npz \
      --parts head=1 arm=3 torso=0 legs=4
  add --blend soft --blend-iters 4 for soft joint blending (soft4 in the report).
"""

import os.path as osp
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import roma
import torch
import tyro
import yaml
from loguru import logger as guru
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from flow3d.data import get_train_val_datasets  # noqa: E402
from flow3d.motion_bones import robust_extent  # noqa: E402
from flow3d.renderer import Renderer  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402
from novel_motion import bone_tree, smooth_labels  # noqa: E402
from render_bones import DISTINCT  # noqa: E402
from render_train_videos import guess_data_cls  # noqa: E402


@dataclass
class Args:
    work_dir: str
    labels: str
    ckpt: str | None = None
    data_type: str | None = None
    parts: tuple[str, ...] = ()  # names for bones, e.g. head=1 arm=3
    port: int = 8891
    smooth_iters: int = 3
    # "soft": each Gaussian blends the transforms of the bones of its 16 trajectory neighbours
    # (one-hot labels averaged blend_iters times, top blend_topk kept), as in novel_motion.py
    blend: str = "hard"
    blend_iters: int = 4
    blend_topk: int = 4


def quat_to_mat(wxyz) -> np.ndarray:
    q = torch.tensor(np.asarray(wxyz, dtype=np.float32))[[1, 2, 3, 0]]  # xyzw
    return roma.unitquat_to_rotmat(q).numpy().astype(np.float64)


def mat_to_quat(R) -> np.ndarray:
    q = roma.rotmat_to_unitquat(torch.tensor(R, dtype=torch.float32)).numpy()
    return q[[3, 0, 1, 2]]  # wxyz


class BoneRig:
    """Bones, tree and joints of a trained model; poses the fg Gaussians."""

    def __init__(self, model: SceneModel, labels_file: str, smooth_iters: int,
                 blend: str = "hard", blend_iters: int = 4, blend_topk: int = 4):
        dev = model.fg.params["means"].device
        z = np.load(labels_file)
        lab = torch.from_numpy(z["all_labels"]).long().to(dev)
        assert lab.shape[0] == model.num_fg_gaussians, "labels belong to a different model"
        self.nb = int(lab.max()) + 1
        lab, knn = smooth_labels(model, lab, self.nb, 16, smooth_iters)
        op = torch.from_numpy(z["opaque_idx"]).long().to(dev)
        sizes = np.bincount(lab[op].cpu().numpy(), minlength=self.nb)
        self.root = int(sizes.argmax())
        self.alive = sizes >= 20  # bones (almost) absorbed by smoothing -> part of the root
        for b in np.where(~self.alive)[0]:
            lab[lab == int(b)] = self.root
        self.lab = lab
        N = lab.shape[0]
        if blend == "soft":
            k = knn.shape[1]
            rows = torch.arange(N, device=dev).repeat_interleave(k)
            Am = torch.sparse_coo_tensor(torch.stack([rows, knn.reshape(-1)]),
                                         torch.full((N * k,), 1.0 / k, device=dev), (N, N)).coalesce()
            Wb = torch.nn.functional.one_hot(lab, self.nb).float()
            for _ in range(blend_iters):
                Wb = torch.sparse.mm(Am, Wb)
            self.blend_w, self.blend_idx = Wb.topk(min(blend_topk, self.nb), dim=1)
            self.blend_w = self.blend_w / self.blend_w.sum(1, keepdim=True)
            guru.info(f"soft blending: {(self.blend_w[:, 0] < 0.999).float().mean().item():.1%} of "
                      f"Gaussians get mixed bone weights ({blend_iters} x {k}-neighbour averaging)")
            del Wb, Am
        elif blend == "hard":
            self.blend_idx, self.blend_w = lab[:, None], torch.ones(N, 1, device=dev)
        else:
            raise ValueError(blend)
        olab = lab[op].cpu().numpy()
        self.sizes = np.bincount(olab, minlength=self.nb)
        T = model.num_frames
        ts = torch.linspace(0, T - 1, 10).round().long().to(dev)
        traj, _ = model.compute_poses_fg(ts, op)  # (n, 10, 3)
        Xm = traj.mean(1).cpu().numpy()
        self.parent, _ = bone_tree(Xm, olab, self.root)
        for b in range(self.nb):
            self.parent.setdefault(b, self.root if b != self.root else None)
        self.order = [self.root]
        while len(self.order) < self.nb:
            self.order += [c for c, p in self.parent.items()
                           if p in self.order and c not in self.order]
        # joint of every bone = Gaussians on the boundary between it and its parent
        F = traj.reshape(len(op), -1).cpu().numpy()
        _, nn = NearestNeighbors(n_neighbors=11).fit(F).kneighbors(F)
        nlab = olab[nn[:, 1:]]
        self.joint_idx = {}
        for b in range(self.nb):
            p = self.parent[b]
            if p is None or not self.alive[b]:
                self.joint_idx[b] = op[torch.from_numpy(np.where(olab == (b if self.alive[b] else self.root))[0]).to(dev)]
                continue
            sel = ((olab == b) & (nlab == p).any(1)) | ((olab == p) & (nlab == b).any(1))
            if sel.sum() < 5:  # no contact: the 10 closest point pairs
                ib, ip = np.where(olab == b)[0], np.where(olab == p)[0]
                d = np.linalg.norm(Xm[ib][:, None] - Xm[ip][None], axis=-1)
                k = np.argsort(d.min(1))[:10]
                sel = np.zeros(len(olab), bool)
                sel[ib[k]] = True
            self.joint_idx[b] = op[torch.from_numpy(np.where(sel)[0]).to(dev)]
        self.size = robust_extent(traj[:, 0])
        self.R = {b: np.eye(3) for b in range(self.nb)}  # user rotation per bone (local)

    def children(self, b):
        return [c for c, p in self.parent.items() if p == b and self.alive[c]]

    def world_rot(self, b):
        """Rotation part of A_b (product of user rotations from root to b)."""
        chain = []
        while b is not None:
            chain.append(b)
            b = self.parent[b]
        R = np.eye(3)
        for c in reversed(chain):
            R = R @ self.R[c]
        return R

    @torch.no_grad()
    def pose(self, means_fg, quats_fg):
        """Apply the rig to fg means (N,3) / quats (N,4 wxyz) at one time.
        Returns new means, quats and the posed joint positions {bone: (3,)}."""
        dev = means_fg.device
        pivots = {b: means_fg[self.joint_idx[b]].mean(0).double() for b in range(self.nb)}
        A = {}
        for b in self.order:
            j = pivots[b]
            R = torch.tensor(self.R[b], device=dev, dtype=torch.float64)
            M = torch.eye(4, device=dev, dtype=torch.float64)
            M[:3, :3] = R
            M[:3, 3] = j - R @ j
            A[b] = M if self.parent[b] is None else A[self.parent[b]] @ M
        posed_j = {}
        for b in range(self.nb):
            # a joint sits on the parent: it moves with the parent (root: with itself)
            Ap = A[b] if self.parent[b] is None else A[self.parent[b]]
            posed_j[b] = (Ap[:3, :3] @ pivots[b] + Ap[:3, 3]).float().cpu().numpy()
        if all(np.allclose(self.R[b], np.eye(3)) for b in range(self.nb)):
            return means_fg, quats_fg, posed_j
        Ab = torch.stack([A[b] for b in range(self.nb)]).float()  # (nb,4,4)
        m = torch.zeros_like(means_fg)
        q = torch.zeros_like(quats_fg)
        for k in range(self.blend_idx.shape[1]):  # hard: one slot with weight 1
            Ms = Ab[self.blend_idx[:, k]]
            mk = torch.einsum("nij,nj->ni", Ms[:, :3, :3], means_fg) + Ms[:, :3, 3]
            rq = roma.rotmat_to_unitquat(Ms[:, :3, :3])
            qk = roma.quat_xyzw_to_wxyz(roma.quat_product(rq, roma.quat_wxyz_to_xyzw(quats_fg)))
            if k == 0:
                qref = qk
            else:  # same hemisphere before averaging quaternions
                qk = qk * torch.sign((qk * qref).sum(-1, keepdim=True) + 1e-12)
            w = self.blend_w[:, k:k + 1]
            m += w * mk
            q += w * qk
        return m, torch.nn.functional.normalize(q, dim=-1), posed_j


class PoseRenderer(Renderer):
    def __init__(self, model, device, rig: BoneRig, names, cam0, **kw):
        self.rig = rig
        self.names = names
        self.cam0 = cam0  # (c2w 4x4 np, K 3x3 np, (W,H)) of training frame 0
        named = [b for b in names if b != rig.root and rig.alive[b]]
        self.selected = named[0] if named else (rig.order[1] if rig.nb > 1 else rig.root)
        self.handles = {}
        self.lock = threading.Lock()
        super().__init__(model, device, **kw)
        self._build_gui()

    # ------------------------------------------------------------------ gui
    def label(self, b):
        n = self.names.get(b)
        par = self.parent_name(b)
        return f"{n + ' ' if n else ''}(bone {b}, {self.rig.sizes[b]} pts){par}"

    def parent_name(self, b):
        p = self.rig.parent[b]
        if p is None:
            return " - root"
        return f" <- {self.names.get(p, f'bone {p}')}"

    def _build_gui(self):
        server = self.viewer.server
        rig = self.rig
        bones = sorted((b for b in range(rig.nb) if rig.alive[b]), key=lambda b: -rig.sizes[b])
        self.options = {self.label(b): b for b in bones}
        with server.gui.add_folder("Skeleton", order=0):
            self.dd = server.gui.add_dropdown("Bone", tuple(self.options), initial_value=self.label(self.selected))
            self.info = server.gui.add_markdown("")
            b_reset = server.gui.add_button("Reset this bone")
            b_reset_all = server.gui.add_button("Reset all bones")
            self.cb_skel = server.gui.add_checkbox("Show skeleton", True)
            self.cb_hl = server.gui.add_checkbox("Highlight selected bone", True)
            self.cb_col = server.gui.add_checkbox("Colour all bones", False)
            b_cam = server.gui.add_button("Go to the video camera")
        self.dd.on_update(lambda _: self.select(self.options[self.dd.value]))
        b_reset.on_click(lambda _: self.reset([self.selected]))
        b_reset_all.on_click(lambda _: self.reset(range(rig.nb)))
        for cb in (self.cb_skel, self.cb_hl, self.cb_col):
            cb.on_update(lambda _: self.viewer.rerender(None))
        b_cam.on_click(lambda e: self.goto_cam(e.client))
        server.on_client_connect(self.goto_cam)

        r = 0.012 * rig.size
        for b in bones:
            col = tuple(int(255 * c) for c in DISTINCT[b % len(DISTINCT)])
            h = server.scene.add_icosphere(f"/joints/{b}", radius=r, color=col)
            h.on_click(lambda e, b=b: self.select(b))
            self.handles[b] = h
        self.gizmo = server.scene.add_transform_controls(
            "/gizmo", scale=0.25 * rig.size, disable_axes=True, disable_sliders=True,
            depth_test=False, line_width=3.0)
        self.gizmo.on_update(self.on_gizmo)
        self.select(self.selected)

    def goto_cam(self, client):
        c2w, K, (W, H) = self.cam0
        cam = client.camera
        cam.fov = float(2 * np.arctan(0.5 * H / K[1, 1]))
        cam.up_direction = tuple(-c2w[:3, 1])
        cam.position = tuple(c2w[:3, 3])
        center = self.model.fg.params["means"].mean(0).detach().cpu().numpy()
        depth = float(np.dot(center - c2w[:3, 3], c2w[:3, 2]))
        cam.look_at = tuple(c2w[:3, 3] + depth * c2w[:3, 2])

    def select(self, b):
        with self.lock:
            self.selected = b
            Rw = self.rig.world_rot(b)
            self.gizmo.wxyz = mat_to_quat(Rw)
        if self.dd.value != self.label(b):
            self.dd.value = self.label(b)
        kids = ", ".join(self.names.get(c, f"bone {c}") for c in self.rig.children(b)) or "none"
        self.info.content = (f"**{self.names.get(b, f'bone {b}')}** rotates about its joint "
                             f"with {self.parent_name(b)[4:] or 'itself (root)'}. "
                             f"Moves along with it: {kids}.\n\nDrag the gizmo rings to rotate.")
        self.viewer.rerender(None)

    def on_gizmo(self, _):
        b = self.selected
        p = self.rig.parent[b]
        Rp = np.eye(3) if p is None else self.rig.world_rot(p)
        new = Rp.T @ quat_to_mat(self.gizmo.wxyz)
        if np.allclose(new, self.rig.R[b], atol=1e-6):
            return  # gizmo only moved (we set its position each render): no change
        with self.lock:
            self.rig.R[b] = new
        self.viewer.rerender(None)

    def reset(self, bones):
        with self.lock:
            for b in bones:
                self.rig.R[b] = np.eye(3)
        self.select(self.selected)

    # --------------------------------------------------------------- render
    @torch.inference_mode()
    def render_fn(self, camera_state, img_wh):
        if isinstance(img_wh, tuple):
            W, H = img_wh
        else:
            W, H = img_wh.viewer_width, img_wh.viewer_height
        if self.viewer is None or not hasattr(self, "gizmo"):
            return np.full((H, W, 3), 255, dtype=np.uint8)
        dev = self.device
        focal = 0.5 * H / np.tan(0.5 * camera_state.fov).item()
        K = torch.tensor([[focal, 0.0, W / 2.0], [0.0, focal, H / 2.0], [0.0, 0.0, 1.0]], device=dev)
        w2c = torch.linalg.inv(torch.from_numpy(camera_state.c2w.astype(np.float32)).to(dev))
        t = int(self.viewer._playback_guis[0].value)
        m = self.model
        means, quats = m.compute_poses_fg(torch.tensor([t], device=dev))
        with self.lock:
            fm, fq, joints = self.rig.pose(means[:, 0], quats[:, 0])
        colors = m.get_colors_all().clone()
        nfg = m.num_fg_gaussians
        if self.cb_col.value:
            pal = torch.tensor(DISTINCT, device=dev).float()
            colors[:nfg] = 0.35 * colors[:nfg] + 0.65 * pal[self.rig.lab % len(DISTINCT)]
        if self.cb_hl.value:
            sel = self.rig.lab == self.selected
            colors[:nfg][sel] = 0.45 * colors[:nfg][sel] + 0.55 * torch.tensor([1.0, 0.85, 0.2], device=dev)
        if m.has_bg:
            bm, bq = m.compute_poses_bg()
            fm, fq = torch.cat([fm, bm]), torch.cat([fq, bq])
        img = m.render(t, w2c[None], K[None], (W, H), means=fm, quats=fq,
                       colors_override=colors)["img"][0]
        self._update_scene(joints)
        return (img.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)

    def _update_scene(self, joints):
        rig = self.rig
        show = self.cb_skel.value
        for b, h in self.handles.items():
            h.position = joints[b]
            h.visible = show
        self.gizmo.position = joints[self.selected]
        segs = [[joints[rig.parent[b]], joints[b]] for b in range(rig.nb)
                if rig.parent[b] is not None and rig.alive[b]]
        self.viewer.server.scene.add_line_segments(
            "/bones", np.array(segs, dtype=np.float32), colors=(255, 220, 80),
            thickness=3.0, thickness_units="screen", visible=show)


def main(a: Args):
    torch.set_grad_enabled(False)
    dev = torch.device("cuda")
    with open(f"{a.work_dir}/cfg.yaml") as f:
        cfg = yaml.safe_load(f)
    data = cfg["data"]
    data_cls = guess_data_cls(data, a.data_type)
    data = {k: v for k, v in data.items() if k in data_cls.__dataclass_fields__}
    data["load_from_cache"] = True
    train_ds, _, _, _ = get_train_val_datasets(data_cls(**data), load_val=False)
    w2c0 = train_ds.get_w2cs()[0].cpu().numpy()
    K0 = train_ds.get_Ks()[0].cpu().numpy()
    img0 = train_ds.get_image(0)
    cam0 = (np.linalg.inv(w2c0), K0, (img0.shape[1], img0.shape[0]))

    ck = torch.load(a.ckpt or f"{a.work_dir}/checkpoints/last.ckpt", map_location="cpu",
                    weights_only=False)
    model = SceneModel.init_from_state_dict(ck["model"]).to(dev)
    model.use_2dgs = cfg.get("use_2dgs", False)
    model.training = False
    rig = BoneRig(model, a.labels, a.smooth_iters, a.blend, a.blend_iters, a.blend_topk)
    names = {int(v): k for k, v in (p.split("=") for p in a.parts)}
    guru.info("tree: " + ", ".join(
        f"{names.get(b, b)} <- {names.get(rig.parent[b], rig.parent[b])}"
        for b in rig.order if rig.parent[b] is not None))
    PoseRenderer(model, dev, rig, names, cam0, work_dir=a.work_dir, port=a.port)
    guru.info(f"open http://localhost:{a.port}  (Ctrl+C to stop)")
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main(tyro.cli(Args))
