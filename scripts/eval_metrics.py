"""MotionSplicer-style metrics for our runs.

recon: render every training frame of a checkpoint (no video compression) and compare with
       the input image: PSNR (full frame, object only), SSIM, LPIPS (AlexNet).
       -> <work_dir>/metrics_recon.json
edit:  for side-by-side clips written by novel_motion.py (left = reconstruction of the captured
       motion, right = edited motion), on both halves:
         T-LPIPS   mean LPIPS between consecutive frames (temporal smoothness / flicker)
         Flow-Warp mean L1 error after warping frame t+1 to t with RAFT flow, pixels failing the
                   forward-backward check excluded (temporal consistency)
         KVD       MMD (cubic polynomial kernel, KID-style, unbiased) between DINOv2 ViT-S/14
                   features of the clip and of the captured input frames (realism)
       The top 8% of every frame is cropped (caption box). -> <clip>.metrics.json

Usage:
  python scripts/eval_metrics.py recon --work-dir outputs/turtle_fixed --ckpt .../epoch_0500.ckpt
  python scripts/eval_metrics.py edit --clips a.mp4 b.mp4 --gt-dir /path/images/seq
"""

import glob
import json
import os
import os.path as osp
import sys
from dataclasses import dataclass

import imageio.v3 as iio
import numpy as np
import torch
import torch.nn.functional as F
import tyro
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

DEV = torch.device("cuda")


def lpips_model():
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    return LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(DEV).eval()


@torch.no_grad()
def lpips_pairs(model, a, b, bs=16):
    """Mean LPIPS over aligned image pairs a[i], b[i] ((N,3,H,W) in [0,1])."""
    tot, n = 0.0, 0
    for s in range(0, len(a), bs):
        x, y = a[s:s + bs].to(DEV), b[s:s + bs].to(DEV)
        tot += float(model(x, y)) * len(x)
        n += len(x)
    return tot / n


# ------------------------------------------------------------------ recon
@dataclass
class Recon:
    work_dir: str
    ckpt: str | None = None


@torch.no_grad()
def run_recon(a: Recon):
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
    from flow3d.data import get_train_val_datasets
    from flow3d.scene_model import SceneModel
    from render_train_videos import guess_data_cls

    cfg = yaml.safe_load(open(f"{a.work_dir}/cfg.yaml"))
    data = cfg["data"]
    data_cls = guess_data_cls(data, None)
    d = {k: v for k, v in data.items() if k in data_cls.__dataclass_fields__}
    d["load_from_cache"] = True
    _, view, _, _ = get_train_val_datasets(data_cls(**d), load_val=False)
    mask_files = sorted(glob.glob(f"{data['data_dir']}/masks/{data.get('res', '')}/*.png"))
    ck = torch.load(a.ckpt or f"{a.work_dir}/checkpoints/last.ckpt", map_location="cpu",
                    weights_only=False)
    model = SceneModel.init_from_state_dict(ck["model"]).to(DEV)
    model.training = False
    lp = lpips_model()
    rows = []
    for bt in DataLoader(view, batch_size=1):
        t = int(bt["ts"][0])
        gt = bt["imgs"][0].to(DEV)  # H,W,3
        out = model.render(t, bt["w2cs"][0][None].to(DEV), bt["Ks"][0][None].to(DEV),
                           gt.shape[-2::-1])["img"][0].clamp(0, 1)
        m = iio.imread(mask_files[t]) if t < len(mask_files) else None
        m = None if m is None else torch.from_numpy((m.reshape(*m.shape[:2], -1).max(-1) > 0)).to(DEV)
        mse = (out - gt).pow(2).mean()
        r = {"t": t, "psnr": float(-10 * torch.log10(mse))}
        if m is not None and m.any():
            r["psnr_obj"] = float(-10 * torch.log10((out - gt).pow(2)[m].mean()))
        x, y = out.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
        r["ssim"] = float(ssim(x, y, data_range=1.0))
        r["lpips"] = float(lp(x, y))
        rows.append(r)
    keys = ["psnr", "psnr_obj", "ssim", "lpips"]
    summ = {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}
    summ.update(frames=len(rows), ckpt=a.ckpt, epoch=ck.get("epoch"))
    json.dump({"summary": summ, "per_frame": rows}, open(f"{a.work_dir}/metrics_recon.json", "w"), indent=1)
    print(json.dumps(summ))


# ------------------------------------------------------------------- edit
@dataclass
class Edit:
    clips: tuple[str, ...]
    gt_dir: str
    crop_top: float = 0.08
    stride: int = 1  # use every k-th frame pair for Flow-Warp / T-LPIPS
    # object only: needs <clip>_masks.npz (novel_motion.py --save-masks) for the clip halves and
    # <data>/masks/<seq> (derived from gt_dir) for the input frames. Background is set to black
    # for T-LPIPS / KVD, and Flow-Warp is averaged over object pixels only.
    masked: bool = False


def load_halves(path, crop_top, masked=False):
    v = iio.imread(path)  # T,H,W,3
    H, W = v.shape[1], v.shape[2] // 2
    c = int(crop_top * H)
    to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255
    rec, edt = to_t(v[:, c:, :W]), to_t(v[:, c:, W:2 * W])
    if not masked:
        return rec, edt, None, None
    z = np.load(path.replace(".mp4", "_masks.npz"))
    mt = lambda m: torch.from_numpy(np.ascontiguousarray(m[:, c:H, :W]))[:, None].float()
    return rec, edt, mt(z["captured"]), mt(z["edited"])


class Raft:
    def __init__(self):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
        self.m = raft_large(weights=Raft_Large_Weights.DEFAULT).to(DEV).eval()

    @torch.no_grad()
    def __call__(self, a, b):  # (B,3,H,W) in [0,1] -> flow (B,2,H,W)
        H, W = a.shape[-2:]
        ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
        pad = lambda x: F.pad(x * 2 - 1, (0, pw, 0, ph), mode="replicate")
        return self.m(pad(a), pad(b))[-1][..., :H, :W]


def warp(x, flow):
    B, _, H, W = x.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    gx = (xx[None] + flow[:, 0]) / (W - 1) * 2 - 1
    gy = (yy[None] + flow[:, 1]) / (H - 1) * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1), align_corners=True)


@torch.no_grad()
def flow_warp(raft, v, stride, bs=8, m=None):
    errs = []
    idx = list(range(0, len(v) - 1, stride))
    for s in range(0, len(idx), bs):
        i = torch.tensor(idx[s:s + bs])
        a, b = v[i].to(DEV), v[i + 1].to(DEV)
        f, r = raft(a, b), raft(b, a)
        r_w = warp(r, f)
        ok = (f + r_w).pow(2).sum(1) < 0.01 * (f.pow(2).sum(1) + r_w.pow(2).sum(1)) + 0.5
        if m is not None:  # object pixels (in frame t or t+1) only
            ok = ok & ((m[i] + m[i + 1]) > 0)[:, 0].to(DEV)
        e = (warp(b, f) - a).abs().mean(1)
        errs += [float(e[k][ok[k]].mean()) for k in range(len(i)) if ok[k].any()]
    return float(np.mean(errs))


class Dino:
    def __init__(self):
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(DEV).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV)[:, None, None]

    @torch.no_grad()
    def __call__(self, v, bs=32):
        out = []
        for s in range(0, len(v), bs):
            x = F.interpolate(v[s:s + bs].to(DEV), size=(224, 224), mode="bilinear", antialias=True)
            out.append(self.m((x - self.mean) / self.std))
        return torch.cat(out).double()


def mmd_poly(x, y):
    d = x.shape[1]
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    m, n = len(x), len(y)
    return float((kxx.sum() - kxx.diag().sum()) / (m * (m - 1))
                 + (kyy.sum() - kyy.diag().sum()) / (n * (n - 1)) - 2 * kxy.mean())


def run_edit(a: Edit):
    lp, raft, dino = lpips_model(), Raft(), Dino()
    gt_files = sorted(glob.glob(f"{a.gt_dir}/*.png")) + sorted(glob.glob(f"{a.gt_dir}/*.jpg"))
    gt = np.stack([iio.imread(f)[..., :3] for f in gt_files])
    c = int(a.crop_top * gt.shape[1])
    gt = torch.from_numpy(gt[:, c:]).permute(0, 3, 1, 2).float() / 255
    if a.masked:
        mdir = a.gt_dir.replace("/images/", "/masks/")
        gm = np.stack([iio.imread(f) for f in sorted(glob.glob(f"{mdir}/*.png"))])
        gm = gm.reshape(*gm.shape[:3], -1).max(-1) > 0
        gt = gt * torch.from_numpy(gm[:, c:])[:, None].float()
    f_gt = dino(gt)
    cache = {}
    for clip in a.clips:
        rec, edt, m_rec, m_edt = load_halves(clip, a.crop_top, a.masked)
        res = {}
        for name, v, m in (("captured", rec, m_rec), ("edited", edt, m_edt)):
            key = (osp.dirname(clip), name) if name == "captured" else None
            if key in cache:  # left half is the same for every edit of one model
                res[name] = cache[key]
                continue
            idx = torch.arange(0, len(v) - 1, a.stride)
            if m is None:
                pa, pb, vk = v[idx], v[idx + 1], v
            else:  # black background; T-LPIPS pairs share the union mask of both frames
                u = ((m[idx] + m[idx + 1]) > 0).float()
                pa, pb, vk = v[idx] * u, v[idx + 1] * u, v * m
            res[name] = {
                "t_lpips": lpips_pairs(lp, pa, pb),
                "flow_warp": flow_warp(raft, v, a.stride, m=m),
                "kvd": mmd_poly(dino(vk), f_gt),
            }
            if key:
                cache[key] = res[name]
        suffix = ".metrics_masked.json" if a.masked else ".metrics.json"
        json.dump(res, open(clip.replace(".mp4", suffix), "w"), indent=1)
        e, r = res["edited"], res["captured"]
        print(f"{clip}: edited T-LPIPS {e['t_lpips']:.4f} FlowWarp {e['flow_warp']:.4f} "
              f"KVD {e['kvd']:.4f} | captured {r['t_lpips']:.4f} {r['flow_warp']:.4f} {r['kvd']:.4f}",
              flush=True)


if __name__ == "__main__":
    cmd = tyro.extras.subcommand_cli_from_dict({"recon": Recon, "edit": Edit})
    run_recon(cmd) if isinstance(cmd, Recon) else run_edit(cmd)
