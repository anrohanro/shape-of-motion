"""Render a trained run with every fg Gaussian coloured by its bone.

Bones are extracted exactly as in training / analyze_motion_structure.py
(connected components of the kNN graph after cutting edges whose motion
weights differ by more than tau). Output, next to the training videos:
  <work_dir>/videos/bones/bones.mp4      input | bone colours, all train frames
  <work_dir>/videos/bones/frame_XXXX.png a few stills
  <work_dir>/videos/bones/legend.txt     colour -> bone size

The largest bones get distinct colours (red, green, blue, ...), other valid
bones random colours, bones too small for joints (< n_min) dark grey, and the
static background mid grey.

Usage:
  python scripts/render_bones.py --work-dir outputs/long_tv0.1_joint
  python scripts/render_bones.py --work-dir outputs/long_baseline --prior.bone-tau 0.2
  # a specific checkpoint, with an "epoch N | M bones" label on every frame:
  python scripts/render_bones.py --work-dir outputs/yoga2_ours \
      --ckpt outputs/yoga2_ours/checkpoints/epoch_0150.ckpt --out-name bones_epoch_0150
"""

import os
import os.path as osp
import sys
from dataclasses import dataclass, field

import imageio as iio
import numpy as np
import torch
import tyro
import yaml
from loguru import logger as guru
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from flow3d.configs import PriorConfig  # noqa: E402
from flow3d.data import get_train_val_datasets  # noqa: E402
from flow3d.relational_prior import RelationalPrior  # noqa: E402
from flow3d.scene_model import SceneModel  # noqa: E402
from flow3d.vis.utils import make_video_divisble  # noqa: E402
from render_train_videos import guess_data_cls  # noqa: E402

DISTINCT = np.array([
    [230, 25, 75], [60, 180, 75], [0, 130, 200], [255, 225, 25], [245, 130, 48],
    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212],
    [0, 128, 128], [170, 110, 40], [128, 0, 0], [170, 255, 195], [0, 0, 128],
]) / 255.0


def draw_label(frame: np.ndarray, text: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    size = max(14, frame.shape[0] // 22)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    xy = (frame.shape[1] // 2 + 6, 4)  # top-left of the bones panel
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font)
    d.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0))
    d.text(xy, text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


@dataclass
class Args:
    work_dir: str
    data_type: str | None = None
    prior: PriorConfig = field(default_factory=PriorConfig)
    stills: tuple[int, ...] = (0, 69, 138, 207)
    # checkpoint to load (default <work_dir>/checkpoints/last.ckpt)
    ckpt: str | None = None
    # output folder name under <work_dir>/videos/
    out_name: str = "bones"
    # draw "epoch N | M bones" in the top-left corner of every frame
    label: bool = True


@torch.no_grad()
def main(args: Args):
    device = torch.device("cuda")
    with open(f"{args.work_dir}/cfg.yaml") as f:
        train_cfg = yaml.safe_load(f)
    data = train_cfg["data"]
    data_cls = guess_data_cls(data, args.data_type)
    data = {k: v for k, v in data.items() if k in data_cls.__dataclass_fields__}
    data["load_from_cache"] = True
    _, video_view, _, _ = get_train_val_datasets(data_cls(**data), load_val=False)
    assert video_view is not None, "this data type has no video view"

    ckpt_path = args.ckpt or f"{args.work_dir}/checkpoints/last.ckpt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SceneModel.init_from_state_dict(ckpt["model"]).to(device)
    model.use_2dgs = train_cfg.get("use_2dgs", False)
    model.training = False

    prior = RelationalPrior(args.prior, model.num_frames)
    prior._maybe_rebuild_knn(model, epoch=0)
    bones = prior.rebuild_bones(model)
    sizes = bones.sizes.cpu().numpy()
    valid = bones.valid.cpu().numpy()

    header = (f"tau={args.prior.bone_tau} n_min={args.prior.bone_n_min} "
              f"bones={bones.num_bones} valid={int(valid.sum())}")
    small_note = f"smaller than n_min={args.prior.bone_n_min}"
    text = f"epoch {ckpt.get('epoch', '?')} | {int(valid.sum())} bones"
    render_labels(model, video_view, bones.labels.cpu().numpy(), sizes, valid,
                  osp.join(args.work_dir, "videos", args.out_name), args.stills,
                  text if args.label else None, header, small_note)


@torch.no_grad()
def render_labels(model, video_view, lab, sizes, valid, out, stills, text, header,
                  small_note="too small"):
    """Render every train frame as input | fg Gaussians coloured by `lab`.
    Valid labels get distinct colours by size rank, invalid dark grey, bg mid grey."""
    device = model.fg.params["means"].device
    num = len(sizes)
    order = np.argsort(-sizes)
    palette = np.full((num, 3), 0.25)  # invalid (too small): dark grey
    rng = np.random.default_rng(0)
    rank = 0
    legend = []
    for b in order:
        if not valid[b]:
            continue
        palette[b] = DISTINCT[rank] if rank < len(DISTINCT) else rng.uniform(0.2, 1.0, 3)
        rgb255 = (palette[b] * 255).astype(int).tolist()
        legend.append(f"bone {b:>5}  size {sizes[b]:>6}  rgb {rgb255}")
        rank += 1
    n_small = int((~valid).sum())
    legend.append(f"{n_small} bones {small_note}: dark grey "
                  f"({int(sizes[~valid].sum())} Gaussians); background: mid grey")

    colors = torch.from_numpy(palette[lab]).float().to(device)
    colors = torch.cat([colors, torch.full((model.bg.num_gaussians, 3), 0.5, device=device)])

    os.makedirs(out, exist_ok=True)
    frames = []
    for i, batch in enumerate(tqdm(DataLoader(video_view, batch_size=1), desc="Rendering bones")):
        t, w2c, K, img = (batch[k][0].to(device) for k in ("ts", "w2cs", "Ks", "imgs"))
        r = model.render(t, w2c[None], K[None], img.shape[-2::-1], colors_override=colors)
        frame = (torch.cat([img, r["img"][0]], dim=1).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        if text:
            frame = draw_label(frame, text)
        frames.append(frame)
        if i in stills:
            iio.imwrite(osp.join(out, f"frame_{i:04d}.png"), frame)
    fps = getattr(video_view.dataset, "fps", 15.0)
    iio.mimwrite(osp.join(out, "bones.mp4"), make_video_divisble(np.stack(frames)), fps=fps)
    with open(osp.join(out, "legend.txt"), "w") as f:
        f.write(header + "\n" + "\n".join(legend) + "\n")
    print("\n".join(legend[:16]))
    guru.info(f"wrote {out}/bones.mp4, stills and legend.txt")


if __name__ == "__main__":
    main(tyro.cli(Args))
