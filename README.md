# Discovered Rigid Bones for Shape of Motion

Part-based motion editing from a single video, built on
[Shape of Motion](https://shape-of-motion.github.io/) (SoM, ICCV 2025).

SoM rebuilds a moving scene in 3D from one video, but it has no notion of parts: every 3D Gaussian
follows its own blend of 10 shared rigid motions, so points on the same rigid door or forearm drift
apart. Inside parts that should be rigid, 62–98% of neighbouring point pairs change their distance by
more than 20% over the video. The reconstruction can be replayed but not edited part by part.

This fork teaches SoM which points move together, then lets you edit each part's motion:

| Stage | What it does | Code |
|---|---|---|
| **1. SoM + smoothness prior** ("SoM+prior") | SoM training plus an L1 total-variation term that makes neighbouring Gaussians use the same motion weights | [flow3d/relational_prior.py](flow3d/relational_prior.py) |
| **2. Bone discovery** | Finds rigid parts ("bones") from the reconstructed trajectories: 120 k-means patches, merged bottom-up while one rigid motion still fits (MotionSplicer-style *unify*), split into connected pieces | [scripts/split_bones_by_motion.py](scripts/split_bones_by_motion.py), [flow3d/motion_bones.py](flow3d/motion_bones.py) |
| **3. Frozen bones** ("Ours") | Resumes the Stage 1 model at epoch 400 with the bones frozen and adds a bone term and a within-bone rigidity loss for 100 epochs | [flow3d/relational_prior.py](flow3d/relational_prior.py) |
| **Editing** | Builds a bone tree, stores each bone's motion relative to its parent and replays every bone on its own clock: freeze, delay, speed up, isolate. Soft blending at the joints | [scripts/novel_motion.py](scripts/novel_motion.py) |

**Result:** median within-bone stretch drops 9–28× compared with SoM (yoga2 0.428 → 0.046, turtle
0.307 → 0.021, car 0.249 → 0.009), and reconstruction PSNR stays within ±0.2 dB. On paper-windmill,
3D tracking against ground truth is unchanged.

---

## Contents

1. [Repository layout](#repository-layout)
2. [Installation](#installation)
3. [Data](#data)
4. [Reproduce everything](#reproduce-everything)
5. [Use the trained models](#use-the-trained-models)
6. [Prior options](#prior-options)
7. [Tests](#tests)
8. [Troubleshooting](#troubleshooting)
9. [Original Shape of Motion instructions](#original-shape-of-motion-instructions)

---

## Repository layout

What this fork adds or changes, on top of the original SoM code:

```
flow3d/
  relational_prior.py   Stage 1 and Stage 3 losses: TV on motion weights, joints, bone term, rigidity
  motion_bones.py       bone discovery from motion (visibility, k-means patches, rigid-fit merge)
  configs.py            PriorConfig: every --prior.* option (all off by default = plain SoM)
  trainer.py            calls the prior; rebuilds neighbour graphs after densification
run_training.py         + --prior.*, --save-ckpt-every, --skip-videos
scripts/
  prepare_data.py       frames, crops and automatic masks of yoga2 / turtle / car
  static_camera.py      fixed-camera file for turtle / car + depth sanity check
  split_bones_by_motion.py   Stage 2 bone discovery on one checkpoint
  transfer_bones.py     copy bone labels to another model of the same video
  novel_motion.py       part-based editing (freeze / delay / speed / isolate, hard or soft joints)
  pose_bones.py         interactive browser viewer: rotate bones by hand
  render_bones.py       render Gaussians coloured by bone
  analyze_motion_structure.py   stretch / bones / joints of a checkpoint
  bone_stability.py     agreement (ARI) between bone discoveries at different epochs
  rigidity_metrics.py   stretch and rigid-fit error on given bones
  eval_metrics.py       reconstruction (PSNR/SSIM/LPIPS) and edit metrics (T-LPIPS, Flow-Warp, KVD)
  seam_crops.py         joint close-ups, hard vs soft blending
  collect_metrics.py    every metric -> outputs/report_metrics/{tables.md,summary.csv}
  pipeline/             one script per step of the full reproduction (below)
tests/test_relational_prior.py   24 unit tests of the losses and bone discovery
```

**Run names.** Every video gets these run folders under `outputs/`:

| Name in the report | Run folder | What it is |
|---|---|---|
| SoM | `<video>_baseline` | plain Shape of Motion, 500 epochs |
| SoM+prior | `<video>_ours` | Stage 1, 500 epochs (bones are discovered at its epoch 400) |
| Ours | `<video>_fixed` | Stage 3: `<video>_ours` at epoch 400 + 100 epochs with frozen bones |
| Re-found bones | `yoga2_motion` | ablation: bones re-discovered every 25 epochs instead of frozen |

paper-windmill uses `long_baseline`, `long_tv0.1` (TV only), `long_tv0.1_joint` (SoM+prior),
`long_fixed` (Ours) and `long_cont` (a control that trains the same extra 100 epochs without bones).

---

## Installation

```bash
git clone --recurse-submodules -b relational-priors https://github.com/anrohanro/shape-of-motion
cd shape-of-motion
```

Two conda environments are used, because DROID-SLAM needs an older PyTorch than training:

| Environment | Used for | PyTorch |
|---|---|---|
| `som` | preprocessing (depth, tracks, DROID-SLAM, mask tool) | 2.2.0 + CUDA 12.1 |
| `som_train` | training, bone discovery, editing, metrics, viewers | 2.9.1 + CUDA 12.8 |

**`som` (preprocessing).** Follow the original instructions:

```bash
conda create -n som python=3.10 && conda activate som
pip install -r requirements.txt          # set the CUDA version in the file first (cu122 / cu12)
pip install git+https://github.com/nerfstudio-project/gsplat.git
```

Then install the preprocessing dependencies and model checkpoints as described in
[preproc/README.md](preproc/README.md).

**`som_train` (training).** Tested on an RTX 2080 Ti / RTX 2070 with driver CUDA 12.8:

```bash
conda create -n som_train python=3.10 && conda activate som_train
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 opencv-python==4.11.0.86 imageio==2.38.0 imageio-ffmpeg==0.6.0 \
  matplotlib==3.10.9 tensorboard scikit-learn==1.7.2 scipy==1.15.3 jaxtyping==0.3.7 roma==1.8.0 ninja \
  pytorch-msssim==1.0.0 loguru==0.7.3 nerfview==0.1.3 torchmetrics==1.9.0 splines==0.3.2 pyyaml tqdm \
  ipdb tyro==1.0.16 viser==1.1.1 trimesh==5.2.0 pillow==10.2.0 cupy-cuda12x==13.6.0
pip install --extra-index-url https://pypi.nvidia.com "cuml-cu12==24.6.*" numpy==1.26.4
pip install gsplat==1.6.0
```

The edit metrics also download RAFT (torchvision) and DINOv2 (`torch.hub`) on first use. `ffmpeg` must
be on the `PATH`.

The pipeline scripts find the two environments through `PY` and `PRE`:

```bash
export PY=~/miniforge3/envs/som_train/bin/python    # training env
export PRE=~/miniforge3/envs/som/bin/python         # preprocessing env
```

---

## Data

The videos are not stored in this repository. Each video gets its own folder under `$SOM_DATA`
(default: the folder that contains this repository):

```
$SOM_DATA/
  yoga2/   turtle/   car/          one data root per video (created below)
shape-of-motion/data/iphone/paper-windmill/   SoM's processed iPhone sequence
```

| Video | Source clip | Frames used |
|---|---|---|
| **yoga2** | a public YouTube video of a yoga sequence, 1280×720 at 30 fps (30 s) | crop 400×432, 10 fps → 300 frames, moving camera |
| **turtle** | a render of the animated *Turtle* model from Sketchfab, 858×488 at 30 fps | 189 frames, cropped to 720×344, fixed camera |
| **car** | a render of the animated *Car* model from Sketchfab, 678×604 at 30 fps | every 2nd frame → 123 frames, cropped to 504×552, fixed camera |
| **paper-windmill** | iPhone dataset ([SoM's processed version](https://drive.google.com/drive/folders/1xJaFS_3027crk7u36cue7BseAX80abRe?usp=sharing)) | held-out cameras and 3D keypoints for the ground-truth check |

The crop boxes and frame rates in [scripts/prepare_data.py](scripts/prepare_data.py) assume these exact
source clips. With other clips, change the crop or draw masks by hand.

---

## Reproduce everything

Every step is one script. They write to `outputs/` (git-ignored), skip runs that have already
finished, and stop at the first failure. Set the GPU with `GPU=<id>`.

### 1. Frames and masks

```bash
$PY scripts/prepare_data.py turtle --src /path/to/turtle.mp4 --root $SOM_DATA/turtle
$PY scripts/prepare_data.py car    --src /path/to/car.mp4    --root $SOM_DATA/car
$PY scripts/prepare_data.py yoga2  --src /path/to/yoga2.mp4  --root $SOM_DATA/yoga2
```

turtle and car get automatic masks: the turtle by thresholding its black background, the car against
a fitted model of its grey vignette background. With the original clips these give exactly the frames
and masks used for the results.

yoga2 needs masks drawn by hand with SoM's Segment Anything tool:

```bash
cd preproc && $PRE mask_app.py --root_dir $SOM_DATA/yoga2
```

In the browser: choose `yoga2`, click the person on the first frame, run tracking and save. The masks go
to `$SOM_DATA/yoga2/masks/yoga2/`.

### 2. Preprocessing: depth, cameras and 2D tracks (`som` env)

```bash
bash scripts/pipeline/preprocess.sh yoga2     # also runs DROID-SLAM (moving camera)
bash scripts/pipeline/preprocess.sh turtle    # fixed camera: identity poses + UniDepth intrinsics
bash scripts/pipeline/preprocess.sh car
```

Each run computes UniDepth metric depth, Depth Anything depth aligned to it, and BootsTAPIR tracks
between every pair of frames (the slowest step, about 1 h for 189 frames). It then checks that every
output has the right number of files and that the aligned depth is not inverted.

### 3. Training (`som_train` env)

```bash
bash scripts/pipeline/train.sh yoga2 --ablation   # --ablation also trains "Re-found bones"
bash scripts/pipeline/train.sh turtle
bash scripts/pipeline/train.sh car
```

Per video this trains `<video>_ours` (Stage 1), discovers the bones at epoch 400 (Stage 2), trains
`<video>_fixed` (Stage 3) and `<video>_baseline` (SoM). It then runs bone discovery at other epochs
(for the stability table) and the structure analysis of every run. A 500-epoch run takes 1–3 h on an
RTX 2080 Ti.

The prior's bone and joint terms switch on about 10 epochs after SoM stops adding and removing
Gaussians (step 4000): epoch 115 for yoga2, 176 for turtle and 260 for car. The TV term is on from the
start.

> **Bone ids.** The edits refer to bones by id (yoga2 `head=1 arm=3 torso=0 legs=4`; turtle
> `shell=0 left_flipper=2 right_flipper=3`; car `body=1 left_door=57 right_door=50`). These are the ids
> of *our* discovered bones. A new training run gives slightly different bones with different ids. Look
> at `outputs/<video>_ours/videos/unify_epoch_0400/` (`frame_*.png` coloured by bone, `legend.txt`
> colour → id), then pass your ids, e.g. `PARTS_turtle="shell=4 left_flipper=1 right_flipper=7"`, to
> `evaluate.sh`.

### 4. Evaluation

```bash
bash scripts/pipeline/evaluate.sh yoga2
bash scripts/pipeline/evaluate.sh turtle
bash scripts/pipeline/evaluate.sh car
```

Per video this computes:
- reconstruction metrics (PSNR, PSNR on the object, SSIM, LPIPS);
- the same bones transferred to every model and the same edits rendered on each, with T-LPIPS, Flow-Warp
  and KVD, full frame and object only;
- hard vs. soft joint blending with seam metrics;
- rigidity on the same bones.

### 5. Ground-truth check on paper-windmill

Download the processed iPhone data (link in [Data](#data)) to `data/iphone/paper-windmill`, then run:

```bash
bash scripts/pipeline/windmill.sh    # about 11 h on an RTX 2080 Ti, ~16 GB RAM
```

This trains SoM, SoM + TV only, SoM+prior, Ours and the control from one shared initialisation. Each
model is scored with [scripts/evaluate_iphone.py](scripts/evaluate_iphone.py): 3D tracking EPE / PCK,
2D tracking AJ, and novel-view mPSNR / mLPIPS on the held-out cameras.

### 6. All tables

```bash
$PY scripts/collect_metrics.py   # -> outputs/report_metrics/tables.md and summary.csv
```

---

## Use the trained models

**Edit motion.** Writes side-by-side clips: captured motion on the left, edited on the right.

```bash
$PY scripts/novel_motion.py --work-dir outputs/turtle_fixed \
  --ckpt outputs/turtle_fixed/checkpoints/epoch_0500.ckpt \
  --labels outputs/turtle_ours/videos/unify_epoch_0400/labels.npz \
  --parts shell=0 left_flipper=2 right_flipper=3 \
  --edits speed_right_flipper delay_left_flipper freeze_right_flipper isolate_left_flipper \
  --speed 2.0 --delay 48 --delay-wrap --min-bone-points 150 \
  --blend soft --blend-iters 4 --out-name my_edits
# -> outputs/turtle_fixed/videos/my_edits/<edit>.mp4
```

An edit is `<kind>_<part>`, where `<part>` is a name given in `--parts`:

| Kind | Effect |
|---|---|
| `freeze` | the part keeps the pose of `--freeze-frame` relative to its parent |
| `delay` | the part plays `--delay` frames late; `--delay-wrap` loops instead of holding the first frame |
| `speed` | the part plays at `--speed`× |
| `isolate` | everything is frozen except the part |

Options:
- `--blend soft --blend-iters 4` blends motions at the joints, so edited joints tear less.
- `--no-captions` writes clips without text.

**Pose bones by hand** (browser viewer; select a bone, drag the rotation gizmo):

```bash
$PY scripts/pose_bones.py --work-dir outputs/turtle_fixed \
  --ckpt outputs/turtle_fixed/checkpoints/epoch_0500.ckpt \
  --labels outputs/turtle_ours/videos/unify_epoch_0400/labels.npz \
  --parts shell=0 left_flipper=2 right_flipper=3 --blend soft --port 8891
# open http://localhost:8891 (forward the port first if the machine is remote)
```

**Other tools:**

```bash
$PY run_rendering.py --work-dir outputs/turtle_fixed --port 8890    # SoM's 4D viewer
$PY render_train_videos.py --work-dir outputs/turtle_fixed          # renders of the training views
$PY scripts/render_bones.py --work-dir outputs/turtle_fixed --ckpt outputs/turtle_fixed/checkpoints/epoch_0500.ckpt
$PY scripts/analyze_motion_structure.py --ckpt outputs/turtle_fixed/checkpoints/last.ckpt \
  --out outputs/turtle_fixed/analysis --prior.joint-start-epoch 0
```

**Train your own video.** Prepare frames, masks and preprocessing as in SoM
([preproc/README.md](preproc/README.md)), then follow the Stage 1 → 2 → 3 commands in
[scripts/pipeline/train.sh](scripts/pipeline/train.sh) with your data folder.

---

## Prior options

All prior options live in `PriorConfig` ([flow3d/configs.py](flow3d/configs.py)) and are passed as
`--prior.<name>` before `data:...`. Every weight defaults to 0, so without them training is plain SoM.

| Option | Used value | Meaning |
|---|---|---|
| `w-tv` | 0.1 | TV (Charbonnier L1) on motion-weight differences between 8 nearest neighbours |
| `w-joint`, `w-hinge` | 0.1, 0.01 | joint residual between touching bones, hinge-axis term |
| `w-bone` | 0.1 (Stage 1), 0.01 (Stage 3) | pulls each Gaussian's weights to its bone's mean |
| `w-rigid` | 0.1 | keeps distances between same-bone neighbours constant (Stage 3) |
| `bone-source` | `motion` | bones from motion (Stage 2) instead of from weights |
| `bone-labels-file` | `.../unify_epoch_0400/labels.npz` | freeze these bones (Stage 3) |
| `bone-opaque-only` | on | enforce bone terms on opaque Gaussians only |
| `bone-start-epoch`, `joint-start-epoch` | 115 / 176 / 260 | when the bone and joint terms start |

Other run options added to `run_training.py`:
- `--save-ckpt-every N` keeps `checkpoints/epoch_XXXX.ckpt` every N epochs. Bone discovery reads these.
- `--skip-videos` skips the final video render, which can run out of memory on large scenes.

---

## Tests

```bash
$PY tests/test_relational_prior.py   # 24 tests, ~1 min on a GPU
```

---

## Troubleshooting

- **Out of GPU memory:** the scripts set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Add
  `--skip-videos` for long runs.
- **A run stopped half-way:** re-run the same pipeline command. Training resumes from
  `checkpoints/last.ckpt`, and finished runs are skipped.
- **A training run raises `RuntimeError` on a NaN loss** instead of opening a debugger as in upstream
  SoM. Re-run it; it resumes from the last checkpoint.
- **`droid_recon.npy` missing:** training reads `<root>/droid_recon.npy`. `preprocess.sh` copies it
  there (yoga2) or writes it (turtle, car).
- **Depth check fails:** the aligned Depth Anything depth is inverted in too many frames. Check the masks
  and the UniDepth output before training.

---

## Original Shape of Motion instructions

The sections below are from the upstream repository and still apply to this fork.

**[Project Page](https://shape-of-motion.github.io/) | [Arxiv](https://arxiv.org/abs/2407.13764)**

[Qianqian Wang](https://qianqianwang68.github.io/)<sup>1,2</sup>*, [Vickie Ye](https://people.eecs.berkeley.edu/~vye/)<sup>1</sup>\*, [Hang Gao](https://hangg7.com/)<sup>1</sup>\*, [Weijia Zeng](https://fantasticoven2.github.io/)<sup>1</sup>\*, [Jake Austin](https://www.linkedin.com/in/jakeaustin4701)<sup>1</sup>, [Zhengqi Li](https://zhengqili.github.io/)<sup>2</sup>, [Angjoo Kanazawa](https://people.eecs.berkeley.edu/~kanazawa/)<sup>1</sup>
(<sup>1</sup>UC Berkeley, <sup>2</sup>Google Research; \* equal contribution), ICCV 2025 (Highlight)

Preprocessed NVIDIA and custom data are
[here](https://drive.google.com/drive/folders/1xzn-Mu_jyr-JTsrERRU-Mh2hQ-NWdfv8); MegaSaM was used for
the custom-data cameras and depth.

```bash
# NVIDIA dataset
python run_training.py --work-dir <OUTPUT_DIR> data:nvidia --data.data-dir </path/to/data>
# custom dataset
python run_training.py --work-dir <OUTPUT_DIR> data:custom --data.data-dir </path/to/data>
# 2D Gaussian Splatting (better geometry)
python run_training.py --work-dir <OUTPUT_DIR> --use_2dgs data:custom --data.data-dir </path/to/data>
# iPhone dataset, e.g. paper-windmill, then evaluation
python run_training.py --work-dir <OUTPUT_DIR> --port <PORT> data:iphone --data.data-dir </path/to/paper-windmill/>
PYTHONPATH='.' python scripts/evaluate_iphone.py --data_dir </path/to/iphone/> --result_dir <OUTPUT_DIR> --seq_names paper-windmill
```

Preprocessing (depth maps, masks, cameras, 2D tracks) uses the third-party libraries in `preproc`; see
the [preprocessing README](./preproc/README.md).

## Citation

```bibtex
@inproceedings{som2024,
  title     = {Shape of Motion: 4D Reconstruction from a Single Video},
  author    = {Wang, Qianqian and Ye, Vickie and Gao, Hang and Zeng, Weijia and Austin, Jake and Li, Zhengqi and Kanazawa, Angjoo},
  booktitle = {International Conference on Computer Vision (ICCV)},
  year      = {2025}
}
```

Part discovery and editing follow ideas from MotionSplicer (Min et al., *MotionSplicer: Part-Based
Motion Editing for 4D Volumetric Videos*, ECCV 2026).
