#!/bin/bash
# Evaluate one video after scripts/pipeline/train.sh:
#   1. reconstruction metrics (PSNR / PSNR-object / SSIM / LPIPS) of SoM, SoM+prior, Ours
#   2. the SAME bones on every model (copied from Ours by nearest trajectory) and the same edits rendered
#      on each (side-by-side clips: left captured motion, right edited) + edit metrics
#      (T-LPIPS / Flow-Warp / KVD, full frame and object only)
#   3. hard vs soft joint blending on Ours (hard / soft / soft4) + seam metrics + close-ups
#   4. rigidity on the same bones (stretch, rigid-fit) -> outputs/report_metrics/rigidity_<v>.json
# Then build all tables:  python scripts/collect_metrics.py  -> outputs/report_metrics/{tables.md,summary.csv}
#
#   PY=<som_train env python> bash scripts/pipeline/evaluate.sh turtle
set -u
source "$(dirname "$0")/common.sh"
video_cfg "$1"
export CUDA_VISIBLE_DEVICES=$GPU
LAB=$OUT/${V}_ours/videos/unify_epoch_0400/labels.npz
CK=checkpoints/epoch_0500.ckpt
RUNS="${V}_baseline ${V}_ours ${V}_fixed"

# 1. reconstruction
for r in $RUNS; do
  run $PY scripts/eval_metrics.py recon --work-dir "$OUT/$r" --ckpt "$OUT/$r/$CK"
done

# 2. same bones + same edits on every model
for r in ${V}_baseline ${V}_ours; do
  run $PY scripts/transfer_bones.py --src-ckpt "$OUT/${V}_fixed/$CK" --src-labels "$LAB" \
    --dst-ckpt "$OUT/$r/$CK" --img-wh $WH --out "$OUT/$r/videos/transfer_bones/labels.npz"
done
for r in $RUNS; do
  [ $r = ${V}_fixed ] && L=$LAB || L=$OUT/$r/videos/transfer_bones/labels.npz
  run $PY scripts/novel_motion.py --work-dir "$OUT/$r" --ckpt "$OUT/$r/$CK" --labels "$L" --parts $PARTS \
    --edits $EDITS $EDIT_ARGS --out-name novel_motion_cmp --save-masks
  for m in "" --masked; do
    run $PY scripts/eval_metrics.py edit $m --clips "$OUT/$r"/videos/novel_motion_cmp/*.mp4 --gt-dir "$ROOT/images/$SEQ"
  done
done

# 3. joint blending variants on Ours
for mode in hard soft soft4; do
  case $mode in hard) B="--blend hard";; soft) B="--blend soft --blend-iters 2";; soft4) B="--blend soft --blend-iters 4";; esac
  run $PY scripts/novel_motion.py --work-dir "$OUT/${V}_fixed" --ckpt "$OUT/${V}_fixed/$CK" --labels "$LAB" \
    --parts $PARTS --edits $EDITS $EDIT_ARGS $B --save-masks --seam-stats --out-name blend_$mode
  for m in "" --masked; do
    run $PY scripts/eval_metrics.py edit $m --clips "$OUT/${V}_fixed"/videos/blend_$mode/*.mp4 --gt-dir "$ROOT/images/$SEQ"
  done
done
run $PY scripts/seam_crops.py --dirs "$OUT/${V}_fixed"/videos/blend_{hard,soft,soft4} --names hard soft soft4 \
  --out "$OUT/${V}_fixed/videos/seam_closeups.png"

# 4. rigidity on the same bones
mkdir -p "$OUT/report_metrics"
run $PY scripts/rigidity_metrics.py --video $V --out "$OUT/report_metrics/rigidity_$V.json" --runs \
  baseline@500="$OUT/${V}_baseline/$CK:$OUT/${V}_baseline/videos/transfer_bones/labels.npz" \
  ours@400="$OUT/${V}_ours/checkpoints/epoch_0400.ckpt:$LAB" ours@500="$OUT/${V}_ours/$CK:$LAB" \
  fixed@500="$OUT/${V}_fixed/$CK:$LAB"
if [ $V = yoga2 ] && [ -f "$OUT/yoga2_motion/$CK" ]; then
  run $PY scripts/transfer_bones.py --src-ckpt "$OUT/yoga2_fixed/$CK" --src-labels "$LAB" \
    --dst-ckpt "$OUT/yoga2_motion/$CK" --img-wh $WH --out "$OUT/yoga2_motion/videos/transfer_bones/labels.npz"
  run $PY scripts/rigidity_metrics.py --video yoga2 --out "$OUT/report_metrics/rigidity_yoga2_motion.json" \
    --runs motion@500="$OUT/yoga2_motion/$CK:$OUT/yoga2_motion/videos/transfer_bones/labels.npz"
fi
log "EVALUATE $V DONE"
