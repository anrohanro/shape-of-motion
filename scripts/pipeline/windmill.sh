#!/bin/bash
# Ground-truth check on paper-windmill (iPhone dataset: held-out cameras + annotated 3D tracks).
# Needs SoM's processed iPhone data in $IPHONE/paper-windmill (see README).
#   pw_init            shared initialisation (0 epochs), copied into every run
#   long_baseline      SoM, 500 epochs
#   long_tv0.1         SoM + TV only, 500 epochs
#   long_tv0.1_joint   SoM+prior (TV + joints), 500 epochs  -> bones discovered at epoch 500
#   long_fixed         Ours: resume long_tv0.1_joint@500, frozen bones + rigidity, to epoch 600
#   long_cont          control: resume long_tv0.1_joint@500, same 100 epochs without bones
# Each run: evaluate_iphone (EPE / PCK / AJ / mPSNR / mLPIPS) -> outputs/long_<run>_eval.txt + analysis.
#
#   PY=<som_train env python> bash scripts/pipeline/windmill.sh      (about 11 h on an RTX 2080 Ti, ~16 GB RAM)
set -u
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=$GPU
DATA="data:iphone --data.data-dir $IPHONE/paper-windmill --data.depth-type depth_anything_colmap"

evaluate() {  # evaluate <run>
  PYTHONPATH=. $PY scripts/evaluate_iphone.py --data_dir "$IPHONE" --result_dir "$OUT/long_$1" \
    --seq_names paper-windmill > "$OUT/long_$1_eval.txt" 2>&1
  log "EVAL $1 exit=$? $(grep 'mean 3D tracking EPE' "$OUT/long_$1_eval.txt")"
  analysis long_$1
}
train() {  # train <run> <init ckpt> <epochs> <extra args...>
  local name=$1 init=$2 ep=$3; shift 3
  if [ -s "$OUT/long_$name/analysis.txt" ]; then log "SKIP $name (done)"; return; fi
  mkdir -p "$OUT/long_$name/checkpoints"
  [ -f "$OUT/long_$name/checkpoints/last.ckpt" ] || cp "$init" "$OUT/long_$name/checkpoints/last.ckpt"
  log "TRAIN $name"
  $PY run_training.py --work-dir "$OUT/long_$name" --num-epochs $ep --skip-videos "$@" $DATA \
    --data.load-from-cache > "$OUT/long_$name.log" 2>&1 || { log "FAILED $name"; exit 1; }
  evaluate $name
}

[ -f "$OUT/pw_init/checkpoints/last.ckpt" ] || run $PY run_training.py --work-dir "$OUT/pw_init" --num-epochs 0 $DATA
INIT=$OUT/pw_init/checkpoints/last.ckpt
train baseline "$INIT" 500
train tv0.1 "$INIT" 500 --prior.w-tv 0.1
train tv0.1_joint "$INIT" 500 --prior.w-tv 0.1 --prior.w-joint 0.1 --prior.w-hinge 0.01

SRC=$OUT/long_tv0.1_joint
LAB=$SRC/videos/unify_epoch_0500/labels.npz
mkdir -p "$SRC/videos"
[ -f "$LAB" ] || CUDA_VISIBLE_DEVICES=$GPU $PY scripts/split_bones_by_motion.py --work-dir "$SRC" \
  --ckpt "$SRC/checkpoints/last.ckpt" --mode unify --merge-factor 2.0 --out-name unify_epoch_0500 \
  > "$SRC/videos/unify_epoch_0500.log" 2>&1
train fixed "$SRC/checkpoints/last.ckpt" 600 --prior.bone-source motion --prior.bone-labels-file "$LAB" \
  --prior.w-tv 0.1 --prior.w-bone 0.01 --prior.bone-opaque-only --prior.w-rigid 0.1 \
  --prior.w-joint 0.1 --prior.w-hinge 0.01 --prior.bone-start-epoch 115 --prior.joint-start-epoch 115
train cont "$SRC/checkpoints/last.ckpt" 600 --prior.w-tv 0.1 --prior.w-joint 0.1 --prior.w-hinge 0.01

# rigidity of every model on the same bones
for r in baseline tv0.1; do
  run $PY scripts/transfer_bones.py --src-ckpt "$SRC/checkpoints/last.ckpt" --src-labels "$LAB" \
    --dst-ckpt "$OUT/long_$r/checkpoints/last.ckpt" --img-wh 360 480 \
    --out "$OUT/long_$r/videos/transfer_bones/labels.npz"
done
mkdir -p "$OUT/report_metrics"
run $PY scripts/rigidity_metrics.py --video windmill --out "$OUT/report_metrics/rigidity_windmill.json" --runs \
  baseline@500="$OUT/long_baseline/checkpoints/last.ckpt:$OUT/long_baseline/videos/transfer_bones/labels.npz" \
  ours@500="$SRC/checkpoints/last.ckpt:$LAB" ours@600="$OUT/long_cont/checkpoints/last.ckpt:$LAB" \
  fixed@600="$OUT/long_fixed/checkpoints/last.ckpt:$LAB"
run $PY scripts/rigidity_metrics.py --video windmill --out "$OUT/report_metrics/rigidity_windmill_tv.json" --runs \
  tv@500="$OUT/long_tv0.1/checkpoints/last.ckpt:$OUT/long_tv0.1/videos/transfer_bones/labels.npz"
log "WINDMILL DONE"
