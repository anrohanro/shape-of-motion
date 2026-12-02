#!/bin/bash
# Train every model of one video (all 500 epochs, checkpoints every 50):
#   <v>_ours      Stage 1 = "SoM+prior": SoM + TV on motion weights + joints + weight-bone term
#   bones         Stage 2: bone discovery on <v>_ours at epoch 400
#   <v>_fixed     Stage 3 = "Ours": resume <v>_ours@400, frozen bones + bone term + rigidity, to epoch 500
#   <v>_baseline  "SoM": plain Shape of Motion
#   + bone discovery at other epochs, bone stability (ARI) and structure analysis of every run.
# yoga2 with --ablation also trains yoga2_motion ("Re-found bones": bones re-discovered every 25 epochs).
#
#   PY=<som_train env python> bash scripts/pipeline/train.sh turtle
#   PY=<som_train env python> bash scripts/pipeline/train.sh yoga2 --ablation
# A 500-epoch run takes 1-3 h on an RTX 2080 Ti; the whole script about 4-8 h per video.
set -u
source "$(dirname "$0")/common.sh"
video_cfg "$1"
log "$V: $N frames, $SPE steps/epoch, bone/joint terms from epoch $START"

train() {  # train <run> <extra args...>; resumes if <run> already has a checkpoint
  local name=$1; shift
  if [ -f "$OUT/$name/checkpoints/epoch_0500.ckpt" ]; then log "SKIP $name (done)"; return; fi
  log "TRAIN $name"
  CUDA_VISIBLE_DEVICES=$GPU $PY run_training.py --work-dir "$OUT/$name" --num-epochs 500 \
    --save-videos-every 50 --save-ckpt-every 50 "$@" > "$OUT/$name.log" 2>&1 || { log "FAILED $name (see $OUT/$name.log)"; exit 1; }
}
FIXED_ARGS="--prior.bone-source motion --prior.w-tv 0.1 --prior.w-bone 0.01 --prior.bone-opaque-only \
  --prior.w-rigid 0.1 --prior.w-joint 0.1 --prior.w-hinge 0.01 \
  --prior.bone-start-epoch $START --prior.joint-start-epoch $START"

# Stage 1 (SoM+prior). TV is on from epoch 0; joints and the weight-bone term from $START.
train ${V}_ours --prior.w-tv 0.1 --prior.w-joint 0.1 --prior.w-hinge 0.01 --prior.joint-start-epoch $START \
  --prior.w-bone 0.1 --prior.bone-start-epoch $START $DATA

# Stage 2: bones from motion at epoch 400
LAB=$OUT/${V}_ours/videos/unify_epoch_0400/labels.npz
[ -f "$LAB" ] || unify ${V}_ours 0400

# Stage 3 (Ours): continue the same epoch-400 model with the bones frozen
if [ ! -f "$OUT/${V}_fixed/checkpoints/epoch_0500.ckpt" ]; then
  mkdir -p "$OUT/${V}_fixed/checkpoints" "$OUT/${V}_fixed/videos"
  [ -f "$OUT/${V}_fixed/checkpoints/last.ckpt" ] || cp "$OUT/${V}_ours/checkpoints/epoch_0400.ckpt" "$OUT/${V}_fixed/checkpoints/last.ckpt"
  cp -r "$OUT/${V}_ours/videos/unify_epoch_0400" "$OUT/${V}_fixed/videos/"
fi
train ${V}_fixed $FIXED_ARGS --prior.bone-labels-file "$LAB" $DATA --data.load-from-cache

# SoM baseline
train ${V}_baseline $DATA --data.load-from-cache

# bones at the other epochs (stability table), Stage 2 on SoM (Stage-1-helps table), analysis
for e in $STAB; do e=$(printf %04d $e); [ -f "$OUT/${V}_ours/videos/unify_epoch_$e/labels.npz" ] || unify ${V}_ours $e; done
$PY scripts/bone_stability.py --work-dir "$OUT/${V}_ours" --epochs $STAB > "$OUT/${V}_ours/bone_stability.txt" 2>&1
log "STABILITY ${V}_ours exit=$?"
unify ${V}_baseline 0500
unify ${V}_fixed 0500
for r in ${V}_ours ${V}_fixed ${V}_baseline; do analysis $r; done

if [ "$V" = yoga2 ] && [ "${2:-}" = --ablation ]; then
  # Re-found bones: same terms as Ours, but bones re-discovered from motion every 25 epochs
  train yoga2_motion --prior.bone-source motion --prior.w-tv 0.1 --prior.tv-cut-at-bones \
    --prior.w-bone 0.01 --prior.bone-opaque-only --prior.w-rigid 0.1 --prior.w-joint 0.1 --prior.w-hinge 0.01 \
    --prior.bone-start-epoch $START --prior.joint-start-epoch $START --prior.bone-every-epochs 25 \
    --prior.enforce-fallback-epoch 250 $DATA --data.load-from-cache
  : > "$OUT/yoga2_motion/unify_all_epochs.txt"
  for e in 0150 0200 0250 0300 0350 0400 0450 0500; do
    echo "epoch $e exit=0 $(unify yoga2_motion $e)" >> "$OUT/yoga2_motion/unify_all_epochs.txt"
  done
  $PY scripts/bone_stability.py --work-dir "$OUT/yoga2_motion" > "$OUT/yoga2_motion/bone_stability.txt" 2>&1
  analysis yoga2_motion
fi
log "TRAIN $V DONE"
