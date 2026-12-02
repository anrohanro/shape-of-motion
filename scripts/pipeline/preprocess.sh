#!/bin/bash
# Preprocessing of one video: 2D tracks (BootsTAPIR), metric depth (UniDepth), relative depth
# (Depth Anything, aligned to UniDepth), cameras (DROID-SLAM for yoga2, a fixed camera for turtle/car),
# then sanity checks. Needs the frames and masks first (scripts/prepare_data.py; yoga2 masks by hand).
#
#   PRE=<som env python> PY=<som_train env python> bash scripts/pipeline/preprocess.sh turtle
set -u
source "$(dirname "$0")/common.sh"
video_cfg "$1"
M=$(ls "$ROOT/masks/$SEQ" 2>/dev/null | wc -l)
[ "$M" -eq "$N" ] || { echo "$ROOT/masks/$SEQ has $M masks, expected $N"; exit 1; }
mkdir -p "$ROOT/unidepth_intrins" "$ROOT/droid_recon"
export CUDA_VISIBLE_DEVICES=$GPU

cd "$REPO/preproc"
run $PRE compute_metric_depth.py --img-dir "$ROOT/images/$SEQ" \
  --depth-dir "$ROOT/unidepth_disp/$SEQ" --intrins-file "$ROOT/unidepth_intrins/$SEQ.json"
run $PRE compute_depth.py --img_dir "$ROOT/images/$SEQ" --out_raw_dir "$ROOT/depth_anything/$SEQ" \
  --out_aligned_dir "$ROOT/aligned_depth_anything/$SEQ" --model depth-anything \
  --metric_dir "$ROOT/unidepth_disp/$SEQ"
if [ "$STATIC" -eq 0 ]; then
  run $PRE recon_with_depth.py --img_dir "$ROOT/images/$SEQ" --calib "$ROOT/unidepth_intrins/$SEQ.json" \
    --depth_dir "$ROOT/aligned_depth_anything/$SEQ" --out_path "$ROOT/droid_recon/$SEQ.npy"
  cp "$ROOT/droid_recon/$SEQ.npy" "$ROOT/droid_recon.npy"   # the loader reads <root>/droid_recon.npy
fi
# slowest step: tracks between every pair of frames (N*N files)
run $PRE compute_tracks_torch.py --image_dir "$ROOT/images/$SEQ" --mask_dir "$ROOT/masks/$SEQ" \
  --out_dir "$ROOT/bootstapir/$SEQ" --model_type bootstapir --grid_size 8
cd "$REPO"

if [ "$STATIC" -eq 1 ]; then
  run $PY scripts/static_camera.py --root "$ROOT" --seq "$SEQ"
else
  run $PY scripts/static_camera.py --root "$ROOT" --seq "$SEQ" --check-only
fi

fail=0
for d in masks unidepth_disp depth_anything aligned_depth_anything; do
  n=$(ls "$ROOT/$d/$SEQ" 2>/dev/null | wc -l)
  [ "$n" -eq "$N" ] || { log "CHECK FAILED: $d has $n files, expected $N"; fail=1; }
done
nt=$(ls "$ROOT/bootstapir/$SEQ" 2>/dev/null | wc -l)
[ "$nt" -eq $((N * N)) ] || { log "CHECK FAILED: bootstapir has $nt files, expected $((N * N))"; fail=1; }
[ -f "$ROOT/droid_recon.npy" ] || { log "CHECK FAILED: no $ROOT/droid_recon.npy"; fail=1; }
[ $fail -eq 0 ] && log "PREPROCESS $V OK: $N frames, $nt track files" || exit 1
