# Shared settings for the pipeline scripts. Sourced, not run.
#
# Override any of these from the environment, e.g.
#   PY=~/miniforge3/envs/som_train/bin/python PRE=~/miniforge3/envs/som/bin/python GPU=1 bash scripts/pipeline/train.sh turtle

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SOM_DATA=${SOM_DATA:-$(dirname "$REPO")}   # one folder per video: $SOM_DATA/{yoga2,turtle,car}
IPHONE=${IPHONE:-$REPO/data/iphone}        # $IPHONE/paper-windmill (SoM's processed iPhone data)
PY=${PY:-python}                           # som_train env: training, analysis, editing, metrics
PRE=${PRE:-$PY}                            # som env: preprocessing (DROID-SLAM needs torch 2.2)
GPU=${GPU:-0}
OUT=${OUT:-$REPO/outputs}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$REPO"

log() { echo "=== $* $(date '+%F %T')"; }
run() { log "RUN $*"; "$@" || { log "FAILED: $*"; exit 1; }; }

# video_cfg <yoga2|turtle|car>: sets the per-video settings used in the report.
#   PARTS / EDITS / EDIT_ARGS: which bones are the head, arm, flippers, doors... and the edits rendered.
#   The bone ids are those of OUR discovered bones. A new run discovers bones with different ids:
#   look at $OUT/<video>_ours/videos/unify_epoch_0400/{legend.txt,frame_*.png} and set PARTS_<video>.
video_cfg() {
  V=$1
  SEQ=$1
  ROOT=$SOM_DATA/$1
  [ -d "$ROOT/images/$SEQ" ] || { echo "no frames in $ROOT/images/$SEQ (run scripts/prepare_data.py)"; exit 1; }
  N=$(ls "$ROOT/images/$SEQ" | wc -l)
  SPE=$(( (N + 7) / 8 ))              # steps per epoch at batch size 8
  START=$(( 4000 / SPE + 10 ))        # bone/joint terms start ~10 epochs after densification stops (step 4000)
  DATA="data:custom --data.data-dir $ROOT --data.res $SEQ --data.camera-type droid_recon"
  case $1 in
    yoga2)
      WH="400 432"; STATIC=0; STAB="150 200 250 300 350 400 450 500"
      PARTS=${PARTS_yoga2:-"head=1 arm=3 torso=0 legs=4"}
      EDITS="isolate_arm delay_legs freeze_head freeze_arm delay_arm"
      EDIT_ARGS="--min-bone-points 1" ;;
    turtle)
      WH="720 344"; STATIC=1; STAB="250 300 350 400 450 500"
      PARTS=${PARTS_turtle:-"shell=0 left_flipper=2 right_flipper=3"}
      EDITS="delay_left_flipper freeze_right_flipper isolate_left_flipper speed_right_flipper"
      EDIT_ARGS="--delay 48 --delay-wrap --speed 2.0 --min-bone-points 150" ;;
    car)
      WH="504 552"; STATIC=1; STAB="300 350 400 450 500"
      PARTS=${PARTS_car:-"body=1 left_door=57 right_door=50"}
      EDITS="delay_right_door freeze_right_door speed_left_door"
      EDIT_ARGS="--delay 46 --delay-wrap --freeze-frame 45 --speed 2.0 --min-bone-points 150" ;;
    *) echo "unknown video $1 (yoga2 | turtle | car)"; exit 1 ;;
  esac
}

# unify <run> <epoch, 4 digits>: Stage 2 bone discovery on one checkpoint
#   -> $OUT/<run>/videos/unify_epoch_<epoch>/{labels.npz,report.txt,legend.txt,bones.mp4}
unify() {
  log "UNIFY $1 $2" >&2
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/split_bones_by_motion.py --work-dir "$OUT/$1" \
    --ckpt "$OUT/$1/checkpoints/epoch_$2.ckpt" --mode unify --merge-factor 2.0 \
    --out-name "unify_epoch_$2" > "$OUT/$1/videos/unify_epoch_$2.log" 2>&1 || { log "FAILED unify $1 $2"; exit 1; }
  grep '^MOTION' "$OUT/$1/videos/unify_epoch_$2/report.txt"
}

# analysis <run>: rigidity / bone / joint statistics of the last checkpoint -> $OUT/<run>/analysis.txt
analysis() {
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/analyze_motion_structure.py --ckpt "$OUT/$1/checkpoints/last.ckpt" \
    --out "$OUT/$1/analysis" --prior.joint-start-epoch 0 > "$OUT/$1/analysis.txt" 2>&1
  log "ANALYSIS $1 exit=$?"
}
