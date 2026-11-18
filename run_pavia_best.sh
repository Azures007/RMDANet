#!/bin/bash
# Reproduce the best Pavia results (single seed):
#   seed 1237 -> 91.38 / 90.98 ; seed 1239 -> 90.38 ; seed 1251 -> 90.14 (same pipeline)
#
# Usage:
#   bash run_pavia_best.sh <seed> [gpu]
# Example:
#   bash run_pavia_best.sh 1237 0
#
# Pipeline:
#   1) stage1: v7.6 training (11 loss terms, P4 prototype filter)
#   2) stage2: SLIC pseudo-label refinement + 8-epoch fine-tune (reads stage1 checkpoint)
#   3) eval:   radius-3 sliding (49 views) + guided filter + prior calibration
#              + pair bias + majority filter k=3
set -e
SEED=${1:?usage: bash run_pavia_best.sh <seed> [gpu]}
GPU=${2:-0}
PAV_PATH=${PAV_PATH:?please export PAV_PATH to the Pavia dataset directory}
PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

export CUDA_VISIBLE_DEVICES=$GPU
export PSEUDO_MODE_OVERRIDE=history
export DRSE_ALPHA_LOGIT=-4.0
TAG="pavia_best_s${SEED}"

echo "==== stage1 (seed=$SEED) ===="
$PY -u ablate_4rows.py --dataset pavia --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1 \
  --tag "$TAG"

BASE="results_ablation_clean/pavia/${TAG}_seed${SEED}"
echo "==== stage2 SLIC (segments=3000, conf=0.80, 8 epochs, cap=1500) ===="
$PY -u scripts/stage2_selftrain.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$PAV_PATH" --output "$BASE/slic.pt" \
  --epochs 8 --steps 200 --lr 0.0001 --lambda-target 0.5 \
  --conf 0.95 --margin 0.10 --cap-per-class 1500 \
  --slic --slic-segments 3000 --slic-conf 0.80 --confirm-final-eval

echo "==== evaluation (best protocol) ===="
env SLIDING_RADIUS=3 GUIDED_FILTER=1 GF_GUIDE=pc1 GF_RADIUS=10 GF_EPS=0.04 \
  MARGIN_MATCH=1 PAIR_BIAS=1 PAIR_ETA=0.3 PAIR_ITERS=10 MAJORITY_K=3 \
  PSEUDO_MODE_OVERRIDE=history \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/slic.pt" \
  --data-path "$PAV_PATH" --output "$BASE/final.json" \
  --sliding --confirm-final-eval
