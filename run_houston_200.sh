#!/bin/bash
# Reproduce the current best Houston result:
#   200/class source labels + default config (patch7/history) + 50 epochs, NO distillation.
# Usage:
#   export HOU_PATH=/path/to/Houston
#   bash run_houston_200.sh 1249       # seed1237/1239/1241/1249 -> 80.26/80.07/79.37/80.88
set -e
SEED=${1:?usage: bash run_houston_200.sh <seed> [gpu]}
GPU=${2:-0}
HOU_PATH=${HOU_PATH:?please export HOU_PATH to the Houston dataset directory}
PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=$GPU
export DRSE_ALPHA_LOGIT=-4.0

TAG="houston_200_seed${SEED}"
echo "==== train: patch7 + 50 epochs, 200/class ===="
SOURCE_SPC=200 \
$PY -u ablate_4rows.py --dataset houston --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1 --tag "$TAG"

BASE="results_ablation_clean/houston/${TAG}_seed${SEED}"
echo "==== evaluation (full image, adaptive smooth) ===="
env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 MARGIN_MATCH=0 PAIR_BIAS=0 \
  TENT=0 P2_ALPHA=0 MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$HOU_PATH" --output "$BASE/adapt.json" --sliding --confirm-final-eval
