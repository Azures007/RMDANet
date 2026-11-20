#!/bin/bash
# Strict-baseline pipeline: stage1 training only, strict evaluation
#   - train: v8.3 (11 losses)
#   - eval : predict ALL valid target pixels (no target GT mask),
#            single-view full-image inference + adaptive Gaussian smoothing
#            (no guided filter / prior matching / TENT / pair bias / majority).
#
# Usage:  export PAV_PATH=/path/to/Pavia ; bash run_strict_baseline.sh <seed> [gpu]
set -e
SEED=${1:?usage: bash run_strict_baseline.sh <seed> [gpu]}
GPU=${2:-0}
PAV_PATH=${PAV_PATH:?please export PAV_PATH to the Pavia dataset directory}
PY=${PY:-python}
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=$GPU
export PSEUDO_MODE_OVERRIDE=history
export DRSE_ALPHA_LOGIT=-4.0
TAG="pavia_strict_s${SEED}"
$PY -u ablate_4rows.py --dataset pavia --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1 \
  --tag "$TAG"
BASE="results_ablation_clean/pavia/${TAG}_seed${SEED}"
env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 MARGIN_MATCH=0 PAIR_BIAS=0 TENT=0 \
  ADAPTIVE_SMOOTH=1 PSEUDO_MODE_OVERRIDE=history \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$PAV_PATH" --output "$BASE/strict_final.json" \
  --sliding --confirm-final-eval
