#!/bin/bash
# Reproduce the current best Pavia pipeline (strict UDA protocol, 180/class).
#
# Results (seed1237): v8.3 base 87.32 -> MS(3/5/7)+S2 spectral heads 88.73
# 3-seed mean with spectral heads: 88.79 (88.73 / 88.95 / 88.70).
#
# Usage:
#   export PAV_PATH=/path/to/Pavia
#   bash run_pavia_best.sh <seed> [gpu]
#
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
TAG="pavia_adopted_s${SEED}"

echo "==== stage1: v8.3 UDA training (180/class, 50 epochs) ===="
$PY -u ablate_4rows.py --dataset pavia --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1 \
  --tag "$TAG"

BASE="results_ablation_clean/pavia/${TAG}_seed${SEED}"

echo "==== strict evaluation (full-image prediction + adaptive Gaussian smooth) ===="
env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 MARGIN_MATCH=0 PAIR_BIAS=0 \
  TENT=0 P2_ALPHA=0 MAJORITY_K=0 ADAPTIVE_SMOOTH=1 PSEUDO_MODE_OVERRIDE=history \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$PAV_PATH" --output "$BASE/adapt.json" \
  --sliding --confirm-final-eval

echo "==== best result: spectral-head sequential fusion (MS eta .4 -> S2 eta .2) ===="
$PY -u scripts/pavia_eval_seq.py --ckpt "$BASE/selected_model.pt" \
  --seed "$SEED" --spc 180 --out "$BASE/seq_fusion.jsonl"
