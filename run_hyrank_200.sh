#!/bin/bash
# Reproduce the current best HyRANK result:
#   200/class source labels + patch5/current + spectral-expert distillation + 50 epochs.
# Usage:
#   export HYR_PATH=/path/to/HyRANK
#   bash run_hyrank_200.sh 1239        # seed1237/1239/1241 -> 60.78/62.32/59.42
set -e
SEED=${1:?usage: bash run_hyrank_200.sh <seed> [gpu]}
GPU=${2:-0}
HYR_PATH=${HYR_PATH:?please export HYR_PATH to the HyRANK dataset directory}
PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=$GPU
export DRSE_ALPHA_LOGIT=-4.0

TEACHER="teacher_hyrank_s${SEED}.npz"
echo "==== teacher: source-supervised MS/S2 spectral experts (200/class) ===="
$PY -u scripts/make_distill_teacher.py --dataset hyrank --data-path "$HYR_PATH" \
  --seed "$SEED" --spc 200 --out "$TEACHER"

TAG="hyrank_200_seed${SEED}"
echo "==== train: patch5/current + 50 epochs + distillation ===="
SOURCE_SPC=200 DISTILL_TEACHER="$TEACHER" DISTILL_W=0.5 \
$PY -u ablate_4rows.py --dataset hyrank --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1 --tag "$TAG"

BASE="results_ablation_clean/hyrank/${TAG}_seed${SEED}"
echo "==== evaluation (full image, adaptive smooth) ===="
env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 MARGIN_MATCH=0 PAIR_BIAS=0 \
  TENT=0 P2_ALPHA=0 MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$HYR_PATH" --output "$BASE/adapt.json" --sliding --confirm-final-eval
