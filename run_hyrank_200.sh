#!/bin/bash
# Reproduce HyRANK: HYRANK_BEST profile (patch 5, 200/class, 50 epochs,
# history pseudo labels, spectral-expert distillation 0.5).  Single model.
# Usage:
#   export HYR_PATH=/path/to/HyRANK
#   bash run_hyrank_200.sh <seed> [gpu]
set -e
SEED=${1:?usage: bash run_hyrank_200.sh <seed> [gpu]}
GPU=${2:-0}
HYR_PATH=${HYR_PATH:?please export HYR_PATH to the HyRANK dataset directory}
PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=$GPU

TEACHER="teacher_hyrank_s${SEED}.npz"
echo "==== teacher: source-supervised MS/S2 spectral experts (200/class) ===="
$PY -u scripts/make_distill_teacher.py --dataset hyrank --data-path "$HYR_PATH" \
  --seed "$SEED" --spc 200 --pct 0 --out "$TEACHER"

TAG="hyrank_200"
BASE="results_ablation_clean/hyrank/${TAG}_seed${SEED}"
rm -rf "$BASE"

echo "==== train: HYRANK_BEST profile (history + distillation 0.5) ===="
DISTILL_TEACHER="$PWD/$TEACHER" DISTILL_W=0.5 HYRANK_BEST=1 \
$PY -u ablate_4rows.py --dataset hyrank --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-rgrat 1 --abl-pool guided --abl-fusion bidirectional --abl-rmpm 1 --tag "$TAG"

echo "==== single-model evaluation (full image, adaptive smooth) ===="
env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 \
  P2_ALPHA=0 MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$HYR_PATH" --output "$BASE/adapt.json" --sliding --confirm-final-eval
