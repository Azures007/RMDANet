#!/bin/bash
# Reproduce the current best Pavia result:
#   200/class + PAVIA_BEST profile (patch5/center3, 100 epochs, spectral-expert
#   distillation, pseudo_mode=history).  Single model: inference uses RMPDA-Net only.
# Usage:
#   export PAV_PATH=/path/to/Pavia
#   bash run_pavia_200.sh 1241        # -> OA 89.61 (AA 89.18); 19-seed mean 88.81 +- 0.60
set -e
SEED=${1:?usage: bash run_pavia_200.sh <seed> [gpu]}
GPU=${2:-0}
PAV_PATH=${PAV_PATH:?please export PAV_PATH to the Pavia dataset directory}
PY=${PY:-python}
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=$GPU

TEACHER="teacher_pavia_s${SEED}.npz"
echo "==== teacher: source-supervised MS/S2 spectral experts (200/class) ===="
$PY -u scripts/make_distill_teacher.py --dataset pavia --data-path "$PAV_PATH" \
  --seed "$SEED" --spc 200 --pct 0 --out "$TEACHER"

TAG="pavia_200_seed${SEED}"
echo "==== train: PAVIA_BEST profile ===="
PAVIA_BEST=1 \
$PY -u ablate_4rows.py --dataset pavia --seed "$SEED" --gpu 0 --num_workers 2 \
  --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rmpm 1 --tag "$TAG"

BASE="results_ablation_clean/pavia/${TAG}_seed${SEED}"
echo "==== single-model evaluation (full image, adaptive smooth) ===="
env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 MARGIN_MATCH=0 PAIR_BIAS=0 \
  TENT=0 P2_ALPHA=0 MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
  $PY -u scripts/final_eval_locked.py --checkpoint "$BASE/selected_model.pt" \
  --data-path "$PAV_PATH" --output "$BASE/adapt.json" --sliding --confirm-final-eval
