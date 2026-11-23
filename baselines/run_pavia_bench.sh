#!/usr/bin/env bash
# Pavia UDA baseline comparison under the RMPDA-Net protocol.
#   source: PaviaU (200 labelled samples per class, patch 5)
#   target: PaviaC (30000 unlabelled patches for training)
#   50 epochs x 40 steps = 2000 updates, batch 128, lr 1e-3, L2 normalization
#   evaluation: same as the main model (all image-valid pixels predicted, then
#   adaptive Gaussian smoothing, GT opened only for scoring)
set -uo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA=${PAV_PATH:?please export PAV_PATH to the Pavia dataset directory}
PY=${PY:-python}
SEED=${1:-1237}
OUT=results_benchmark
mkdir -p "$OUT/logs"

for M in dan dann jan; do
  echo "===== $M ====="
  "$PY" -u "baselines/${M}.py" \
    --dataset pavia --seed "$SEED" \
    --epochs 50 --steps-per-epoch 40 --batch-size 128 \
    --source-per-class 200 --lr 1e-3 --out-root "$OUT" \
    2>&1 | tee "$OUT/logs/${M}_seed${SEED}.log"
done

"$PY" -u baselines/aggregate.py --dataset pavia --seed "$SEED" --out-root "$OUT"
