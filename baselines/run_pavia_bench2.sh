#!/usr/bin/env bash
# Pavia baseline comparison, second batch: MTLDA / CACL / UIPCL / PCDM / VCMoE.
# Same protocol as the first batch (200/class, patch 5, L2 normalization,
# adaptive-smoothing evaluation) so the numbers are directly comparable.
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

for M in mtlda cacl uipcl pcdm vcmoe; do
  echo "===== $M ====="
  "$PY" -u "baselines/${M}.py" \
    --dataset pavia --seed "$SEED" \
    --epochs 50 --steps-per-epoch 40 --batch-size 128 \
    --source-per-class 200 --lr 1e-3 --out-root "$OUT" \
    2>&1 | tee "$OUT/logs/${M}_seed${SEED}.log"
done

"$PY" -u baselines/aggregate.py --dataset pavia --seed "$SEED" --out-root "$OUT"
