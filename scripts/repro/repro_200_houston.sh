#!/bin/bash
# Exact reproduction: Houston 200/class, history, no distillation, P2=0.
# Requires: current repo, HOU_PATH.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
HOU=${HOU_PATH:?export HOU_PATH=/path/to/Houston}
SEEDS=${SEEDS:-"1237 1239 1241 1243 1245 1247 1249 1251"}
GPU=${GPU:-0}
LOG=logs/repro_200_houston
mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=$GPU

for S in $SEEDS; do
    tag="repro_houston_200_s${S}"
    echo "[houston] train $tag"
    env HOUSTON_BEST=1 $PY -u ablate_4rows.py --dataset houston --seed "$S" --gpu 0 --num_workers 2 \
        --abl-drse 1 --abl-rgrat 1 --abl-pool guided --abl-fusion bidirectional --abl-rmpm 1 \
        --tag "$tag" > "$LOG/${tag}.log" 2>&1
    base="results_ablation_clean/houston/${tag}_seed${S}"
    env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 P2_ALPHA=0 \
        MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
        $PY -u scripts/final_eval_locked.py --checkpoint "$base/selected_model.pt" \
        --data-path "$HOU" --output "$base/adapt.json" --sliding --confirm-final-eval \
        > "$LOG/${tag}_eval.log" 2>&1
    $PY -c "import json;m=json.load(open('$base/adapt.json'))['metrics'];print('houston seed $S OA=%.2f AA=%.2f'%(m['OA'],m['AA']))"
done
