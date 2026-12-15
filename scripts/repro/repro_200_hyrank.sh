#!/bin/bash
# Exact reproduction: HyRANK 200/class, CURRENT pseudo labels, no distillation, P2=0.
# This recipe needs the pre-cleanup code (commit 48c99f4) because the "current"
# pseudo-label path was removed later.
#
# Usage:
#   export OLD_CODE=/path/to/checkout-at-48c99f4
#   export HYR_PATH=/path/to/HyRANK
#   bash scripts/repro/repro_200_hyrank.sh
set -euo pipefail
OLD_CODE=${OLD_CODE:?export OLD_CODE=/path/to/checkout-at-48c99f4}
HYR=${HYR_PATH:?export HYR_PATH=/path/to/HyRANK}
PY=${PY:-python}
SEEDS=${SEEDS:-"1239"}
GPU=${GPU:-0}
cd "$OLD_CODE"
export CUDA_VISIBLE_DEVICES=$GPU
LOG=logs/repro_200_hyrank
mkdir -p "$LOG"

if ! grep -q "def current_pseudo_batch" core/memory.py; then
    echo "ERROR: OLD_CODE does not contain the 'current' pseudo-label path (need commit 48c99f4)." >&2
    exit 1
fi

CFG=datasets/hyrank/config.yaml
cp -f "$CFG" "$LOG/config.yaml.orig"
restore() { cp -f "$LOG/config.yaml.orig" "$CFG"; }
trap restore EXIT

# Historical run configuration (differs from the cleaned default config).
sed -i 's/source_samples_per_class: 180/source_samples_per_class: 200/' "$CFG"
sed -i 's/pool_alpha_logit: -3.5/pool_alpha_logit: -4.0/' "$CFG"
sed -i 's/pseudo_mode: history/pseudo_mode: current/' "$CFG"

for S in $SEEDS; do
    tag="repro_hyrank_200_s${S}"
    echo "[hyrank] train $tag"
    $PY -u ablate_4rows.py --dataset hyrank --seed "$S" --gpu 0 --num_workers 2 \
        --abl-drse 1 --abl-rgrat 1 --abl-pool guided --abl-fusion bidirectional \
        --abl-rtml 1 --abl-history 0 \
        --tag "$tag" > "$LOG/${tag}.log" 2>&1
    base="results_ablation_clean/hyrank/${tag}_seed${S}"
    env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 P2_ALPHA=0 \
        TENT=0 MARGIN_MATCH=0 PAIR_BIAS=0 MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
        $PY -u scripts/final_eval_locked.py --checkpoint "$base/selected_model.pt" \
        --data-path "$HYR" --output "$base/adapt.json" --sliding --confirm-final-eval \
        > "$LOG/${tag}_eval.log" 2>&1
    $PY -c "import json;m=json.load(open('$base/adapt.json'))['metrics'];print('hyrank seed $S OA=%.2f AA=%.2f Kappa=%.4f'%(m['OA'],m['AA'],m['Kappa']))"
done
