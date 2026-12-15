#!/bin/bash
# Exact reproduction: Pavia 200/class, history, distillation, P2=0.
# Requires: current repo (>= commit with P2 default 0), PAV_PATH.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-python}
PAV=${PAV_PATH:?export PAV_PATH=/path/to/Pavia}
SEEDS=${SEEDS:-"1237 1239 1241"}
GPU=${GPU:-0}
LOG=logs/repro_200_pavia
mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=$GPU

for S in $SEEDS; do
    TEACHER="teacher_pavia_s${S}.npz"
    if [ ! -f "$TEACHER" ]; then
        echo "[pavia] teacher s${S}"
        $PY -u scripts/make_distill_teacher.py --dataset pavia --data-path "$PAV" \
            --seed "$S" --spc 200 --pct 0 --out "$TEACHER" > "$LOG/teacher_s${S}.log" 2>&1
    fi
    tag="repro_pavia_200_s${S}"
    echo "[pavia] train $tag"
    env PAVIA_BEST=1 $PY -u ablate_4rows.py --dataset pavia --seed "$S" --gpu 0 --num_workers 2 \
        --abl-drse 1 --abl-rgrat 1 --abl-pool guided --abl-fusion bidirectional --abl-rmpm 1 \
        --tag "$tag" > "$LOG/${tag}.log" 2>&1
    base="results_ablation_clean/pavia/${tag}_seed${S}"
    env SLIDING_RADIUS=0 EVAL_TEMPERATURE=1.0 GUIDED_FILTER=0 P2_ALPHA=0 \
        MAJORITY_K=0 ADAPTIVE_SMOOTH=1 \
        $PY -u scripts/final_eval_locked.py --checkpoint "$base/selected_model.pt" \
        --data-path "$PAV" --output "$base/adapt.json" --sliding --confirm-final-eval \
        > "$LOG/${tag}_eval.log" 2>&1
    $PY -c "import json;m=json.load(open('$base/adapt.json'))['metrics'];print('pavia seed $S OA=%.2f AA=%.2f'%(m['OA'],m['AA']))"
done
