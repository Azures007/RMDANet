# Exact 200/class reproduction recipes

Settings shared by all three datasets: evaluation with `P2_ALPHA=0`,
sliding full-image prediction, GT opened only after predictions are frozen.

## Pavia (200/class, history, distillation)

```bash
export PAV_PATH=/path/to/Pavia
bash scripts/repro/repro_200_pavia.sh          # seeds 1237 1239 1241
# expected: 88.14 / 89.20 / 89.61
```

Teacher: `--spc 200 --pct 0` (same 1,400 labels as the student).

## Houston (200/class, history, no distillation)

```bash
export HOU_PATH=/path/to/Houston
bash scripts/repro/repro_200_houston.sh        # 8 seeds 1237..1251
# expected mean 80.05 +- 0.71
```

## HyRANK (200/class, history, distillation)

Use the top-level script `run_hyrank_200.sh` (the legacy
`scripts/repro/repro_200_hyrank.sh` targeted commit `48c99f4` and has been
removed).  It generates `teacher_hyrank_s<seed>.npz` with
`scripts/make_distill_teacher.py`; the `HYRANK_BEST` profile
(`distill_w=0.5`) loads it automatically.

```bash
export HYR_PATH=/path/to/HyRANK
bash run_hyrank_200.sh <seed>
```

## Why these specific values matter

| dataset | budget | pseudo | distill | P2 |
|---|---|---|---|---|
| Pavia | 200 | history | yes (200-label teacher) | 0 |
| Houston | 200 | history | no | 0 |
| HyRANK | 200 | history | yes (200-label teacher) | 0 |

The historical `prior_calib: True` field in old `adapt.json` files was
hard-coded metadata; the run scripts always passed `P2_ALPHA=0`.
