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

## HyRANK (200/class, CURRENT pseudo labels, no distillation)

This recipe needs the pre-cleanup code (`48c99f4`), because the `current`
pseudo-label path no longer exists in the cleaned tree.

```bash
git worktree add /tmp/v7old 48c99f4            # in the original repository
export OLD_CODE=/tmp/v7old
export HYR_PATH=/path/to/HyRANK
bash scripts/repro/repro_200_hyrank.sh         # seed 1239
# expected: OA 64.97, AA 65.81, Kappa 0.5813
```

The script temporarily edits the old code's HyRANK config to the historical
values (`source_samples_per_class: 200`, `pool_alpha_logit: -4.0`,
`pseudo_mode: current`) and restores it on exit.

## Why these specific values matter

| dataset | budget | pseudo | distill | P2 |
|---|---|---|---|---|
| Pavia | 200 | history | yes (200-label teacher) | 0 |
| Houston | 200 | history | no | 0 |
| HyRANK | 200 | **current** | no | 0 |

The historical `prior_calib: True` field in old `adapt.json` files was
hard-coded metadata; the run scripts always passed `P2_ALPHA=0`.
