# 环境变量开关（2026-11-22 起）

训练侧现在**只有 3 个开关**，每个数据集一个，对应各自准确率最高的配置：

| 开关 | 数据集 | 效果 |
|---|---|---|
| `PAVIA_BEST=1` | Pavia | patch 5 / center 3 / 100 epochs / 200 类 / pseudo=history / 光谱专家蒸馏 0.5 |
| `HOUSTON_BEST=1` | Houston | patch 7 / center 5 / 50 epochs / 200 类 / pseudo=history / 不蒸馏 |
| `HYRANK_BEST=1` | HyRANK | patch 5 / center 3 / 50 epochs / 200 类 / pseudo=history / 光谱专家蒸馏 0.5 |

规则：**最多只能设置一个**；不设置时完全按 `datasets/*/config.yaml` 运行。

## 原先的 9 个开关去哪了

这些数值已写进 `core/trainer.py` 的 `BEST_PROFILES` 表（不再作为独立环境变量）：

| 原开关 | 现在的位置 |
|---|---|
| `PATCH_SIZE_OVERRIDE` | `BEST_PROFILES[*]["patch_size"]` |
| `ABL_POOL_CENTER_SIZE` | `BEST_PROFILES[*]["pool_center_size"]` |
| `EPOCHS_OVERRIDE` | `BEST_PROFILES[*]["epochs"]` |
| `SOURCE_SPC` | `BEST_PROFILES[*]["source_samples_per_class"]` |
| `SOURCE_PCT` | 已删除（20% 实验不再走环境变量） |
| `PSEUDO_MODE_OVERRIDE` | `BEST_PROFILES[*]["pseudo_mode"]` |
| `NORMALIZE_MODE_OVERRIDE` | 已删除（由 `amplitude_channel` 决定） |
| `DISTILL_TEACHER` | 由约定文件名确定：`teacher_<dataset>_s<seed>.npz` |
| `DISTILL_W` | `BEST_PROFILES[*]["distill_w"]` |

一键脚本只设置这三个开关之一，例如：

```bash
PAVIA_BEST=1 python -u ablate_4rows.py --dataset pavia --seed 1241 ...
```

## 评估脚本

`scripts/final_eval_locked.py` 内部仍有少量评估期选项（如 `TENT`、`MARGIN_MATCH`、
`PAIR_BIAS`、`PAVIA_*` 后处理系数）。严格协议的默认值即为关闭/无后处理，
正式入口只需：

```bash
python -u scripts/final_eval_locked.py --checkpoint <ckpt> --data-path <dir> \
  --output <out.json> --sliding --confirm-final-eval
```
