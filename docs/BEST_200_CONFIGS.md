# 200/类 最佳训练配置记录

更新时间：2026-11-30
代码：`RMPDA-Net v1.3-paper-clean`
协议：源域 200/类，单模型，`P2_ALPHA=0`，`ADAPTIVE_SMOOTH=1`，`final_tta=true`，目标 GT 仅评估。

## 1. Pavia（PaviaU → PaviaC）

| 项 | 值 |
|---|---|
| 开关 | `PAVIA_BEST=1` |
| patch | 5 × 5 |
| epochs | 100 |
| 源域采样 | 200/类 |
| 伪标签 | history（`use_probability_history=True`） |
| 蒸馏 | **开，`distill_w=0.5`**（源监督 MS/S2 光谱专家 teacher） |
| pool center / alpha logit | 3 / -4.0 |
| lr / batch | 1e-3 / 128 |
| 最佳 seed | **1241** |
| 最佳 OA / AA / Kappa | **90.63 / 89.91 / 0.8871** |
| 命令 | `bash run_pavia_200.sh 1241` |

## 2. Houston（Houston13 → Houston18）

| 项 | 值 |
|---|---|
| 开关 | `HOUSTON_BEST=1` |
| patch | 7 × 7 |
| epochs | 50 |
| 源域采样 | 200/类 |
| 伪标签 | history |
| 蒸馏 | 关（`distill_w=0.0`） |
| pool center / alpha logit | 5 / -4.0 |
| lr / batch | 1e-3 / 128 |
| 最佳 seed | **1249** |
| 最佳 OA / AA / Kappa | **80.88 / 79.51 / 0.7022** |
| 5 seed 均值 ± std | 80.45 ± 0.35 / 80.31 ± 0.65 / 0.697 ± 0.004 |
| 命令 | `bash run_houston_200.sh 1249` |

## 3. HyRANK（Dioni → Loukia）

| 项 | 值 |
|---|---|
| 开关 | `HYRANK_BEST=1` |
| patch | 5 × 5 |
| epochs | 50 |
| 源域采样 | 200/类 |
| 伪标签 | history |
| 蒸馏 | **开，默认 `distill_w=0.5`**（2026-11-30 起改为默认开启） |
| pool center / alpha logit | 3 / -4.0 |
| lr / batch | 1e-3 / 128 |
| 最佳 seed | **1243** |
| 最佳 OA / AA / Kappa | **65.88 / 59.01 / 0.5759** |
| 5 seed 均值 ± std | 62.80 ± 3.05 / 58.07 ± 2.21 / 0.542 ± 0.032 |
| 命令 | `bash run_hyrank_200.sh 1243` |

## 4. 蒸馏说明

- Pavia：`make_distill_teacher.py` 用源标签训练 MS/S2 光谱专家，teacher 概率蒸馏进主模型（训练时，非推理期融合）。
- HyRANK：教师来自历史蒸馏 checkpoint 的 `_distill_prob`，`teacher_hyrank_s{seed}_ckpt.npz`。
- Houston：不加蒸馏（实测蒸馏会降低约 2 分）。

## 5. 变更记录

| 日期 | 改动 |
|---|---|
| 2026-11-30 | `BEST_PROFILES["hyrank"]["distill_w"]` 由 0.0 改为 **0.5**；`run_hyrank_200.sh` 增加 teacher 生成（`teacher_hyrank_s{seed}.npz`，由 HYRANK_BEST profile 自动加载） |
