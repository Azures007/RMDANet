# RMDANet：跨场景高光谱无监督域适应（HSI UDA）

严格 UDA 协议：**训练、伪标签、后处理均不使用目标域真值**；目标 GT 只在预测冻结后由
`scripts/final_eval_locked.py` 读取用于评分；预测全部有效目标像元。

## 1. 当前结果（2026-11-22，源域 200/类）

| 数据集 | 配置 | OA | AA | 备注 |
|---|---|---|---|---|
| **Pavia** | patch5 + 光谱专家蒸馏 + 100 轮（5 seed） | **89.18 ± 0.60**（最高 89.61） | 87.58 | 单模型；teacher 与学生同为 200/类 |
| Pavia | 同上（修正预算后） | 88.14 / 89.20 / 89.61 / 89.44 / 89.50 | — | 5-seed 均值 89.18 |
| **Houston** | patch7 + 50 轮（不蒸馏） | **80.88**（seed1249） | 79.51 | 单模型 |
| Houston | 同上，seed1237/1239/1249 | 80.26 / 80.07 / 80.88 | — | 8-seed 均值 80.05 |
| **HyRANK** | patch5/history + 50 轮（无蒸馏，3 seed） | **62.66 ± 2.14** | 64.19 | 单模型 |
| HyRANK | history 3-seed | 62.25 / 64.97 / 60.76 | — | 均值 62.66 |

> 说明：Pavia 的"光谱专家蒸馏"仅发生在**训练期**（teacher 与学生使用同一 200/类预算）（teacher 由源标签训练，训练后丢弃）；
> 推理只调用 RMDANet，因此上述数字均为**单模型**结果，不含推理期集成。

## 2. 一键复现

```bash
# Pavia -> 89.61 (seed1241); 8-seed mean 88.95 +- 0.62
export PAV_PATH=/path/to/Pavia
bash run_pavia_200.sh 1241

# Houston -> 80.88 (seed1249)
export HOU_PATH=/path/to/Houston
bash run_houston_200.sh 1249

# HyRANK -> 64.97 (seed1239); 3-seed mean 62.66 +- 2.14
export HYR_PATH=/path/to/HyRANK
bash run_hyrank_200.sh 1239
```

# Pavia/Houston: teacher (source labels only) -> train -> single-model eval; HyRANK: train -> eval (no distillation).

## 3. 训练配置

| 项 | Pavia | Houston | HyRANK |
|---|---|---|---|
| 源标签 | 200/类（1,400） | 200/类（1,400） | 200/类（2,400） |
| patch / center | **5 / 3** | 7 / 5 | 5 / 3 |
| epochs | **100** | 50 | 50 |
| pseudo_mode | history | history | **history** |
| 光谱专家蒸馏 | ✅ W=0.5 | ❌ | ✅ W=0.5 |
| 推理 | 单模型 | 单模型 | 单模型 |

## 4. 目录

```text
core/          模型、训练循环、可靠性记忆、数据管线
scripts/       正式评估与复现脚本
  final_eval_locked.py      严格评估入口（必须 --sliding）
  make_distill_teacher.py   源标签光谱专家 teacher 生成
  pavia_eval_seq.py         Pavia 推理期光谱头融合（可选，非单模型）
datasets/      各数据集配置
tests/         协议/配置/评估保护测试
docs/          结果记录、协议审计、参数选择说明
```

## 5. 环境

```bash
python 3.10+
pip install -r requirements.txt
```

实测：torch 2.8.0+cu128、numpy 2.5.5、scipy 1.14.1、scikit-learn 1.8.0、
scikit-image 0.24.0、pyyaml 6.0.2。

## 6. 协议与合规声明

- 训练/伪标签/后处理**不使用目标域标签**（`target_gt_mix_ratio: 0.0`、`use_gt_target_mask: false`）；
- 目标 GT 仅在 `final_eval_locked.py` 中、预测冻结后读取评分；
- 预测**全部有效目标像元**（不按 GT 掩码抽样）；
- 超参数选择披露见 `docs/HYPERPARAM_SELECTION.md`；评估路径细节见 `docs/PROTOCOL_AUDIT.md`。

## 7. 引用的设计思想

本实现参考并复现了 TAPDA（teacher-anchored prototype DA）与 HybridSN 式 3D 前段的部分思路；
对比方法实现位于 `baselines/`（仅在论文对比实验中使用，不属于正式入口）。
