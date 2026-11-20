# RMDANet v8.3 / v8.4-clean — 跨场景高光谱无监督域自适应（HSI UDA）

仓库：`RMDANet最新版`（git 分支 `feat/loss-families`）
版本基线：**v8.3-adaptive-smooth**（11 项损失 + 全图自适应平滑推理）
本 README 对应提交：以 `git describe --tags --always` 的输出为准（v8.4-clean 之后的工作树）

> 论文口径以 [`docs/EFFECTIVE_MODULES.md`](docs/EFFECTIVE_MODULES.md) 为准（哪些损失/模块真实存在）；
> 超参数选择披露见 [`docs/HYPERPARAM_SELECTION.md`](docs/HYPERPARAM_SELECTION.md)；
> 全部环境变量见 [`docs/ENV_FLAGS.md`](docs/ENV_FLAGS.md)。

## 1. 结果（严格无监督协议：目标 GT 只在预测固化后评分）

| 数据集 | 配置 | OA | AA | Kappa | 种子 |
|---|---|---|---|---|---|
| **Pavia** | 180/类 + MS→S2 光谱头顺序融合 | **88.79**（88.73/88.95/88.70） | — | — | 3 seed |
| Pavia | 180/类 基座（无光谱头） | 86.56（87.32/86.02/86.34） | 84.80 | 0.8471 | 3 seed |
| Pavia | 360/类 + 顺序融合（超预算参考） | 89.47 | 88.55 | — | seed1237 |
| **Houston** | 基座（自适应 σ=2） | **80.73** | 80.86 | 0.7006 | seed1237 |
| **HyRANK** | 基座（center=3，current 伪标签） | **62.63** | 64.67 | 0.5530 | seed1237 |

完整逐 seed 记录与协议说明见 [`results/RESULTS.md`](results/RESULTS.md)。

## 2. 正式运行入口（只保留一套）

| 步骤 | 入口 | 说明 |
|---|---|---|
| 训练（UDA） | `python -u ablate_4rows.py --dataset pavia --seed 1237 --gpu 0 --num_workers 2 --abl-drse 1 --abl-prat 1 --abl-pool guided --abl-fusion bidirectional --abl-rtml 1 --tag pavia_adopted_s1237` | 三数据集通用；伪标签路径由 `datasets/*/config.yaml` 的 `pseudo_mode` 决定 |
| 严格评估 | `python -u scripts/final_eval_locked.py --checkpoint <ckpt> --data-path <dataset_dir> --output <out.json> --sliding --confirm-final-eval` | **必须带 `--sliding`**（全图概率图 + 自适应平滑） |
| Pavia 最优结果 | `python -u scripts/pavia_eval_seq.py --ckpt <ckpt> --seed 1237 --spc 180 --out <out.jsonl>` | MS(3/5/7) η=0.4 → S2 η=0.2 顺序融合 |

一键复现：`bash run_pavia_best.sh 1237 0`（需 `export PAV_PATH=<Pavia目录>`）。

其他历史实验入口已归入 [`legacy/`](legacy/README.md) 与 `scripts/experimental/`，仅作追溯保留，不作为论文复现入口。

## 3. 数据

| 数据集 | 源→目标 | 类别 | patch | 说明 |
|---|---|---|---|---|
| Pavia | PaviaU→PaviaC | 7 | 7 | 标准 7 类公共子集（去掉 Gravel / Painted metal），映射表见 [`docs/CLASS_MAPPING.md`](docs/CLASS_MAPPING.md) |
| Houston | Houston13→Houston18 | 7 | 7 | 180/类 |
| HyRANK | Dioni→Loukia | 12 | 5 | 数据下载需自行申请（Hyperion 影像） |

数据目录通过 `--data-path` 传入，仓库不含原始影像与 GT。

## 4. 环境

```bash
python 3.10+（本仓库在 Python 3.12 上验证）
pip install -r requirements.txt
```
实测环境（服务器）：`torch 2.8.0+cu128`、`numpy 2.5.5`、`scipy 1.14.1`、`scikit-learn 1.8.0`、`scikit-image 0.24.0`、`pyyaml 6.0.2`。

## 5. 协议与合规声明

- 训练/伪标签/后处理**不使用目标域标签**（`target_gt_mix_ratio: 0.0`、`use_gt_target_mask: false`）；
- 目标 GT 仅在 `final_eval_locked.py` 中、预测固化后读取用于算指标；
- 预测**全部有效目标像元**（不按 GT 掩码抽样）；
- **超参数在目标基准场景上以 OA 选定**（patch、伪标签路径、损失权重、融合参数、平滑参数、光谱头 η），论文需如实披露，详见 `docs/HYPERPARAM_SELECTION.md`；
- TENT / AdaBN / prior-calibration 等可选评估路径默认关闭；TENT/AdaBN 若启用也使用**无标签**全图像元，prior-calibration 仅允许在 `--sliding` 下运行。

## 6. 目录

```text
core/        模型、训练循环、可靠性记忆、数据管线
scripts/     评估与实验脚本（final_eval_locked.py 为正式评估入口）
datasets/    三个数据集的配置（类别数、patch、损失权重、伪标签路径）
tests/       协议/配置/评估保护测试
docs/        有效模块表、超参数披露、类别映射、环境变量表、消融记录
results/     已报告结果的完整记录
```

## 7. 引用与致谢

本实现参考并复现了 TAPDA（teacher-anchored prototype DA）与 HybridSN 式 3D 前段的思路；对比方法的实现位于 `baselines/`。
