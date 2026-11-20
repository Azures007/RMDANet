# 有效模块表（v8.3 / v8.4-clean 代码的真实机制）

> 本文档回答一个问题：**论文里能写什么、不能写什么**。
> 凡未在此表列出的"模块/损失/开关"，在当前离线代码中要么不存在，要么是 no-op（不参与训练目标）。

## 1. 训练损失（11 项，代码实际计算）

| 组别 | 项 | 权重 | 代码位置 |
|---|---|---|---|
| L_sup | 源域交叉熵（source CE） | 1.0 | `core/trainer.py` |
| L_sup | PRAT 风格迁移源视图 CE | 1.0 | 同上（`prat_styled_ce`） |
| L_sup | 光谱辅助 CE（中心光谱分支） | 0.06 | 同上（`spectral_aux_ce`） |
| L_align | 源特征度量对齐（hard-negative hinge） | 0.055 | 同上（`source_metric`） |
| L_align | CCA 类条件原型对齐 | 0.5 | 同上（`cca`） |
| L_align | CORAL 二阶对齐 | 0.3 | 同上（`coral`） |
| L_align | LMMD 类条件均值对齐 | 0.3 | 同上（`lmmd`） |
| L_cons | 源/风格化源一致性（配对） | 0.08 | 同上（`style_pair`） |
| L_cons | 尺度权重互信息正则 | 0.01 | 同上（`scale_mi`） |
| L_cons | EMA teacher 软一致性 | 0.12 | 同上（`teacher_soft`） |
| L_self | 目标伪标签 CE（可靠性加权） | 0.38 | 同上（`pseudo_ce`） |

> 权重来源说明：11 项损失的实际权重由 `datasets/*/config.yaml` 提供；parser 中
> `lambda_cca/lambda_coral/lambda_lmmd` 默认 0，三个正式数据集 config 均显式设为 0.5/0.3/0.3，
> 训练启动时若发现权重为 0 会打印 `[config][WARN] alignment losses disabled`。

## 2. 网络结构（代码实际存在并生效）

| 组件 | 说明 |
|---|---|
| 3D 卷积前段（LocalSpectralSpatialEncoder） | 光谱-空间联合卷积 + 残差，输出 64 通道 |
| 2D 残差主干（ResidualBlock2D ×3） | 64→96→128→128 |
| MicroASPP + 中心引导池化（CenterGuidedPooling） | 4 分支空洞卷积 + 三路门控池化（残差式） |
| 光谱形状分支（CenterSpectralShapeEncoder） | 原始光谱 + 一阶/二阶差分 1D 卷积 |
| 双向可靠性融合（SpectralReliabilityFusion） | 按分支一致性/置信度门控融合，**不是可学习 gate MLP** |
| 共享余弦分类器（CosineClassifier） | **128** 维特征 → 类别 logits（checkpoint 实测 `classifier.weight: [7,128]`） |

## 3. 原型相关（能写/不能写的边界）

| 实际用途 | 可以写 |
|---|---|
| 源/目标类原型用于目标域概率精化（`memory.refine_probabilities`） | ✅ "利用源域与目标域类原型辅助目标域概率修正" |
| 类原型用于伪标签可靠性/稳定性判断 | ✅ "原型用于伪标签可靠性判断" |
| 独立"原型对齐损失" | ❌ **不存在**（v7.3 移除，v8.4 清理删除残留函数与开关） |

## 4. 推理与评估（默认行为）

| 项 | 默认 |
|---|---|
| 预测 | 单视图、**全部有效目标像元**（`SLIDING_RADIUS=0` + `--sliding`） |
| 平滑 | `ADAPTIVE_SMOOTH=1`：全图概率图 Gaussian 平滑；σ 由 `gsd_m × patch` 的**固定经验规则**给出（Pavia 3 / Houston 2 / HyRANK 0）。`gsd_m` 是 config 常量，60/20 为开发期经目标 OA 调定的常量，见 `docs/HYPERPARAM_SELECTION.md` |
| 温度 | `EVAL_TEMPERATURE=1.0` |
| EM 先验 | 关闭（`P2_ALPHA=0`） |
| 后处理 | guided filter / margin match / pair bias / majority / TENT 默认全关 |
| 目标 GT | 只在预测固化后读取用于评分 |

## 5. 历史开关 = no-op（**不可写入论文**）

| 开关 | 状态 | 说明 |
|---|---|---|
| `use_guard` | 已废弃 | guard 模型从未被 `run_epoch()` 使用（整段死链已删） |
| `use_confusion_loss` | 已废弃 | 总损失中没有混淆损失项 |
| `use_time_score` / `use_feature_score` | 已废弃 | memory 固定使用 3 可靠性分量 |
| `use_spatial_reliability` | 已废弃 | 空间分量恒开，开关无意义 |
| `use_view_score` | 已废弃 | view 一致性分量恒开 |
| `prototype_align_flag` | 已废弃 | 独立原型对齐损失 v7.3 移除，仅打印 deprecated |
| `balance_weight_flag` / `lambda_center_pair` / `lambda_scale_pair` / `prototype_temperature` / `anchor_freeze_epoch` / `prototype_weight` / `prototype_confidence` | 已删除 | 代码中无任何读取或读取后无效果 |

> 实现保证：这些开关即使被 config/CLI 传入，也会被中和并记录在
> `run_config.json` 的 `noop_switches_requested` 字段，同时打印 `[deprecated] ... IGNORED`。

## 6. 实验开关总表

全部环境变量（167 个）见 [`docs/ENV_FLAGS.md`](ENV_FLAGS.md)，含默认值与读取位置；未在文档出现的已标注。

## 7. 实验性模块（默认关闭，不计入论文）

| 模块 | 开关 | 状态 |
|---|---|---|
| BDTA（边界感知拓扑对齐） | `BDTA_W`（默认 0） | 已实现并做过 Pavia 单 seed 验证（W=0.1 与 W=0.3）：基座 87.49/87.24、光谱头融合 88.53/88.41，均不高于基线（87.32/88.73）且随权重增大而下降 → **不采用，默认关闭** |
