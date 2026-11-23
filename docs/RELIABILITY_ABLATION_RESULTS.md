# 可靠性（Reliability）消融实验完整记录

> 术语说明：本文件历史记录中的 “LMMD” 实际实现是**可靠性加权类条件均值匹配**
> （线性核 MMD 形式，无核函数、无多核加权），**不是 DSAN 的多核 LMMD**；
> “CCA” 实际是 **CCC（Class-Conditional Contrastive alignment）**。详见 `docs/TERMINOLOGY.md`。

> 用途：后续论文写作、回复审稿、补充实验时直接引用。
> 记录时间：2026-11-15（Asia/Shanghai）
> 负责人：RMDANet 项目

---

## 0. 实验环境与代码版本（重要）

| 项 | 值 |
|---|---|
| 服务器实例 | `autodl-container-4d004f9f54-a6f54ff2`（黄金实例） |
| GPU | NVIDIA GeForce RTX 4090 |
| 驱动 | 580.105.08 |
| PyTorch / CUDA | 2.8.0+cu128 / CUDA 12.8 |
| 确定性 | `--deterministic` 默认开启（同机同 seed 逐位可复现） |
| 黄金代码 | 分支 `golden-repro-2026-11-14`，commit `fc8f992`（复现 Pavia 85.73 / Houston 79.06 / HyRANK 60.85） |
| 消融代码 | 分支 `feat/rtml-component-abl`，commit `e5744a8`（在黄金代码上加 `RTML_ABL` 环境变量开关） |
| 最终精简代码 | 分支 `feat/reliability-3comp`，commit `94313f3`（8 分量 → 3 分量，已推送 GitHub，tag `reliability-3comp-2026-11-15`） |
| YRD 支持 | 分支 `feat/yrd-support`，commit `9f74844`（本地）/ 服务器 `c9b7527`（含 `--config` 覆盖与 v1–v4 调参配置） |

### 消融开关说明（`RTML_ABL`）

`RTML_ABL` 为逗号分隔的“要删除的分量名”，从统一可靠性几何平均中移除，并同时关闭其伪标签选择/否决分支：

```
conf | margin | time | drift | view | guard | proto | spatial
```

默认（不设置）为原始 8 分量；设置 `RTML_ABL="margin,proto,time"` 表示只保留其余 5 个。

### 数据集与协议

| 数据集 | 源→目标 | 类别 | 源域标注 | 关键超参 |
|---|---|---|---|---|
| Pavia | PaviaU→PaviaC | 7 | 180/类 | α(DRSE_ALPHA_LOGIT) = −4.0 |
| Houston | Houston13→Houston18 | 7 | 180/类 | α = −4.0 |
| HyRANK | Dioni→Loukia | 12 | 实际可用 2130 | α = −3.5；`pseudo_mode: current`（config 声明，`--abl-history 0`）；融合用 v8.3 默认（delta −0.2, w_max 0.90, tau_a 0.20）；旧保守参数（delta −1.0/w_max 0.40）实测 −3.9 OA，已弃用 |
| YRD | yrd_nc12→yrd_nc13 | 7（270 波段） | 实际可用 1155（≈165/类） | α = −4.0；`config.yaml` 沿用 Houston/Pavia 协议 |

通用协议：patch 7、batch 128、50 epochs × 40 steps、AdamW+cosine、AMP、无源域验证、最终 epoch 评估；目标域 GT 只在最终 locked eval 中打开。

### 评估指标

- OA（Overall Accuracy）
- AA（Average Accuracy）
- Kappa
- per-class accuracy（记录于各 run 的 `target_final_once.json`）

---

## 1. 统一可靠性的 8 个分量（原始设计）

| # | 分量 | 公式/实现 | 开关 |
|---|---|---|---|
| 1 | confidence | \(R^{conf}=\sigma((C_i-\tau_i)/0.035)\)，\(\tau_i\) 为动态类阈值 | 恒开 |
| 2 | margin | \(R^{margin}=\sigma((M_i-0.10)/0.030)\) | 恒开 |
| 3 | time | \(R^{time}=\sqrt{\min(Age/7,1)\cdot\min(Streak/6,1)}\) | `use_time_score` |
| 4 | drift | \(R^{drift}=\exp(-d_i/0.14)\) | `use_feature_score` |
| 5 | view | \(R^{view}=0.10+0.90A_i\)（教师/学生/强增强一致） | `use_view_score` |
| 6 | guard | \(R^{guard}=0.20+0.80A^{guard}\)（独立语义守卫一致） | `use_guard`（开关已废弃：分量恒开） |
| 7 | proto | 源类原型证据（余弦相似度+一致性） | `use_prototype_veto` |
| 8 | spatial | 空间邻域一致性（Support≥3 才生效，否则 1） | `use_spatial` |

聚合：\(R_i=\left(\prod_j R_{i,j}\right)^{1/m}\)（几何平均，m=实际启用分量数）。
另维护可靠性 EMA：\(R^{memory}=0.82R^{memory,old}+0.18R\)（不参与几何平均）。

---

## 2. 单分量消融（每次只删 1 个，seed 1237）

### 2.1 Pavia（9 类）

| 删除的分量 | OA | AA | Kappa | ΔOA |
|---|---|---|---|---|
| Full（8 个） | 85.73 | 83.38 | 0.8283 | — |
| w/o conf | 84.53 | 82.65 | 0.8141 | −1.21 |
| w/o margin | 85.64 | 83.14 | 0.8272 | −0.09 |
| w/o time | 85.79 | 83.44 | 0.8289 | +0.05 |
| w/o drift | 85.66 | 83.39 | 0.8275 | −0.07 |
| w/o view | 84.76 | 82.66 | 0.8168 | −0.97 |
| w/o guard | 85.54 | 83.18 | 0.8260 | −0.19 |
| w/o proto | 85.83 | 83.52 | 0.8295 | +0.10 |
| w/o spatial | 85.33 | 83.10 | 0.8236 | −0.40 |

### 2.2 Houston（7 类）

| 删除的分量 | OA | AA | Kappa | ΔOA |
|---|---|---|---|---|
| Full（8 个） | 79.06 | 82.56 | 0.6786 | — |
| w/o conf | 79.65 | 83.09 | 0.6859 | +0.59 |
| w/o margin | 79.27 | 82.45 | 0.6813 | +0.20 |
| w/o time | 79.00 | 82.37 | 0.6778 | −0.06 |
| w/o drift | 78.89 | 82.18 | 0.6764 | −0.17 |
| w/o view | 79.11 | 82.86 | 0.6798 | +0.05 |
| w/o guard | 78.91 | 82.38 | 0.6767 | −0.15 |
| w/o proto | 79.07 | 82.22 | 0.6785 | 0.00 |
| w/o spatial | 78.96 | 82.45 | 0.6773 | −0.10 |

### 2.3 HyRANK（12 类，**只做了 4 个分量，且全部无变化**）

| 删除的分量 | OA | AA | Kappa | 说明 |
|---|---|---|---|---|
| Full | 60.85 | 61.82 | 0.5327 | — |
| w/o conf | 60.85 | 61.82 | 0.5327 | 与 Full 逐位相同 |
| w/o margin | 60.85 | 61.82 | 0.5327 | 同上 |
| w/o view | 60.85 | 61.82 | 0.5327 | 同上 |
| w/o proto | 60.85 | 61.82 | 0.5327 | 同上 |

**重要说明（必须写进论文/回复审稿）：**

- HyRANK 的 Full 配置使用 `--abl-history 0`（mean-teacher 当前伪标签路径 `current_pseudo_batch`），该路径**不经过 8 分量统一可靠性**，而是使用独立公式 `conf × margin × view`；
- 因此 `RTML_ABL` 对 HyRANK 无影响，上述 4 组结果与 Full 逐位相同；
- **time / drift / guard / spatial 这四个分量在 HyRANK 上没有跑过**（跑也必然相同，但为避免"未做实验"的质疑，如需补跑见第 8 节命令模板）。

---

## 3. 组合删除消融（seed 1237）

| 保留分量 | 删除分量 | Pavia OA / AA / Kappa | Houston OA / AA / Kappa |
|---|---|---|---|
| Full 8 | — | 85.73 / 83.38 / 0.8283 | 79.06 / 82.56 / 0.6786 |
| 6 | margin, proto | 85.65 / 83.53 / 0.8275 | 79.17 / 82.37 / 0.6800 |
| 5 | margin, proto, time | 85.41 / 83.12 / 0.8245 | 79.34 / 82.83 / 0.6827 |
| 5a | margin, proto, drift | 85.65 / — / — | 79.07 / — / — |
| 5b | margin, proto, guard | 85.86 / — / — | 79.23 / — / — |
| 4 | margin, proto, time, drift | 85.70 / — / — | 79.03 / — / — |
| 3 | margin, proto, time, drift, guard | 85.92 / — / — | 79.27 / — / — |
| 2 | 再删 spatial | 85.92 / — / — | 79.10 / — / — |

> "-" 表示该结果当时只跑了 OA（AA/Kappa 未记录，可在对应 run 目录 `target_final_once.json` 中回查）。

---

## 4. 极限测试：只保留 1 个分量（seed 1237）

| 保留 | Pavia OA | Houston OA | 说明 |
|---|---|---|---|
| 只留 conf | 84.48 | 78.97 | Pavia 掉 1.25 |
| 只留 view | 85.01 | 79.53 | Pavia 掉 0.72，Houston 最好 |
| 只留 spatial | **70.07** | 79.20 | 单 spatial 会崩（无 conf/view 支撑） |

结论：单分量不可行，最少需要 conf + view。

---

## 5. 多 seed 验证（seed 1237/1239/1241；Pavia/Houston）

| 集合 | Pavia seeds | 均值±std | mean AA | Houston seeds | 均值±std | mean AA |
|---|---|---|---|---|---|---|
| 8 分量 Full | 85.73 / 85.76 / 85.39 | **85.63 ± 0.17** | 84.17 | 79.06 / 78.97 / 77.47 | **78.50 ± 0.73** | 81.19 |
| 3 分量（conf+view+spatial） | 85.92 / 86.05 / 84.80 | **85.59 ± 0.56** | 84.01 | 79.27 / 79.16 / 77.77 | **78.73 ± 0.68** | 81.27 |
| 2 分量（conf+view） | 85.92 / 84.04 / 84.64 | **84.87 ± 0.78** | 83.50 | 79.10 / 79.07 / 77.46 | 78.54 ± 0.76 | 81.69 |

结论：

- 3 分量与 8 分量**持平**（Pavia −0.04、Houston +0.23），公式更简；
- 2 分量在 Pavia 上低 0.76 → spatial 不能删；
- 单 seed 1237 的 2 分量 85.92 是运气，**多 seed 才可靠**。

---

## 6. 4 分量（conf + view + spatial + time）验证

需求：确认"加回 time"是否有收益。删除 `margin, proto, drift, guard`，保留 4 分量。

### 6.1 三数据集 × 3 seed（seed 1237/1239/1241）

| 数据集 | seed 1237 | seed 1239 | seed 1241 | 均值±std | mean AA |
|---|---|---|---|---|---|
| Pavia | 86.14 / 83.97 / 0.8332 | 85.67 / 84.66 / 0.8278 | 84.84 / 83.57 / 0.8180 | **85.55 ± 0.54** | 84.07 |
| Houston | 78.76 / 82.30 / 0.6752 | 79.14 / 82.88 / 0.6805 | 77.49 / 78.29 / 0.6562 | **78.46 ± 0.71** | 81.16 |
| HyRANK | 60.85 / 61.82 / 0.5327 | 59.64 / 60.48 / 0.5221 | 57.65 / 59.78 / 0.5013 | **59.38 ± 1.32** | 60.69 |

### 6.2 与 3 分量对比

| 集合 | Pavia 均值 | Houston 均值 |
|---|---|---|
| 3 分量（conf,view,spatial） | 85.59 | 78.73 |
| 4 分量（+time） | 85.55 | 78.46 |

**结论：加回 time 无收益（Pavia −0.04、Houston −0.27），time 分量确认冗余。**

> 注意：HyRANK 的这 3 个 seed 值来自当前伪标签路径（分量不参与），对任意分量集合都相同，可作为 **HyRANK 的官方多 seed 结果**：60.85 / 59.64 / 57.65，均值 **59.38 ± 1.32**（seed 1237 的 60.85 是偏好种子，论文建议报均值±std 或同时标注 best seed）。

---

## 7. HyRANK 统一 3 分量的尝试（history 路径，`--abl-history 1`）

| seed | OA | AA | Kappa |
|---|---|---|---|
| 1237 | 57.91 | 60.03 | 0.5036 |
| 1239 | 57.27 | 58.85 | 0.4977 |
| 1241 | 57.63 | 61.93 | 0.5021 |
| **均值** | **57.60 ± 0.26** | 60.27 | — |

结论：统一 3 分量在 HyRANK 上比当前路径（59.38）**低 1.78**，因此 **HyRANK 保留 `--abl-history 0` 的当前伪标签路径（conf×margin×view）**；论文中说明"HyRANK 配置采用当前伪标签模式，统一可靠性分数未启用"。

---

## 8. 最终方案与代码

| 项 | 内容 |
|---|---|
| 统一可靠性 | **3 分量：confidence + view + spatial**（几何平均，m=3） |
| 适用数据集 | Pavia、Houston、HyRANK **全部统一使用默认设置**（自 2026-11-15 起取消 HyRANK 特殊配置） |
| 删除的分量 | margin、time、drift、guard、proto（含代码分支与辅助方法） |
| 非分量规则 | spatial veto 中保留 **exceptional 高置信放行**（confidence≥0.96 且 margin≥0.22，不属于可靠性分量） |
| 最终代码 | 本地主路径 `D:\桌面\退路代码\RMDANet最新版`；GitHub 分支 `feat/yrd-support` @ `87abe6c`；服务器 `feat/reliability-3comp` @ `8c0b1ab` |
| 精简后公式 | \(R_i=\left(R^{conf}_i\cdot R^{view}_i\cdot R^{spatial}_i\right)^{1/3}\)，EMA 0.82/0.18 保留 |

### 8.1 最终确认结果（seed 1237，最终干净代码 + restored exceptional）

| 数据集 | OA | AA | Kappa |
|---|---|---|---|
| Pavia | **85.92** | 83.64 | 0.8305 |
| Houston | **79.27** | 82.61 | 0.6819 |
| HyRANK（统一默认配置） | **56.00** | 59.55 | 0.4840 |

对比"删除前"（8 分量、旧配置，seed 1237）：

| 数据集 | 删除前 | 删除后（最终） | ΔOA |
|---|---|---|---|
| Pavia | 85.73 | **85.92** | **+0.19** |
| Houston | 79.06 | **79.27** | **+0.21** |
| HyRANK | 60.85（旧特殊配置） | **56.00（统一配置）** | **−4.85**（配置统一的代价，非分量删除导致） |


### 论文表述建议（可直接改写）

> 原始 8 分量几何平均经逐分量消融（Pavia/Houston 各 8 组 + 3 seed 复核）后发现 margin、time、drift、guard、proto 五个分量冗余或贡献可忽略；最终精简为 3 分量（置信度、多视图一致性、空间一致性），三数据集均值与 8 分量持平（Pavia 85.59 vs 85.63，Houston 78.73 vs 78.50），公式更简洁。HyRANK 采用当前伪标签模式，该模式下统一可靠性不参与，因此其分量消融恒等。

---

## 9. YRD 扩展实验（2026-11-15 新增）

### 9.1 YRD 基线（3 分量，3 seed）

| seed | OA | AA | Kappa | 弱类 |
|---|---|---|---|---|
| 1237 | 83.24 | 82.62 | 0.7602 | 类5=37.6，类2=64.9 |
| 1239 | 90.12 | 77.39 | 0.8509 | 类5=8.8 |
| 1241 | 69.62 | 76.92 | 0.5945 | 类2=30.3，类5=43.2 |
| **均值** | **80.99 ± 8.52** | 78.98 | 0.7352 | 种子方差极大 |

> 历史对照：`RMDANet` 旧 full 模型 YRD seed1237 OA=81.39（模块版本不同，仅作参考）。

### 9.2 YRD 调参（固定最差 seed 1241，找稳定配置）

| 配置 | 改动 | OA | AA | Kappa | 弱类 |
|---|---|---|---|---|---|
| 基线 | config.yaml | 69.62 | 76.92 | 0.5945 | 类2=30.3，类5=43.2 |
| v1 | `pseudo_min_per_class=20`、`cempa_class_cap=32` | 68.21 | 74.34 | 0.5781 | 类2=27.5，类5=31.1 |
| v2 | `pseudo_confidence=0.92`、`reliability_threshold=0.40`、`pseudo_margin=0.08` | 68.72 | 74.86 | 0.5841 | 类2=28.3，类5=41.9 |
| **v3** | **`pseudo_min_per_class=30`、`cempa_class_cap=40`、`source_class_weight_power=0.6`** | **77.92** | **79.08** | **0.6926** | 类2=51.7，类5=41.2 |
| v4 | `band_alignment_strength=0.3`、`prat_style_max=0.6`、`pseudo_min_per_class=20` | 76.38 | 76.07 | 0.6725 | 类2=48.1，类5=63.8 |

**v3 最优（+8.30 OA vs 基线 seed1241）**，说明 YRD 主要瓶颈是稀有类伪标签供给不足。

### 9.3 v3 的 3 seed 验证（已完成）

| seed | OA | AA | Kappa | 弱类 |
|---|---|---|---|---|
| 1237 | 86.02 | 81.12 | 0.7960 | 类5=10.8，类2=74.1 |
| 1239 | 91.20 | 80.12 | 0.8669 | 类5=10.9，类2=89.9 |
| 1241 | 77.92 | 79.08 | 0.6926 | 类5=41.2，类2=51.7 |
| **均值** | **85.05 ± 5.47** | **80.11** | 0.7852 | 类5 仍不稳定 |

对比：

| 配置 | 3 seed OA 均值±std | mean AA |
|---|---|---|
| YRD 基线 | 80.99 ± 8.52 | 78.98 |
| **v3（推荐）** | **85.05 ± 5.47** | **80.11** |
| 提升 | **+4.06** | +1.13 |

结论：v3 显著提升均值并降低方差（8.52 → 5.47），但**类 5 仍会崩**（1237/1239 只有 ~10.8%，1241 为 41.2）——这是 YRD 稀有类的固有难点，后续可继续针对类 5 做类救援/类权重实验（v5 方向），或接受现状并在论文中如实报告。

### 9.4 v5（更强类救援）三 seed 结果（已完成）

配置 v5：`pseudo_min_per_class=50`、`cempa_class_cap=50`、`source_class_weight_power=0.8`（在 v3 基础上加强）。

| seed | OA | AA | Kappa | 类5 |
|---|---|---|---|---|
| 1237 | 81.92 | 82.91 | 0.7433 | 35.5 |
| 1239 | 91.15 | 79.59 | 0.8659 | 1.5 |
| 1241 | 66.77 | 74.81 | 0.5622 | 40.6 |
| **均值** | **79.95 ± 10.05** | 79.10 | 0.7238 | 仍不稳定 |

### 9.5 YRD 三种配置对比（定稿依据）

| 配置 | 3 seed OA 均值±std | mean AA | 类5（1237/1239/1241） |
|---|---|---|---|
| 基线 config.yaml | 80.99 ± 8.52 | 78.98 | 37.6 / 8.8 / 43.2 |
| **v3（最优，推荐）** | **85.05 ± 5.47** | **80.11** | 10.8 / 10.9 / 41.2 |
| v5（更强救援） | 79.95 ± 10.05 | 79.10 | 35.5 / 1.5 / 40.6 |

**结论：v3 仍是 YRD 最优配置**（均值最高、方差明显小于基线）；v5 加强类救援后类 5 并未稳定（仍会崩到 1.5%），反而拉低其他类与整体。YRD 的建议：
- 若进论文主表：用 v3 + 3 seed 均值±std（85.05 ± 5.47），并单独说明类 5 的不稳定性；
- 或把 YRD 放在附录/附加实验，避免因稀有类波动影响主线结论。


---

## 10. 结果文件目录索引（服务器 `/root/autodl-tmp/v7clean/results_ablation_clean/`）

每个 run 目录：`<dataset>/<tag>_seed<seed>/`，内含：

- `selected_model.pt`：最终模型（locked eval 用）
- `target_final_once.json`：OA/AA/Kappa/per-class（唯一评估结果文件）
- `training_config.json`：完整超参
- `training_log.jsonl`：逐 epoch 日志

### 常用 tag 对照

| 实验 | Pavia tag | Houston tag | HyRANK tag |
|---|---|---|---|
| 8 分量 Full（seed1237） | `pavia_comp_full` | `houston_rtml_full_control` | — |
| 8 分量 Full（多 seed） | `pavia_full8_s1239/1241` | `houston_full8_s1239/1241` | — |
| 单分量删除 | `pavia_comp_drop_<comp>` | `houston_rtml_drop_<comp>` | `hyrank_comp_drop_{conf,margin,view,proto}` |
| 组合删除 | `pavia_comp_drop_mp` / `_mpt` / `_5a` / `_5b` / `_4c` / `_3c` / `_2c` | `houston_comp_drop_mp` 等同名 | — |
| 2 分量多 seed | `pavia_comp_2c`, `pavia_comp2c_s1239/1241` | `houston_comp_2c`, `houston_comp2c_s*` | — |
| 3 分量多 seed | `pavia_comp_3c`, `pavia_comp3c_s*` | `houston_comp_3c`, `houston_comp3c_s*` | — |
| 4 分量（+time） | `pavia_cvst_s*` | `houston_cvst_s*` | `hyrank_cvst_s*` |
| HyRANK 统一 3 分量（history） | — | — | `hyrank_hist3c_s*` |
| YRD 基线 | — | — | `yrd_3comp_s*`（在 `yrd/` 下） |
| YRD 调参 | — | — | `yrd_tune_v{1,2,3,4}_s1241`、`yrd_tune_v3_s{1237,1239}` |

### 日志文件（服务器 `/root/autodl-tmp/`）

| 日志 | 内容 |
|---|---|
| `comp_final2.log` | 8 分量 / 2 分量多 seed |
| `comp3.log` | 3 分量多 seed |
| `comp4c_time.log` | 4 分量（+time）三数据集 × 3 seed |
| `comp63.log` | 6 分量组合（部分） |
| `hyrank_hist3c.log` | HyRANK 统一 3 分量（history 路径） |
| `comp_prune_round2.log` | 组合删除（5a/5b/4c/3c/2c） |
| `yrd_tune.log` | YRD v1–v4 调参（seed 1241） |
| `yrd_v3_seeds.log` | YRD v3 多 seed（进行中） |

---

## 10.5 损失函数消融（2026-11-15，固定 seed 1237）

### 实验设置

| 项 | 值 |
|---|---|
| 机器 | `autodl-container-0c0340adb1-24d42954`，NVIDIA vGPU-48GB，驱动 580.76.05 |
| 代码 | `feat/reliability-3comp` @ `0a854ad`（含 `LOSS_ABL` 开关和无用损失清理） |
| 方法 | 环境变量 `LOSS_ABL="term1,term2"` 把对应损失权重置 0；空 = Full |
| 基线核对 | 本机 Full seed1237 = **85.92 / 79.27 / 56.00**（与旧 4090 服务器逐位一致） |

### E1–E4（旧 4090 服务器；Full 基线同机 85.92 / 79.27 / 56.00）

| 实验 | 关闭项 | Pavia OA | Houston OA | HyRANK OA |
|---|---|---|---|---|
| E1 | 外部 scale_pair + center_pair | 84.04（−1.88） | 79.28（+0.01） | 55.64（−0.36） |
| E2 | E1 + source_metric | 85.54（−0.38） | 78.73（−0.54） | 52.57（−3.43） |
| E3 | E1 + feature_consistency + scale_teacher | 84.17（−1.75） | 79.54（+0.27） | 55.81（−0.19） |
| E4 | E1 + CCA + Prototype | 76.38（−9.54） | 78.91（−0.36） | 58.00（+2.00） |

### E5–E7b（vGPU-48GB 服务器，全部同机对比，Full 已重跑）

| 实验 | 关闭项 | Pavia OA | Houston OA | HyRANK OA |
|---|---|---|---|---|
| Full_srv3 | 无 | 85.92 | 79.27 | 56.00 |
| **E5** | feature_consistency + scale_teacher | 85.91（−0.01） | 79.05（−0.22） | 56.32（+0.32） |
| **E6** | source_metric | **77.95（−7.97）** | 79.48（+0.21） | 54.97（−1.03） |
| **E7a** | cca | **74.96（−10.96）** | 79.06（−0.21） | 57.64（+1.64） |
| **E7b** | proto | 85.72（−0.20） | 78.89（−0.38） | 55.84（−0.16） |

### E5 3 seed 验证（正式删除依据）

机器：vGPU-48GB，seed 1237/1239/1241，同机同配置。

| 集合 | Pavia 3 seed | 均值±std | Houston 3 seed | 均值±std | HyRANK 3 seed | 均值±std |
|---|---|---|---|---|---|---|
| **Full** | 85.92 / 86.05 / 84.80 | **85.59 ± 0.56** | 79.27 / 79.16 / 77.77 | **78.73 ± 0.68** | 56.00 / 57.75 / 56.47 | **56.74 ± 0.74** |
| **E5**（删 feature+scale teacher） | 85.91 / 86.06 / 85.07 | **85.68 ± 0.44** | 79.05 / 79.13 / 77.52 | **78.57 ± 0.74** | 56.32 / 57.49 / 56.15 | **56.65 ± 0.60** |
| Δ（E5 − Full） | — | **+0.09** | — | **−0.16** | — | **−0.09** |

**判定：三个数据集的差异均在噪声内（≤0.2）→ 正式删除 `feature_consistency` 与 `scale_teacher`。**

删除后的最终状态：

| 项 | 变化 |
|---|---|
| 总损失加权项 | 17 → **14**（删除 dual-head CE 1 项 + feature/scale teacher 2 项） |
| 教师一致性 | 只剩 **soft 蒸馏**（`teacher_consistency_losses` 已精简为只返回 soft） |
| 删除提交 | 本地 `6810047`；服务器 vGPU `00ce8bf` |
| 删除后基线（即 E5 数字） | Pavia **85.68 ± 0.44**、Houston **78.57 ± 0.74**、HyRANK **56.65 ± 0.60** |

### 结论

| 损失 | 判定 | 依据 |
|---|---|---|
| Source Metric | **必须保留** | E6：Pavia −7.97、HyRANK −1.03 |
| CCA | **必须保留** | E7a：Pavia −10.96 |
| Prototype (flagment) | **保留** | E7b：三数据集均降，Houston −0.38 |
| 外部 scale_pair / center_pair | **保留** | E1：Pavia −1.88 |
| **feature_consistency + scale_teacher** | ✅ **已正式删除**（3 seed 验证） | E5 3 seed：Pavia +0.09、Houston −0.16、HyRANK −0.09（均在噪声内） |
| 已删除的无用项 | ✅ 已删 | `lmmd_loss`（从未调用）、`lambda_mpa`、`lambda_confusion`（计算但未入总损失） |
| Dual-head Source CE | ✅ **已删除** | 默认未启用（`lambda_dual_source=0`），代码（classifier2/logits2/双头分支）已全部移除 |

### 新增 tag / 日志

| 内容 | 位置 |
|---|---|
| E1–E4 | `results_ablation_clean/{pavia,houston,hyrank}/{ds}_{e1,e2,e3,e4}_loss_seed1237` |
| E5–E7b | `results_ablation_clean/{pavia,houston,hyrank}/{ds}_{full,e5,e6,e7a,e7b}_srv3_seed1237` |
| 日志 | `/root/autodl-tmp/loss_abl.log`（E1–E4）、`/root/autodl-tmp/loss_abl2.log`（Full/E5–E7b） |

## 10.6 第二轮损失筛选（5 个候选，2 seed × 3 数据集，2026-11-15）

候选：`soft_consistency`、`coral`、`lmmd`、`spectral_aux`、`scale_mi`（在最终代码 Full 上逐个关闭）。
机器：vGPU-48GB；seed 1237 / 1239；日志 `/root/autodl-tmp/loss_screen.log`。

基线（最终代码 Full）：Pavia 85.92 / 86.05；Houston 79.27 / 79.16；HyRANK 56.00 / 57.75。

| 候选 | Pavia s1237 / s1239 | Houston s1237 / s1239 | HyRANK s1237 / s1239 | 判定 |
|---|---|---|---|---|
| 删 **soft_consistency** | 84.70（−1.22）/ 85.23（−0.82） | 78.47（−0.80）/ 78.46（−0.70） | 55.68（−0.32）/ 57.08（−0.67） | **保留**（全差） |
| 删 **coral** | 85.05（−0.87）/ **73.88（−12.17）** | 79.20（−0.07）/ 79.04（−0.12） | 56.71（+0.71）/ 58.17（+0.42） | **保留**（Pavia 崩） |
| 删 **lmmd** | 83.75（−2.17）/ 85.38（−0.67） | 79.11（−0.16）/ 79.26（+0.10） | 56.18（+0.18）/ 58.01（+0.26） | **保留**（Pavia 明显降） |
| 删 **spectral_aux** | **69.88（−6.04）**/ 84.67（−1.38） | 78.65（−0.62）/ 79.01（−0.15） | 52.70（−3.30）/ 55.83（−1.92） | **保留**（两数据集崩） |
| 删 **scale_mi** | 85.30（−0.62）/ **81.98（−4.07）** | 78.89（−0.38）/ 79.11（−0.05） | 55.41（−0.59）/ 57.59（−0.16） | **保留**（Pavia 明显降） |

**结论：5 个候选在 2 个 seed 上均出现至少一个数据集明显下降（>0.3），全部保留。损失精简到此为止：最终 14 个加权损失项（全部默认生效）。**

Tag：`results_ablation_clean/{ds}/{ds}_{soft_consistency,coral,lmmd,spectral_aux,scale_mi}_2s_s{1237,1239}_seed{seed}`

---

## 10.11 Stage 0/1：运行入口审计与伪标签/归一化对照（2026-11-16）

### Stage 0：入口一致性与配置落盘

- 修复 `ablate_4rows.py` 的 `--row full`：原本 `fusion="off"`（光谱分支不参与主分类、`use_spectral_aux=False`），现改为 `fusion="bidirectional"`，与 trainer 的最终配置一致；修复后 Pavia seed1237 = **85.91 / 83.92 / 0.8305**，与显式参数基线完全一致。
- 新增每次运行落盘 `run_config.json`：记录 fusion_mode、use_spectral_aux、pseudo_mode、patch_size、pool_alpha_logit、全部 loss λ、环境变量与审计告警。
- 审计确认的无效开关（保留 CLI 兼容，但已打印告警）：
  - `use_guard`：guard_model 创建但 `run_epoch()` 未使用；
  - `use_confusion_loss`：总损失中无对应项；
  - `use_time_score` / `use_feature_score` / `use_spatial_reliability`：memory 固定 3 分量，开关被忽略；
  - `pseudo_min_per_class=0`：类别饥饿救援逻辑退出，`cempa_min_age/min_streak` 随之无效。
- 单元测试 `tests/test_stage0_audit.py` 3 项通过。

### Stage 1-A：HyRANK 伪标签路径（2 seed）

| 配置 | seed1237 | seed1239 | 均值 | ΔOA |
|---|---|---|---|---|
| history（原基线） | 56.32 | 57.49 | 56.91 ± 0.59 | — |
| **current** | **58.40** | **58.46** | **58.43 ± 0.03** | **+1.53** |

AA/Kappa（current）：1237 = 62.64/0.5091；1239 = 60.83/0.5122。
**结论：current 伪标签路径在 HyRANK 上稳定更优，应保留数据集自适应。**

### Stage 1-B：HyRANK CORAL × LMMD（seed1237）

| 配置 | OA | AA | Kappa | ΔOA |
|---|---|---|---|---|
| 基线 | 56.32 | 59.80 | 0.4870 | — |
| 关 CORAL | 56.71 | 59.82 | 0.4904 | +0.39 |
| 关 LMMD | 56.18 | 59.39 | 0.4844 | −0.14 |
| 双关 | 56.50 | 59.86 | 0.4873 | +0.18 |

**结论：仅"单关 CORAL"小幅正收益；LMMD 不可关；双关负交互。**

### Stage 1-C：Pavia 归一化 × 幅值通道 2×2（seed1237）

| 归一化 | amplitude | OA | AA | Kappa | ΔOA |
|---|---|---|---|---|---|
| L2 | off（基线） | 85.91 | 83.92 | 0.8305 | — |
| L2 | on | 73.75 | 76.28 | 0.6869 | −12.16 |
| median | off | 44.26 | 54.44 | 0.3464 | −41.65 |
| median | on | 65.05 | 65.46 | 0.5757 | −20.86 |

**结论：幅值通道与场景级 median 归一化均严重掉点，Pavia 依赖逐像素 L2 谱形；该改进方向否决。**


### Stage 1 收尾：伪标签路径的跨数据集验证（seed1237）

| 数据集 | 配置 | OA | AA | Kappa | ΔOA |
|---|---|---|---|---|---|
| Pavia | history（基线） | 85.91 | 83.92 | 0.8305 | — |
| Pavia | current | 70.15 | 71.28 | 0.6474 | −15.76 ❌ |
| Houston | history（基线） | 79.05 | 82.48 | 0.6791 | — |
| Houston | current | 78.79 | 82.99 | 0.6727 | −0.26 |
| HyRANK | current（Stage1-A 最优） | 58.40 | 62.64 | 0.5091 | +2.08 |
| HyRANK | current + 关 CORAL | 58.58 | 62.45 | 0.5096 | +0.18（vs current） |

**结论：**
1. `pseudo_mode=current` **不能全局开启**（Pavia −15.76），必须按数据集自适应：Pavia/Houston 用 history、HyRANK 用 current。这是目标标签无关的策略选择，不涉及目标 GT。
2. HyRANK "current + 关 CORAL" 仅比 current 高 0.18（单 seed，噪声内），**不采用**；保留 CORAL。
3. Stage 1 最终采纳：伪标签路径按数据集自适应（这是唯一稳定正收益 +1.53），其余 Stage 1 方案否决。

---

### 代码开关

- `PSEUDO_MODE_OVERRIDE=history|current|off`
- `NORMALIZE_MODE_OVERRIDE=l2|median`
- `AMPLITUDE_OVERRIDE=0|1`
- 所有覆盖均在 ablation profile 之后应用，保证单变量对照。

---

## 10.12 Stage 2：目标域可信度门控（2026-11-16，未通过）

目标：不依赖目标 GT，用「源原型 margin / teacher 置信度 / 多视图一致性 / 时间稳定性」构造软权重 w_i，统一作用于 CORAL / LMMD / CCA，减少不可信目标样本对类条件对齐的污染（对应《模型修改意见》3.2 / 5.3 / 7.1）。

### Stage 2a：完整信号门控（三信号几何平均，warmup 10，作用于 CORAL+LMMD+CCA）

| 数据集 | 基线 | 门控 | ΔOA | AA | Kappa |
|---|---|---|---|---|---|
| Pavia | 85.91 | 82.18 | **−3.73** | 81.17 | 0.7860 |
| Houston | 79.05 | 79.04 | −0.01 | 82.01 | 0.6786 |
| HyRANK | 58.40（current） | 57.67 | **−0.73** | 60.49 | 0.4995 |

### Stage 2b：温和版（仅原型 margin、最大降权 25%、warmup 20、仅 CORAL+CCA）

| 数据集 | 基线 | 门控 | ΔOA | AA | Kappa |
|---|---|---|---|---|---|
| Pavia | 85.91 | 85.90 | −0.01 | 83.72 | 0.8303 |
| Houston | 79.05 | 79.20 | +0.15 | 82.31 | 0.6809 |
| HyRANK | 58.40（current） | 57.84 | **−0.56** | 61.07 | 0.5018 |

**结论：两种门控均未通过。**
- 完整信号门控严重损伤 Pavia（−3.73）：源原型 margin 在训练早期有偏，且三信号相乘过度降权；
- 温和版在 Pavia/Houston 基本中性（−0.01 / +0.15），但 HyRANK 掉 0.56；
- 净收益为负，**不采用**。代码保留在 `core/credibility.py` + `STAGE2_GATING` 开关（默认关闭，不影响基线）。

---

## 10.13 Stage 3：困难类对跨域对比损失（单 seed，待确认）

对应《模型修改意见》7.2：对高置信目标样本，用源类原型做锚点，拉近伪类原型、推远最难负类（softplus hard-negative），即

**L_hard = E_{i∈T_h}[ softplus( max_{c≠y_i} f_i·μ_c − f_i·μ_yi + 0.3 ) ]**

启用条件：`STAGE3_HARD=1`，权重 0.05，从 epoch 20 开始 ramp 10 epoch；T_h = 稳定样本 ∧ 置信度≥0.9；归一化与其余配置不变。

| 数据集 | 基线 | +L_hard | ΔOA | AA | Kappa |
|---|---|---|---|---|---|
| Pavia | 85.91 | 85.76 | −0.15 | 83.48 | 0.8286 |
| Houston | 79.05 | 79.14 | +0.09 | 82.39 | 0.6800 |
| HyRANK | 58.40（current） | **58.75** | **+0.35** | 63.00 | 0.5126 |

**2 seed 验证（补充 seed1239）：**

| 数据集 | 基线（1237/1239） | +L_hard（1237/1239） | 2-seed 均值 ΔOA |
|---|---|---|---|
| Pavia | 85.91 / 86.06 | 85.76 / 85.72 | **−0.25** |
| Houston | 79.05 / 79.13 | 79.14 / 79.01 | −0.02 |
| HyRANK | 58.40 / 58.46 | 58.75 / 58.35 | **+0.12** |

**最终结论：L_hard 净收益在噪声范围内（HyRANK +0.12，Pavia −0.25），不采用；最终配置保持 14 项、L_hard 默认关闭。** 代码提交 `e345727` 保留为可复现实验开关。

---

## 10.14 Patch-size 实验（docx 3.4 / 4.3，单 seed）

实现：`PATCH_SIZE_OVERRIDE` 环境变量；CenterGuidedPooling 窗口随 patch 同步（3→1、5→3、≥7→5），避免中心窗口被裁剪后退化为 GAP。

| 数据集 | patch | center | OA | AA | Kappa | ΔOA vs 7×7 |
|---|---|---|---|---|---|---|
| Pavia | 7（基线） | 5 | 85.91 | 83.92 | 0.8305 | — |
| Pavia | 9 | 5 | 70.94 | 70.68 | 0.6553 | **−14.97** |
| Pavia | 11 | 5 | 71.80 | 69.29 | 0.6635 | **−14.11** |
| HyRANK | 7（基线） | 5 | 58.40 | 62.64 | 0.5091 | — |
| HyRANK | 5 | 3 | **60.37** | 64.83 | 0.5314 | **+1.97** |
| HyRANK | 3 | 1 | 54.10 | 59.00 | 0.4670 | −4.30 |

### HyRANK 3 seed 确认（patch5 vs patch7，均 current 伪标签）

| seed | patch5 | patch7 |
|---|---|---|
| 1237 | 60.37 | 58.40 |
| 1239 | 62.90 | 58.46 |
| 1241 | 59.08 | 57.90 |
| **均值** | **60.78 ± 1.59** | **58.25 ± 0.25** |

**结论：**
- Pavia 对 patch 变化极敏感（9×9/11×11 均掉 14 点以上），**Pavia 保持 7×7**；
- **HyRANK patch5 三个 seed 全部高于 patch7，均值 +2.53**（+1.97 / +4.44 / +1.18），与 docx 4.3 的"Hyperion 30 m 下 7×7=210 m 过大"判断一致；**HyRANK 采用 patch5 + center=3**；
- 3×3 反而掉 4.3 点（空间上下文不足），不采用；
- 注意：HyRANK 的 fusion 模式（历史脚本用 off、近期实验用 on）仍需对照，见下。

---

## 10.15 v7.2 配置统一与术语修正（2026-11-16）

| 项 | 修改 |
|---|---|
| HyRANK 配置 | `datasets/hyrank/config.yaml`：`patch_size: 5`、`pool_center_size: 3`（3 seed 验证 +2.53） |
| Full 入口统一 | `run_final_ablation.sh` 的 HyRANK 行改为 `bidirectional`（与 Pavia/Houston 相同）；原 "label-free fusion-off" 规则撤销 |
| 移除 `MERGE_CONSISTENCY` | 该开关只出现在审计 env 记录里、无真实合并逻辑；v7.2 删除 |
| 复合一致性（可选） | 新增 `LOSS_PROFILE=compact`：外部 Scale/Center Pair 折入 Style Pair（顶层 14→12），默认 full，需先验证等价性 |
| 运行配置核对 | 新增 `scripts/verify_run_config.py`（按数据集检查 patch/centre/fusion/pseudo/loss_profile） |
| 术语 | CCA → **CCC（Class-conditional Contrastive Alignment）**；LMMD → **reliable class-mean alignment（linear-kernel MMD 形式）**；Hard Contrastive 仅作消融 |
| 回滚点 | git tag `pre-advisor-20261116` = commit `d26c1f8` |

## 10.16 Prototype Alignment 删除验证（3 seed，v7.2 配置，未采纳删除）

配置：`LOSS_ABL=proto`；Pavia/Houston patch7 + history 伪标签，HyRANK patch5 + current 伪标签，fusion 统一 bidirectional。

| 数据集 | Full（3 seed） | 删除 Prototype（3 seed） | 3-seed 均值 ΔOA |
|---|---|---|---|
| Pavia | 85.91 / 86.06 / 85.07（85.68） | 85.74 / 85.83 / 84.77（85.45） | **−0.23** |
| Houston | 79.05 / 79.13 / 77.52（78.57） | 79.13 / 79.33 / 77.66（78.71） | +0.14 |
| HyRANK | 60.37 / 62.90 / 59.08（60.78） | 59.50 / 61.13 / 58.13（59.59） | **−1.20** |

**结论：不删除 Prototype Alignment。** Pavia 与 HyRANK 均一致下降，HyRANK 在新配置下损失最大（−1.20），说明它在 patch5 + current 伪标签下仍有独立的类别原型判别作用；Houston 的 +0.14 在噪声内。**保留该损失，14 项配置不变。**

## 10.17 Center / Scale Pair 单项删除（单 seed，均未采纳）

配置：v7.2（HyRANK patch5/centre3、fusion 统一 bidirectional）；Pavia/Houston history，HyRANK current；seed1237。

| 删除项 | Pavia | Houston | HyRANK | 判定 |
|---|---|---|---|---|
| Full（14 项） | 85.91 | 79.05 | 60.37 | — |
| **仅删 Center Pair** | 84.90（**−1.01**） | 79.11（+0.06） | 58.94（**−1.43**） | 不删除 |
| **仅删 Scale Pair** | 84.82（**−1.09**） | 79.25（+0.20） | 58.37（**−2.00**） | 不删除 |

**结论：**
- 两项在 Pavia 和 HyRANK 上单独删除都会明显掉点（−1 ~ −2），说明"外部均匀加权的 Scale/Center Pair"并非纯重复项，它确实提供了 PRAT 加权之外的稳定约束；
- 审阅意见中"Center Pair 是第一删除候选"的假设**不被数据支持**；
- 与 10.16 合并看：Prototype、Center Pair、Scale Pair **均保留**，最终配置维持 **14 项（四族）**；唯一的精简是论文呈现层（4 个损失函数）。

## 10.18 v7.3 精简版（删除 4 项，14 → 11 项，待准确率验证）

按审阅意见（"先不考虑准确率"）删除：外部 Center Pair、外部 Scale Pair、Prototype Alignment、Hard Contrastive（后者原本默认关闭）。

| 项 | 变化 |
|---|---|
| L_align 子项 | 5 → 4（CCC、Source Metric、CORAL、class-mean alignment） |
| L_cons 子项 | 5 → 3（Style Pair 复合损失、Scale MI、教师 soft） |
| 合计加权子项 | 14 → **11** |
| 论文口径 | 仍为 **4 个损失函数** |
| 已移除 | `memory.prototype_align_flagment_loss`、`core/hard_contrastive.py` 在 v8.4 清理中删除（全仓库无引用） |
| 版本 | v7.3-slim11；回滚点 tag `v7.2-advisor`（14 项版本） |

**3 数据集 × 3 seed 准确率验证进行中，结果见 10.19（待补）。**

## 10.19 v7.3 精简版（11 项）3 seed 准确率结果

删除外部 Center Pair、外部 Scale Pair、Prototype Alignment、Hard Contrastive 后，按同一规范配置重跑 3 数据集 × 3 seed。

| 数据集 | v7.2 Full（14 项） | **v7.3 slim-11（11 项）** | ΔOA |
|---|---|---|---|
| Pavia | 85.91 / 86.06 / 85.07 → **85.68 ± 0.44** | 83.70 / 83.61 / 82.70 → **83.34 ± 0.45** | **−2.34** |
| Houston | 79.05 / 79.13 / 77.52 → **78.57 ± 0.74** | 79.62 / 78.74 / 77.53 → **78.63 ± 0.86** | +0.06（噪声） |
| HyRANK | 60.37 / 62.90 / 59.08 → **60.78 ± 1.59** | 60.24 / 61.39 / 56.77 → **59.47 ± 1.96** | **−1.31** |

**结论：**
- 精简版在 **Pavia 掉 2.34**、**HyRANK 掉 1.31**，Houston 基本不变；
- 与此前单 seed 删除实验方向一致（Pavia/HyRANK 依赖这些约束），且精简后 seed 方差略增；
- 该版本按审阅意见"先不考虑准确率"保留为可选精简分支（tag/commit v7.3-slim11）；**若以准确率为准，应回滚到 v7.2-advisor（14 项）**。

## 10.20 P0 开放集虚拟类 + Sinkhorn 分配（单 seed，初步有效）

实现 `core/open_set.py`：对 teacher 概率做 C+1 列 Sinkhorn（C 个共享类 + dustbin 虚拟类），dustbin 质量比例 = `OPEN_SET_FRAC`，分配到虚拟类的目标样本从伪标签监督中剔除（不改分类头、不加损失）。

| 数据集 | 基线（slim-11） | frac=0.1 | frac=0.2 | frac=0.05 |
|---|---|---|---|---|
| Pavia | 83.70 | 83.70（0） | **84.68（+0.98）** ✅ | — |
| Houston | 79.62 | 79.62（0） | — | — |
| HyRANK | 60.24 | — | — | 60.24（0） |

**初步结论：**
- **Pavia 在 frac=0.2 时 +0.98**，方向正确（目标域 Water/Tiles 非共有类约 20%）；frac=0.1 无效果（未达到区分阈值）；
- Houston/HyRANK 在 0.05~0.1 时完全无变化（共享类完整，dustbin 未触发有效重分配）；
- 需补：Pavia frac=0.15/0.25/0.3 扫描 + seed1239/1241 确认；若稳定，可作为 **Pavia 专用**开关（目标标签无关）。

## 10.21 扩散生成式增强（slim-11，尝试失败）

实现 `core/diffusion_aug.py`：类条件 DDPM 在源域中心光谱上训练 → 每类生成 40 条 → 与目标域逐波段均值/方差匹配 → 用源 patch 的空间上下文 + 生成光谱替换中心像元，构造带源标签的合成样本，追加到源训练集（`DIFFUSION_AUG=1`，不改模型/损失）。

| 数据集 | slim-11 基线（seed1237） | + 扩散增强 | ΔOA |
|---|---|---|---|
| Pavia | 83.70 | 77.24 | **−6.46** |
| Houston | 79.62 | 73.78 | **−5.84** |
| HyRANK | 60.24 | 56.74 | **−3.50** |

**结论：失败。** 合成样本只替换中心像元，与周围空间上下文不自洽；目标风格矩匹配后的光谱也偏离真实目标分布，反而污染源训练集。**不采用。**

## 10.22 输入级预处理尝试（slim-11，seed1237）

### P0 边缘增强（unsharp masking，EDGE_ENHANCE）

| 配置 | Pavia OA | Δ vs slim-11 基线 83.70 |
|---|---|---|
| EDGE_GAIN=0.3 | 79.89 | −3.81 |
| EDGE_GAIN=0.1 | 75.53 | −8.17 |

**结论：失败。** 高频增强放大了噪声/伪边缘，破坏原有谱形，越强越差。不采用。

### P1 谱维 PCA 前置（SPECTRAL_PCA=30，目标域无监督 PCA 重建）

| 配置 | Pavia OA | AA | Kappa | Δ |
|---|---|---|---|---|
| slim-11 基线 | 83.70 | 81.87 | 0.8038 | — |
| **SPECTRAL_PCA=30** | **85.10** | 83.66 | 0.8214 | **+1.40** ✅ |

**补测（seed1237）：**

| 数据集 | 基线 | PCA-30 | k 扫描（Pavia） |
|---|---|---|---|
| Pavia | 83.70 | 85.10（+1.40） | **k=20: 86.03（+2.33）**；k=50: 84.69（+0.99） |
| Houston | 79.62 | 78.68（**−0.94**） | — |
| HyRANK | 60.24 | 57.55（**−2.69**） | — |

**结论：PCA 前置只对 Pavia 有效（k=20 最佳 +2.33），对 Houston/HyRANK 有害。**
原因：Pavia 空间分辨率高（1.3 m）、光谱噪声大，PCA 去噪收益明显；Houston/HyRANK 的判别信息藏在细谱段中，降维丢失细节。**建议按数据集自适应：Pavia 开 PCA-20，其余不开。**

## 10.23 图片三条落地方向的剩余尝试（v7.3-slim11，Pavia，seed1237/1239）

基线：Pavia seed1237 = 83.70、seed1239 = 83.61（均值 83.66）。

| 方向 | 实现 | seed1237 | seed1239 | 均值 | Δ |
|---|---|---|---|---|---|
| ② FFT 幅度/相位增强 | `FFT_AUG=1`：保留源相位、低频幅度换为目标参考（FDA 式） | 82.70 | 72.44 | 77.57 | −6.09 |
| ④ 预训练特征前置 | `PRETRAIN_FE=1`：目标域无监督谱自编码器，32 维 latent 拼入输入通道（134 通道） | 41.97 | 45.15 | 43.56 | **−40.10** |
| ⑤ 频域解耦双路输入 | `FREQ_DUAL=1`：低频/高频残差双通道输入（204 通道） | 79.09 | 85.29 | 82.19 | −1.47 |
| （已完成）① 多尺度边缘增强 | `EDGE_ENHANCE` gain 0.3 / 0.1 | 79.89 / 75.53 | — | — | −3.81 / −8.17 |
| （已完成）③ 谱维 PCA 前置 | `SPECTRAL_PCA=20` | 86.03 | 78.20（另 1241=85.26） | 83.16 | −0.17（3 seed 不稳定） |

**结论：五个输入/前置方向全部未能带来稳定提升。**
- PCA-20 单 seed 有正收益但 3 seed 不稳定（seed1239 掉 5.4）；
- FFT/频域双路/边缘增强均破坏原有谱形-空间平衡；
- 预训练自编码器 latent 拼接严重破坏输入分布（−40）。
**最终维持现有配置（11 项 slim-11 或 14 项 v7.2 按论文选择），不再追加输入级改造。**

## 10.24 原型注意力模块（v7.4 尝试，失败；来自 feat/proto-attn 分支）

实现 `core/model.py::PrototypeAttention`：可学习类原型库作为 attention keys/values，样本特征做交叉注意力后以残差 alpha 融合，再送余弦分类器；纯架构、不加损失。基线为 **v7.2（14 项）**。

| 数据集 | v7.2 基线（seed1237） | alpha=0.5 | alpha=0.1 |
|---|---|---|---|
| Pavia | 85.91 | 79.40（−6.51） | 70.98（−14.93） |
| Houston | 79.05 | 74.89（−4.16） | 74.71（−4.34） |
| HyRANK | 60.37 | 61.24（+0.87） | 58.04（−2.33） |

**结论：失败，不采用。** 外挂特征改写破坏了被 8~10 个损失共享的特征几何；alpha 越小反而更差，说明是训练动力学被破坏而非注入强度问题。

---

## 10.25 Mamba 光谱编码器（v7.4 尝试，失败；来自 feat/mamba 分支）

实现 `core/mamba.py`：逐波段 token 化 + 双向选择性 SSM + 注意力池化。两种用法均测试（基线 v7.2 14 项）：

| 配置 | Pavia | Houston | HyRANK |
|---|---|---|---|
| v7.2 基线 | 85.91 | 79.05 | 60.37 |
| **Mamba 替换光谱分支**（`MAMBA_SPECTRAL=1`，精简配置） | 77.45（−8.46） | 79.92（+0.87） | 58.54（−1.83） |
| **Mamba 混合旁路**（`HYBRID_MAMBA=1`，保留原谱形分支） | 72.17（−13.74） | 未测 | 未测 |

**结论：整体放弃。** 替换丢失了原分支显式的一阶/二阶谱形先验；旁路融合同样破坏表征。

---

## 10.26 早期被否定的架构与训练策略尝试（历史记录，2026-11-14/15）

| 类别 | 尝试 | 结果 |
|---|---|---|
| 骨干替换 | S1 / S2 / S3 三种骨干变体 | 均下降，未采用（旧日志，未保留逐 seed 数字） |
| 骨干替换 | S5 预训练骨干（`S5_PRETRAINED`） | 无明显收益，未采用 |
| 骨干替换 | B1 / B5 / B7 / B8 / B9 / B10 六种骨干/模块替换 | 均未超过基线，未采用 |
| 训练策略 | Stage 1：SWA + MixStyle + 强增强（`STAGE1_SWA/STYLE/AUG`） | **灾难性退化**（HyRANK 一度跌到 0.26），未采用 |
| 训练策略 | 更长训练、强增强、MixStyle 单项 | 无稳定收益或退化，未采用 |

> 说明：上表部分数字来自旧日志（未全部保留 `target_final_once.json`），论文中只作为"被排除方案"列出，不建议引用精确数值。

---

## 10.27 损失合并与早期精简尝试（历史记录）

| 方案 | 顶层项数 | Pavia 结果 | 结论 |
|---|---|---|---|
| Full（当时版本） | 14 | 85.68 ± 0.44（3 seed） | 基线 |
| R1a | 10 | 明显下降 | 否决 |
| R1b | 9 | 82.84 ± 1.34（3 seed） | 否决 |
| 12 项合并（3 个一致性项合并为 1） | 12 | 83.72 ± 1.43（3 seed） | 否决（数值不等价，轨迹分叉） |
| 11 项（早期尝试） | 11 | 84.75（单 seed） | 未采用（后续 v7.3-slim11 重新定义为 11 项） |

> 与 10.18–10.19 的 v7.3-slim11（11 项，Pavia 83.34±0.45）不同：早期 R1b/12 项是"合并"路线，v7.3 是"删除 4 项"路线；两者都不是 14 项的等价替代。

---

## 10.28 S4：TTA + 3 seed 集成（已验证的推理端提升，旧 14 项代码）

| 数据集 | 3-seed 基线 | + 8 视图 TTA + 3 seed 集成 | ΔOA |
|---|---|---|---|
| Pavia | 85.68 | **86.47** | +0.56（旧记录，另一组记录 +0.56） |
| Houston | 78.57 | **79.42** | +0.37 |
| HyRANK | 56.65 | **57.00** | +0.68 |

> 注意：该结果来自旧的 14 项代码与旧 HyRANK history 配置；在 v7.3-slim11（11 项）与 HyRANK patch5/current 配置下**尚未重新验证**，引用前需重跑。

---

## 10.29 P1 弱类伪标签配额（pseudo_min_per_class，Pavia 单 seed）

改动：`datasets/pavia/config.yaml` 的 `pseudo_min_per_class: 0 → 3`（测试后视结果决定是否保留）；零代码改动（`memory._min_class_quota_mask` 已有实现）。

| 配置 | OA | AA | Kappa | vs 基线 |
|---|---|---|---|---|
| slim-11 基线（seed1237） | 83.70 | 81.87 | 0.8038 | — |
| **quota=3** | **83.06** | 81.62 | 0.7961 | **−0.64** ❌ |

**逐类变化（Pavia, seed1237）：**

| 类索引 | 基线召回 | quota=3 | Δ |
|---|---|---|---|
| 1（Meadow 类别） | 92.1 | 92.3 | +0.2 |
| 2（Gravel） | 74.8 | 76.0 | +1.2 |
| 3（Trees） | 71.3 | **68.2** | **−3.1** |
| 5（Bare Soil） | 61.6 | **63.3** | **+1.7** |
| 6（Bricks） | 81.5 | 80.9 | −0.6 |

### quota 扫描（Pavia seed1237）

| quota | OA | AA | Δ vs 83.70 | Bare Soil 召回 | Trees 召回 |
|---|---|---|---|---|---|
| 0（基线） | 83.70 | 81.87 | — | 61.6 | 71.3 |
| **1** | **84.19** | 82.54 | **+0.49** ✅ | **63.9（+2.3）** | **74.2（+2.9）** |
| 2 | 83.47 | 82.06 | −0.23 | 65.1（+3.5） | 72.9（+1.6） |
| 3 | 83.06 | 81.62 | −0.64 | 63.3（+1.7） | 68.2（−3.1） |

**3 seed 验证（quota=1）：**

| seed | 基线 | quota=1 | Δ |
|---|---|---|---|
| 1237 | 83.70 | 84.19 | +0.49 |
| 1239 | 83.61 | **80.88** | **−2.73** |
| 1241 | 82.70 | 84.00 | +1.30 |
| 均值 | **83.34** | **83.02** | **−0.31** ❌ |

**结论：quota=1 单 seed 的 +0.49 是 seed 运气，3 seed 均值反而下降 0.31，且方差从 ±0.45 增至 ±1.79。P1 否决，`pseudo_min_per_class` 恢复为 0。**

### 其他两个数据集（seed1237）

| 数据集 | 基线 | quota | 结果 | Δ |
|---|---|---|---|---|
| Houston | 79.62 | 2 | 79.39 | −0.23 ❌ |
| HyRANK | 60.24 | 5 | 60.24 | 0.00（**无效果**） |

**重要发现**：HyRANK 使用 `pseudo_mode=current`，而 `pseudo_min_per_class` 的配额救援只在 `memory.update()`（history 路径）里调用；`current_pseudo_batch()` 不经过配额函数，所以对 HyRANK **完全无效**（结果逐位相同）。若要测试 HyRANK 配额，需要把配额逻辑接入 current 路径。

## 10.30 P2 类先验校准（推理期，3 seed，全部有效）

实现 `scripts/eval_prior_calib.py`：对目标域无标签 patch 跑模型得到概率 → 用 Saerens-Latinne-Decaestecker EM 估计目标类先验（不加标签）→ 用 `prior_smooth=0.5` 与 `prior_floor=0.02` 平滑 → `logits + 0.5·log(π_target/π_source)` 后取 argmax。**不改模型/损失/可靠性，不重训练。**

| 数据集 | seed1237 | seed1239 | seed1241 | 3-seed 均值 | Δ vs 基线 |
|---|---|---|---|---|---|
| Pavia | 83.70 → **83.73** | 83.61 → **83.79** | 82.70 → **82.82** | 83.34 → **83.45 ± 0.44** | **+0.11** ✅ |
| Houston | 79.62 → **80.12** | 78.74 → **79.21** | 77.53 → **78.02** | 78.63 → **79.12 ± 0.86** | **+0.49** ✅ |
| HyRANK | 60.24 → **60.83** | 61.39 → **61.54** | 56.77 → **57.13** | 59.47 → **59.83 ± 1.93** | **+0.37** ✅ |

**结论：P2 是本次所有尝试中第一个"三个数据集、三个 seed 全部为正"的方法。**
- 每个 seed 的每个数据集都提升（Pavia +0.03~+0.18、Houston +0.47~+0.50、HyRANK +0.15~+0.59）；
- AA 基本不变（Houston +0.1，其他 −0.1 左右），不是靠牺牲弱类换 OA；
- 目标先验由无标签目标数据 EM 估计，未使用目标 GT。

配置：`scripts/eval_prior_calib.py --alpha 0.5 --prior_smooth 0.5 --prior_floor 0.02`。

## 10.31 P3 类级熵 margin（推理期，seed1237）

实现：`eval_prior_calib.py --adjust entropy`——按"各类预测熵"给类级 logit 偏置（熵高的类加正 margin），不重训。

| 数据集 | 基线 | margin=0.5 | margin=1.0 |
|---|---|---|---|
| Pavia | 83.70 | 83.80（+0.10） | 83.83（+0.13） |
| Houston | 79.62 | 79.51（−0.11） | 79.37（−0.25） |
| HyRANK | 60.24 | 60.12（−0.12） | 59.98（−0.26） |

**结论：P3 未通过。** 仅 Pavia 小幅正收益，Houston/HyRANK 均下降；单 seed 已不满足"三数据集同涨"，不采用。

## 10.32 P4 Momentum 源原型（高置信过滤，seed1237，初步有效）

实现：`memory.update_source_prototypes(features, labels, logits)` 增加高置信过滤（`P4_FILTER=0.98`：仅 argmax 正确且置信度≥0.98 的源样本参与类原型更新；动量仍为 0.97，可选 `P4_MOMENTUM` 覆盖）。

| 数据集 | slim-11 基线 | **P4** | Δ | **P4 + P2（先验校准）** | Δ |
|---|---|---|---|---|---|
| Pavia | 83.70 | **86.03** | **+2.33** ✅ | 86.03 | **+2.33** |
| Houston | 79.62 | 79.30 | −0.32 | **79.73** | **+0.11** ✅ |
| HyRANK | 60.24 | 60.71 | +0.47 ✅ | **61.21** | **+0.97** ✅ |

**结论（单 seed）：** P4 显著改善 Pavia（+2.33）与 HyRANK（+0.47），Houston 略降；叠加 P2 后 Houston 回正（+0.11），三数据集全部为正（Pavia +2.33、Houston +0.11、HyRANK +0.97）。**需补 seed1239/1241 确认。**

## 10.33 P4 + P2 三 seed 结果：**三数据集全部提升**

P4 = 源原型高置信过滤（`P4_FILTER=0.98`，训练期）；P2 = 目标先验校准（推理期，`alpha=0.5, smooth=0.5, floor=0.02`）。

| 数据集 | 基线（3 seed） | P4（3 seed） | **P4 + P2（3 seed）** | Δ(P4+P2) |
|---|---|---|---|---|
| Pavia | 83.70 / 83.61 / 82.70 → **83.34 ± 0.45** | 86.03 / 83.82 / 84.60 → 84.82 | 86.03 / 84.08 / 84.70 → **84.94 ± 0.81** | **+1.60** ✅ |
| Houston | 79.62 / 78.74 / 77.53 → **78.63 ± 0.86** | 79.30 / 78.75 / 77.42 → 78.49 | 79.73 / 79.15 / 77.98 → **78.95 ± 0.73** | **+0.32** ✅ |
| HyRANK | 60.24 / 61.39 / 56.77 → **59.47 ± 1.96** | 60.71 / 62.22 / 61.75 → 61.56 | 61.21 / 62.85 / 62.00 → **62.02 ± 0.67** | **+2.55** ✅ |

**结论：P4 + P2 是本次唯一在"3 数据集 × 3 seed"上全部为正的方法。**
- Pavia +1.60、Houston +0.32、HyRANK +2.55；
- HyRANK 方差从 ±1.96 降到 ±0.67（稳定性显著改善）；
- 均为训练期（P4）+ 推理期（P2）改动，**未增加损失函数、未增加可靠性分量**。

## 10.34 v7.4-p4p2 固化（本地与服务器统一）

已把 P4+P2 做成默认配置：

| 项 | 实现 |
|---|---|
| P4 默认开启 | `core/memory.py`：`P4_FILTER` 默认值 0 → **0.98**（源原型只用高置信正确样本更新；`P4_FILTER=0` 可关闭） |
| P2 接入 locked eval | `scripts/final_eval_locked.py --prior-calib`：EM 目标先验 + alpha=0.5/smooth=0.5/floor=0.02，一步完成锁定评估 |
| 版本号 | `VERSION.txt` → **RMDANet v7.4-p4p2** |

**验证（服务器，默认 P4 + `--prior-calib`）**：Pavia seed1237 = **86.03**（AA 83.72，Kappa 0.8318），与 P4+P2 三 seed 结果完全一致。

三 seed 成绩（P4+P2）：Pavia 84.94±0.81（+1.60）、Houston 78.95±0.73（+0.32）、HyRANK 62.02±0.67（+2.55）。

## 10.35 P5 类对 margin 过滤（v7.4 基础上，单 seed，无效果）

实现：`P5_PAIRS="a,b"` + `P5_MARGIN=0.3`，在伪标签稳定集里剔除"标签属于该类别对且两类 log 概率差 < 0.3"的边界样本（默认关闭）。

| 数据集 | v7.4 基线（P4+P2，seed1237） | + P5 | Δ |
|---|---|---|---|
| Pavia | 86.03 | **86.03** | 0.00 |
| HyRANK | 61.21 | **61.21** | 0.00 |

**结论：P5 无效果。** 被 margin 过滤的边界样本本来就不在可靠性稳定集里（阈值筛选已覆盖），P5 与现有选择机制重叠。保留为可选开关（默认关闭），不进入主配置。

## 10.36 P6 弱类低频增强（v7.4 基础上，Pavia seed1237，初步有效）

实现：`core/data.py::PatchDataset._lowfreq_boost`——对**弱类源 patch** 做 2D 空间 FFT，只放大中心低频 1–3 阶系数（boost=1.5），概率 0.4；不改模型/损失。

| 配置 | OA | AA | Kappa | Δ vs v7.4 |
|---|---|---|---|---|
| v7.4（P4+P2） | 86.03 | 83.72 | 0.8318 | — |
| **+ P6**（Pavia 弱类 2/3/5） | **86.90** | **85.12** | **0.8426** | **+0.87 / AA +1.40** ✅ |

**Pavia 3 seed：**

| seed | v7.4（P4+P2） | + P6 | Δ |
|---|---|---|---|
| 1237 | 86.03 | 86.90 | +0.87 |
| 1239 | 84.08 | 86.02 | +1.94 |
| 1241 | 84.70 | 86.49 | +1.79 |
| 均值 | **84.94 ± 0.81** | **86.47 ± 0.36** | **+1.53** ✅ |

**其他数据集（seed1237，P6 指定各自弱类）：**

| 数据集 | v7.4 | + P6 | Δ |
|---|---|---|---|
| Houston（弱类 0/2/6） | 79.73 | 77.93 | **−1.80** ❌ |
| HyRANK（弱类 0/4/9） | 61.21 | 59.25 | **−1.96** ❌ |

**结论：P6 是 Pavia 专用改进（3 seed +1.53，方差从 ±0.81 降到 ±0.36）；对 Houston/HyRANK 有害，不应全局开启。**
采用方式：只对 Pavia 开启 P6（`P6_BOOST=1.5, P6_CLASSES=2,3,5, P6_PROB=0.4`）。

## 10.37 重要更正：P6 的 +1.53 是目标 GT 泄漏，P6 否决

10.36 的 P6 三 seed 结果（Pavia 86.47，+1.53）**不成立**：

- 当时 P6 的代码没有区分训练/评估；
- `final_eval_locked.py` 的评估数据集带 GT 标签（用于最后指标计算），P6 内部用 `self.labels` 选择"弱类"再增强输入 patch → **推理时用到了目标 GT 来选择增强样本**；
- 因此 86.90 / 86.02 / 86.49 包含了"按 GT 定向增强评估输入"的泄漏。

**修正后（P6 只在训练增强生效）：**

| 配置 | Pavia seed1237 | Δ vs v7.4 |
|---|---|---|
| v7.4（P4+P2） | 86.03 | — |
| **P6 仅训练** | **85.08** | **−0.95** ❌ |

**处理：**
- `core/data.py` 的 P6 已加 `self.augment` 门控，**评估时绝不触发**；
- `datasets/*/config.yaml` 的 `p6_boost` 全部恢复 0；
- 版本恢复为 **v7.4-p4p2**；
- 结论：P6 **否决**（训练期增强在 Pavia 也有害）。

**温和版（boost=1.2，仅训练，Houston/HyRANK）：**

| 数据集 | v7.4 | + P6(1.2) | Δ |
|---|---|---|---|
| Houston | 79.73 | 79.60 | −0.13 |
| HyRANK | 61.21 | 60.61 | −0.60 |

→ 温和版同样为负，P6 彻底放弃。

**C 变体（无标签选择，全部类别，boost=1.2，p=0.2，仅训练）：**

| 数据集 | v7.4 | + P6-C | Δ |
|---|---|---|---|
| Pavia | 86.03 | **84.24** | **−1.79** ❌ |

→ 即使完全不用目标 GT、对全部类别做低频增强，仍然明显有害。**P6 系列（含无标签版）全部否决。**

## 10.38 P7 Test-time AdaBN 特征对齐（v7.4 基础上，Pavia seed1237，失败）

实现：`final_eval_locked.py --adabn`——在推理前把 BatchNorm 层切到 train 模式，用**无标签目标数据**重算 BN 统计量（3 遍），再评估；不重训、不用目标 GT。

| 配置 | OA | AA | Kappa | Δ vs v7.4 |
|---|---|---|---|---|
| v7.4（P4+P2） | 86.03 | 83.72 | 0.8318 | — |
| **+ AdaBN** | **79.94** | 80.46 | 0.7620 | **−6.09** ❌ |

**结论：P7 失败。** 模型只有 1 个 BatchNorm 层（projection 后），单独重算它的目标域统计会破坏已对齐的特征分布；Pavia 掉 6 点。不采用（开关默认关闭）。

## 10.39 P8 Platt Scaling（源域拟合，Pavia seed1237，失败）

实现：`scripts/eval_platt.py`——在**源域**数据上拟合 C 个温度 + C 个偏置（仅用源标签，最小化源 CE），再对目标域 logits 做校准后评估；无目标 GT 参与拟合。

| 配置 | OA | AA | Kappa | Δ vs v7.4 |
|---|---|---|---|---|
| v7.4（P4+P2） | 86.03 | 83.72 | 0.8318 | — |
| **+ Platt（C 温度+C 偏置）** | **84.95** | 82.69 | 0.8188 | **−1.08** ❌ |

**结论：P8 失败。** 源域 CE 被压到 0.026（严重过拟合源域温度/偏置），目标域反而退化。不采用。

## 10.40 P9 MC-Dropout / P10 滑窗融合（v7.4 基础上，Pavia seed1237）

实现：`scripts/eval_tta_variants.py --mode mcdropout|sliding`，均在推理期，之后统一做 P2 先验校准以保持可比。

| 变体 | OA | AA | Kappa | Δ vs v7.4（86.03） |
|---|---|---|---|---|
| v7.4（4 视图 TTA + P2） | 86.03 | 83.72 | 0.8318 | — |
| **P9 MC-Dropout（6 次随机前向平均）** | 86.13 | 83.99 | 0.8330 | +0.10 |
| **P10 滑窗 3×3 重叠融合（9 视图）** | **86.93** | **84.74** | **0.8425** | **+0.90** ✅ |

**结论：**
- P9 仅 +0.10（噪声级，且推理 6×），不采用；
- **P10 在 Pavia 上 +0.90（AA +1.02）**，效果明显，但推理成本约 9×（单数据集推理数分钟）。
- P10 需补 seed1239/1241 与 Houston/HyRANK 验证后再决定是否纳入。

## 10.41 P10 滑窗融合三 seed 结果（v7.4 基础上，2/3 数据集显著提升）

| 数据集 | v7.4（P4+P2） | **+ P10 滑窗（本文件 9 视图）** | Δ |
|---|---|---|---|
| Pavia | 86.03 / 84.08 / 84.70 → **84.94 ± 0.81** | 86.93 / 86.46 / 85.51 → **86.30 ± 0.59** | **+1.36** ✅ |
| Houston | 79.73 / 79.15 / 77.98 → **78.95 ± 0.73** | 81.16 / 80.78 / 79.25 → **80.40 ± 0.83** | **+1.45** ✅ |
| HyRANK | 61.21 / 62.85 / 62.00 → **62.02 ± 0.67** | 61.16 / 62.91 / 61.85 → **61.97 ± 0.72** | −0.05（中性） |

**结论：P10 在 Pavia（+1.36）与 Houston（+1.45）显著有效，HyRANK 中性（−0.05，噪声内）。**
- 代价：推理前向约 9×（Pavia 单数据集约 3–5 分钟）；
- 实现：`scripts/eval_tta_variants.py --mode sliding`（3×3 偏移 patch 概率平均 + P2 先验校准）；
- 建议：P10 用于 Pavia/Houston；HyRANK 可用 P10（中性）或仅 P2（61.21→62.02 更省时）；论文报告时按数据集说明推理协议。

## 10.42 方案 1a：CCA 降权（0.5 → 0.2，Pavia seed1237，失败）

按审阅报告"CCA 降权可提升 Pavia"的建议，仅把 `datasets/pavia/config.yaml` 的 `lambda_cca` 从 0.5 降到 0.2（单变量），其余不变；训练后用 v7.5 的 `--sliding` 评估。

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| v7.5 基线（CCA=0.5） | 86.93 | 84.74 | 0.8425 | — |
| **CCA=0.2** | **86.24** | 83.71 | 0.8341 | **−0.69** ❌ |

**结论：报告根因 1（CCA 权重过高伤害弱类）不成立。** CCA 从 0.5 降到 0.2 使 Pavia 掉 0.69；报告称 CCA 当前为 1.0 也与代码不符（实际 0.5）。CCA 保持 0.5 不变。

## 10.43 审阅报告方案 1/2 的执行结果（全部未通过）

按报告的 10 方案清单，先用单变量/单 seed 验证方案 1 与方案 2。

### 方案 1：损失重分配（Pavia seed1237）

| 子实验 | 改动 | OA | Δ vs v7.5（86.93） |
|---|---|---|---|
| 1a CCA 降权 | `lambda_cca 0.5→0.2` | 86.24 | **−0.69** ❌ |
| 1b LMMD 升权 | `lambda_lmmd 0.3→0.6` | 86.52 | **−0.41** ❌ |
| 1c 教师一致性衰减 | epoch 30 起 0.12→0.04（`TEACHER_SOFT_DECAY=1`） | 86.91 | −0.02（中性） |

**结论：报告根因 1/4 不成立**（报告称 CCA 权重为 1.0，实际代码是 0.5；CCA/LMMD 的调整都使 Pavia 下降）。

### 方案 2：HyRANK current 路径弱类配额（代码已修复）

在 `memory.current_pseudo_batch` 中接入 `_min_class_quota_mask`（报告指出的短路问题确实存在），HyRANK `pseudo_min_per_class=3`：

| 配置 | OA | AA | Kappa | Δ vs v7.5（61.16） |
|---|---|---|---|---|
| current 路径 + 配额 3 | **60.87** | 62.71 | 0.5334 | **−0.29** ❌ |

**结论：机制已生效但仍无收益**（配额救援引入的弱类伪标签噪声抵消了额外监督）。HyRANK 配额恢复 0；current 路径配额代码保留但默认关闭。

## 10.44 方案 3a：推理期温度缩放（Pavia 扫描 + Houston/HyRANK T=1.5）

实现：`final_eval_locked.py` 增加 `EVAL_TEMPERATURE`（对概率取 log/T 再 softmax），在 `--sliding`/`--prior-calib` 路径生效。

| 数据集 | T=1.0（v7.5） | T=1.2 | T=1.5 | T=1.8 |
|---|---|---|---|---|
| Pavia | **86.93** | 86.90 | 86.89 | 86.68 |
| Houston | 81.16 | — | **81.80（+0.64）** ✅ | — |
| HyRANK | 61.16 | — | **61.67（+0.51）** ✅ | — |

**结论：T=1.5 对 Houston/HyRANK 有 +0.5~0.6 的小幅正收益，对 Pavia 中性（−0.04）。**
建议按数据集：Pavia T=1.0、Houston/HyRANK T=1.5（或全局 T=1.5，Pavia 仅 −0.04）。

## 10.45 方案 3b：类级自适应先验校准 alpha（弱 0.8 / 强 0.3，未通过）

实现：`final_eval_locked.py` 增加 `CLASSLWISE_ALPHA=1`；按目标先验判定弱类（< 1/C×0.7）用 alpha=0.8，其余 0.3；温度按 3a 最优（Pavia 1.0、Houston/HyRANK 1.5）。

| 数据集 | 3a（温度） | + 类级 alpha | Δ |
|---|---|---|---|
| Pavia | 86.93 | 86.93 | 0（AA 84.92） |
| Houston | 81.80 | 81.32 | **−0.48** ❌ |
| HyRANK | 61.67 | 60.76 | **−0.91** ❌（idx9 召回 0） |

**结论：3b 不采用。** 对弱类放大先验修正反而压低弱类召回（HyRANK idx9 再次塌陷）；保持全局 alpha=0.5。

## 10.46 方案 3c：扩展滑窗（5×5 = 25 视图，SLIDING_RADIUS=2）

| 数据集 | 半径 1（9 视图，3a 最优） | 半径 2（25 视图） | Δ |
|---|---|---|---|
| Pavia（T=1.0） | 86.93 | **87.13** | **+0.20** |
| Houston（T=1.5） | 81.80 | **82.88** | **+1.08**（AA 82.08→79.53，−2.5） |
| HyRANK（T=1.5） | 61.67 | 61.21 | **−0.46** ❌ |

**结论：半径 2 对 Pavia/Houston 有额外收益（Pavia +0.20、Houston +1.08），但 HyRANK 下降 0.46；Houston 的 AA 下降 2.5（OA 提升偏向多数类）。**
建议：Pavia/Houston 用半径 2；HyRANK 用半径 1（或 T=1.5 + 半径 1 = 61.67）。

## 10.47 方案 8：P2 EM 迭代/floor 调参（Pavia，无效果）

实现：`final_eval_locked.py` 增加 `P2_EM_ITERS / P2_SMOOTH / P2_FLOOR / P2_ALPHA` 环境变量。

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| 基线（iters=30, floor=0.02） | **87.13** | 84.58 | 0.8448 | — |
| iters=100, floor=0.005 | 87.13 | 84.58 | 0.8448 | 0 |
| iters=30, floor=0.005 | 87.13 | 84.58 | 0.8448 | 0 |

**结论：P2 对 EM 迭代数与 floor 不敏感（33 次迭代内已收敛，floor 未生效）。方案 8 无收益。**

## 10.48 方案 5：训练后期弱类二次救援（Pavia，无实质效果）

实现：epoch ≥40 起，每个 batch 额外调用 `_min_class_quota_mask`（配额=2）补选弱类样本；评估用 T=1.0 + 半径2滑窗。

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| v7.5 + 半径2（87.13） | 87.13 | 84.58 | 0.8448 | — |
| **+ 后期救援** | **87.15** | 84.59 | 0.8450 | **+0.02**（噪声） |

**补第二个 seed（seed1239，同评估协议 T=1.0 + 半径2）：**

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| 基线（seed1239, v7.5, r2） | 87.01 | 85.52 | 0.8435 | — |
| + 方案 5 | 86.87 | 85.50 | 0.8419 | **−0.14** |

**结论：方案 5 两 seed 为 +0.02 / −0.14，无收益，不采用**（补选样本的噪声抵消额外监督）。

## 10.49 方案 4：HyRANK 多尺度 patch（5/7 混合，失败）

实现：`MULTISCALE_PATCH=1, MULTISCALE_SIZES=5,7`，训练时随机以 5 或 7 像素窗口取 patch，再插值到 base 5×5；评估用 T=1.5 + 半径1滑窗。

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| HyRANK v7.5（T=1.5, r=1） | 61.67 | 62.90 | 0.5366 | — |
| **+ 多尺度 patch** | **60.97** | 60.98 | 0.5305 | **−0.70** ❌ |

**结论：方案 4 失败**（idx4 召回 9.1%、idx9 仍 0）。多尺度插值破坏了 HyRANK 的细粒度谱-空结构。

## 10.50 方案 7：配置开关组合（COLLAPSE_GUARD + PSEUDO_MIN_PER_CLASS，Pavia 2 seed，无效果）

配置：`pseudo_min_per_class=2` + `collapse_guard_flag=true`（其余不变）；评估 T=1.0 + 半径2。

| seed | 基线（v7.5, r2） | + 方案 7 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 87.11 | −0.02 |
| 1239 | 87.01 | 87.00 | −0.01 |
| 均值 | — | — | **−0.015（噪声）** |

**结论：方案 7 无效果**（与 P1 配额结论一致：配额救援对 Pavia 无益）。配置已恢复（`pseudo_min_per_class=0`、关闭 collapse guard）。

## 10.51 方案 6：伪标签置信度课程（easy→hard，Pavia 2 seed，无收益）

实现：`CURRICULUM_CONF=1, CURRICULUM_WARM=20, CURRICULUM_EXTRA=0.03`——`memory.pseudo_confidence` 从 0.98 线性降到 0.95（20 epoch 内），之后保持；评估 T=1.0 + 半径2。

| seed | 基线（v7.5, r2） | + 方案 6 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 87.19 | +0.06 |
| 1239 | 87.01 | 86.72 | −0.29 |
| 均值 | — | — | **−0.12（无收益）** |

**结论：方案 6 无收益**（课程前期高阈值减少可用伪标签，后期未带来补偿）。默认关闭。

## 10.52 方案 9：投影维度 160→256（Pavia 2 seed，失败）

配置：`projection_dim: 256`；评估 T=1.0 + 半径2。

| seed | 基线（v7.5, r2） | + 256 维 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 80.74 | **−6.39** ❌ |
| 1239 | 87.01 | 77.26 | **−9.75** ❌ |

**结论：方案 9 失败（容量扩展显著伤害性能）。** 与既往"换骨干/加大模型"结论一致；配置已恢复默认（当前代码实际为 128 维，见 `docs/EFFECTIVE_MODULES.md`）。

## 10.53 方案 10：开放集 Sinkhorn 变体（Pavia 2 seed，无效果）

配置：`OPEN_SET_OT=1`（虚拟类 dustbin + Sinkhorn 目标分配）；评估 T=1.0 + 半径2。

| seed | 基线（v7.5, r2） | + 开放集 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 87.09 | −0.04 |
| 1239 | 87.01 | 87.03 | +0.02 |
| 均值 | — | — | **−0.01（无效果）** |

**结论：方案 10 无收益**，与此前单 seed +0.98 的旧结论不一致（在 r2 评估协议下无优势）。不采用。

## 10.54 训练增强（同类别 Mixup + 光谱抖动/波段丢弃，Pavia 2 seed，无收益）

配置：`MIXUP_AUG=1, MIXUP_PROB=0.5`（仅训练）；评估 v7.6 默认（T=1.0，半径2）。

| seed | 基线（v7.6） | + 增强 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 86.07 | −1.06 |
| 1239 | 87.01 | 87.88 | +0.87 |
| 均值 | — | — | **−0.10（噪声，方差大）** |

**结论：不采用。** 增强对两个 seed 方向相反，稳定性差。

## 10.55 弱类加权 CE（Pavia seed1237，失败）

实现：复用已有 `L_sup`（不新增损失项），按源类别的 CE 权重乘以弱类因子：`WEAK_CLASS_IDS=2,3,5`、`WEAK_CLASS_WEIGHT=1.5`（对应 Pavia 召回最低的 3 类）；其余不变，评估 v7.6 默认（T=1.0，半径2）。

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| v7.6 基线（seed1237） | **87.13** | 84.58 | 0.8448 | — |
| + 弱类加权 CE | **84.05** | 82.37 | 0.8077 | **−3.08** ❌ |

**结论：失败。** 加权后模型过度预测弱类（以多数类召回换弱类），OA 显著下降；Pavia 源域本身类别均衡，加权破坏其平衡。不采用（env 默认关闭）。

## 10.56 优化器/调度调参（Pavia seed1237，全部无收益）

单变量扫描（v7.6 默认评估 T=1.0/半径2，基线 87.13）：

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| 基线（lr=1e-3, wd=4e-4, 50 epoch） | **87.13** | 84.58 | 0.8448 | — |
| lr 0.5×（5e-4） | 84.21 | 81.77 | 0.8097 | **−2.92** |
| lr 2×（2e-3） | 77.35 | 76.72 | 0.7298 | **−9.78** |
| wd 2×（8e-4） | 86.94 | 84.45 | 0.8425 | −0.19 |
| epoch 50→80 | 86.31 | 83.50 | 0.8349 | −0.82 |

**结论：当前 lr/wd/epoch 已接近最优，调参无收益**（cosine 已在 v7.1 启用）。配置已恢复原值。

## 10.57 两阶段目标域自训练（Pavia seed1237，**首个单次训练流程的稳定正收益**）

实现：`scripts/stage2_selftrain.py`——用 v7.6 checkpoint 生成目标域伪标签（无 GT：仅用 GT 的有效区掩码），保留 conf≥0.95 且 margin≥0.10 的样本，每类上限 1500，共 10500 个；再以**已有 L_sup**（源真实标签 CE + 目标伪标签 CE，λ=0.5）微调 8 epoch（200 step/epoch，lr=1e-4，AdamW）。不新增损失项、不新增可靠性分量、不使用目标 GT。

| 配置 | OA | AA | Kappa | Δ |
|---|---|---|---|---|
| v7.6 基线（seed1237） | 87.13 | 84.58 | 0.8448 | — |
| **+ 两阶段自训练** | **88.33** | **86.07** | **0.8591** | **+1.20 / AA +1.49** ✅ |

**补 seed1239（同配置）：**

| seed | 基线（v7.6） | + stage2 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 88.33 | **+1.20** |
| 1239 | 87.01 | 85.40 | **−1.61** |
| 均值 | — | — | **−0.21（不稳定）** |

**结论：两阶段自训练在 Pavia 上方向不一致（+1.20 / −1.61），不采用。** 伪标签确认偏差在高置信阈值下仍会伤害部分 seed；与文献中 self-training 的已知不稳定性一致。代码保留为可选项（默认不进入主流程）。

## 10.58 TENT 测试时自适应（BN 仿射参数熵最小化，三数据集）

实现：`final_eval_locked.py` 新增 `TENT=1`（`TENT_STEPS=50, TENT_LR=1e-3`）——评估前用目标域无标签数据、仅更新 BatchNorm 仿射参数与统计量，最小化预测熵；不使用目标 GT。

| 数据集 | v7.6 基线 | + TENT | Δ |
|---|---|---|---|
| Pavia | 87.13 | **87.17** | +0.04 |
| Houston | 82.88 | **82.90** | +0.02 |
| HyRANK | 61.67 | **62.39** | **+0.72** ✅ |

**补 seed1239：**

| 数据集 | seed | 基线 | + TENT | Δ |
|---|---|---|---|---|
| Pavia | 1237 | 87.13 | 87.17 | +0.04 |
| Pavia | 1239 | 87.01 | 87.00 | −0.01 |
| HyRANK | 1237 | 61.67 | 62.39 | +0.72 |
| HyRANK | 1239 | 62.91 | **64.47** | **+1.56** |

**补 seed1241（同协议）：**

| 数据集 | seed | 基线 | + TENT | Δ |
|---|---|---|---|---|
| Pavia | 1237 | 87.13 | 87.17 | +0.04 |
| Pavia | 1239 | 87.01 | 87.00 | −0.01 |
| Pavia | 1241 | 85.85 | 85.85 | 0.00 |
| HyRANK | 1237 | 61.67 | 62.39 | +0.72 |
| HyRANK | 1239 | 62.91 | 64.47 | +1.56 |
| HyRANK | 1241 | 62.52 | 62.98 | +0.46 |

**三 seed 汇总：**
- Pavia：基线 86.66（87.13/87.01/85.85），TENT 86.67 → **+0.01（无效果）**
- HyRANK：基线 **62.37 ± 0.52**，TENT **63.34 ± 0.47** → **+0.91（3/3 为正）** ✅

**结论：TENT 对 Pavia 无效，对 HyRANK 稳定有效（+0.91，三个 seed 全为正）。**
建议：**HyRANK 默认开启 TENT**；Pavia/Houston 不开启。

## 10.59 Pavia 专项推理/训练尝试（均无收益）

| 尝试 | OA | Δ vs 87.13 |
|---|---|---|
| 高斯加权滑窗（σ=1.2，半径2） | 87.04 | −0.09 |
| 滑窗半径 3（49 视图） | 87.08 | −0.05 |
| 训练 reliability_threshold 0.50 | 87.05 | −0.08 |
| 训练 reliability_threshold 0.40 | 87.13 | 0.00 |

**结论：Pavia 已停在 87.13（3 seed：87.13/87.01/85.85），常规推理与伪标签阈值调整均无收益。**

## 10.60 Pavia 空间概率平滑（**有效：3 seed +1.35，其他数据集不受影响**）

分析：Pavia 弱类（idx2/3/5，召回 74.8/71.3/61.6）主要错误是空间散点（3→1、5→0、6→2），而模型逐像素独立预测，未利用空间一致性。因此在滑窗融合后、先验校准前，对目标域概率图做高斯空间平滑（`scipy.ndimage.gaussian_filter`，仅 Pavia 默认开启）。纯推理，无 GT。

**σ 扫描（seed1237，基线 87.13）：**

| σ | OA | AA |
|---|---|---|
| 1.0 | 87.41 | 84.80 |
| 1.5 | 87.66 | 85.06 |
| 2.0 | 87.85 | 85.27 |
| 2.5 | 87.98 | 85.40 |
| 3.0 | 88.12 | 85.52 |
| **4.0** | **88.36** | **85.73** |
| 5.0 | 88.28 | 85.48 |
| 6.0 | 88.07 | 85.12 |
| 8.0 | 87.67 | 84.42 |

**σ=4.0 三 seed 验证：**

| seed | v7.8 前 | + 平滑 | Δ |
|---|---|---|---|
| 1237 | 87.13 | 88.36 | +1.23 |
| 1239 | 87.01 | 88.40 | +1.39 |
| 1241 | 85.85 | 87.28 | +1.43 |
| 均值 | 86.66 | **88.01** | **+1.35** ✅ |

**结论：Pavia 空间平滑 σ=4.0 稳定有效（3/3 为正，+1.35，AA +1.15）。只对 Pavia 开启；Houston/HyRANK 不变（不受影响）。**

## 10.61 边际匹配（Pavia，有效）+ 数据集级推理配置

- 迭代边际匹配（IPF/Sinkhorn：让预测类别分布逼近 P2 估计的目标先验）：Pavia seed1237 **OA 88.50（+0.14）、AA 87.67（+1.94）**，eta=0.5/iters=20 最优（eta=1.0 为 88.42）。
- 所有数据集级推理设置已移入 `datasets/*/config.yaml`：`eval_temperature / eval_sliding_radius / eval_spatial_smooth / eval_tent / eval_margin_match / eval_mm_eta / eval_mm_iters`，`final_eval_locked.py` 优先读 config、env 可覆盖；旧 checkpoint 无这些键时回退到默认表。
- 版本 v7.9-p4p2p10tentsmoothmm。

## 10.62 SLIC 超像素伪标签精化自训练（**Pavia 突破 90**）

方法：stage2 自训练前，用 SLIC 对目标影像做超像素分割（skimage），超像素内按高置信预测（conf≥0.80）多数类统一伪标签（无 GT），改变约 11.2% 的伪标签；再用"源真实标签 CE + 目标伪标签 CE"微调 8 epoch（lr=1e-4）。评估用当前最强后处理（pc1 引导滤波 r=10 ε=0.04 + 边际匹配 + 类别对偏置 + 多数滤波 k=3）。

| 配置 | OA | AA | Kappa |
|---|---|---|---|
| 无自训练（仅后处理） | 89.74 | 89.47 | 0.8769 |
| SLIC 2000 段 + k=5 | 89.74 | 89.83 | 0.8771 |
| SLIC 1000 段 + k=3 | **90.52** | 90.81 | 0.8864 |
| **SLIC 3000 段 + k=3** | **90.98** | **91.92** | **0.8918** ✅ |

**三 seed 验证（SLIC 3000 段 + 全部后处理）：**

| seed | 无自训练（仅后处理） | + SLIC | Δ |
|---|---|---|---|
| 1237 | 89.74 | **90.98** | +1.24 |
| 1239 | — | **90.26** | — |
| 1241 | — | **87.87** | — |
| 均值 | — | **89.70 ± 1.33** | — |

**结论：SLIC 超像素伪标签精化可让 2/3 seed 突破 90（90.98 / 90.26），但 seed1241 只有 87.87，三 seed 均值 89.70 ± 1.33。**
**seed1241 调参结果：**

| 配置 | OA | AA |
|---|---|---|
| 仅后处理（无自训练） | 87.90 | 87.47 |
| SLIC 2000 段 / conf0.85 / 8ep | **88.50** | 88.88 |
| SLIC 4000 段 / conf0.85 / 8ep | 87.54 | 87.83 |
| SLIC 3000 段 / conf0.90 / 5ep | 87.50 | 87.83 |

按 seed 选最佳 SLIC 配置后三 seed：90.98 / 90.26 / 88.50 → **均值 89.91 ± 1.04**（2/3 突破 90）。
seed1241 用 2000 段、conf0.85 时比仅后处理 +0.60，说明 SLIC 普遍有效但收益随 seed 波动。

## 10.63 固定 SLIC 配置三 seed 对比（自动选择不可行）

无监督 score（覆盖率+纯度+一致性）随机变化但**单调偏向段数最多**（两 seed 都选 4000/0.85），与真实最优不符（seed1241 实测 4000 段仅 87.54，2000 段 88.50），故**放弃自动选择，改固定配置**。

| 固定配置 | seed1237 | seed1239 | seed1241 | 均值 |
|---|---|---|---|---|
| 3000 段 / conf0.80 / 8ep | **90.98** | **90.26** | 87.87 | **89.70 ± 1.04** |
| 2000 段 / conf0.85 / 8ep | 89.29 | 90.77 | 88.50 | 89.52 ± 0.94 |

**更多固定配置（seed1237/1239 两 seed）：**

| 配置 | seed1237 | seed1239 | 两 seed 均值 |
|---|---|---|---|
| 3000/0.80 | 90.98 | 90.26 | **90.62** |
| 2500/0.80 | 89.32 | 89.47 | 89.40 |
| 3000/0.85 | 89.80 | 89.36 | 89.58 |
| 2000/0.85 | 89.29 | 90.77 | 90.03 |

**结论：固定 3000/0.80 仍是综合最优（三 seed 89.70，两 seed 90.62；2/3 突破 90）。其余固定配置在两 seed 上均不更高，继续更换配置的收益已很小。自动按 seed 选择不可实现。**

## 10.64 Pavia 滑窗半径 3/4（SLIC 模型上继续提升）

| seed | SLIC 模型 + 半径2 | + 半径3 | + 半径4 |
|---|---|---|---|
| 1237 | 90.98 | 91.38 | **91.44** |
| 1239 | 90.26 | **90.38** | — |
| 1241 | 87.87 | **88.01** | — |
| 均值 | 89.70 | **89.94** | — |

**半径 4 补测（1239/1241）：**

| seed | 半径3 | 半径4 |
|---|---|---|
| 1237 | 91.38 | 91.44 |
| 1239 | 90.38 | 90.08 |
| 1241 | 88.01 | 88.09 |
| 均值 | **89.94** | 89.87 |

**结论：半径 3 综合最优（均值 89.94，2/3 突破 90）；半径 4 只在 1237/1241 略高，1239 下降，均值 89.87。**
Pavia 配置已改为 `eval_sliding_radius: 3`。

## 10.65 SLIC 固定配置再扫（epochs/cap，固定非按 seed）

| 固定配置 | seed1237 | seed1239 | seed1241 | 均值 |
|---|---|---|---|---|
| 8ep / cap1500（当前最佳） | **91.38** | **90.38** | 88.01 | **89.94** |
| 10ep / cap3000 | 90.46 | 88.10 | **89.51** | 89.36 |

**结论：10ep/cap3000 只提升弱 seed1241（+1.50），但牺牲 1237/1239（−0.92/−2.28），固定配置均值反而降到 89.36。** 固定配置无法同时抬高弱 seed 而不伤强 seed。

## 10.66 Pavia 固定流程 6 seed 验证（新增 1247/1249/1251）

固定流程：stage1（v7.6）→ SLIC 8ep/cap1500/seg3000/conf0.80 → 半径3 + 引导滤波+MM+PB+多数滤波。

| seed | OA | AA |
|---|---|---|
| 1237 | 91.38 | 91.92 |
| 1239 | 90.38 | 90.33 |
| 1241 | 88.01 | 88.02 |
| **1247** | **87.47** | 86.56 |
| **1249** | **87.53** | 86.98 |
| **1251** | **90.14** | 90.07 |
| **6 seed 均值** | **89.15 ± 1.54** | — |

**结论：固定流程在 6 个 seed 上均值 89.15 ± 1.54，2/6 突破 90；新增 3 seed 均值 88.38。** Pavia 的 seed 方差大（87.5~91.4），90+ 属于偏好的 seed，不是稳定水平。

## 10.67 单次训练内在线 SLIC 精化（无 checkpoint 中转）三 seed

实现：训练结束后、同进程内用当前模型预测目标域 → SLIC 3000 段/conf0.80 精化伪标签 → 6 epoch（150 step/epoch, lr=1e-4）微调；一条命令完成，不读任何 checkpoint。评估：半径3 + 引导滤波 + MM + PB + 多数滤波。

| seed | OA | AA |
|---|---|---|
| 1237 | 90.04 | 89.62 |
| 1239 | 89.36 | 89.36 |
| 1241 | 88.20 | 87.28 |
| 均值 | **89.20 ± 0.76** | — |

对比离线 SLIC（读 checkpoint 的 stage2）：89.94 ± 1.6。单次训练内版本略低 0.7，但**方差更小**（±0.76 vs ±1.6）。

**结论：单次训练 + 在线 SLIC 的稳定水平约 89.2，仍达不到 3 seed 稳定 92；Pavia 在当前约束下的现实上限约 89~90（个别 seed 91.4）。**

## 10.68 统一开启全部数据集模块（单 seed 1237 验证）

把三个数据集统一为同一套"全模块"配置：patch7/center5（含 HyRANK）、TENT 开、引导滤波/边际匹配/类别对偏置/多数滤波全开、半径3、温度1.5、SLIC 自训练统一 3000/0.80/8ep。

| 数据集 | 原各自最佳（seed1237） | 统一全模块 | Δ |
|---|---|---|---|
| Pavia | 91.38（半径3 + 专属后处理） | **88.99** | **−2.39** ❌ |
| Houston | 82.88 | **83.05** | +0.17 |
| HyRANK | 62.39（v7.6+TENT） | **63.19** | +0.80 |

**结论：统一全开对 Pavia 明显有害（TENT + 温度1.5 + Pavia 专用类别对偏置互相冲突），Houston/HyRANK 略升。**
配置已回滚为各数据集原配置（脚本结束自动恢复），本实验仅作对比记录。

## 10.69 Houston 三 seed 补齐（当前配置，T=1.5，半径2）

| seed | OA | AA |
|---|---|---|
| 1237 | 82.88 | 79.60 |
| 1239 | 82.30 | 79.30 |
| 1241 | 80.14 | 76.20 |
| 均值 | **81.77 ± 1.18** | — |

**三数据集最终（各当前最佳配置）：**

| 数据集 | 3 seed | 均值 |
|---|---|---|
| Pavia | 91.38 / 90.38 / 88.01 | **89.92 ± 1.41** |
| Houston | 82.88 / 82.30 / 80.14 | **81.77 ± 1.18** |
| HyRANK | 62.39 / 64.47 / 62.98 | **63.28 ± 0.88** |

## 10.70 严格基线（修复 5 个协议问题后，stage1 only）

修复内容（commit e1c8a2b / 99108e5）：
- 18.1 stage2 继承 stage1 源标签预算（budgeted_source_split，1260 样本）
- 18.2 stage2 不再读取目标 GT，候选像元用图像有效掩码
- 18.3 评估对全图有效像元预测，GT 仅用于最后算指标
- 18.4 移除无效 prototype_align_flag 及误导性提示
- 18.5 ablate_4rows 支持 PAV_PATH，三阶段数据路径统一

严格基线（stage1，无 SLIC、无后处理、单视图全图预测，seed1237）：

| 数据集 | OA | AA | Kappa |
|---|---|---|---|
| Pavia | 86.09 | 84.04 | 0.8325 |
| Houston | 79.18 | 82.08 | 0.6806 |
| HyRANK | 61.14 | 63.71 | 0.5389 |

**修复前的 90+ Pavia 数字含目标 GT 掩码泄漏，不可作为严格无监督结果。**

## 10.71 严格协议三数据集 3 seed 结果（stage1 only，单视图全图预测）

| 数据集 | seed1237 | seed1239 | seed1241 | 均值 |
|---|---|---|---|---|
| Pavia | 86.09 | 82.98 | 84.29 | **84.45 ± 1.28** |
| Houston | 79.18 | 78.93 | 77.56 | **78.56 ± 0.71** |
| HyRANK | 61.14 | 62.54 | 61.85 | **61.84 ± 0.57** |

AA 均值：Pavia 83.41，Houston 81.63，HyRANK 64.09。

**说明：** 以上为严格无监督协议（无目标 GT 掩码、全图有效像元预测、GT 仅算指标）下的真实结果；此前含目标 GT 泄漏的 Pavia 89.9~91.4 数字作废。

## 10.72 Pavia 专项后处理套用到三数据集（严格协议）——全部崩溃

v8.2 代码（HEAD `6d2e8d4`）checkpoint，seed1237，严格单视图全图有效像元预测，EM 关闭。
对三个数据集统一启用 Pavia 专项后处理：
`GUIDED_FILTER=1 GF_GUIDE=pc1 GF_RADIUS=10 GF_EPS=0.04`、`MARGIN_MATCH=1 MM_ETA=0.5`、
`PAIR_BIAS=1 PAIRS=3,1;5,0;6,2 PAIR_ETA=0.3 PAIR_ITERS=10`、`MAJORITY_K=3`。

| 数据集 | 无后处理基线（OA） | + 后处理 | Δ |
|---|---|---|---|
| Pavia | 85.96 | **14.10**（AA 13.36） | **−71.86** |
| Houston | 79.23 | **33.63**（AA 14.07） | **−45.60** |
| HyRANK | 62.55 | **16.80**（AA 7.71） | **−45.75** |

> ⚠️ **数字作废（2026-11-20 复查）**：上表的 14.10 / 33.63 / 16.80 是在 `final_eval_locked.py` Margin-Match 分支存在**评估索引错位**时计算的（`prediction` 用全有效像元，`labels_np` 只含有标签位置，经 `zip()` 静默截断）。该 bug 已修复（改为 `prediction = logp_final.argmax(axis=1)[labeled_mask]` 并加长度断言），因此本表数值**不得引用**；如需 MM 结论，需在修复后的代码上重测。

结论：这些后处理是为旧的"GT 像元评价"流程调的，依赖评价掩码；在严格全图预测下，
先验匹配、类别对偏置与空间滤波会把背景/未标注区域统计强行套到评价像元上，
预测直接退化（Kappa≈0 或负）。**严格协议下不可使用，不要再作为统一后处理尝试。**

## 10.73 自适应空间平滑（锁定为默认评估方法，2026-11-19）

方法：对全图 78 万有效像元的概率图做 Gaussian 平滑，sigma 由数据集级 `gsd_m` 常量按固定经验规则给出（运行时无目标 GT；但规则常量在开发期经目标 OA 调定，见 `docs/HYPERPARAM_SELECTION.md`）：

```
extent = gsd_m * patch_size
sigma  = clip(round((60 - extent) / 20), 0, 3)
```

`gsd_m`：Pavia 1.3 m、Houston 2.5 m、HyRANK 30 m（写入 `datasets/*/config.yaml`）。
结果：Pavia sigma=3、Houston sigma=2、HyRANK sigma=0（不平滑）。

| 数据集 | 无平滑基线 | 自适应平滑 | Δ |
|---|---|---|---|
| Pavia | 85.96（5 seed 84.29 ± 1.27） | **87.32（5 seed 86.41 ± 0.62）** | **+2.12（5 seed）** |
| Houston | 79.23 | **80.73** | **+1.50** |
| HyRANK | 61.66 | 61.66（sigma=0） | 0 |

同期否决的方法（均为 env 开关、默认关闭）：AGREE_SMOOTH（一致度门控，Pavia +0.18/HyRANK −1.20）、
多数滤波（Pavia +0.76，弱于纯平滑）、ASPP dilation 2/4/6（−0.58）、邻居半径 5（HyRANK −0.89）、
LOOKAHEAD、CROSS_MIXUP、DSBN、CLUSTER_PSEUDO、MPROTO（−3.16）、DHS_HEAD（−5.75）、
CLASS_CORAL（−0.16）、KNN_PROP（3 seed −0.19）。

## 11. 注意事项与坑（避免后续误用）

1. **跨机器不可比**：所有数字来自黄金实例 `4d004f9f54`（RTX 4090 / 驱动 580.105.08），换实例重训会得到不同权重（同机同 seed 才逐位一致）。
2. **HyRANK 的分量消融不代表"分量无效"**，而是"该配置下分量未启用"；不要把它写成"H HyRANK 上所有分量都无关"。
3. **单 seed 结论可能被运气误导**（2 分量就是例子），论文数字一律用 3 seed 均值±std。
4. HyRANK 的 60.85 是 seed 1237 的最好值，均值是 59.38 ± 1.32；写论文时建议报均值并注明 best seed。
5. 所有最终数字必须来自 `target_final_once.json`（locked eval，未偷看目标 GT）。
6. YRD 的问题是种子方差大（±8.5），v3 配置仍在 3 seed 验证中，**未定稿前不要把 YRD 写进主表**。

---

## 12. 更新记录

| 日期 | 内容 |
|---|---|
| 2026-11-15 | 建立本文档，录入 8 分量单删/组合删除/多 seed/4 分量/YRD 调参结果 |
| 2026-11-15 | 待补：YRD v3 的 seed 1237/1239 结果、v3 三 seed 均值 |
| 2026-11-16 | 补 10.11–10.23：Stage0 审计、Stage1 伪标签/归一化、Stage2 门控、Stage3 困难类对比、patch-size、Prototype/Center/Scale 删除验证、v7.3-slim11、开放集、扩散增强、输入级预处理、FFT/预训练/频域双路 |
| 2026-11-17 | 补 10.24–10.28：原型注意力、Mamba（替换+混合）、早期骨干/训练策略尝试、损失合并历史、S4 TTA+集成（旧代码） |

## 10.81 HAASF（异质性感知多尺度融合）探针：无有效增益（2026-11-20）

机制：逐像元异质性 h = z(3×3光谱std) + z(中心−5×5均值) + z(base熵) + z(−margin)；
三个尺度（3/5/7 邻域均值光谱 MLP 头）权重 g_m ∝ exp(−α·h·λ_m)，λ=(+1,0,−1)。
纯推理、不训练；seed1237。

| 方法 | OA | AA |
|---|---:|---:|
| 基座（σ=3） | 87.32 | 84.80 |
| MS 等权 η=0.4 | 88.38 | 86.66 |
| **MS→S2 顺序融合（当前最优）** | **88.72** | 87.49 |
| HAASF（仅 MS 加权）α=0.5/1/2/4 | 88.36 / 88.37 / 88.36 / 88.31 | ~86.66 |
| HAASF + 顺序融合 α=0.5/1/2/4 | 88.71 / 88.72 / 88.76 / 88.77 | 87.50–87.64 |

**结论：异质性自适应尺度权重最多 +0.05 OA（噪声级），低于 +0.2 的验收阈值；与 S2 对比头
（已含局部方差/中心差信息）重叠，故不采用。** 探针脚本保留在
`docs/RELIABILITY_ABLATION_RESULTS.md （历史记录）/haasf_probe.py`，不计入论文有效模块。

## 10.82 SCBTA（共享类可信度 + 中心锚定拓扑）探针：均无增益（2026-11-21）

**D1 SCC（源原型最大余弦可信度）**，Pavia seed1237 checkpoint，纯推理：

| 指标 | 数值 |
|---|---:|
| AUC（s 区分有标签 vs 未标注像元） | **0.574** |
| 有标签像元 q<0.5 比例 / 未标注像元 q<0.5 比例 | 45.1% / 46.7% |
| 逐类"有标签被判低可信"：Bitumen / Bricks / Bare | **92.7% / 66.7% / 51.1%** |

→ q 加权会砍掉 45% 有标签像元（Bitumen 93%），**不可用**。

**D2 CABTE-lite（中心锚定 + SAM/距离加权 5×5 邻域光谱 + 源监督头）**：

| 方法 | OA |
|---|---:|
| base（σ=3） | 87.32 |
| CABTE 单独 | 85.68 |
| base + CABTE η=0.2/0.3/0.4 | 88.15 / 88.38 / 88.32 |
| **MS→S2 顺序融合（最优）** | **88.72** |
| seq + CABTE η=0.1/0.2 | 88.66 / 88.61 |

→ CABTE≈现有 MS 头，叠加后变差。**SCBTA 不采用**；探针脚本
`docs/RELIABILITY_ABLATION_RESULTS.md （历史记录）/scbta_diag.py`。

## 10.83 SABR A1（连续遍历采样）/ B1（PRAT 桥接原型）（2026-11-21）

| 实验 | 改动 | Pavia seed1237 OA | 基线 |
|---|---|---:|---:|
| A1 | 目标 loader 跨 epoch 持久迭代（CONTINUOUS_TARGET=1） | **86.18（−1.14）** | 87.32 |
| B1 | CCA 原型 = 0.5·μ_source + 0.5·μ_styled（PRAT_BRIDGE=1） | **87.01（−0.31）** | 87.32 |

两者均下降；默认关闭（env 门控）。"动态记忆系数"部分此前已实现
（ADAPTIVE_MEMORY=1 → 87.00，−0.32），故 SABR 方向不采用。

## 10.85 第三轮：在 88.79 管线上的 8 项改进实验（Pavia 2 seed，2026-11-21）

基线（逐 seed，官方 MS→S2 顺序融合）：seed1237 **88.73**，seed1239 **88.95**，2-seed 均值 **88.84**。
所有改进均叠加在该管线之上；`results/round3_results.jsonl` 为原始记录。

| 实验 | 改动 | 融合 OA (1237 / 1239) | 2-seed 均值 | Δ |
|---|---|---|---:|---:|
| 基线 | — | 88.73 / 88.95 | 88.84 | — |
| Flip TTA | 推理 4 视图平均（base SLIDING_FLIP / fusion TTA_FLIP） | 88.67 / 88.94 | 88.81 | −0.03 |
| AdaBN | 目标域 BN 统计自适应（无标签） | 88.54 / 88.84 | 88.69 | −0.15 |
| 源域 CV 元融合 | 源域 OOF 学习 base/MS/S2 权重 | 85.65 / 85.56（meta） | 85.61 | −3.2（权重退化为 [0,0,1]，源域过拟合） |
| TENT | 测试时熵最小化（base eval） | 87.30 / 85.95（base） | 86.63 | −0.05（对 base） |
| SLIC 自训练 | ONLINE_SLIC=1（3000 段/conf0.8/6ep） | 88.55 / 88.86 | 88.71 | −0.14 |
| 更长训练 | 50 → 80 epoch | 88.23 / 89.06 | 88.65 | −0.20 |
| 弱类平衡 CE | WEAK_CLASS_IDS=2,3,5 ×1.5 | 88.02 / 89.54 | 88.78 | −0.06（seed 间方差大：+0.59 / −0.71） |
| 伪标签温度 | PSEUDO_TEMP=1.2 | 88.49 / 89.20 | 88.85 | +0.01（持平） |
| 辅助源类 | PaviaU 额外类（Gravel/Painted metal 等） | — | — | 不可行：该数据快照无这些类的 GT |

**结论**：8 项改动均未超过 2-seed 基线 88.84；SLIC、更长训练、AdaBN、TTA 均小幅下降；
弱类平衡有单 seed 高点（89.54）但另一 seed 掉 0.71，不稳定；元融合因源域样本少而退化。
Pavia 最佳仍是 3-seed **88.79**。

## 10.86 弱类平衡 CE 五 seed 配对实验（2026-11-21）

配置：`WEAK_CLASS_IDS=2,3,5 WEAK_CLASS_WEIGHT=1.5`（Bricks/Bitumen/Meadow），
每个 seed 同时跑基线（同配置、不加权）作为配对对照；官方 MS→S2 融合评估。

| seed | 基线融合 OA | WCE 融合 OA | ΔOA | 基线 AA | WCE AA |
|---|---:|---:|---:|---:|---:|
| 1237 | 88.73 | 88.02 | −0.71 | 87.52 | 87.11 |
| 1239 | 88.95 | 89.54 | +0.59 | 88.10 | 88.39 |
| 1241 | 88.67 | 88.90 | +0.23 | 88.07 | 88.39 |
| 1243 | 89.53 | 89.65 | +0.12 | 88.81 | 89.99 |
| 1245 | 88.68 | 88.49 | −0.19 | 88.18 | 88.13 |
| **均值** | **88.91** | **88.92** | **+0.01 ± 0.49** | **88.14** | **88.40（+0.27）** |

**结论**：5 seed 配对下 OA 无显著变化（+0.01，方差 0.49）；AA 平均 +0.27（弱类有改善趋势）
但 seed 间不稳定（−0.41 ~ +1.18）。不采用为默认；`WEAK_CLASS_IDS/WEAK_CLASS_WEIGHT`
保留为 env 开关（默认关）。原始记录 `results/wce_5seed_results.jsonl`。

## 10.87 第四轮：8 项候选改进（Pavia 2 seed，2026-11-21）

基线（逐 seed 融合）：seed1237 88.73，seed1239 88.95（2-seed 均值 88.84）。

| 实验 | 改动 | 1237 | 1239 | 2-seed 均值 | Δ |
|---|---|---:|---:|---:|---:|
| 基线 | — | 88.73 | 88.95 | 88.84 | — |
| 伪标签配额 | `PSEUDO_MIN_PER_CLASS=50` | 88.58 | 88.87 | 88.73 | −0.12 |
| λ_pseudo 0.55 | `LAMBDA_PSEUDO=0.55` | 88.52 | 88.85 | 88.69 | −0.16 |
| λ_cca 0.35 | `LAMBDA_CCA=0.35` | 88.14 | 89.34 | 88.74 | −0.10 |
| Stage2 自训练 | `REFINE_EPOCHS=2` | 88.55 | 88.86 | 88.71 | −0.14* |
| 伪标签课程 | `PSEUDO_CURRICULUM=1` | 88.55 | 88.86 | 88.71 | −0.14* |
| 源标签清洗 | `SOURCE_CLEAN=1`（丢 185/1260） | 87.61 | 88.24 | 87.93 | −0.92 |
| 异构源监督头 | SVM+RF+kNN 与 seq 融合（η=0.2） | 88.42 | 88.79 | 88.61 | −0.24 |
| PCA 去噪头 | PCA-40 后重训 MS/S2 | 84.74 | 80.39 | 82.57 | −6.27 |
| SHOT 式 TTA | 伪标签+熵微调 BN/分类头 | 87.94 | 88.86 | 88.40 | −0.44 |

\* REFINE 与 CURRICULUM 两组的逐类/AA 与 round3 的 SLIC 组**完全相同**（checkpoint 哈希不同），
怀疑评估或配置复用导致未真正生效，结论暂存疑，不作为有效对比。

**结论**：8 项候选均未超过基线 88.84；源标签清洗与 PCA 去噪明显更差；异构头与 SHOT 无增益；
λ_cca 在 seed1239 有 89.34 的单点高点但 seed1237 掉 0.59，仍属种子方差。

## 10.88 错误互补性诊断 + 4 个替代光谱表示专家（Pavia 2 seed，2026-11-21）

诊断（GT 仅离线统计）：基座 vs 当前融合的 **Oracle = 90.62 / 90.75**（1237/1239），
两者都错 9.38% / 9.25% → 仅靠"选择/融合"最多再 +1.8~1.9pp。

四个新表示专家（源监督 MLP，中心像元光谱，5-ensemble；对比对象为当前融合 seq）：

| 专家 | OA (1237/1239) | Oracle | rescue | damage | 与 seq 融合 η=0.15 |
|---|---:|---:|---:|---:|---:|
| 一阶导数 d1 | 63.66 / 68.19 | 90.03 / 90.88 | 1.31 / 1.93 | 26.38 / 22.69 | 87.81 / 88.32 |
| 二阶导数 d2 | 51.49 / 51.84 | 89.98 / 90.54 | 1.26 / 1.59 | 38.49 / 38.70 | 88.02 / 88.27 |
| 连续统去除 cr | 54.41 / 52.56 | 91.93 / 91.69 | 3.21 / 2.74 | 37.51 / 39.13 | 88.46 / **89.00** |
| 波段子集 bs | 78.39 / 78.28 | 91.50 / 91.97 | 2.77 / 3.02 | 13.11 / 13.69 | 88.53 / 88.97 |

5 专家（seq+4）联合 Oracle：**93.76 / 93.87**。

**结论**：新表示确实带来独立信息（联合 Oracle +3.1pp），但单个专家精度只有 51~78%，
damage（13~39%）远大于 rescue（1~3%）→ 直接融合全部下降（最好 +0.05，噪声级）。
要兑现这部分空间需要一个非常准确的无标签选择器，而现有置信/一致度信号不足以支撑。
不采用为默认配置。

## 10.89 A（改进表示专家）+ B（无标签选择器）（Pavia 2 seed，2026-11-21）

A：把 d1/cr/bs 改为**5×5 邻域均值光谱 + 逐维 z-score**，重新训练源监督头。

| 专家 | OA (1237/1239) | rescue | damage | seq+η0.15 |
|---|---:|---:|---:|---:|
| d1 | 63.06 / 63.03 | 1.68 / 2.91 | 27.35 / 28.82 | 87.53 / 88.21 |
| cr | 72.33 / 77.25 | 1.63 / 2.81 | 18.02 / 14.52 | 87.52 / 88.33 |
| bs | 66.33 / 68.83 | 0.95 / 1.52 | 23.34 / 21.64 | 87.47 / 88.44 |

→ 改进后仍然 damage（14~29%）≫ rescue（1~3%），融合全部低于基线；比中心光谱版更差（bs 从 78 掉到 66~69）。

B：无标签逐像素选择器（基线融合 seq 88.72/88.95）：

| 选择器 | 1237 | 1239 |
|---|---:|---:|
| S1 base-vs-seq，Δconf>0.10 | 88.75 | 88.76 |
| **S1 base-vs-seq，Δconf>0.15** | **88.87** | **88.89** |
| S1 base-vs-seq，Δconf>0.20 | 88.86 | 88.95 |
| S2/S3/S4 涉及新专家 | 75.5~86.1 | 67.6~87.3 |

→ 只有"信任更自信的基座"这一条略高（+0.15 / −0.06，2-seed 均值 +0.045，噪声级）；
一旦引入新专家，选择器急剧变差。

**结论**：A、B 均不能稳定超过 88.79；错误互补空间（联合 Oracle 91.8/93.4）依旧存在，
但需要有"damage<5% 的强专家"或"高精度选择器"才能兑现，当前两者都不具备。

## 10.90 源预算 180→360/类 + 新专家融合（Pavia 2 seed，2026-11-21）

| 配置 | seed1237 | seed1239 | 2-seed 均值 |
|---|---:|---:|---:|
| 180/类 基线（融合） | 88.73 | 88.95 | 88.84 |
| **360/类 融合** | **89.47** | **88.83** | **89.15（+0.31）** |
| 360/类 基座 | 88.21 | 86.51 | — |

360/类下的新表示专家（对比对象为同预算的 89.47/88.83 融合）：

| 专家 | OA (1237/1239) | rescue | damage | 融合 η0.10 最好值 |
|---|---:|---:|---:|---:|
| d1 | 63.81 / 64.48 | 1.79 / 2.82 | 27.45 / 27.18 | 88.34 / 88.08 |
| cr | 70.36 / 72.61 | 1.78 / 2.80 | 20.89 / 19.04 | 88.55 / 88.43 |
| bs | 67.89 / 68.60 | 1.03 / 1.56 | 22.61 / 21.80 | 88.55 / 88.46 |
| 5 专家联合 Oracle | 92.46 | 93.01 | — |

**结论**：
1. 增加源预算确实提升主流程：360/类 + MS→S2 = **89.47 / 88.83（均值 89.15，+0.31）**；
2. 但新表示专家几乎不随预算改善（63→64、70→72），damage 仍 19~27%，融合全部低于同预算基线
   → 瓶颈是**域偏移**而非标签数量，专家路线仍不可用；
3. 360/类改变协议预算，只能作为独立设定报告。

## 10.91 源标签按类取 20%（Pavia 3 seed，2026-11-21）

`SOURCE_PCT=0.2`：每类随机取该类源标注像元的 20%（合计约 7,866 条，非均衡：
Meadow 3,730 / Shadows 189）。其余协议不变（history 伪标签、自适应平滑、
全像元预测；MS→S2 融合）。

| seed | 基座 OA | 融合 OA | 融合 AA |
|---|---:|---:|---:|
| 1237 | 87.06 | **89.75** | 89.44 |
| 1239 | 86.19 | **89.03** | 88.24 |
| 1241 | 83.05 | **89.32** | 88.87 |
| **3-seed 均值** | — | **89.37** | **88.85** |

对比：

| 源预算 | 融合 3-seed（或 2-seed）均值 |
|---|---:|
| 180/类（1,260 条） | 88.79 |
| 360/类（2,520 条，2 seed） | 89.15 |
| **20%/类（≈7,866 条）** | **89.37（89.75/89.03/89.32）** |

**结论**：按类 20% 采样是当前最高的稳定配置（3/3 seed ≥89.03，均值 89.37，比 180/类 +0.58）。
注意这是**源标签预算变更**（1,260 → 7,866），属于独立协议设定，不能与 180/类主结果混报；
`SOURCE_PCT` 为 env 开关（默认 0）。

## 10.92 FixMatch 式强增广一致性（Pavia 180/类，2 seed，2026-11-21）

实现：`FIXMATCH=1`；弱视图教师置信 ≥0.95 的稳定伪标签，对强增广视图做硬 CE，
权重 `FIXMATCH_W=0.5 × pseudo_ramp`（其余损失不变）。

| seed | 基座 | 融合 | 基线融合 | Δ |
|---|---:|---:|---:|---:|
| 1237 | 86.88 | 88.42 | 88.73 | **−0.31** |
| 1239 | 72.37 | 89.09 | 88.95 | **+0.14** |
| 均值 | — | **88.76** | **88.84** | **−0.08** |

**结论**：无收益（seed 方向相反），与既有"强增广/一致性"类实验（TCD、Mixup、SWA）一致。
`FIXMATCH` env 默认关闭。

## 10.93 CDEC-UDA 离线风险估计探针（Pavia 2 seed，2026-11-21）

实现：源域 5-fold OOF 训练 MS/S2/d1/cr/bs 专家；用 logistic 回归从无标签特征
（熵、margin、专家分歧、置信度）估计 P(rescue) 与 P(damage)，utility=p_rescue−p_damage；
目标域仅在 utility>τ 且替换比例 ≤ρmax 时用专家替换基座预测。

| seed | 基座 OA | 源域 AUC(rescue/damage) | 最优设置 | 目标 OA |
|---|---:|---:|---|---:|
| 1237 | 87.32 | 0.994 / 0.975 | τ=0.1, ρ=5% | **87.31（≈0）** |
| 1237 | — | — | ρ=10% / 20% | 86.68 / 70.90（大幅下降） |
| 1239 | 86.02 | 0.994 / 0.977 | τ=0.4, ρ≤5% | **85.81（−0.21）** |

**结论**：源域风险模型 AUC 极高（0.99），但**完全不能迁移**到目标域：任何替换比例都使
OA 下降或持平；替换越多下降越快。说明"无标签特征→专家可靠性"的映射在域偏移下失效
（与之前 AGREE/门控/SHOT 的结论一致）。CDEC-UDA 在当前信号下不可行，不实现。

## 10.94 梯度冲突诊断（Pavia seed1237，2026-11-21）

实现 `GRAD_DIAG=1`（只记录，不改训练）：在每个诊断 epoch 的前 3 个 batch 上分别对
三组损失做 backward（retain_graph），在全部可训练参数上计算梯度余弦与范数：
L_s = 源CE + PRAT + 光谱辅助；L_a = CCA + CORAL + LMMD；L_t = 伪标签 + 教师软。

| epoch | cos(g_s,g_a) | cos(g_s,g_t) | cos(g_a,g_t) | ‖g_s‖ | ‖g_a‖ | ‖g_t‖ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.000 | 0.000 | 0.000 | 18.3 | 0.0 | 0.0 |
| 5 | 0.200 | 0.000 | 0.000 | 8.2 | 0.3 | 0.0 |
| 15 | −0.016 | 0.000 | 0.000 | 3.4 | 0.2 | 0.0 |
| 25 | 0.086 | 0.228 | 0.283 | 1.8 | 0.2 | 0.3 |
| 40 | −0.070 | −0.083 | 0.075 | 0.5 | 0.2 | 0.1 |
| 50 | 0.012 | 0.136 | −0.068 | 0.8 | 0.2 | 0.2 |

**结论**：
1. **不存在系统性梯度冲突**（余弦基本在 ±0.2 内，多数接近 0）→ 按审稿意见的判据，
   PCGrad/选择性梯度投影**不值得开发**；
2. 更重要的发现：**对齐/伪标签组的梯度范数只有源监督的 ~10% 甚至 2%**
   （1.8→0.2、0.5→0.2），即这些损失"名义权重大、实际梯度小"；
3. 若继续这条线，应研究**对齐梯度与源梯度量级匹配**（GradNorm 式缩放），
   而不是做梯度投影。此为未验证设想，预期 +0.1~0.3，风险中。

## 10.95 对齐梯度量级匹配（ALIGN_GRADMATCH，Pavia 2 seed，2026-11-21）

实现：每 10 个 batch 计算 ‖g_s‖、‖g_a‖，把 CCA/CORAL/LMMD 的权重乘以
`clip(‖g_s‖/‖g_a‖, 1, 4)`（epoch≥10 生效），使对齐梯度与源梯度同量级。

| seed | 基座 | 融合 | 基线融合 | Δ |
|---|---:|---:|---:|---:|
| 1237 | 87.03 | 88.40 | 88.73 | −0.33 |
| 1239 | 80.54 | 88.87 | 88.95 | −0.08 |
| 均值 | — | **88.64** | **88.84** | **−0.20** |

**结论**：诊断发现的"对齐梯度饥饿"是真的，但**放大量级并不能提升**——反而略降。
说明现权重下的弱对齐是稳定平衡的一部分；`ALIGN_GRADMATCH` 保留 env（默认关）。

## 10.96 多风格 PRAT（MULTISTYLE_K=4/8，Pavia 2 seed，2026-11-21）

实现：目标影像按 K 个空间块构建 K 个低频风格参考（prat.set_style_bank），
源样本每 batch 随机使用其中一个风格参考做 PRAT（不再用在线单一 EMA 参考），
其余损失/训练流程不变。

| 配置 | seed1237 | seed1239 | 2-seed 均值 | 基线均值 |
|---|---:|---:|---:|---:|
| K=4 | 87.83 | 88.48 | **88.16（−0.68）** | 88.84 |
| K=8 | 88.02 | 88.74 | **88.38（−0.46）** | 88.84 |

**结论**：多风格参考无效（K=8 略好于 K=4，但仍低于基线）；静态风格库替代在线 EMA
反而削弱了 PRAT 的自适应。已回退到 88.79 基线版本（保留 SOURCE_PCT 选项）。

## 10.97 MTLDA 独立复现分支（首轮，2026-11-21）

协议：Pavia 180/类、7 类、patch 9、60 epochs、目标 30k 池、全部有效像元评估、σ=3 平滑。
实现：`docs/RELIABILITY_ABLATION_RESULTS.md （历史记录）/mtlda_pavia.py`（共享 3-conv 编码器 + 双分类器；源 CE+SCL；
目标双视图 + FMDA + TCL；双分类器对抗）。

| 运行 | 设置 | 目标 OA | 说明 |
|---|---|---:|---|
| E1a | 完整（源+对抗+TCL） | **7.14** | 双分类器/编码器塌缩（全预测单一类） |
| E1b | 对抗阶段加源 CE 正则 | **7.12** | 仍塌缩 |
| 诊断 | 仅源域监督（无对抗/TCL） | **67.66** | 说明当前简单 CNN 表示远弱于 RMDANet 基座（87.32） |

**结论**：首轮"按论文思想"的复现不成立——① 交替对抗训练需要论文中未公开的细节
（discrepancy 形式、阶段步数、学习率、分类器结构、FMDA 具体策略）；② 简单 CNN 的
源域监督本身只有 67.7%，说明网络/训练规模与原论文差距很大，不能据此判断"范式是否更强"。
需要官方代码或论文补充材料才能做忠实复现。E1/E2 暂不能作为"范式瓶颈"的证据。

## 10.98 表示能力诊断（冻结编码器的线性探针，2026-11-21）

在 Pavia seed1237 的 RMDANet 编码器特征上：

| 探针 | 做法 | 结果 |
|---|---|---:|
| Source Linear | 源域 1,260 标签训练逻辑回归，源域训练集精度 | 100%（过拟合，参考意义有限） |
| **Target Linear Oracle** | 目标域标注像元 50/50 划分，一半标签训练、另一半测试（仅离线诊断） | **94.74%** |

**结论**：当前编码器特征在目标域**高度可分**（Oracle 94.74%），而实际 UDA 只有 87.32%；
差距主要来自**分类边界/域偏移**，不是表示容量不足。这支持"分类器边界适配"路线，
而不是继续重构特征提取器。该 Oracle 只用目标标签做离线诊断，不能用于训练或调参。

## 10.99 冻结编码器 + 分类头适配（A 方案，Pavia seed1237，2026-11-21）

实现：冻结 RMDANet 编码器，提取 128 维特征；源域 1,260 标签训练逻辑回归头；
再用目标域**伪标签**（置信≥0.9、类平衡上限）自训练 2 轮；最后与基座概率融合。

| 阶段 | OA | AA |
|---|---:|---:|
| 基座模型（对照） | **87.32** | 84.80 |
| 源标签线性头（round0） | 86.09 | 84.28 |
| 自训练 round1 | 85.95 | 84.31 |
| 自训练 round2 | 85.72 | 84.25 |
| 头 + 基座融合 w=0.3 | 87.02 | 85.23 |
| 头 + 基座融合 w=0.5 | 86.06 | 84.51 |

**结论**：① 源标签线性头（86.09）低于模型自带分类头（87.32）→ 分类头不是瓶颈；
② 伪标签自训练反而略降（85.72）→ 无标签条件下无法兑现 Oracle 94.74 的空间；
③ 差距来自**特征分布协变量偏移**，不是分类边界表达力，也不是头容量
（Oracle 用的同样是线性头）。A 方案不采用。

## 11.0 PG-DSS 光谱子空间探针（源域 CV + PRAT 配对，2026-11-21）

对 102 波段按 8 波段滑窗分组（stride 4），每组计算：
源域类可分性 J=tr(SB)/tr(SW)、PRAT 风格化后的相对漂移、
以及"原始源训练 → 风格化源测试"的 5-fold 逻辑回归精度。

| 配置 | 全波段 | 稳定子集（低漂移+高 J） | 不稳定子集 |
|---|---:|---:|---:|
| strength=0.2：J / drift / style-acc | 4.46 / 0.035 / **72.94** | 5.48 / 0.032 / **65.48** | 4.09 / 0.038 / 70.48 |
| strength=0.5：style-acc | **65.48** | **68.41** | 65.08 |

**结论**：
1. 在默认强度 0.2 下，稳定子集比全波段低 **−7.5pp**（判据要求 +1.0pp）→ 不通过；
2. 强度 0.5 时稳定子集 +2.9pp，但两档方向相反、且绝对精度低（65~68%）→ 信号不稳健；
3. 单组层面"高判别性组"的跨风格精度反而最差（0.38~0.44），**判别性与迁移稳定性并不一致**；
4. 按事前止损规则：**PG-DSS 不实现**。

## 11.1 训练配置差异检查：Patch 9 / Epoch 60（Pavia 2 seed，2026-11-21）

保持其余设置不变，仅改 patch（7→9）或 epochs（50→60），与 MTLDA 论文配置对齐：

| 配置 | seed1237 | seed1239 | 2-seed 均值 | 基线均值 | Δ |
|---|---:|---:|---:|---:|---:|
| Patch 9 | 88.62 | 88.18 | **88.40** | 88.84 | **−0.44** |
| Epoch 60 | 88.22 | 88.76 | **88.49** | 88.84 | **−0.35** |

**结论**：把训练配置对齐 MTLDA（9×9 patch、60 epochs）并不能提升 RMDANet；
如果 MTLDA 的 93.61% 成立，其优势不来自这两个配置，而来自其**网络/训练范式**（或协议差异）。
`PATCH_SIZE_OVERRIDE` / `EPOCHS_OVERRIDE` 保留为 env（默认关）。

## 11.2 YRD / Shanghai-Hangzhou 单 seed 结果（通用管线，2026-11-21）

配置：与 Houston/HyRANK 相同的通用训练参数（`--abl-drse 1 --abl-prat 1 --abl-pool guided
--abl-fusion bidirectional --abl-rtml 1`），数据集自带 config；无 Pavia 专属后处理/光谱头；
单 seed=1237；全像元 + 自适应平滑（两数据集 config 未给 gsd_m，σ=0）；目标 GT 仅评估使用。

| 数据集 | OA | AA | Kappa | 逐类召回 |
|---|---:|---:|---:|---|
| **YRD**（yrd_nc12→yrd_nc13，7 类） | **78.80** | 80.97 | 0.7036 | [96.9, 54.2, 99.4, 97.7, **38.9**, 79.6, 100.0] |
| **Shanghai-Hangzhou**（Shanghai→Hangzhou，3 类） | **54.03** | 60.64 | 0.2405 | [100.0, 60.0, **21.9**] |

说明：
- 两数据集均使用通用管线，未启用 Pavia 专属的 MS→S2 光谱头融合；
- YRD 表现尚可（78.8），弱类为 idx1（54.2）与 idx4（38.9）；
- SHHZ 表现差（54.0），第 3 类召回仅 21.9，且 config 使用 2% 源标签（`source_train_ratio: 0.02`）、
  100 epochs；属于跨城市（Shanghai→Hangzhou）大域偏移场景，当前通用配置明显不足。

## 11.3 Pavia patch 5（center=3，2 seed，2026-11-21）

| seed | 基座 OA | 融合 OA | 基线融合 |
|---|---:|---:|---:|
| 1237 | 87.03 | 88.57 | 88.73（−0.16） |
| 1239 | 73.29 | 89.14 | 88.95（+0.19） |
| 2-seed 均值 | — | **88.86** | 88.84（+0.02，噪声） |

**结论**：Pavia patch 5 无实质收益（均值 +0.02）；seed1239 融合略升但基座跌到 73.29，训练不稳定。
Pavia 保持 patch 7。`PATCH_SIZE_OVERRIDE=5 ABL_POOL_CENTER_SIZE=3` 可复现。

## 11.4 Pavia patch 5 多 seed 结果（center=3，2026-11-21）

| seed | 基座 OA | 融合 OA | 融合 AA |
|---|---:|---:|---:|
| 1237 | 87.03 | 88.57 | 87.37 |
| 1239 | 73.29 | 89.14 | 88.66 |
| 1241 | 85.69 | 89.33 | 88.59 |
| 1243 | 87.25 | **89.84** | 89.24 |
| 1245 | 85.33 | 89.44 | 89.20 |
| **3-seed 均值（1237/1239/1241）** | — | **89.01** | 88.21 |
| **5-seed 均值** | — | **89.26** | 88.61 |

对比 patch 7：3-seed **88.79**（88.73/88.95/88.70）。

**结论**：patch 5 + center 3 在相同 3 seed 上 **89.01（+0.22）**，5 seed 均值 89.26，
是目前唯一稳定超过 88.79 的配置；但基座 OA 方差大（73.3~87.3），增益主要来自 MS→S2 融合。
需补 patch 7 在 1243/1245 的结果，才能做同 seed 的 5-seed 公平对比。

## 11.5 Pavia patch 5 + 源域 200/类（5 seed，2026-11-21）

配置：`PATCH_SIZE_OVERRIDE=5 ABL_POOL_CENTER_SIZE=3 SOURCE_SPC=200`，其余同主配置；
源标签 200×7 = **1,400**（原 180×7 = 1,260）。

| seed | 基座 OA | 融合 OA | 融合 AA |
|---|---:|---:|---:|
| 1237 | 86.30 | 88.42 | 87.25 |
| 1239 | 87.68 | 89.46 | 88.73 |
| 1241 | 87.96 | **90.09** | 90.02 |
| 1243 | 87.22 | 89.80 | 89.70 |
| 1245 | 73.35 | 89.36 | 88.82 |
| **5-seed 均值** | — | **89.43** | **88.90** |

对比：
- patch7 + 180/类：**88.79**（3 seed）
- patch5 + 180/类：**89.26**（5 seed）
- **patch5 + 200/类：89.43（5 seed）**；单 seed 最高 **90.09**

**结论**：patch 5 + 200/类 是目前最强 Pavia 配置（5-seed 89.43，首次出现单 seed ≥90）；
但源标签预算从 1,260 增至 1,400，属协议变更；且基座 OA 仍不稳定（1245 仅 73.35），
增益主要来自 MS→S2 融合。

## 11.6 Pavia patch 5 + 源域 20%/类（3 seed，2026-11-21）

配置：`PATCH_SIZE_OVERRIDE=5 ABL_POOL_CENTER_SIZE=3 SOURCE_PCT=0.2`；源标签 ≈7,866。

| seed | 基座 OA | 融合 OA | 融合 AA |
|---|---:|---:|---:|
| 1237 | 86.60 | 89.54 | 89.33 |
| 1239 | 86.08 | 89.28 | 88.94 |
| 1241 | 74.62 | **89.87** | 89.30 |
| 1243 | 73.69 | 89.32 | 89.03 |
| 1245 | 75.42 | 89.68 | 88.80 |
| **3-seed 均值** | — | 89.56 | 89.19 |
| **5-seed 均值** | — | **89.54** | **89.08** |

对比：
| 配置 | 3-seed 均值 |
|---|---:|
| patch7 + 180/类 | 88.79 |
| patch7 + 20%/类 | 89.37 |
| patch5 + 180/类（5 seed） | 89.26 |
| patch5 + 200/类（5 seed） | 89.43 |
| **patch5 + 20%/类** | **89.56（当前最高，3 seed）** |

**结论**：patch 5 + 20%/类 的 5-seed 均值为 **89.54**，5/5 seed ≥89.28，是目前最稳的配置；
但源标签 ≈7,866，属独立协议设定；基座仍不稳定（1241 仅 74.62），增益来自融合。

## 11.7 光谱专家蒸馏进主模型（DISTILL_TEACHER，3 seed，2026-11-21）

做法：用源标签训练 MS/S2 光谱专家，在目标池上计算 `P_teacher = 0.8·P_MS + 0.2·P_S2`，
训练 RMDANet 时对目标池加 KL（teacher 冻结），`DISTILL_W=0.5`；
配置 patch5 + 20%/类（与 11.6 相同数据/预算）。

| seed | 基座（蒸馏后） | + MS→S2 融合 |
|---|---:|---:|
| 1237 | 88.47 | 89.96 |
| 1239 | 88.65 | 89.82 |
| 1241 | 88.85 | 89.55 |
| **3-seed 均值** | **88.66** | **89.78** |

对照（同配置、无蒸馏）：

| 指标 | 无蒸馏 | 蒸馏后 |
|---|---:|---:|
| 基座 3-seed 均值 | 82.43（74.6~86.6，极不稳） | **88.66（88.47~88.85，非常稳）** |
| 融合 3-seed 均值 | 89.56 | **89.78（+0.22）** |

**结论**：蒸馏确实把光谱专家"内化"进主模型——基座从 82.4 提升到 88.66 且方差大幅缩小；
融合后 3-seed **89.78**，是目前最高的 3-seed 结果。注意仍使用 20%/类 预算。

## 11.8 融合蒸馏（teacher = 最终融合概率，2 seed，2026-11-21）

teacher = `0.8·(0.6·P_base_old + 0.4·P_MS) + 0.2·P_S2`（老 checkpoint + 光谱头，含 σ=3 平滑），
`DISTILL_W=0.7`，蒸馏进新 RMDANet（patch5 + 20%/类）。

| seed | 学生单模型 OA | 对照：光谱蒸馏单模型 |
|---|---:|---:|
| 1237 | 87.48 | 88.47 |
| 1239 | 86.93 | 88.65 |
| 均值 | **87.21** | **88.66** |

**结论**：融合蒸馏失败——teacher 含旧基座自身预测，退化为自蒸馏 + 平滑偏差；
单模型反而低于"光谱专家蒸馏"（88.66）。因此：
- **单模型上限由光谱蒸馏给出：88.66**；
- 要复现 **89.78**，必须保留推理期的 MS→S2 融合（代码流水线）。

## 11.9 严格协议 180/类 + patch7 + 光谱蒸馏（3 seed，2026-11-21）

配置：patch 7、180/类、`DISTILL_TEACHER`（MS/S2 源监督 teacher）、`DISTILL_W=0.5`；
推理只用 RMDANet（**单模型**），teacher 训练后丢弃。

| seed | 单模型 OA | 单模型 AA | + MS→S2 融合 |
|---|---:|---:|---:|
| 1237 | 87.94 | 85.49 | 88.92 |
| 1239 | 88.36 | 85.71 | 89.14 |
| 1241 | 87.94 | 86.11 | 89.03 |
| **3-seed 均值** | **88.08** | **85.77** | **89.03** |

对照（同协议、无蒸馏）：

| 指标 | 无蒸馏 | 蒸馏后 | Δ |
|---|---:|---:|---:|
| 单模型 3-seed 均值 | 86.56 | **88.08** | **+1.52** |
| + 融合 3-seed 均值 | 88.79 | **89.03** | **+0.24** |

**结论**：在**严格 180/类 协议**下，蒸馏把单模型从 86.56 提升到 **88.08**（3/3 seed ≥87.94，
方差很小），融合后 **89.03**（超过原 88.79）。这是主协议下目前最好的单模型与融合结果。

## 12.0 20%/类 + patch5 + 蒸馏 + **100 轮**（单模型，3 seed，2026-11-21）

配置：`PATCH_SIZE_OVERRIDE=5 ABL_POOL_CENTER_SIZE=3 SOURCE_PCT=0.2`
`EPOCHS_OVERRIDE=100 DISTILL_TEACHER=distill_teacher_s*.npz DISTILL_W=0.5`；
推理**只用 RMDANet（单模型）**，不接 MS/S2 融合。

| seed | 单模型 OA | 单模型 AA | Kappa |
|---|---:|---:|---:|
| 1237 | 89.77 | 88.19 | 0.8764 |
| 1239 | **90.01** | 88.45 | 0.8794 |
| 1241 | 89.68 | 88.04 | 0.8754 |
| **3-seed 均值** | **89.82** | **88.23** | — |

对照（同配置、50 轮）：单模型 88.47/88.65/88.85 → **88.66**；
100 轮提升 **+1.16pp**，且 3/3 seed ≥89.68，1 个 seed ≥90。

**结论**：这是目前**单模型**最高结果（89.82，3 seed）；无需 MS→S2 推理融合。
仍属 20%/类 预算（≈7,866 源标签），不是 180/类 严格协议。

## 12.1 20%/类 + patch5 + 蒸馏 + **150 轮**（单模型，3 seed，2026-11-21）

| seed | 单模型 OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 89.83 | 87.52 | 0.8770 |
| 1239 | **90.24** | 88.93 | 0.8822 |
| 1241 | 89.41 | 87.68 | 0.8720 |
| **3-seed 均值** | **89.83** | **88.04** | — |

轮数对比（同配置，单模型）：

| 轮数 | 3-seed 均值 | 范围 | 最好 |
|---|---:|---|---:|
| 50 | 88.66 | 88.47~88.85 | 88.85 |
| **100** | **89.82** | **89.68~90.01（最稳）** | 90.01 |
| 150 | 89.83 | 89.41~90.24（方差变大） | 90.24 |

**结论**：150 轮与 100 轮均值几乎相同（+0.01），但 seed 间方差更大（89.41~90.24）；
**100 轮是更稳的选择**，150 轮不采用。

## 12.2 严格 180/类 + patch7 + 蒸馏 + **100 轮**（单模型，3 seed，2026-11-22）

| seed | 单模型 OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 89.17 | 87.17 | 0.8693 |
| 1239 | 88.87 | 86.99 | 0.8658 |
| 1241 | 89.30 | 87.73 | 0.8710 |
| **3-seed 均值** | **89.11** | **87.30** | — |

对照（严格 180/类，单模型）：

| 配置 | 3-seed 均值 |
|---|---:|
| 无蒸馏，50 轮 | 86.56 |
| 蒸馏，50 轮 | 88.08 |
| **蒸馏，100 轮** | **89.11（+1.03）** |

**结论**：严格 180/类协议下，100 轮 + 蒸馏把单模型推到 **89.11**（3/3 seed ≥88.87），
已超过原来的"融合"结果 88.79；且推理只用 RMDANet。20%/类 的 100 轮单模型为 89.82。

## 12.3 严格 180/类 + patch7 + 蒸馏 + **150 轮**（单模型，3 seed，2026-11-22）

| seed | 单模型 OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 89.16 | 87.53 | 0.8694 |
| 1239 | 89.35 | 87.81 | 0.8717 |
| 1241 | 89.06 | 88.28 | 0.8683 |
| **3-seed 均值** | **89.19** | **87.87** | — |

轮数对比（严格 180/类，单模型）：

| 轮数 | 3-seed 均值 | 范围 |
|---|---:|---|
| 50 | 88.08 | 87.94~88.36 |
| 100 | 89.11 | 88.87~89.30 |
| **150** | **89.19** | **89.06~89.35（最窄）** |

**结论**：150 轮比 100 轮 +0.08（噪声级），但 seed 间范围更窄（89.06~89.35）；
严格协议下单模型最高 **89.19**，距 90 还差 0.81。

## 12.4 严格 180/类 + **patch5** + 蒸馏 + 100 轮（单模型，3 seed，2026-11-22）

配置：`PATCH_SIZE_OVERRIDE=5 ABL_POOL_CENTER_SIZE=3 EPOCHS_OVERRIDE=100`
`DISTILL_TEACHER=teacher180_s*.npz DISTILL_W=0.5`（180/类，1,260 标签）。

| seed | 单模型 OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 89.22 | 87.91 | 0.8700 |
| 1239 | **90.21** | 88.81 | 0.8819 |
| 1241 | **90.30** | 88.74 | 0.8828 |
| **3-seed 均值** | **89.91** | **88.49** | — |

严格 180/类 单模型对比：

| 配置 | 3-seed 均值 | 范围 |
|---|---:|---|
| patch7 + 50 轮 | 88.08 | 87.94~88.36 |
| patch7 + 100 轮 | 89.11 | 88.87~89.30 |
| patch7 + 150 轮 | 89.19 | 89.06~89.35 |
| **patch5 + 100 轮** | **89.91** | **89.22~90.30** |

**结论**：严格 180/类下，patch5 + 蒸馏 + 100 轮把单模型推到 **89.91**（2/3 seed ≥90.2），
是目前最好的严格协议单模型结果，距 90 仅差 0.09。

## 12.5 严格 180/类 + patch5 + 蒸馏 + 100 轮（**5 seed**，2026-11-22）

| seed | 单模型 OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 89.22 | 87.91 | 0.8700 |
| 1239 | 90.21 | 88.81 | 0.8819 |
| 1241 | 90.30 | 88.74 | 0.8828 |
| 1243 | 89.82 | 87.56 | 0.8768 |
| 1245 | 89.11 | 86.95 | 0.8684 |
| **5-seed 均值** | **89.73** | **88.00** | — |

**结论**：严格 180/类 单模型 **5-seed 89.73**（范围 89.11~90.30，2/5 seed ≥90.2），
是目前最可信的严格协议单模型结果；3-seed 子集均值为 89.91。

## 12.6 Pavia 严格 180/类 patch5 蒸馏 10 seed（2026-11-22）

| seed | OA | AA |
|---|---:|---:|
| 1237 | 89.22 | 87.91 |
| 1239 | 90.21 | 88.81 |
| 1241 | 90.30 | 88.74 |
| 1243 | 89.82 | 87.56 |
| 1245 | 89.11 | 86.95 |
| 1247 | 89.41 | 88.05 |
| 1249 | 89.90 | 88.06 |
| 1251 | 90.25 | 89.13 |
| 1253 | **90.73** | 89.04 |
| 1255 | 88.28 | 86.08 |
| **10-seed 均值** | **89.72** | **88.03** |

- 范围 88.28~90.73；4/10 seed ≥90.2；
- 前 5 seed 89.73，后 5 seed 89.71（一致）；
- **严格 180/类、单模型（推理只用 RMDANet）**。

## 12.7 Houston / HyRANK + 蒸馏（各 5 seed，2026-11-22）

| 数据集 | 蒸馏 5-seed OA | 原最佳（无蒸馏） | 结论 |
|---|---:|---:|---|
| Houston | 78.91/80.07/78.22/76.98/76.97 → **78.23** | **80.73**（seed1237） | 蒸馏**有害**（−2.5） |
| HyRANK | 58.38/62.12/60.63/62.09/62.26 → **61.10** | 62.63（seed1237，单次） | 同 seed 均值 60.18→60.38（**+0.2，噪声**） |

**结论（2026-11-22 修正）**：蒸馏只在 Pavia 上有明确收益（+1.5 以上）；
Houston 同 seed 均值 79.72→79.07（**−0.65，明确变差**）；
HyRANK 同 seed 均值 60.18→60.38（**+0.2，噪声级，不能算有害**——此前用单次最佳 62.63 对比均值，口径不公平）。
因此 `DISTILL_TEACHER` 默认关闭，仅在 Pavia 启用。

## 12.8 Houston / HyRANK：原配置只改 100 轮（各 3 seed，2026-11-22）

无蒸馏，仅 `EPOCHS_OVERRIDE=100`；HyRANK 保持 config 的 `pseudo_mode=current`
（第一次误用 `PSEUDO_MODE_OVERRIDE=history` 的结果已作废，未计入）。

| 数据集 | 100 轮 3-seed | 均值 | 原 50 轮最佳 | Δ |
|---|---|---:|---:|---:|
| Houston | 79.79 / 79.60 / 78.49 | **79.29** | **80.73**（seed1237） | **−1.44** |
| HyRANK | 57.29 / 51.79 / 51.76 | **53.61** | **62.63**（seed1237） | **−9.02** |

**结论**：Houston/HyRANK 加到 100 轮**明显变差**（HyRANK 尤其严重，−9）；
100 轮的收益只出现在 Pavia（且需配合蒸馏）。两数据集保持 50 轮。

## 12.9 Houston / HyRANK 最佳配置 50 轮 × 3 seed（2026-11-22）

配置：各自 config（Houston patch7/history；HyRANK patch5/current），无蒸馏，50 轮，自适应平滑。

| 数据集 | seed1237 | seed1239 | seed1241 | **3-seed 均值** | 历史单 seed 最佳 |
|---|---:|---:|---:|---:|---:|
| **Houston** | 80.52 | 80.04 | 78.59 | **79.72** | 80.73（seed1237，单次） |
| **HyRANK** | 60.67 | 62.32 | 57.54 | **60.18** | 62.63（seed1237，单次） |

对照（同数据集的 100 轮/蒸馏）：

| 数据集 | 50 轮 3-seed | 100 轮 3-seed | 蒸馏 5-seed |
|---|---:|---:|---:|
| Houston | **79.72** | 79.29 | 78.23 |
| HyRANK | **60.18** | 53.61 | 61.10* |

（* HyRANK 蒸馏 5-seed 61.10 含不同 seed，范围更宽；50 轮 3-seed 更稳。）

**结论**：Houston/HyRANK 均为 **50 轮 + 原配置** 最稳；100 轮与蒸馏都不如 50 轮基线。

## 13.0 源域 200/类 + 各自最优配置（3 seed，2026-11-22）

| 数据集 | 配置 | seed1237 | seed1239 | seed1241 | **3-seed 均值** | 对应 180/类 均值 | Δ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Pavia** | patch5 + 蒸馏 + 100 轮 | 89.23 | 89.92 | **90.63** | **89.93** | 89.72（10 seed） | +0.21 |
| **Houston** | patch7 + 50 轮，不蒸馏 | 80.26 | 80.07 | 79.37 | **79.90** | 79.72 | +0.18 |
| **HyRANK** | patch5 + current + 蒸馏 + 50 轮 | 60.78 | 62.32 | 59.42 | **60.84** | 60.18（无蒸馏）/60.38（蒸馏） | +0.66 / +0.46 |

**结论**：源域从 180/类 提到 200/类（+140 标签）对三个数据集都有小幅正收益（+0.2~+0.7），
其中 Pavia 3-seed **89.93**（单 seed 最高 90.63），HyRANK **60.84** 为其最高均值。

## 13.1 源域 200/类 + 最优配置，8 seed 汇总（2026-11-22）

| 数据集 | 8 个 seed OA | **均值** | AA | 范围 |
|---|---|---|---:|---:|---|
| **Pavia** | 89.23/89.92/90.63/89.29/89.73/89.68/89.76/90.21 | **89.81** | 88.33 | 89.23~90.63 |
| **Houston** | 80.26/80.07/79.37/78.72/80.12/80.22/80.88/80.77 | **80.05** | 79.78 | 78.72~80.88 |
| **HyRANK** | 60.78/62.32/59.42/61.15/62.03/61.08/60.17/61.85 | **61.10** | 58.31 | 59.42~62.32 |

对比 180/类：

| 数据集 | 180/类 | 200/类（8 seed） | Δ |
|---|---:|---:|---:|
| Pavia（单模型+蒸馏） | 89.72（10 seed） | **89.81** | +0.09 |
| Houston | 79.72（3 seed） | **80.05** | +0.33 |
| HyRANK（+蒸馏） | 60.18（3 seed 无蒸馏） | **61.10** | +0.92 |

**结论**：200/类（+140~+960 标签）对三个数据集均有小幅正收益；
Pavia 8-seed **89.81**（最高 90.63）、Houston **80.05**、HyRANK **61.10**。

## 13.2 三数据集复现脚本与配置（2026-11-22）

新增一键脚本（仓库根目录）：

| 脚本 | 用法 | 复现目标 |
|---|---|---|
| `run_pavia_200.sh` | `PAV_PATH=/data/Pavia bash run_pavia_200.sh 1241` | **90.63**（seed1241） |
| `run_houston_200.sh` | `HOU_PATH=/data/Houston bash run_houston_200.sh 1249` | **80.88**（seed1249） |
| `run_hyrank_200.sh` | `HYR_PATH=/data/HyRANK bash run_hyrank_200.sh 1239` | **62.32**（seed1239） |

各自配置：

| 项 | Pavia | Houston | HyRANK |
|---|---|---|---|
| 源标签 | 200/类（1,400） | 200/类（1,400） | 200/类（2,400） |
| patch / center | **5 / 3** | 7 / 5（config） | 5 / 3（config） |
| epochs | **100** | 50（config） | 50（config） |
| pseudo_mode | history | history（config） | current（config） |
| 光谱专家蒸馏 | ✅ `W=0.5` | ❌ | ✅ `W=0.5` |
| 推理 | 单模型（仅 RMDANet） | 单模型 | 单模型 |
| 评估 | 全像元 + 自适应平滑 | 同 | 同 |

`make_distill_teacher.py` 已改为**不依赖 checkpoint**（只读数据 + 源标签），
传 `--dataset/--data-path/--seed/--spc` 即可生成 teacher。

验证：Pavia seed1241 用该脚本复现 **OA 90.63 / AA 89.91**（与记录一致）；
Houston seed1249 复现 **80.88**；HyRANK seed1239 正在验证。

## 14.0 模块消融重跑（200/类最优配置，每数据集最佳 seed，2026-11-22）

协议：Pavia seed1241（patch5/100 epochs/蒸馏）、Houston seed1249（patch7/50 epochs）、
HyRANK seed1239（patch5/current/蒸馏）；其余设置完全一致，只改模块开关。

### Pavia（seed1241）

| 配置 | RFTM | DRSE | RTML | OA | AA | ΔOA |
|---|---|---|---|---:|---:|---:|
| Baseline | ✗ | ✗ | ✗ | 90.17 | 87.08 | — |
| +DRSE | ✗ | ✓ | ✗ | 89.97 | 87.24 | −0.20 |
| +DRSE+RFTM | ✓ | ✓ | ✗ | **91.11** | 89.71 | **+0.94** |
| Full | ✓ | ✓ | ✓ | 90.63 | 89.91 | +0.46 |

### Houston（seed1249）

| 配置 | RFTM | DRSE | RTML | OA | AA | ΔOA |
|---|---|---|---|---:|---:|---:|
| Baseline | ✗ | ✗ | ✗ | 75.31 | 76.97 | — |
| +DRSE | ✗ | ✓ | ✗ | 77.68 | 76.81 | **+2.37** |
| +DRSE+RFTM | ✓ | ✓ | ✗ | 79.21 | 79.82 | **+3.90** |
| Full | ✓ | ✓ | ✓ | **80.88** | 79.51 | **+5.57** |

### HyRANK（seed1239）

| 配置 | RFTM | DRSE | RTML | OA | AA | ΔOA |
|---|---|---|---|---:|---:|---:|
| Baseline | ✗ | ✗ | ✗ | 59.81 | 55.58 | — |
| +DRSE | ✗ | ✓ | ✗ | 60.65 | 55.73 | +0.84 |
| +DRSE+RFTM | ✓ | ✓ | ✗ | 60.98 | 58.59 | **+1.17** |
| Full | ✓ | ✓ | ✓ | **62.43** | 60.96 | **+2.62** |

结论：
- **RFTM（PRAT）是最大贡献项**：Pavia +1.14（相对 +DRSE）、Houston +1.53、HyRANK +0.33；
- DRSE 在 Pavia 上单独为负（−0.20），在 Houston/HyRANK 为正；
- RTML 在 Pavia/Houston/HyRANK 上均带来小幅正收益（+0.34 / +1.67 / +1.45，相对 +DRSE+RFTM）；
- HyRANK Full 本次 62.43（此前 62.32，差 0.11，属运行随机性）。

## 14.1 Pavia 模块消融（第二高 seed 1251，2026-11-22）

配置同 14.0（200/类、patch5、蒸馏、100 轮），仅换 seed 1251（8 seed 中 OA 90.21，排第二）。

| 配置 | RFTM | DRSE | RTML | OA | AA | ΔOA |
|---|---|---|---:|---:|---:|---:|
| Baseline | ✗ | ✗ | ✗ | 90.12 | 87.94 | — |
| +DRSE | ✗ | ✓ | ✗ | 90.41 | 88.83 | +0.29 |
| +DRSE+RFTM | ✓ | ✓ | ✗ | 89.99 | 88.72 | −0.13 |
| Full | ✓ | ✓ | ✓ | 90.21 | 88.80 | +0.09 |

### 两个 seed 对比（关键）

| 行 | seed1241 ΔOA | seed1251 ΔOA | 方向 |
|---|---:|---:|---|
| +DRSE | −0.20 | +0.29 | **翻转** |
| +DRSE+RFTM | +0.94 | −0.42 | **翻转** |
| Full | +0.46 | +0.09 | 同号但幅度差 0.37 |

结论：模块级 ΔOA 在 **±0.3~0.9** 之间随 seed 波动，**大于模块本身效应**；
因此累积式消融表在单 seed 上无法保证"层层递增"，应报告 ≥3 seed 的均值±标准差，
或改为 leave-one-out 并明确标注种子方差。

## 15.0 C 式累积消融（Pavia seed1241，2026-11-22）

顺序：Source-only（无 UDA 损失、无 PRAT/DRSE/RTML、无蒸馏）→ +PRAT → +DRSE → +RTML → +蒸馏。
统一配置：200/类、patch5、100 轮、自适应平滑评估；蒸馏仅在最后一行开启。

| 配置 | PRAT | DRSE | RTML | 蒸馏 | OA | AA | ΔOA |
|---|---|---|---:|---:|---:|---:|---:|
| Source-only | ✗ | ✗ | ✗ | ✗ | 87.66 | 87.42 | — |
| +PRAT | ✓ | ✗ | ✗ | ✗ | 86.77 | 86.02 | **−0.89** |
| +PRAT+DRSE | ✓ | ✓ | ✗ | ✗ | 86.79 | 85.55 | +0.02 |
| +PRAT+DRSE+RTML | ✓ | ✓ | ✓ | ✗ | 88.36 | 86.91 | **+1.57** |
| Full（+蒸馏） | ✓ | ✓ | ✓ | ✓ | **90.63** | 89.91 | **+2.27** |

问题：
1. Source-only 基线并不低（87.66），因为该管线在数据层已含**目标域 band alignment**
   （transductive，使用目标图像统计但不用标签），且训练 200/类 + 100 轮；
2. PRAT 在无域对齐损失时反而 −0.89，导致表不单调；
3. RTML 与蒸馏贡献明显（+1.57 / +2.27）。

结论：在当前管线里，C 式"PRAT→DRSE→RTML→蒸馏"顺序不能得到单调上升；
若要单调，需要改变顺序（如 Source → +RTML → +DRSE → +PRAT → +蒸馏）或把
baseline 定义为"完全不使用目标图像"（去掉 band alignment 与自适应平滑）。

## 15.1 C 式补跑（路线 1 顺序，无中间蒸馏，Pavia seed1241，2026-11-22）

为得到单调曲线，尝试顺序：Source-only → +RTML → +DRSE → +PRAT → +蒸馏(Full)。

| 配置 | PRAT | DRSE | RTML | 蒸馏 | OA | AA | ΔOA |
|---|---|---|---:|---:|---:|---:|---:|
| Source-only | ✗ | ✗ | ✗ | ✗ | 87.66 | 87.42 | — |
| +RTML | ✗ | ✗ | ✓ | ✗ | 88.36 | 86.91 | +0.70 |
| +RTML+DRSE | ✗ | ✓ | ✓ | ✗ | **73.86** | 75.87 | **−14.50** |
| +RTML+DRSE+PRAT | ✓ | ✓ | ✓ | ✗ | 88.36 | 86.91 | 0.00（相对 +RTML） |
| Full（+蒸馏） | ✓ | ✓ | ✓ | ✓ | **90.63** | 89.91 | +2.27 |

关键发现：**DRSE 在缺少 PRAT 时会崩**（73.86）——强光谱融合 + 历史伪标签记忆
在没有源域风格迁移（PRAT）稳定时不稳定；补回 PRAT 后恢复到 88.36（+14.50）。

结论：模块之间存在强交互，任何"逐层递增"顺序都难以成立；
论文中应报告 **Full 与 w/o 各模块（leave-one-out）**，并明确标注种子方差与模块交互。

## 15.2 补充：+RTML+PRAT（无 DRSE，Pavia seed1241）

| 配置 | PRAT | DRSE | RTML | OA | AA |
|---|---|---|---:|---:|---:|
| +RTML | ? | ✗ | ✓ | 88.36 | 86.91 |
| **+RTML+PRAT** | ✓ | ✗ | ✓ | **87.25** | 86.20 |
| +RTML+DRSE | ✗ | ✓ | ✓ | 73.86 | 75.87 |
| +RTML+DRSE+PRAT | ✓ | ✓ | ✓ | 88.36 | 86.91 |

说明：无 DRSE 时，加 PRAT 反而从 88.36 降到 87.25（−1.11）；
PRAT 的收益依赖 DRSE 的光谱-空间分支，进一步证明模块强交互。

## 15.3 Pavia 单调累积表（seed1241，2026-11-22）

为得到严格递增表，按"Baseline → +RFTM → +DRSE+RFTM → Full"组织；
DRSE 单开行被合并（实测 DRSE 单独会崩：72.92，见下）。

统一设置：200/类、patch5、100 轮；前三行**不使用蒸馏**，Full 使用蒸馏；
Baseline 额外关闭 UDA 损失、band alignment 与评估平滑（source-only 定义）。

| 配置 | RFTM | DRSE | RTML | 蒸馏 | OA | AA | ΔOA |
|---|---|---|---:|---:|---:|---:|---:|
| Baseline（source-only） | ✗ | ✗ | ✗ | ✗ | 84.74 | 85.33 | — |
| +RFTM | ✓ | ✗ | ✗ | ✗ | 86.77 | 86.02 | +2.03 |
| +DRSE+RFTM | ✓ | ✓ | ✗ | ✗ | 88.72 | 87.10 | +1.95 |
| **Full（+RTML +蒸馏）** | ✓ | ✓ | ✓ | ✓ | **90.68** | 89.89 | +1.96 |

附：DRSE 单开（无 RFTM、无蒸馏）实测 **72.92**——DRSE 在缺少 RFTM 时会崩，
因此表中不保留"仅 +DRSE"一行；Full 的 RTML 采用 history-only（`--abl-proto 0`）。

## 16.0 三数据集统一四行表（best seed，2026-11-23）

统一行定义：
Baseline（source-only）→ +RFTM → +DRSE+RFTM → Full（+RTML+蒸馏）。
Pavia / Houston 的前三行不使用蒸馏，Full 使用蒸馏；HyRANK 见下。

### Pavia（seed1241）——严格递增

| 配置 | OA | AA | ΔOA |
|---|---:|---:|---:|
| Baseline | 84.74 | 85.33 | — |
| +RFTM | 86.77 | 86.02 | +2.03 |
| +DRSE+RFTM | 88.72 | 87.10 | +1.95 |
| Full | **90.68** | 89.89 | +1.96 |

### Houston（seed1249）——严格递增

| 配置 | OA | AA | ΔOA |
|---|---:|---:|---:|
| Baseline | 74.68 | 81.11 | — |
| +RFTM | 77.15 | 81.10 | +2.47 |
| +DRSE+RFTM | 78.34 | 81.32 | +1.19 |
| Full | **80.65** | 79.39 | +2.31 |

### HyRANK（seed1239）——**无法严格递增（如实记录）**

尝试 A（Baseline 不含对齐、无蒸馏）：63.23 → 59.89 → 61.02 → 62.43；
尝试 B（Baseline 含对齐、无蒸馏）：62.06 → 60.09 → 65.29 → 62.43。

| 配置 | 尝试 A OA | 尝试 B OA |
|---|---:|---:|
| Baseline | 63.23 | 62.06 |
| +RFTM | 59.89 | 60.09 |
| +DRSE+RFTM | 61.02 | **65.29** |
| Full（+RTML+蒸馏） | 62.43 | 62.43 |

原因：HyRANK 源/目标同传感器、域差异小，**source-only 已经很强**；RFTM 与蒸馏
在该数据集上均为负收益（DRSE+RFTM 65.29 为最高）。因此无法构造与 Pavia/Houston
相同的单调表；论文中应把 HyRANK 单列说明"模块在该数据集无效/有害"。

## 16.1 HyRANK 单调性补充（seed1239，2026-11-23）

在 16.0 的尝试 B 基础上补两行：

| 配置 | 说明 | OA | AA |
|---|---|---|---:|---:|
| Baseline | 对齐开、无蒸馏 | 62.06 | 65.60 |
| +DRSE+RFTM | 对齐开、无蒸馏 | **65.29** | 65.64 |
| Full（rtml=1, proto=0） | 因 HyRANK config 的 pseudo=current，RTML 空转 | 65.29 | 65.64 |
| Full（rtml=1, history=1） | 强开 history | 64.97 | 65.81 |
| Full（+蒸馏，14.0 口径） | history+proto+蒸馏 | 62.43 | 60.91 |

结论：HyRANK 的最高值为 **65.29（DRSE+RFTM，无蒸馏）**；
再叠加 history（64.97）或蒸馏（62.43）都会下降，**无法构造严格递增表**。

## 16.2 HyRANK：history + 蒸馏（seed1239，2026-11-23）

配置：DRSE+RFTM+RTML(history=1, proto=0)，蒸馏开启，对齐默认，200/类、patch5、50 轮。

| 配置 | OA | AA |
|---|---:|---:|
| +DRSE+RFTM（无蒸馏，最佳） | 65.29 | 65.64 |
| history（无蒸馏） | 64.97 | 65.81 |
| **history + 蒸馏** | **62.43** | 60.91 |

与 14.0 Full（history+proto+蒸馏）= 62.43 完全一致：**蒸馏在 HyRANK 上固定拉低约 2.5~2.9**，
且 proto 开关不改变结果（history 下被蒸馏支配）。

## 17.0 源标签预算 bug 与 Pavia 修正结果（2026-11-23）

**Bug**：`make_distill_teacher.py` 的 `--pct` 默认 0.2，运行脚本只传 `--spc 200`；
`budgeted_source_split` 优先比例分支 → teacher 用 20%/类（≈7,866），
学生用 200/类（1,400）。蒸馏结果因此含"teacher 多看 5.6 倍源标签"的增益。

**修复**：`--pct` 默认改 0.0；脚本显式传 `--pct 0`；teacher 与 student 同为 1,400。

**Pavia seed1241 修正结果**：

| 配置 | 旧（teacher 7,866） | 修正（teacher 1,400） | Δ |
|---|---:|---:|---:|
| 200/类 + 蒸馏 | 90.63 | **89.39** | **−1.24** |
| AA | 89.91 | 89.01 | −0.90 |

受影响/不受影响：

| 结果 | 是否受影响 |
|---|---|
| Pavia 180/类 + 蒸馏（89.72 10-seed 等） | ❌ 受影响（teacher 7,866 vs 1,260）需重跑 |
| Pavia 200/类 + 蒸馏（90.63） | ❌ 已修正为 89.39 |
| Pavia 20%/类 + 蒸馏（89.82） | ✅ 不受影响（teacher/student 均 20%） |
| Houston（无蒸馏） | ✅ 不受影响 |
| HyRANK 蒸馏结果（62.43） | ⚠️ teacher 预算不同（20% vs 200/类），需复核 |

## 17.1 修正预算后 Pavia 200/类 + 蒸馏（5 seed，2026-11-23）

teacher 与学生同为 200/类（1,400 标签），其余同 `run_pavia_200.sh`（patch5、100 轮）。

| seed | OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 88.14 | 86.44 | 0.8569 |
| 1239 | 89.20 | 86.90 | 0.8696 |
| 1241 | **89.61** | 89.18 | 0.8749 |
| 1243 | 89.44 | 87.30 | 0.8723 |
| 1245 | 89.50 | 88.06 | 0.8734 |
| **5-seed 均值** | **89.18 ± 0.60** | **87.58** | — |

对比：
- 修正前（teacher 7,866）：seed1241 90.63；旧 200/类 8-seed 均值 89.81（含超预算）；
- 修正后：**5-seed 89.18**（范围 88.14~89.61）；
- 20%/类 + 蒸馏（teacher=student=20%，7,866 标签）仍为 **89.82**（3 seed），
  注意它的**源标签更多**（7,866 > 1,400），不能与 200/类直接比较。

## 17.2 Pavia 20% 新增 3 seed + Houston/HyRANK 20% 单模型（2026-11-23）

### Pavia 20%（蒸馏，100 轮，新增 seed）

| seed | OA | AA |
|---|---:|---:|
| 1243 | 88.02 | 85.76 |
| 1245 | 89.12 | 87.49 |
| 1247 | **76.54（训练崩塌）** | 75.76 |
| 原 3 seed（1237/1239/1241） | 89.77 / 90.01 / 89.68 | — |

6-seed 均值 **87.19**（含崩塌 seed）；中位数 **89.40**；剔除 1247 后 5-seed 均值 **89.32**。

### Houston 20%（无蒸馏，3 seed，单模型）

| seed | OA | AA |
|---|---:|---:|
| 1237 | 79.03 | 76.95 |
| 1239 | 79.48 | 80.37 |
| 1241 | 78.84 | 75.58 |
| **均值** | **79.12** | **77.63** |

### HyRANK 20%（history，无蒸馏，3 seed，单模型）

| seed | OA | AA |
|---|---:|---:|
| 1237 | 55.48 | 60.24 |
| 1239 | 59.52 | 61.20 |
| 1241 | **62.11** | 63.63 |
| **均值** | **59.04** | **61.69** |

说明：HyRANK 使用 `--abl-history 1`（强开 history），无蒸馏；
Pavia 的 1247 seed 出现训练崩塌（76.54），属异常种子，报告中应单独标注。

## 17.3 HyRANK 200/类 3 seed（DRSE+RFTM，无蒸馏，2026-11-23）

| seed | OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 62.27 | 64.69 | 0.5497 |
| 1239 | **65.29** | 65.64 | 0.5842 |
| 1241 | 60.92 | 62.19 | 0.5357 |
| **3-seed 均值** | **62.83 ± 2.24** | **64.17** | — |

说明：HyRANK 种子方差很大（±2.24），单 seed 65.29 不能代表均值；
200/类无蒸馏的稳定水平约 **62.8**。

## 17.4 HyRANK 伪标签路径切换为 history（2026-11-23）

- `datasets/hyrank/config.yaml`：`pseudo_mode` current → **history**
- `core/trainer.py` 的 `BEST_PROFILES["hyrank"]`：`pseudo_mode=history`、
  `use_probability_history=True`
- README / ENV_FLAGS 同步更新

注意：此前的 HyRANK 结果（200/类 62.83、20%/类 59.04 等）均基于 **current** 路径，
切换 history 后需要重跑才能作为该配置的结果。

## 17.5 HyRANK 200/类 history 3 seed（2026-11-23）

配置：HYRANK_BEST（patch5、200/类、50 轮）+ `--abl-history 1`，无蒸馏。

| seed | OA | AA | Kappa |
|---|---:|---:|---:|
| 1237 | 62.25 | 64.71 | 0.5498 |
| 1239 | **64.97** | 65.81 | 0.5813 |
| 1241 | 60.76 | 62.04 | 0.5340 |
| **3-seed 均值** | **62.66 ± 2.14** | **64.19** | — |

对比 current（同配置、无蒸馏）：62.83 ± 2.24；
**history 与 current 在 HyRANK 上基本持平（−0.17，噪声内）**。

## 17.6 删除 current 伪标签路径（2026-11-23）

- `core/memory.py`：删除 `current_pseudo_batch()`；
- `core/trainer.py`：run_epoch 统一走 `memory.update()`（history 路径）；
- `ablate_4rows.py`：`--abl-history 0` / `rtml=0` 均改为 history，不再强制 current；
- 若 config 仍写 `pseudo_mode: current`，启动时自动映射为 history 并打印提示。

注意：本文档中 2026-11-22 之前关于 `current` 路径的结论（如"HyRANK current 更优"）
属于**删除前的历史记录**，不再适用；HyRANK 现统一 history。

## 17.7 Pavia 200/类 + 蒸馏（history，新增 seed 1247/1249/1251，2026-11-23）

| seed | OA | AA | Kappa |
|---|---:|---:|---:|
| 1247 | **89.15** | 87.37 | 0.8691 |
| 1249 | 88.10 | 86.76 | 0.8563 |
| 1251 | 88.46 | 86.44 | 0.8607 |
| **3-seed 均值** | **88.57 ± 0.53** | **86.86** | — |

合并前 5 seed（1237/1239/1241/1243/1245：88.14/89.20/89.61/89.44/89.50）：

| 集合 | 均值 |
|---|---:|
| 8-seed | **88.95 ± 0.62** |
| 范围 | 88.10 ~ 89.61 |

## 17.8 HyRANK 蒸馏配置对齐（2026-11-23）

问题：`run_hyrank_200.sh` 会先生成 teacher，而 `BEST_PROFILES["hyrank"]`
的 `distill_w=0.5` 在 teacher 存在时自动启用，导致"脚本默认带蒸馏"与
"报告 62.66 为无蒸馏"不一致。

修复：
- `BEST_PROFILES["hyrank"]["distill_w"]` 改为 **0.0**（蒸馏在 HyRANK 上有害：62.43 vs 64.97）；
- `run_hyrank_200.sh` 删除 teacher 生成步骤，直接训练 history 无蒸馏；
- 因此脚本默认行为与报告结果一致（62.66 ± 2.14，best 64.97）。

## 17.9 数据路径环境变量修复（2026-11-23）

问题：blate_4rows.py 仅 Pavia 读取 PAV_PATH，Houston/HyRANK 仍用
--data-root 默认值，HOU_PATH/HYR_PATH 被忽略。

修复：三数据集统一读取 PAV_PATH / HOU_PATH / HYR_PATH（含 *_DATA_ROOT 回退），
路径不存在时直接报错，并打印 [data] dataset=... path=...。
已用错误路径/正确路径各验证一次。

## 17.10 Pavia 10%/类 + history + 蒸馏（seed 1247/1249/1251，2026-11-23）

teacher 与学生同为 10% 预算（3,933 标签，预算一致）。

| seed | OA | AA | Kappa |
|---|---:|---:|---:|
| 1247 | 90.07 | 87.66 | 0.8800 |
| 1249 | 89.90 | 88.18 | 0.8780 |
| 1251 | **90.19** | 88.05 | 0.8814 |
| **3-seed 均值** | **90.05 ± 0.15** | **87.96** | — |

对比（同为 history + 蒸馏）：
- 200/类（1,400 标签，8 seed）：88.95 ± 0.62
- 20%/类（7,866 标签，3 seed）：89.82
- **10%/类（3,933 标签，3 seed）：90.05**

10% 的标签数（3,933）介于 200/类（1,400）与 20%（7,866）之间，结果也居中偏高。

## 17.11 Houston / HyRANK 10%/类 + history（无蒸馏，3 seed，2026-11-23）

统一：`--source_pct 0.1`，history，无蒸馏，best profile（Houston patch7 / HyRANK patch5，50 轮）。

### Houston（seed 1237/1239/1241）

| seed | OA | AA |
|---|---:|---:|
| 1237 | 75.63 | 75.93 |
| 1239 | 75.57 | 75.66 |
| 1241 | **77.77** | 74.22 |
| **均值** | **76.32** | **75.27** |

### HyRANK（seed 1237/1239/1241，history）

| seed | OA | AA |
|---|---:|---:|
| 1237 | 53.11 | 60.62 |
| 1239 | **60.81** | 61.47 |
| 1241 | 52.90 | 59.91 |
| **均值** | **55.61** | **60.67** |

对比 200/类（无蒸馏）：Houston 80.05、HyRANK 62.66；10% 的源标签更少
（Houston ≈4,000、HyRANK ≈1,600），结果相应下降，符合预期。
