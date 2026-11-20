# 已报告结果的完整记录（可核验）

> 严格无监督协议：目标 GT 只在预测固化后读取算指标；预测覆盖全部有效目标像元。
> 所有数字均来自 `results_ablation_clean/` 下的 checkpoint + `final_eval_locked.py --sliding`（Pavia 光谱头结果另经 `pavia_eval_seq.py`）。

## 1. 基座（v8.3，180/类，无光谱头）

| 数据集 | seed | OA | AA | Kappa | checkpoint（相对 results_ablation_clean/） |
|---|---:|---:|---:|---:|---|
| Pavia | 1237 | 87.3205 | 84.8047 | 0.8471 | `pavia/pavia_adopted_s1237_seed1237/selected_model.pt` |
| Pavia | 1239 | 86.0221 | 84.8856 | 0.8320 | `pavia/pavia_adopted_s1239_seed1239/selected_model.pt` |
| Pavia | 1241 | 86.3423 | 83.9120 | 0.8355 | `pavia/pavia_adopted_s1241_seed1241/selected_model.pt` |
| **Pavia 3-seed** | — | **86.5616** | — | — | 均值 |
| Houston | 1237 | 80.7350 | 80.8596 | 0.7006 | `houston/houston_adopted_s1237_seed1237/selected_model.pt` |
| HyRANK | 1237 | 62.6311 | 64.6657 | 0.5530 | `hyrank/pavia_hyrank_center3_s1237_seed1237/selected_model.pt` |

## 2. Pavia 光谱头顺序融合（当前最优，180/类）

融合规则（无目标 GT、无训练）：`p = 0.8·(0.6·p_base + 0.4·p_MS) + 0.2·p_S2`
其中 MS = 3/5/7 邻域均值光谱 5-MLP 集成，S2 = 均值+标准差+中心差特征 5-MLP。

| seed | OA | AA |
|---|---:|---:|
| 1237 | 88.73 | 87.52 |
| 1239 | 88.95 | — |
| 1241 | 88.70 | — |
| **3-seed** | **88.79** | — |

复现：`python scripts/pavia_eval_seq.py --ckpt <基座ckpt> --seed <seed> --spc 180 --out out.jsonl`

## 3. 其他口径（不作为主结果）

| 配置 | 数据集 | OA | 说明 |
|---|---|---:|---|
| 360/类 + 顺序融合（2520 标签） | Pavia | 89.47 | 超出 180/类预算，仅参考 |
| 200/类 + 多尺度头（2 seed） | Pavia | 88.62 | 单点更高但 seed1241 需 bf16 才稳定（3-seed 88.35） |
| 多尺度均值头 η=0.4（180/类） | Pavia | 88.40（3 seed） | 顺序融合的前一版 |
| 3 模型集成 + 多尺度头 | Pavia | 88.49 | 集成口径 |

## 4. 未通过验证的机制（不可写入论文）

| 机制 | 结果 |
|---|---|---|
| P4map / 逐类 σ 与光谱头组合 | 88.33（2 seed）→ 冲突，否决 |
| H6 光谱软教师进训练 | 87.55（seed1237）→ 否决 |
| F1 融合去 0.5 兜底 | 87.16（−0.16）→ 否决 |
| F2 分支 logits 加权 | 83.22（−4.10）→ 否决 |
| MARGIN_MATCH / GUIDED_FILTER / PAIR_BIAS / TENT（严格协议下） | 旧数字受评估 bug 影响，作废；TENT 修复后 87.31（无收益） |

## 5. 实验日志与原始 JSON

- 逐轮实验记录：`docs/RELIABILITY_ABLATION_RESULTS.md`
- 服务器原始产物：`results_ablation_clean/<dataset>/<tag>_seed<seed>/{selected_model.pt, adapt.json, run_config.json}`
- 光谱头结果：`/root/autodl-tmp/s2ms_results.json`、`spc200_results.jsonl`、`s2_results.jsonl`
