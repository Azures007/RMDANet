# Pavia 最佳流程复现手册（v8.0-pavia-best）

## 结果（实测，单 seed）

| seed | OA | AA | 备注 |
|---|---|---|---|
| 1237 | **91.38** | 91.92 | 半径3 |
| 1237 | 90.98 | 91.92 | 半径2 |
| 1237 | 91.44 | 91.97 | 半径4 |
| 1239 | **90.38** | 90.33 | 半径3 |
| 1251 | **90.14** | 90.07 | 半径3 |
| 1241 | 88.01 | 88.02 | 半径3（该 seed 本身弱） |
| 1247 / 1249 | 87.47 / 87.53 | — | 该 seed 本身弱 |

> seed 间方差较大：本流程在 6 个 seed 上均值约 89.2；91+ 出现在偏好 seed。

## 流程（三步，一条脚本）

```bash
export PAV_PATH=/path/to/Pavia          # 内含 PaviaU/PaviaC 数据
bash run_pavia_best.sh 1237 0
```

内部执行：
1. **stage1**：`ablate_4rows.py --dataset pavia --seed 1237 ...`（v7.6 训练，11 项损失，P4 原型过滤默认开启）
2. **stage2 SLIC**：`scripts/stage2_selftrain.py`
   - 目标域伪标签：conf≥0.95、margin≥0.10、每类上限 1500
   - SLIC：segments=3000、conf=0.80（超像素内多数类统一伪标签）
   - 微调：8 epoch × 200 step，lr=1e-4，λ_target=0.5
3. **评估**：`scripts/final_eval_locked.py --sliding`
   - 滑窗半径 3（49 视图）
   - 引导滤波（pc1 引导，r=10，ε=0.04）
   - 先验校准 + 边际匹配（P2, alpha=0.5/smooth=0.5/floor=0.02）
   - 类别对偏置（3↔1、5↔0、6↔2，η=0.3，10 次）
   - 多数滤波 k=3

## 其他数据集（不变）

| 数据集 | 配置 | OA |
|---|---|---|
| Houston | v7.6（T=1.5，半径2） | 82.88 |
| HyRANK | v7.6 + TENT（默认开启） | 63.34 ± 0.47 |

## 关键文件

- `scripts/final_eval_locked.py`：所有推理期开关（温度/滑窗/引导滤波/MM/类别对/多数滤波/TENT）
- `scripts/stage2_selftrain.py`：SLIC 伪标签精化 + 微调（本流程第 2 步）
- `datasets/pavia/config.yaml`：Pavia 默认推理参数（`eval_*`），以及 `online_slic: false`
- `docs/RELIABILITY_ABLATION_RESULTS.md`：10.1–10.67 全部实验记录（含失败消融）

## 注意

- 流程第 2 步会读取第 1 步保存的 checkpoint；如需严格"单进程无 checkpoint"，见 `core/trainer.py` 的 `online_slic`（效果约 89.2，低于本流程）。
- Pavia 的 seed 方差大，报告均值时建议用 3–6 seed，并注明 seed 范围。
