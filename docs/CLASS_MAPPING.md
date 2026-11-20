# 类别映射表（统一口径）

> 历史文档里出现过 "Pavia 9 类 / 7 类" 混用。当前代码**统一为 7 类**（标准公共子集）。
> 论文中必须使用本表，避免类别数或类别索引不一致。

## 1. Pavia（PaviaU → PaviaC，7 类）

标准 PaviaU 9 类去掉 **Gravel** 与 **Painted metal sheets** 后得到 7 类公共子集。

| 本仓库标签 | 类别名 | PaviaU（源）像元数 | PaviaC（目标）像元数 |
|---:|---|---:|---:|
| 1 | Trees | 3064 | 7598 |
| 2 | Asphalt | 6631 | 9248 |
| 3 | Bricks (Self-Blocking Bricks) | 3682 | 2685 |
| 4 | Bitumen | 1330 | 7287 |
| 5 | Shadows | 947 | 2863 |
| 6 | Meadow (Meadows) | 18649 | 3090 |
| 7 | Bare Soil | 5029 | 6584 |
| — | **合计** | **39332** | **39355** |

校验：源域 39332 = 标准 9 类总数 42776 − Gravel 2099 − Painted metal 1345（逐类计数与标准统计完全一致）。

## 2. Houston（Houston13 → Houston18，7 类）

- 代码按 `num_classes: 7` 读取共享 7 类子集，具体类别语义由随代码提供的 GT 文件的标签值定义；
- 论文中表述为 "the 7 shared classes of Houston13/Houston18"；
- 不在此处硬编码类别名，避免与数据集提供方标签顺序不一致。

## 3. HyRANK（Dioni → Loukia，12 类）

标准 HyRANK 12 类（按标签 1–12）：Dense Urban, Mineral, Non-Irrigated, Fruit Trees, Olive Groves,
Coniferous, Dense Sclerophyllous, Sparse Sclerophyllous, Sparsely Vegetated, Rocks/Sand,
Water, Coastal Water。

## 4. 使用约定

- 所有表格的逐类召回顺序 = 本仓库标签顺序（Pavia 见上表）；
- 与文献对比逐类结果时，按**类别名**对齐，不要按索引对齐；
- 评估脚本输出的 `per_class` 列表顺序与本表一致。
