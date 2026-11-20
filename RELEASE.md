# 代码发布清单（对应审稿意见逐项处理）

> 目的：把仓库从"实验工作区"整理到"可独立核验的论文代码发布"。

**发布版本信息**：branch `feat/loss-families`，commit `357425c`，`git describe` = `pavia_best_88.79-25-g357425c`（在论文附录/README 中引用此 commit 即可定位代码）。

| 审稿意见 | 当前情况 | 本版本处理 | 状态 |
|---|---|---|---|
| README 仍是 v7.0 | 旧文档 | 重写为 v8.3/v8.4-clean，含结果表、正式入口、协议声明 | ✅ |
| 版本信息只写版本说明 | 无精确 commit | `RELEASE.md` 记录 `git describe`；`VERSION.txt` 指向有效模块表与超参披露 | ✅ |
| 无依赖锁定文件 | 缺 | 新增 `requirements.txt`（含实测版本注释） | ✅ |
| 多个历史启动器并存 | 20+ 脚本 | README 明确"正式入口"：`ablate_4rows.py` + `scripts/final_eval_locked.py` + `scripts/pavia_eval_seq.py`；其余标注为历史实验入口 | ✅（文件保留，避免误删） |
| 实验脚本用绝对路径 | 19 个脚本硬编码 `/root/...` | 全部改为基于 `__file__` 的相对路径；数据/权重/HyperSIGMA 路径改为环境变量覆盖 | ✅ |
| ZIP 无训练日志与 checkpoint | 缺 | 新增 `results/RESULTS.md`（逐 seed OA/AA/Kappa + checkpoint 路径 + 复现命令）；`results/summary.json` 机器可读 | ✅（权重体积大，不入 zip，按清单从服务器获取） |
| 自动化测试偏少 | 2 个测试文件 | 新增 `tests/test_protocol_guards.py`：非滑窗拒绝、prior-calib 拒绝、无标签适应 loader、no-op 开关中和、11 项损失断言 | ✅ |
| 评估流程开关交互多 | 无保护 | 评估入口增加硬性协议守卫（非 `--sliding` 直接报错；prior-calib 需 `--sliding`） | ✅ |
| 类别定义 7/9 不一致 | 文档混用 | 新增 `docs/CLASS_MAPPING.md`（Pavia 7 类逐类计数与映射，HyRANK 12 类名单） | ✅ |

## 发布步骤

```bash
git checkout feat/loss-families
git describe --tags --always            # 写入 RELEASE.md / 论文附录
pip install -r requirements.txt
pytest tests -q                          # 协议守卫测试
bash run_pavia_best.sh 1237 0            # PAV_PATH 指向数据目录
```

## 未随包发布的材料（需按清单获取）

1. 原始影像与 GT（Pavia/Houston/HyRANK 有各自许可要求）；
2. 训练 checkpoint 与逐轮日志（体积大，位于服务器 `results_ablation_clean/`）；
3. HyperSIGMA 预训练权重（第三方许可）。
