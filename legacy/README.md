# legacy/ 与 scripts/experimental/ 说明

本目录保存**不属于正式复现入口**的历史文件，仅为追溯保留，不参与论文结果复现。

## legacy/（仓库根目录的历史文件）

| 文件 | 说明 |
|---|---|
| `eval_tuned.py` | 早期评估脚本，已被 `scripts/final_eval_locked.py --sliding` 取代 |
| `drse_patch.py` | 一次性补丁脚本 |
| `verify_code.py` | 旧的打包一致性检查器 |
| `run_ablation_clean.sh`、`run_drseoff_row.sh` | 早期消融启动脚本（已被 `run_final_ablation.sh` 取代） |
| `README_ABLATION.md`、`RUNBOOK_PAVIA_BEST.md` | 旧版运行说明（内容已并入 `README.md` / `RELEASE.md`） |
| `RMDANet_v7.5_深度审阅报告_完整版.md` | 历史审阅报告（结论已并入 `docs/`） |

## scripts/experimental/（一次性实验脚本）

包含验证过程中使用过的单次实验/分析脚本，例如：

- 光谱头消融：`pavia_s2ms.py`、`pavia_s1s2s3.py`、`pavia_mlp_eta.py`、`pavia_eval_multiscale.py`、`pavia_eval_combo.py`、`pavia_spec_ensemble.py`、`pavia_six_ext.py`、`pavia_neigh_sweep.py`、`pavia_neigh_bilateral.py`、`pavia_h1h4h5.py`、`pavia_s2_eval.py`
- 评估变体：`eval_platt.py`、`eval_prior_calib.py`、`eval_tta_variants.py`、`eval_ms_generic.py`、`eval_ms_autoeta.py`
- 其他：`head_finetune.py`、`stage2_selftrain.py`、`train_stable.py`、`run_v71.py`、`report_metrics.py`、`verify_run_config.py`、HyperSIGMA 接入脚本

这些脚本中的结果均为开发过程记录，**不作为论文主结果**；主结果见 `results/RESULTS.md`。
