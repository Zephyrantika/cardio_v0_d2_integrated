# 身份恢复与条件化功能通道：可验收执行版

```powershell
python scripts/run_cardio_condition_recovery_v2.py
python scripts/run_cardio_condition_recovery_v2.py --stage verify
```

方案：`docs/cardio_condition_recovery_plan_v2_20261117.md`；后续模块顺序：`docs/cardio_module_optimization_order_20261117.md`。

结果目录：`outputs/cardio_condition_recovery/condition_recovery_20261117_v2/`；Parquet目录：`data/processed/cardio_condition_recovery/condition_recovery_20261117_v2/`。

先看`report_zh.md`、`recovery_accounting.csv`、`membership_changes.csv`、`culture_source_evidence.csv`、`condition_compatibility.csv`、`functional_metrics.csv`及`decision.json`。历史完整、新完整与共同总体分别比较；v1因审计记录号类型接口中断，保留供追溯，使用本入口的v2。

Goedeke降低摄取历史Top500为13/15，Emmer LDL-rich任一方向为9，不能混用。没有严格合格源时停止融合；同细胞探索不是严格匹配。所有终点已暴露，本轮不是新盲测，也不改变默认C0或重验机制模块。

CPU/Python3.11；无需安装或下载。脚本按仓库位置解析相对路径，可从任意工作目录调用。迁移需复制completion_manifest.json注册的所有输入/输出及依赖；封存后命令自动转为只读核验。
