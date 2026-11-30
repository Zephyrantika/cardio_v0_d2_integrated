# 身份修复和条件化功能通道

方案：`docs/cardio_condition_recovery_plan_20261117.md`。

```powershell
python scripts/run_cardio_condition_recovery.py
python scripts/run_cardio_condition_recovery.py --stage verify
```

复用本地NCBI/HGNC官方快照，保留raw及原作者标签；全行账、重复冲突和成员增减分别保存。输出`data/processed/cardio_condition_recovery/condition_recovery_20261117_v1/`及`outputs/cardio_condition_recovery/condition_recovery_20261117_v1/`。

先看`report_zh.md`、`recovery_accounting.csv`、`membership_changes.csv`、`condition_compatibility.csv`、`training_source_ledger.csv`、`functional_metrics.csv`和`decision.json`。原始总体、修复总体和共同总体不可混用。Goedeke降低摄取Top500的13/15与Emmer LDL-rich的9来自不同实验。

没有合格严格通道就停止融合；同细胞但干预/培养不匹配的通道只作探索。默认C0继续提供表型约束机制推理，独立功能通道不替换默认。没有新盲测或临床验证。

CPU/Python3.11，无安装或下载步骤。路径按脚本仓库位置解析，可从任意工作目录调用；迁移同时复制封存清单全部输入/输出和依赖。完整测试随运行保存，封存后只读核验。
