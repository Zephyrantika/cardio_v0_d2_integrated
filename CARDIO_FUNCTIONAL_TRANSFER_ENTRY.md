# 完整功能数据与跨研究迁移

本轮方案：`docs/cardio_functional_transfer_plan_20261116.md`。使用已有完整功能筛选，逐篇论文留出，比较正向功能先验、PPI传播、固定表型融合及查表/打乱对照。另做有限公开文献检索和来源资格审核，不将检索记录当新增功能数据。

## 执行

```powershell
python scripts/run_cardio_functional_transfer.py
python scripts/run_cardio_functional_transfer.py --stage verify
```

Python 3.11、现有CPU环境即可，无GPU和新模型安装。按脚本位置解析仓库，可从其他工作目录调用。阶段中断后检查输入/输出哈希恢复，封存后只读核验。

## 阅读结果

- 完整报告：`outputs/cardio_functional_transfer/functional_transfer_20261116_v1/report_zh.md`。
- 全部指标：同目录`functional_metrics.csv`、`continuous_metrics.csv`、`study_summary.csv`。
- 范围分母和来源隔离：`scope_coverage.csv`、`fold_ledger.csv`、`new_candidate_qualification.csv`。
- 决策与复现：`decision.json`、`pytest_receipt.json`、`completion_manifest.json`。
- 全预测、逐折训练先验及论文证据台账：`data/processed/cardio_functional_transfer/functional_transfer_20261116_v1/`。

区分完整实测总体、排除训练已命中基因、训练论文完全未测基因三个范围。直接借用旧阳性改善不能单独当作网络推理进步。历史结果已暴露，背景图的完整论文来源隔离未建立，本轮只保证新功能先验的整篇论文留出。

本轮不自动替换默认C0，不继承模块显著性，不把未测当阴性，不创造连续终点阳性阈值。若排序门槛通过，仍需另行进行机制模块质量复验。

服务器迁移需保留封存清单列出的全部相对路径输入/输出、代码、配置和已有依赖；迁移后先只读核验。原始数据及旧运行封存不覆盖。
