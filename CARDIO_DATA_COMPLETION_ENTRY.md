# 当前数据补全与数据构成入口

- 数据构成、每个数据集补什么、规模与问题：`docs/cardio_dataset_inventory_20261118.md`。
- 本轮方案：`docs/cardio_data_completion_plan_20261118.md`。
- 实际结果：`outputs/cardio_data_completion/data_completion_20261118_v1/report_zh.md`。
- 机器状态：同目录 `readiness.json`、`completion_manifest.json`。
- 运行：`python scripts/run_cardio_data_completion.py`；封存后自动只读核验。
- 服务器核验：`python scripts/run_cardio_data_completion.py --stage verify`，Python3.11、CPU，路径相对仓库，不需要GPU。

本轮只改善来源核查及RNA程序覆盖。默认C0、raw、历史指标和标签保留。新增完整功能研究与独立临床验证为0，不能声称排序精度提升。Smith附件的验证HTML保留在内容审计中，不视为表格。
