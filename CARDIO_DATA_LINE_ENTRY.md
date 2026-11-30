# 当前数据主线入口

运行：data_line_20261030_v1（2026年10月30日）。

[先读中文报告](D:/projects/phenotype-network-v0/outputs/cardio_data_line/data_line_20261030_v1/数据主线与补缺报告.md)

统一数据目录：`D:/projects/phenotype-network-v0/data/processed/cardio_data_line/data_line_20261030_v1`。当前任务是三表型机制推断，先验收脂质/肝细胞LDL摄取子任务；NHANES是输入，功能筛选是基因参照，两者不当作同一批标注样本。所有终点已用于开发，未见最终留出研究为0。

先读`summary.json`和`protocol.json`，再按`pipeline_connections.parquet`检查连接，按`prioritized_gaps.parquet`补缺。新的算法比较从`core_gene_panel.parquet`出发；模块证据用`module_gene_core_evidence.parquet`。原始数据及历史算法结果保留。

私有接口：`docs/cardio_cohort_gateway.md`。运行与校验命令见中文报告。
