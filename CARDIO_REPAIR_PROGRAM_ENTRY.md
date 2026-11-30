# 心血管项目：细胞程序与数据来源修复

2026-11-02；状态：完整有限周期已完成。

[易懂结果](D:/projects/phenotype-network-v0/outputs/cardio_repair_program/repair_program_20261102_v1/summary_easy_zh.md) · [完整报告](D:/projects/phenotype-network-v0/outputs/cardio_repair_program/repair_program_20261102_v1/report_zh.md) · [完整方案](D:/projects/phenotype-network-v0/docs/cardio_repair_program_cycle_20261102.md)

官方cNMF学到20套程序，形成22个不同PPI连通候选；8组表型针对性主检验均未通过；6项总体功能比较中没有正向区间收益。默认算法保留。

LDL/CRP/尿酸来源和位点证据已补齐并组织，原始QC、映射缺失和来源重叠均保留。完整扰动响应矩阵缺失，因此没有训练State或小样本预测模型。

全项目pytest：1104项通过。没有临床准确率、IVUS或因果结论。

运行`.venv/python.exe scripts/run_cardio_repair_release.py`；本轮封存后该命令仅只读核验。`--stage verify`显式核验。

[数据组织](D:/projects/phenotype-network-v0/outputs/cardio_repair_program/repair_program_20261102_v1/data_organization_zh.md) · [算法对照表](D:/projects/phenotype-network-v0/outputs/cardio_repair_program/repair_program_20261102_v1/algorithm_comparison.md) · [私有入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)
