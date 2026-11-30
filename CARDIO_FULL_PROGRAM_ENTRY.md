# 心血管项目：完整程序与公开扰动结果

2026-11-02；状态：完整有限周期已执行。原始数据、历史封存保留。

[易懂结果](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/summary_easy_zh.md) · [完整报告](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/report_zh.md) · [算法性能表](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/algorithm_comparison.md)

[完整方案](D:/projects/phenotype-network-v0/docs/cardio_full_program_plan_20261102.md) · [目标级学习补充方案](D:/projects/phenotype-network-v0/docs/cardio_full_program_aggregate_plan_20261102.md)

程序支持1547→14247基因；6项脂质AP小幅上升，Top100无提升；8组表型检验均未通过。2113目标×60效应的Ridge误差比均值高0.85%。默认算法保持，未声称临床精度或机制验证。

全项目pytest：1112项通过。

运行`.venv/python.exe scripts/run_cardio_full_program_release.py`；封存完成后只读核验。显式核验加`--stage verify`。

[科学摘要](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/scientific_audit.json) · [数据用途](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/data_role_ledger.json) · [扰动模型结果](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/aggregate_learning_results.json)

[私有数据入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)。未创建无限后台任务。
