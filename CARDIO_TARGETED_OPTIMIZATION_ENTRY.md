# 心血管项目：本轮定向优化入口

已完成预测、机制、算法替换、外部复核与软件兼容修复；实际状态由本轮封存清单决定。

[易懂版](D:/projects/phenotype-network-v0/outputs/cardio_targeted/targeted_optimization_20261031_v1/summary_easy_zh.md) · [完整结果](D:/projects/phenotype-network-v0/outputs/cardio_targeted/targeted_optimization_20261031_v1/report_zh.md)

最好四类平均召回率35.87%，历史35.68%；未证实明确提升，未替换科学默认算法。最终DOMINO采用compat_v3；此前不兼容结果保留但不用于结论。

运行 `.venv/python.exe scripts/run_cardio_targeted_optimization.py` 可恢复未完成阶段；封存后只读核验。

私有队列仍从[原本地网关](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)接入。
