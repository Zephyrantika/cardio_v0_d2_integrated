# 心血管项目：真实细胞身份与同环境扰动

2026-11-03；有限周期已执行完成。

[易懂结果](D:/projects/phenotype-network-v0/outputs/cardio_cell_identity/cell_identity_20261103_v1/summary_easy_zh.md) · [完整报告与性能表](D:/projects/phenotype-network-v0/outputs/cardio_cell_identity/cell_identity_20261103_v1/report_zh.md) · [完整方案](D:/projects/phenotype-network-v0/docs/cardio_cell_identity_plan_20261103.md)

读取官方带名称计数，从真实CBC核对目标、guide和lane；去掉目标自身表达贡献，使用同lane显式对照；完成响应复现和固定目标留出模型比较。严格20细胞/lane门槛无可用目标，采用事先明确的5细胞/lane探索分支，质量限制见报告。默认算法保留。

全项目pytest：1119项通过。

运行`.venv/python.exe scripts/run_cardio_cell_identity_release.py`；完成封存后仅只读核验，显式核验加`--stage verify`。

[科学摘要](D:/projects/phenotype-network-v0/outputs/cardio_cell_identity/cell_identity_20261103_v1/scientific_audit.json) · [响应审计](D:/projects/phenotype-network-v0/outputs/cardio_cell_identity/cell_identity_20261103_v1/named_response_audit.json) · [私有入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)

上一轮表型针对性及单表型幅度问题仍未解决；没有临床精度、因果或IVUS验证结论。
