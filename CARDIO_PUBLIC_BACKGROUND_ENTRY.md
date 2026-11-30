# 心血管项目：公开数据方案执行结果

2026-11-01。状态：S0–S5已完成并封存。仅使用公开数据。

[易懂版](D:/projects/phenotype-network-v0/outputs/cardio_public_background/public_background_20261101_v1/summary_easy_zh.md) · [完整报告及算法比较](D:/projects/phenotype-network-v0/outputs/cardio_public_background/public_background_20261101_v1/report_zh.md)

本轮完成背景校正对照、50次/画像/方法稳定性重复、来源与输入检查、节点路径和公开复核。8项画像×方法对照均未通过表型检验，同时满足计算验收的模块0个。没有证据支持替换默认算法。

新增GSE180082的80人hg38全血表达，公开年龄缺失，仅性别调整补充；GSE180081的hg38表达未取得，两中心复核未完成。分类模型本轮未重新训练。

运行`.venv/python.exe scripts/run_cardio_public_background_release.py`可续跑；封存后只读核验。

[原方案](D:/projects/phenotype-network-v0/docs/cardio_draft_execution_plan_20261101.md) · [私有入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)
