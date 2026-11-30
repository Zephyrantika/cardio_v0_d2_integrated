# 当前项目入口：第二轮公开验证完成

项目：D:/projects/phenotype-network-v0；运行：holdout_round2_20261027_v1。

- 完整结果：docs/cardio_holdout_round2_results.md
- 执行契约与后续路线：docs/cardio_holdout_round2_execution.md
- 私有接入：docs/cardio_cohort_gateway.md
- 封存：outputs/cardio_holdout_round2/holdout_round2_20261027_v1/completion_manifest.json
- 公开增量：outputs/cardio_holdout_round2/holdout_round2_20261027_v1.zip（依赖现有项目与上轮输入）

总入口：`.venv/python.exe scripts/run_cardio_holdout_round2.py`；完成后只读验证。
独立复核：`.venv/python.exe scripts/verify_cardio_holdout_round2.py --read-only`。

本轮补齐两项完整功能研究，测试单个旧实验训练的L2融合；54项新增检验校正后无显著结果，保留默认算法。无临床数据，不宣称患者精度提升。后续先处理来源集中与端点一致性；详细任务与结束条件见执行契约。无需普通阶段逐次确认；未配置后台定时运行。
