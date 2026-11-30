# 肝细胞RNA深度偏差复核完成

2026-11-06

[通俗说明](D:/projects/phenotype-network-v0/outputs/cardio_hepg2_depth_audit/hepg2_depth_audit_20261106_v1/read_first_zh.md) · [实际结果及比较表](D:/projects/phenotype-network-v0/outputs/cardio_hepg2_depth_audit/hepg2_depth_audit_20261106_v1/report_zh.md)

同批匹配细胞数与UMI、199轮技术空对照、跨批次计数比及奇偶/去单细胞批次敏感性已经完成。保留141条原候选及原表型门槛；技术探索不替代独立生物学验证。

重跑`.venv/python.exe -X utf8 scripts/run_cardio_hepg2_depth_audit.py --verify-only`可只读核验。
