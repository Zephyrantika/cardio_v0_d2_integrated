# 公开实验结果快照

这些文件是本地封存实验的只读副本，便于在GitHub直接核对数字，不替代完整数据备份。
生成入口：`python scripts/prepare_github_delivery.py`。
文件来源、字节数与SHA256见[`snapshot_manifest.json`](snapshot_manifest.json)。

- [本科生完整复现：最终结论](../cardio_undergraduate_full_reproduction_results_20261128.md)
- [完整复现汇总CSV](outputs/cardio_undergraduate_reproduction/author_full_20261128_v1/summary.csv)
- [完整复现逐折CSV](outputs/cardio_undergraduate_reproduction/author_full_20261128_v1/per_fold.csv)
- [独立核验及完整模块对照](outputs/cardio_undergraduate_reproduction/author_full_20261128_v1_acceptance/independent_results_verification.json)
- [上轮本地固定参数接入结论](../cardio_undergraduate_integration_results_20261128.md)

`outputs/`镜像子树包含历史实验轻量报告与汇总；`data/processed/`镜像子树保存最新模块实验的
逐病Parquet评价与审计。完整原始数据、图、排序矩阵、扰动过程和环境仍在Git之外。
克隆后的运行与数据恢复见[交付说明](../github_delivery.md)。
