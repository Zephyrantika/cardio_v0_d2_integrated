# 心血管项目：性状遗传证据与斑块细胞对照

2026-11-02；状态：本轮有限公开数据比较已完成并封存。

[易懂版](D:/projects/phenotype-network-v0/outputs/cardio_trait_cells/trait_cells_20261102_v1/summary_easy_zh.md) · [完整对照与限制](D:/projects/phenotype-network-v0/outputs/cardio_trait_cells/trait_cells_20261102_v1/report_zh.md)

新增公开斑块图谱、官方scDRS实际运行、A/B/C三组网络、99次随机对照、50次/组稳定性、当前查询HiPhive、节点/路径及同实测总体功能评估。原势能复算最大误差0；稳定候选18个；同时通过新基因证据随机对照4个。

上述通过条目去重后只有2个基因集合，全部由嗅觉受体组成。同位点/家族影响尚未排除，不能作为免疫代谢机制发现。

对原方案的12项AP差值中，0项描述区间高于0。完整方向、幅度及全部负结果见报告。没有自动替换默认算法；不代表患者准确率或已验证致病机制。

完整测试1099项通过。

在项目目录运行`.venv/python.exe scripts/run_cardio_trait_cells_release.py`可续跑；完成后同命令仅核验封存。`--stage verify`显式只读核验。

[固定方案](D:/projects/phenotype-network-v0/docs/cardio_trait_cells_plan_20261102.md) · [私有接入](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)
