# 遗传证据软接入对照入口

版本：`soft_evidence_20261114_v1`。执行[固定协议](docs/cardio_soft_evidence_protocol_20261114.md)的四组比较：原C0、旧直接加边C0、同63基因遗传单通道、有预算软输入C0。

## 查看结果

- [中文结果与完整条件比较](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/report_zh.md)
- [全部功能指标](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/functional_metrics.csv)
- [逐基因排名与分数变化](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/functional_gene_changes.csv)
- [描述性配对差值区间](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/functional_paired_differences.csv)
- [科学结果摘要](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/scientific_summary.json)

软输入保留原图及每步HPO边界，遗传置信度进入独立有界输入项。预算依据原对应HPO的第一步基因输入固定，不用功能命中调参；缺少PPI或通路的节点保留缺网络支持状态。修正数值放大与改善功能排序分别验收。

本轮仅执行证据接入修正和固定比较。新共定位、模块针对性/稳定性重验及新独立来源未在本轮执行，结果不会自动改变原默认。

## 运行与迁移

```powershell
.\.venv\python.exe scripts/run_cardio_soft_evidence.py
.\.venv\python.exe scripts/run_cardio_soft_evidence.py --stage verify
```

服务器使用已配置依赖的Python3.11执行相同脚本。数据路径均相对仓库，配置为`configs/cardio_soft_evidence.json`，无需新增依赖或GPU。迁移须包含[完成清单](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/completion_manifest.json)中登记的父版本输入、代码和输出。

完成后的相同命令只读核验；新参数实验应使用新run_id和输出目录。[全项目测试回执](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/pytest_receipt.json)和[完整测试日志](outputs/cardio_soft_evidence/soft_evidence_20261114_v1/pytest_full.log)随结果封存。
