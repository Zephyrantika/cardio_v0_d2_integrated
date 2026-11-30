# 数据与异质图证据通道实验

方案：`docs/cardio_network_evidence_plan_20261117.md`。

```powershell
python scripts/run_cardio_network_evidence.py
python scripts/run_cardio_network_evidence.py --stage verify
```

原C0、非转移实验高置信PPI、仅补新中置信实验边三组，其他图关系/算法/候选/表型输入均固定。只读本地STRING背景资源；BioGRID等external-only资源不入图；功能标签不参与选边、权重和候选。

结果在`outputs/cardio_network_evidence/network_evidence_20261117_v1/`，处理表与图分别在同名`data/processed/cardio_network_evidence/`及`data/graphs/cardio_network_evidence/`目录。先看report_zh.md、graph_summary.csv、functional_metrics.csv、positive_gene_diagnosis.csv和decision.json。

三种完整/共同评价总体分别报告，Goedeke降低13和Emmer任一方向9分开比较。阈值固定，不因效果差搜索新值；没有通过门槛保留原默认。新图模块尚未重验稳定性或表型特异性；全部终点已暴露，不是新盲测。

CPU/Python3.11，无下载或安装。服务器迁移复制completion_manifest.json登记的全部输入/输出、代码及依赖；从任意工作目录调用脚本。封存后命令只读核验。
