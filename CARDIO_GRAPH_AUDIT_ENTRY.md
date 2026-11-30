# 异质图权重、证据缺口与传播失位诊断

方案：`docs/cardio_graph_audit_protocol_20261118.md`。

执行：`python scripts/run_cardio_graph_audit.py`。

完成后重复调用或`--stage verify`只读核验。

结果：`outputs/cardio_graph_audit/graph_audit_20261118_v1/report_zh.md`。

本轮解释最初建图及现行C0实际权重，并用固定关系屏蔽检查干扰候选。屏蔽后的次随机算子仅作诊断，未替换默认系统。相对路径封存、CPU执行、不安装或下载，可迁移到Python3.11服务器。
