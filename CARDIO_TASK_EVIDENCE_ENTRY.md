# LDL摄取任务证据与传播诊断

方案：`docs/cardio_task_evidence_protocol_20261118.md`。

执行：`python scripts/run_cardio_task_evidence.py`。

只读核验：`python scripts/run_cardio_task_evidence.py --stage verify`。

结果：`outputs/cardio_task_evidence/task_evidence_20261118_v1/report_zh.md`。

四组比较保持图和参数一致，只分别改变任务边界与是否迭代传播；不是增加独立实验或替换默认系统。无患者数据、无GPU依赖。封存后同入口只核验，迁移时保留清单内相对路径。
