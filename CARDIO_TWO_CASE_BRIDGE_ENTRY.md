# 双案例证据链对照（2026-11-14）

本轮沿用上次表达程序复核提出的下一步，只读连接两个**不同候选**的冻结证据：

- [完整报告](outputs/cardio_two_case_bridge/two_case_bridge_20261114_v1/report_zh.md)
- [程序逐项表](data/processed/cardio_two_case_bridge/two_case_bridge_20261114_v1/program_rows.parquet)
- [摄取逐条件表](data/processed/cardio_two_case_bridge/two_case_bridge_20261114_v1/uptake_rows.parquet)
- [分环节表](data/processed/cardio_two_case_bridge/two_case_bridge_20261114_v1/case_steps.parquet)

DHCR24 是肝细胞直接敲除后完整表达程序的流程实例；HMGCR 是匹配脂质遗传信号及摄取的校准实例。两者均未通过原表型/选择门槛；跨研究/细胞背景不能拼成一条完整机制。独立验证和完整机制新增均为 0；排名、图、模块和旧结果不动。

```powershell
.\.venv\python.exe -X utf8 -B scripts/run_cardio_two_case_bridge.py --verify
.\.venv\python.exe -X utf8 -B -m pytest -q
```

脚本只读核对三个父级封存清单中的输入哈希，复算 3 张 Parquet、汇总和报告，拒绝覆盖同名运行。服务器复制 `configs/cardio_two_case_bridge.json`、脚本及其列出的相对路径输入与父级清单，使用 Python 3.11，并运行 `python scripts/run_cardio_two_case_bridge.py --data-root /srv/phenotype-network-v0 --verify`。历史父级清单内虽含 Windows 绝对路径，本轮仅按仓库相对路径和 SHA256 匹配，不依赖原始盘符。

下一项有价值的输入是同一目标、同一细胞背景/条件的直接干预表达和对应功能终点，并以未暴露研究验证。已有数据未提供这样的闭环；不能因此调高模型权重或宣称患者级效果。
