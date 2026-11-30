# 异质图优化与机制检查入口

方案：`docs/cardio_typed_graph_protocol_20261119.md`；配置：`configs/cardio_typed_graph.json`。

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_typed_graph.py
.\.venv\python.exe -X utf8 scripts/run_cardio_typed_graph.py --stage verify
```

流程：freeze → prepare → calibrate → predict → nulls → stability → explain → evaluate → test → report → seal。
支持单阶段停止、哈希核验后恢复；封存后只读。服务器使用Python3.11及项目已有CPU依赖；
复制清单中的相对路径文件，重建环境，不复制Windows虚拟环境。

结果：`outputs/cardio_typed_graph/typed_graph_20261119_v1/report_zh.md`。
图矩阵、源审计、全基因分数、随机对照、模块和路径位于对应`data/processed/cardio_typed_graph/`。
`completion_manifest.json`登记全部输入/输出哈希。默认C0与历史结果不覆盖。

这是按draft主线组织的构图和机制算法实验；不是完整临床系统验收。
图方向是计算信息流，投影关联不冒充直接实验，稀疏成模不自动证明生物机制。
