# 三条网络方法路线入口

方案：[冻结协议](docs/cardio_network_methods_protocol_20261118.md)。
配置：`configs/cardio_network_methods_v3.json`，三条路线独立，不覆盖默认图、原始数据或历史实验。

```powershell
.\.venv\python.exe -X utf8 scripts/run_cardio_network_methods.py
.\.venv\python.exe -X utf8 scripts/run_cardio_network_methods.py --stage verify
```

运行顺序：freeze → prepare → predict → modules → evaluate → test → report → seal。
单阶段参数可中断恢复；已封存运行只做只读核验。所有路径相对仓库，支持迁移服务器、CPU运行。
依赖为已有 Python 3.11 / SciPy / NumPy / pandas / PyArrow / igraph / leidenalg，无新增GPU或模型依赖。

结果：`outputs/cardio_network_methods/network_methods_20261118_v3/report_zh.md`。
完整预测、审计、源支持、模块及评估 Parquet：配置 processed 目录。
`completion_manifest.json` 记录全部输入/输出哈希；迁移时包含它列出的文件。

NE 是原支持上的谱近似；GeneMANIA 是不使用确认阴性的正对/拓扑参照适配；PCSF为独立MILP求解。
不得将它们分别称为官方完整算法复现。PCSF基础与扰动状态/gap见 `pcsf_solver.csv`。
现有功能筛选均已暴露，不能将结果当新独立验证；模块噪声试验不能替代完整机制稳定性验证。
