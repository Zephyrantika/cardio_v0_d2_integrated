# 心血管表型与模块共同求解版本交付说明

## 本轮解决什么

以研究说明中的“表型持续参与网络计算，形成机制模块、识别关键节点并追溯证据”为主线。
HiPhive继续承担已有疾病知识辅助检索；新主模型不依赖HiPhive、GPU或临床标签。

完整方案见 [CARDIO_NEXT_VERSION_PLAN.md](CARDIO_NEXT_VERSION_PLAN.md)。原稀疏模型和图总变差扩展分别登记，均保留真实结果。

## 系统流程及算法对照

1. 接收HPO、权重及来源，审计重复、层级冗余和未知标识；保留将来同人临床数据接口。
2. 在现有异质图上每轮固定观测HPO，以稀疏优化和分子边总变差共同计算节点状态。
3. 从共同求解的状态及对偶变量读取5–150基因平台，保留所有不合格分量。
4. 每查询199个匹配背景、20次边扰动及20次网络子采样；表型与结构两道门槛分开验收。
5. 提供固定步数的计算轨迹、删点贡献和真实知识边路径；冻结候选后复核功能筛选及队列关联。
6. 全量测试、哈希封存、异目录核验及服务器交接。

| 方法 | 用途 |
|---|---|
| C0 持续约束扩散＋Leiden | 本轮直接基线；与最早V0疾病级RWR评价任务不同 |
| J1 稀疏共同求解 | 保留稀疏化产生大连通块的对照结果 |
| J0 去稀疏 | 检查数值上能否复现原扩散 |
| J2 去通路 | 检查关系层作用 |
| N0 中性HPO | 表型背景对照，不是健康患者 |
| J3 稀疏＋图总变差 | 本轮新的传播与模块共同求解模型 |

本轮不是新增疾病级MRR基准。功能AP、Top-k和首命中排名不能与早期451疾病的MRR直接作改善百分比。

## 如何查看结果

- [最终完整报告](outputs/cardio_joint/joint_fused_20261114_v1/report_zh.md)：所有输入、对照方法、功能绝对指标和表型p/q值。
- `data/processed/cardio_joint/joint_fused_20261114_v1/module_registry.parquet`：候选、结构稳定、表型门槛与双门槛状态。
- 同目录的 `functional_paired_differences.parquet`、`cohort_associations.parquet`：配对AP差异区间、队列效应和样本数。
- `node_contributions.parquet`、`explanation_paths.parquet`：删点贡献与真实图路径。
- `joint_dependency_fused.parquet`、`joint_vs_additive_fused.parquet`：固定共同尺度的表型依赖及非线性诊断。
- `component_audit.parquet`、`functional_audit.parquet`、`validation_role_ledger.parquet`：排除与证据角色记录。
- `outputs/cardio_joint/joint_fused_20261114_v1/completion_manifest.json`：最终完成状态和产物SHA256；没有此文件就不是完整验收。

非线性响应不等于生物协同；数值迭代不等于生物时间，删点不等于敲除，知识路径不证明因果。
既有公开功能与队列材料已被开发过程读取，本轮新增独立验证0、临床验证0。

## 一次运行与核验

从仓库目录执行，Python3.11：

```powershell
.venv/python.exe scripts/run_cardio_joint_release.py
.venv/python.exe scripts/run_cardio_joint_release.py --verify
.venv/python.exe scripts/run_cardio_joint_release.py --verify --package
```

首命令自动完成登记阶段，已有回执则接续，已有封存则只读核验。核验同时检查原稀疏对照和最终模型。
原始读出入口保留；完整入口使用经过小型测试与四组真实输入逐项精确比较的数组读出，目标函数、求解器和容差不变。

## 服务器部署

交接包为 `dist/cardio_joint_server_bundle_20261114.zip`，包括代码、小型测试夹具、实际读取的图/功能/队列输入、两轮产物及逐文件SHA256。
不包含本机虚拟环境或完整数据库下载镜像。本轮未使用私有患者数据。

Linux服务器解压后，在包的根目录执行：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements/cardio_joint_cpu_20261114.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python scripts/run_cardio_joint_release.py --verify
.venv/bin/python -m pytest -q
```

这些是服务器端使用说明，本轮未替用户运行安装命令。依赖文件记录本机实际CPU包版本；操作系统变化后先核验再另开实验。
原始数据只读。不得修改封存配置/来源/代码后复用同一个run_id；新研究须复制登记配置、更换输出目录并登记种子和协议。

## AI协作注意事项

先读AGENTS.md、本轮总方案、此说明和真实报告。不要从历史接续文档重新启动旧实验。
不得按已暴露功能命中调整阈值或重命名“独立验证”；不得把软件通过、数值收敛、模块稳定与生物有效混为一谈。
研究优先级由实际双门槛和功能/队列证据决定，默认算法不会自动升级。
患者数据将来仍按 `docs/cardio_cohort_gateway.md` 核对脱敏同人键、单位、时间、患者/中心隔离；没有IVUS时不报告IVUS预测。
