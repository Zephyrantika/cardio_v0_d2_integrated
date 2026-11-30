# 表型与模块共同求解版本运行及交接

## 运行

使用Python3.11与仓库已有CPU依赖，不需要GPU、下载模型或安装新包。

最终完整入口包含原稀疏对照和图总变差共同求解扩展：

```powershell
.venv/python.exe scripts/run_cardio_joint_fused_cycle.py
.venv/python.exe scripts/run_cardio_joint_fused_cycle.py --stage verify
```

合并后的完整方案为仓库根目录 `CARDIO_NEXT_VERSION_PLAN.md`，原登记方案为
`cardio_joint_mechanism_plan_20261114.md` 与 `cardio_joint_fused_extension_20261114.md`。最终结果目录为
`outputs/cardio_joint/joint_fused_20261114_v1/`，J3为图总变差共同求解模型。
随机对照及稳定性使用4个独立CPU进程；每进程限制1个数值线程，配置可按服务器资源调整后另开运行。
下面命令可单独复核保留的原稀疏对照周期：

```powershell
.venv/python.exe scripts/run_cardio_joint_cycle.py
.venv/python.exe scripts/run_cardio_joint_cycle.py --stage verify
```

同一命令完成所有预设阶段；中断后读取阶段回执续跑，封存后只核验。
单独执行到某阶段可使用 `--stage candidates`；这不是成功验收整个周期。
源代码、配置或登记输入发生变化必须另开run_id/目录，不覆盖已封存产物。

## 服务器迁移

迁移仓库代码及配置指向的七种稀疏关系矩阵、节点表、HPO边表、匹配池、功能表和队列表。
`scientific_protocol.json`及`evaluation_protocol.json`列出本轮实际文件与SHA256；路径相对仓库。
Linux上用服务器的Python3.11执行 `python scripts/run_cardio_joint_cycle.py --root /srv/phenotype-network-v0`。
首次新运行按服务器环境记录版本；迁移已完成运行可直接核验，不会因Windows绝对路径而失败。
旧版配置内无关HiPhive JAR路径不被新传播模型读取。官方HiPhive属于可选知识组件，未嵌入新优化模型。

## 数据与结果

- 处理数据：`data/processed/cardio_joint/joint_mechanism_20261114_v1/`。
- 报告、测试、协议及封存：`outputs/cardio_joint/joint_mechanism_20261114_v1/`。
- 主模型：J1；原方法：C0；J0去稀疏、J2去通路、N0中性背景。
- 表型针对性、结构稳定、功能支持和临床验证分别报告，不能互相替代。
- 稀疏模型为0的基因仍留在完整排序和实测评价背景，0不是确认阴性。
- 生物来源、细胞环境和终点不能跨研究偷换；既有公开结果不能改称盲测。

## 将来接入患者数据

继续使用 `docs/cardio_cohort_gateway.md` 的同人键、单位、时间和结局隔离要求。
本轮核心接口 `phenotype_boundary(records, nodes, ontology)` 接收：

```json
[
  {"hpo_id":"HP:0003141","weight":0.7,"source":"laboratory_reference_v1",
   "subject_id":"deidentified_001","value":4.2,"unit":"mmol/L",
   "reference_low":0.0,"reference_high":3.4,"measured_at":"2026-11-01T08:00:00+08:00"},
  {"hpo_id":"HP:0011227","weight":0.3,"source":"verified_phenotype_mapping_v1"}
]
```

数值仅为格式示例，不是医学阈值或推荐校准。调用者须提供经审定的化验到表型/权重映射；
本接口保留原记录并审计重复、祖先冗余和未知HPO，不自行训练临床校准，不把CRP等同hs-CRP。
患者结局不得放入records或训练图；按患者、中心和时间划分。没有IVUS不能报告IVUS预测。

## 独立验证登记

`validate_evidence_roles`明确检查来源是否用于建图、校准或选择，是否已暴露、终点是否匹配、
实测背景是否完整及来源是否隔离。不合格输入记录拒绝原因。
`validation_role_ledger.parquet`是证据角色台账，不是新增临床验证证明。

## AI协作注意

先读AGENTS.md、当前方案及实际报告；不要把软件测试通过当成生物学结果。
不要为得到阳性结果修改已登记的阈值、匹配池和显著性门槛。新增算法需另立对照运行。
保留所有大小不合格连通分量和缺失证据；不得只展示支持结论的候选。
