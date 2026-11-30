# 心血管项目：模块组合原型入口

本轮编号：`modular_pilot_20261031_v1`。完成状态以本轮`completion_manifest.json`与只读核验结果为准。

项目位置：`D:/projects/phenotype-network-v0`。

## 直接看结果

- [容易理解的结果说明](outputs/cardio_modular/modular_pilot_20261031_v1/先看这个_结果说明.md)
- [中文完整结果](outputs/cardio_modular/modular_pilot_20261031_v1/report_zh.md)
- [跨队列调控活动结果](outputs/cardio_modular/modular_pilot_20261031_v1/activity_report_zh.md)
- [实际组件状态和概况](outputs/cardio_modular/modular_pilot_20261031_v1/summary.json)
- [预先固定的比较方案](outputs/cardio_modular/modular_pilot_20261031_v1/protocol.json)
- [完整性能表](data/processed/cardio_modular/modular_pilot_20261031_v1/evaluation/overall_metrics.parquet)
- [相同特征换预测器、相同预测器换特征的差值](data/processed/cardio_modular/modular_pilot_20261031_v1/evaluation/matched_component_differences.parquet)

## 六个模块

| 模块 | 当前实现 | 本轮做的工作 |
| --- | --- | --- |
| 数据和表型 | 公共/私有数据入口、HPO三分支 | 纳入CVD Atlas研究目录，重新处理PESA完整原始计数 |
| 候选与遗传证据 | HiPhive、PoPS，L2G辅助证据 | 复用已有已审计结果，连接到固定机制模块 |
| 表达状态 | ULM + CollecTRI/PROGENy | 引入作者调控网络、通路模型和刺激示例，计算实际活动特征 |
| 表型约束和模块 | harmonic clamp + weighted Leiden | 复用固定模块与结构/扰动检验，不把结局标签灌入图中 |
| 节点和解释 | 节点贡献、实际图路径 | 用统一基因编号连接到新证据表 |
| 预测评价 | 正则化线性模型、固定树模型、TabPFN-v2 | 在同一391人、相同5折上比较，分清表示和预测器各自的作用 |

BulkFormer源码和官方资源清单已保存；因Google Drive下载连接失败，完整权重与词表未取得，尚未生成其特征或性能。未用随机权重替代。DOMINO保留为下一阶段候选，本轮未运行。

TabPFN实际使用公开可取得的官方v2权重，在本地执行。完整调控活动有786个含年龄、性别的特征，超过v2支持的500个特征上限，该组合单独登记为不支持；其他特征组合正常比较。不能把v2结果称为3.5或当前最优模型结果。

## 数据现在如何连起来

同一个队列内：`受试者 → 样本 → 表达 → 调控活动/固定模块 → 对应样本的结局评价`。

不同来源之间：`HPO → NCBI基因 → 模块成员 → 调控靶基因/遗传证据/实际解释路径`。

连接表实际保存在本轮`data/processed/.../integration/`目录。患者编号只在原队列内有效，不会把PESA、MESA、NHANES、组织队列当成同一批患者。

PESA、MESA、组织数据保留各自的组织背景和终点。CVD Atlas的652行是研究目录；CollecTRI是调控网络；PROGENy是通路权重；TabPFN权重是预测模型；这些资源不共同构成一个临床患者总表。

## 运行

```powershell
Set-Location D:/projects/phenotype-network-v0
$env:PATH = 'D:/projects/phenotype-network-v0/.venv/Library/bin;D:/projects/phenotype-network-v0/.venv/Scripts;D:/projects/phenotype-network-v0/.venv;' + $env:PATH
& .venv/python.exe -X utf8 scripts/run_cardio_modular_pilot.py
```

未封存时按阶段推进；已封存时只读核对输入和产物哈希。外部模型依赖在`.external_envs/cardio_modular`，主环境继续可运行。私人数据继续使用[原有网关](docs/cardio_cohort_gateway.md)，本轮没有上传患者样本到API。

## 结果可以说明什么

主指标是四类斑块负担的平均召回率，反映本次分类任务的能力。它不能替代机制模块的外部支持，更不能称为临床疗效、IVUS精度或因果发现准确率。

draft仍要求持续表型约束、模块形成与稳定性、关键节点和解释路径。本轮把外部成熟组件连接进可运行流程；是否需要更换科学默认算法，要依据新比较和新的独立研究证据决定。全部队列已被查看，本轮均属于开发分析。
