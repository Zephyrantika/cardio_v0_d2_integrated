# 心血管项目：当前接续入口

2026-11-14 [旧核心＋新输入解释验收整合版完成](CARDIO_INTEGRATED_ENTRY.md)：[方案](docs/cardio_integrated_plan_20261114.md)、[绝对结果与验收](docs/cardio_integrated_acceptance_20261114.md)、[使用与服务器迁移](CARDIO_INTEGRATED_GUIDE.md)。默认C0四情景分数、轨迹、模块精确复现，8组功能指标精确复现；C0结构稳定17、可选反馈18，双门槛均0。1253项测试通过。执行 `python scripts/run_cardio_integrated.py`，封存后只读核验；自己输入表型使用 `scripts/query_cardio_integrated.py`。

2026-11-14 [表型与模块共同求解新版已完成](CARDIO_JOINT_FUSED_ENTRY.md)：[完整总方案](CARDIO_NEXT_VERSION_PLAN.md)、[最终验收与绝对结果](docs/cardio_joint_acceptance_20261114.md)、[交接与迁移](CARDIO_JOINT_DELIVERY.md)。原稀疏对照及TV扩展均完成并封存，1237项测试通过。J3共139候选，结构稳定0、双门槛0，原方法结构稳定17、双门槛0；不替换默认算法。统一入口为 `python scripts/run_cardio_joint_release.py`，已完成后只读核验。

以下为历史完成记录；本轮状态优先读取上方入口。

2026-11-14 [双案例分段证据链完成](CARDIO_TWO_CASE_BRIDGE_ENTRY.md)：DHCR24直接敲除表达与HMGCR遗传/摄取分开核对，所有未检出与未测条件保留；新增独立验证0、完整机制0。旧算法及冻结产物保持原样。

2026-11-10 [表达程序特异性复核完成](D:/projects/phenotype-network-v0/CARDIO_PROGRAM_SPECIFICITY_ENTRY.md)：14目标126组合完成随机基因集及全组合技术参考；旧11组合最终1组合满足全部探索规则。独立验证和完整机制新增0。

2026-11-06 [肝细胞RNA深度偏差复核完成](D:/projects/phenotype-network-v0/CARDIO_HEPG2_DEPTH_AUDIT_ENTRY.md)：14目标126组合完成同批细胞/UMI匹配、技术空对照和计数比比较；实际HMGCR/TARS2结果见报告，独立验证和完整机制新增0。

2026-11-06 [肝细胞真实RNA跟进完成](D:/projects/phenotype-network-v0/CARDIO_HEPG2_FOLLOWUP_ENTRY.md)：官方原文件覆盖14个旧候选，已提取真实RNA计数和同批对照；HMGCR/TARS2分性状复核。目标细胞稀疏，严格验证与完整机制均新增0。

2026-11-06 [完整扰动表达补充完成](D:/projects/phenotype-network-v0/CARDIO_TRANSCRIPTOME_ENTRY.md)：新增DHCR24 HepG2完整表达芯片及固定程序响应；15样本、18,288基因。重点四候选仍缺完整直接干预矩阵，完整机制新增0。

2026-11-06 [肝细胞公开证据补充完成](D:/projects/phenotype-network-v0/CARDIO_HEPATIC_GAPFILL_ENTRY.md)：3篇原文、25条含对照的功能事实，PLTP/LIPG/SORT1/PSRC1四个候选获得部分支持；141条卡保留，完整机制仍0。

2026-11-06 [证据链首轮完成](D:/projects/phenotype-network-v0/CARDIO_BRIDGE_CYCLE_ENTRY.md)：肝RNA覆盖正式核验、LDLR校准和完整实测背景算法比较；GSE210681应解释为TeloHAEC内皮细胞，最新勘误和实际结果见本条。

2026-11-06 [LDL功能终点一致性复核完成](D:/projects/phenotype-network-v0/CARDIO_ENDPOINT_CONCORDANCE_ENTRY.md)：5研究13条件重提取和141候选完整衔接；HMGCR同终点支持的实际范围及缺口见最新报告。

2026-11-05 [表型到基因连接的来源与遗传复核完成](D:/projects/phenotype-network-v0/CARDIO_CONNECTION_AUDIT_ENTRY.md)：实际删除路径边及疾病来源，按性状衔接公开L2G与内部功能证据，141候选完整落表；最新解释优先阅读本条。

2026-11-05 [候选筛选偏差的最终复核完成](D:/projects/phenotype-network-v0/CARDIO_CANDIDATE_SELECTION_REVIEW_ENTRY.md)：固定基因比较138/141通过，考虑先筛选的保守复核及两重点候选的最终状态见报告；逐疾病来源和单一来源依赖已落表。应优先阅读本条。

2026-11-05 [候选针对性与功能证据筛选已完成](D:/projects/phenotype-network-v0/CARDIO_CANDIDATE_SPECIFICITY_ENTRY.md)：796次匹配HPO比较、全部实测候选统一校正、去重复功能事实、重点路径来源已落表；详见本轮实际结果，原模块门槛和临床边界保持。

2026-11-04 [本轮最终通俗结论与两个候选路径](D:/projects/phenotype-network-v0/CARDIO_AUTHOR_REVIEW_ENTRY.md)：原论文复现0.969、奇偶批次0.044；HMGCR/TARS2共两个候选组合、四条算法版本模块记录；真实路径已补齐，完整机制仍0。

2026-11-04 [原论文方法复核与候选功能证据已完成](D:/projects/phenotype-network-v0/CARDIO_AUTHOR_FUNCTIONAL_EVIDENCE_ENTRY.md)：真实MAST、阳性/空对照、内部重复性、99模块的实测及拆分支持完整落表并双封存；默认保持。

2026-11-03 [原论文60程序与MAST复核完成](D:/projects/phenotype-network-v0/CARDIO_AUTHOR_REPRODUCTION_ENTRY.md)：有名计数重投影、真实MAST批次调整、阳性/空比较与lane复现、候选模块功能连接已落表；默认保持。

2026-11-03 [真实细胞身份与同环境扰动周期已完成](D:/projects/phenotype-network-v0/CARDIO_CELL_IDENTITY_ENTRY.md)：官方完整计数、真实CBC核对、同lane对照、去自身表达、响应复现及固定目标留出比较已落表，严格质量门槛不足单列；默认保持。

2026-11-02 [完整程序与公开扰动周期已完成](D:/projects/phenotype-network-v0/CARDIO_FULL_PROGRAM_ENTRY.md)：覆盖修复、同域功能比较、1592次HPO选择对照、稳定性、2113目标Ridge留出测试及全项目测试均已完成；不升级默认算法。

2026-11-02 [细胞程序与数据来源修复已完成](D:/projects/phenotype-network-v0/CARDIO_REPAIR_PROGRAM_ENTRY.md)：cNMF、位点来源补齐、199次匹配HPO、稳定性、实际家族删除、功能/队列比较已落表。没有整体收益，保留原默认算法。

2026-11-02 [性状遗传与斑块细胞A/B/C比较已完成](D:/projects/phenotype-network-v0/CARDIO_TRAIT_CELLS_ENTRY.md)：官方scDRS、当前查询HiPhive、随机对照、稳定性及功能比较均已落表并封存；实际收益和限制见新入口。科学默认值未自动替换。

2026-11-01 [公开数据方案已执行完成](D:/projects/phenotype-network-v0/CARDIO_PUBLIC_BACKGROUND_ENTRY.md)：背景校正未确立优势，联合计算验收0个；新增80人公开全血表达及固定模块复核，年龄缺失限制已记录。原算法保留，完整S0–S5结果、测试和封存见新入口。下方“方案待执行”为历史记录。

2026-11-01 [仅用公开数据的draft执行方案](D:/projects/phenotype-network-v0/CARDIO_DRAFT_PLAN_ENTRY.md)已整理，状态为待执行：优先比较原筛选与匹配表型背景校正，按机制主线完成稳定性、节点/路径和公开外部复核；不等待私有数据，不预设阳性结果。本条是方案入口，下面的已完成实验状态保持各自记录。

2026-10-31 [focused_improvement_20261031_v1已完成](D:/projects/phenotype-network-v0/CARDIO_FOCUSED_IMPROVEMENT_ENTRY.md)：加权Elastic Net为36.69%（原PCA35.87%），中间档改善但整体优势不确定；表达网络及新增52人公开队列复核已完成。详见完整结果和易懂版。

2026-10-31 [targeted_optimization_20261031_v1定向优化已完成](D:/projects/phenotype-network-v0/CARDIO_TARGETED_OPTIMIZATION_ENTRY.md)：六组预测最好35.87%，无明确提升；最终DOMINO兼容版、负对照与外部复核均已落表。科学默认值保留；详见易懂版和完整报告。

2026-10-31 [BulkFormer下载恢复与新增对照](D:/projects/phenotype-network-v0/CARDIO_BULKFORMER_ENTRY.md)已完成并封存：通过魔戒本地代理下载并校验全部6个官方文件，GPU完成PESA的391人特征提取。新增4组与原14组沿用同一5折划分。新增组合最高四类平均召回率32.59%，原表达PCA+逻辑回归为35.68%；本轮没有证据支持替换现有方案。1068项测试通过，封存后只读核验通过。详见[完整18组比较报告](D:/projects/phenotype-network-v0/outputs/cardio_modular/bulkformer_recovery_20261031_v1/report_zh.md)。这些是开发数据结果，不是独立外部验证。旧模块原型报告保留当时状态。

2026-10-31 新增[模块组合原型](D:/projects/phenotype-network-v0/CARDIO_MODULAR_MODEL_ENTRY.md)：调控活动、固定模块、表达PCA、线性/树模型/TabPFN的实际同折比较。执行结果与完成状态以新入口链接的报告和封存清单为准；原数据整理和算法历史继续保留。

2026-10-31 当前数据工作入口：[公开主队列调整](D:/projects/phenotype-network-v0/CARDIO_MECHANISM_DATA_ENTRY.md)、[数据总入口](D:/projects/phenotype-network-v0/CARDIO_DATA_HUB.md)。
新数据角色为 PESA 机制主研究、MESA 跨队列复核、NHANES 三项化验与结局、GSE43292 同人配对组织支持。
运行 `.venv/python.exe scripts/run_cardio_mechanism_cohorts.py` 可构建、完整测试并封存；已封存后同命令只读核验。
本轮报告与 `outputs/cardio_mechanism_cohorts/mechanism_cohorts_20261031_v1/completion_manifest.json` 决定数据调整的实际完成状态。
下方 `CARDIO_PROJECT_STATE.json` 记录旧算法实验阶段，不能替代本轮数据状态；算法与历史结果继续保留。

截至2026年10月27日，source_repair_cycle_20261027_v1 已完成；新增 public_translation_20261027_v1 完成状态以 CARDIO_PROJECT_STATE.json、封存清单及回执为准。旧 CONTINUE_HERE.md、CARDIO_CONTINUOUS_EXECUTION_PLAN.md 是历史冻结文件，里面“P1尚未执行”的描述不再代表当前状态，保留原字节供历史哈希核验。

## 当前应读取

1. `CARDIO_PROJECT_STATE.json`：实际阶段与科学默认值。
2. `CARDIO_PUBLIC_TRANSLATION_PLAN.md`：本轮完整执行方案。
3. `docs/cardio_public_translation_results.md`：实际效果、限制、draft对应及算法决策。
4. `docs/cardio_cohort_gateway.md`：私有数据输入、单位/时间/患者划分、结局隔离及本地运行命令。

## 一次运行完整周期

```powershell
Set-Location D:/projects/phenotype-network-v0
.venv/python.exe scripts/run_cardio_public_translation.py
```

相同命令在阶段中断后续跑，在完成后只读核验。整个T0–T5按一次授权推进，常规阶段不询问“是否继续”。完成周期不会自行启动后台定时训练。

## 下一轮的触发条件

- 获得新的合格公开功能结果：完整实测总体、同端点、明确来源；另开运行、先冻结再评价。
- 获得脱敏私有数据及实验室可比性依据：本地预检、独立患者/时间/中心契约，再另开临床验证协议。
- 发现具体输入/软件错误：保留原失败证据，在新运行修复和复核。

现在没有证据支持自动替换算法、在现有测试结果上训练小样本模型或声称临床准确率提高。无患者数据不阻止已经完成的公开研究交付；不需要重复向用户索要同一批尚不存在的患者数据。
