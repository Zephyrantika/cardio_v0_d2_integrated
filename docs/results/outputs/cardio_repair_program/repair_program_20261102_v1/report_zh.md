# 心血管项目：细胞程序与遗传来源修复执行报告

2026-11-02；本轮：repair_program_20261102_v1。公开数据有限实验周期。

**结论：数据链已经更完整，官方cNMF已真正学习程序并完成比较，但尚未获得整体功能排序提升，也没有通过表型针对性检验的机制模块。保留原默认算法。**

## 一、完整方案执行到哪里

| 阶段 | 实际执行 | 结果 |
| --- | --- | --- |
| P0 根因定位 | 12组逐基因、社区规模、分子连接审计 | 遗传混边导致高分候选与可用分子图脱节；没有超大社区被过滤 |
| P1 数据主线 | 性状、研究、位点基因证据、程序基因、模块基因、实验基因及用途表 | 通过NCBI Gene ID连接；不同队列不拼患者 |
| P2 遗传来源 | 逐性状API检索、完整分页、来源质量补采、Ensembl映射审计 | LDL/CRP/尿酸均有来源记录；可靠LD/完整后验仍缺 |
| P3 程序学习 | 官方cNMF1.7.0；两类细胞，各K10/20×30次；构建集选K，留出固定投影 | 两类均选K10，共20程序 |
| P4 单组件替代 | 同一原图持续边界传播；M0 Leiden、M1程序PPI连通部分；另列程序均值参照 | 候选已冻结；没有用遗传分数改写HPO边 |
| P5 评价 | 每组199匹配HPO完整选择对照；20边扰动＋20子采样＋10种子；三类家族实际删除；功能与队列复核 | 8个主HPO检验均未通过；整体AP无可靠收益 |
| P6 扰动预测/大模型 | 检查作者全部15张补充表与说明 | 条件不合格，自动跳过；未伪造缺失标签训练 |
| P7 交付 | 当前HiPhive节点卡、真实路径、删点、结果表、回执、全项目测试、封存入口 | 由发布回执记录最终测试与完整性核验 |

[完整固定方案](D:/projects/phenotype-network-v0/docs/cardio_repair_program_cycle_20261102.md)；[科学摘要](D:/projects/phenotype-network-v0/outputs/cardio_repair_program/repair_program_20261102_v1/scientific_audit.json)。

## 二、当前六个模块的实际算法

| 模块 | 采用什么 | 本轮决策 |
| --- | --- | --- |
| 表型入口 | HPO语义与现有连续表型编码；保留真实数值/单位/时间 | 继续；单一表型幅度不能靠归一化传播解释严重度 |
| 已知及遗传候选 | 当前查询HiPhive；PoPS/CAD及性状L2G分来源展示 | HiPhive做表型候选支持；遗传评分不冒充独立验证或因果概率 |
| 细胞背景 | 官方cNMF学习基因共变程序，固定权重投影；原scDRS结果仍保留 | 新增可审计程序参考，不能因名字成熟就称本项目SOTA |
| 机制传播和模块 | clamped diffusion固定表型边界＋原Leiden；新增cNMF程序内真实PPI连通候选 | 默认保持原算法；新组件作为研究对照 |
| 节点解释 | 势能、当前HiPhive、CAD遗传证据分列；真实边路径及删除敏感性 | 输出支持与反证，不作调控/因果结论 |
| 外部复核 | 实测基因AP/Top100/500、固定模块均值、协变量调整关联、配对组织检验 | 都是已经接触的开发数据；无患者准确率或IVUS验证 |

## 三、为什么上一轮候选变得碎片化

| query | arm | retained_genes | no_molecular_edge | undersize_community_genes | oversize_community_genes |
| --- | --- | --- | --- | --- | --- |
| 炎症 | A_original | 275 | 4 | 25 | 0 |
| 炎症 | B_trait | 29 | 101 | 271 | 0 |
| 炎症 | C_trait_cell | 29 | 101 | 271 | 0 |
| 血脂 | A_original | 296 | 0 | 4 | 0 |
| 血脂 | B_trait | 8 | 85 | 292 | 0 |
| 血脂 | C_trait_cell | 8 | 85 | 292 | 0 |
| 血脂＋炎症 | A_original | 268 | 4 | 32 | 0 |
| 血脂＋炎症 | B_trait | 21 | 165 | 279 | 0 |
| 血脂＋炎症 | C_trait_cell | 21 | 165 | 279 | 0 |
| 尿酸 | A_original | 277 | 3 | 23 | 0 |
| 尿酸 | B_trait | 16 | 78 | 284 | 0 |
| 尿酸 | C_trait_cell | 11 | 78 | 289 | 0 |

例如血脂前300基因，原方案296个保留，遗传混边方案只有8个保留，85个在全图中没有任何PPI/通路分子边。不是把模块规模上限调大就能解决。映射和每一条被排除记录保存在root_cause_gene_audit.parquet。上一轮嗅觉受体集合仍不能视为发现；染色体共处不等于独立LD块。

## 四、cNMF究竟有没有学到规律

| 细胞 | 角色 | 细胞数 | 研究数 | 所选K | 程序重建误差 | 固定均值误差 |
| --- | --- | --- | --- | --- | --- | --- |
| macrophage | development | 1739 | 8 | 10 | 0.83003 | 0.89925 |
| macrophage | heldout | 660 | 3 | 10 | 0.99664 | 0.99856 |
| endothelial cell | development | 1281 | 7 | 10 | 0.81086 | 0.90617 |
| endothelial cell | heldout | 270 | 2 | 10 | 0.85773 | 0.9146 |

这里误差为固定HVG标准化表达的平方重建误差/原数据平方和，越小越好。固定均值由构建集得到。构建与留出都使用同一套程序和构建尺度；留出不重新学习基因权重。两个K的选择只依构建集稳定性和重建误差，未按功能命中或队列结果挑选。

结果说明模型学到了一些共同表达变化，内皮留出改善较明显，巨噬细胞留出改善很小。重建好看不等于找疾病基因更准。参考图谱先前已由作者整合，供者标签不保证一一对应不同人，因此不能把本次留出叫全新患者验证。

500次迭代上限出现收敛警告；上限没有按结果调高。程序库、HVG、尺度、全谱、每细胞/供者使用量及库大小/来源依赖均已保存。独立数值核查将比较本地构建集投影与官方最终usage。

20套程序共2000条基因权重、1547个不同基因。M1产生22个不同连通集合，21个在本次图扰动下结构稳定。程序成员是冻结的，因此四个输入下M1成员集合相同，只改变势能和排序；这是细胞背景约束，尚未实现draft更强的“表型改变模块形成”要求。

## 五、性能对比：同一实测总体，全部结果

**下表是AP×100，不是患者准确率；AP衡量实验命中基因排得是否靠前。** 各方法在同一个实测基因总体上比较；未标记疾病基因没有被当成疾病阴性。

| 输入 | 功能实验 | 原图传播基线 | 本轮cNMF程序支持 | 本轮程序均值参照 | 上轮遗传混边 | 上轮检出率加权 |
| --- | --- | --- | --- | --- | --- | --- |
| lipid | LDL_depleted | 0.640% | 0.238% | 0.238% | 0.392% | 0.390% |
| lipid | LDL_rich | 1.338% | 0.381% | 0.382% | 0.693% | 0.686% |
| lipid | neutral_lipid_basal | 0.310% | 0.276% | 0.530% | 0.140% | 0.139% |
| lipid_inflammation | LDL_depleted | 0.504% | 0.238% | 0.238% | 0.379% | 0.377% |
| lipid_inflammation | LDL_rich | 0.987% | 0.382% | 0.383% | 0.597% | 0.593% |
| lipid_inflammation | neutral_lipid_basal | 0.185% | 0.233% | 0.240% | 0.115% | 0.115% |

原图基线是原图传播得到的基因分数，Leiden用于模块提取，不会改变该排序。M1基因分数用冻结程序权重投影原势能；它和“程序约束后的连通模块”是两项输出。均值参照采用相同程序成员、等权投影。

M1在6项总体比较中1项点估计上升、5项下降，0项成对描述区间整体高于0。LDL两种条件的表现下降，所以不能替代原默认排序。

更小的共同程序总体约1,500个实测基因。该总体LDL-rich只有2个命中，基础脂质3个命中，LDL-depleted没有命中。少数程序子集区间为正高度依赖极少命中；不能盖过总体负结果。无命中的两个输入比较明确不可评价，未把AP=0当作有效性能。程序总体与全总体的AP不能直接互比。

| query | assay | domain | AP_difference | difference_ci_low | difference_ci_high | valid_draws |
| --- | --- | --- | --- | --- | --- | --- |
| lipid | neutral_lipid_basal | all_common_measured_genes | -0.00034032 | -0.0045675 | 0.012898 | 500 |
| lipid_inflammation | neutral_lipid_basal | all_common_measured_genes | 0.00048096 | -0.0015322 | 0.0081777 | 500 |
| lipid | neutral_lipid_basal | common_measured_program_supported_genes | 0.010008 | 0.00044708 | 0.071057 | 487 |
| lipid_inflammation | neutral_lipid_basal | common_measured_program_supported_genes | 0.0075961 | 0.00021291 | 0.046715 | 487 |
| lipid | LDL_rich | all_common_measured_genes | -0.0095725 | -0.043856 | -0.0013154 | 500 |
| lipid_inflammation | LDL_rich | all_common_measured_genes | -0.0060527 | -0.029046 | -0.0010762 | 500 |
| lipid | LDL_rich | common_measured_program_supported_genes | -6.5887e-06 | -0.00044662 | 0.00026145 | 432 |
| lipid_inflammation | LDL_rich | common_measured_program_supported_genes | 0.00026785 | 0.00012249 | 0.0007772 | 432 |
| lipid | LDL_depleted | all_common_measured_genes | -0.004022 | -0.027962 | -0.00018023 | 500 |
| lipid_inflammation | LDL_depleted | all_common_measured_genes | -0.0026633 | -0.018962 | -0.00010189 | 500 |
| lipid | LDL_depleted | common_measured_program_supported_genes | 不可评价 | 不可评价 | 不可评价 | 0 |
| lipid_inflammation | LDL_depleted | common_measured_program_supported_genes | 不可评价 | 不可评价 | 不可评价 | 0 |

区间是500次同基因成对重采样；没有验证的位点块，只能作为描述性区间。基因相关、2至3个命中和已暴露终点限制了推断。Top100/500全部命中数与逐基因对齐分数保存在functional_metrics/functional_aligned_scores.parquet。

## 六、结构稳定与表型针对性不是一回事

| query | method | 候选条目 | 结构稳定 | 表型检验通过 | 双重通过 |
| --- | --- | --- | --- | --- | --- |
| inflammation | M0_Leiden | 12 | 3 | 0 | 0 |
| inflammation | M1_program_connected | 22 | 21 | 0 | 0 |
| lipid | M0_Leiden | 11 | 1 | 0 | 0 |
| lipid | M1_program_connected | 22 | 21 | 0 | 0 |
| lipid_inflammation | M0_Leiden | 10 | 2 | 0 | 0 |
| lipid_inflammation | M1_program_connected | 22 | 21 | 0 | 0 |
| urate | M0_Leiden | 17 | 3 | 0 | 0 |
| urate | M1_program_connected | 22 | 21 | 0 | 0 |

| query | method | observed_maximum | p_value | null_draws | matched_pool_role | q_value |
| --- | --- | --- | --- | --- | --- | --- |
| inflammation | M0_Leiden | 0.014835 | 0.485 | 199 | evaluation | 0.71429 |
| inflammation | M1_program_connected | 0.0045685 | 0.135 | 199 | evaluation | 0.71429 |
| lipid | M0_Leiden | 0.018934 | 0.625 | 199 | evaluation | 0.71429 |
| lipid | M1_program_connected | 0.0030866 | 0.36 | 199 | evaluation | 0.71429 |
| lipid_inflammation | M0_Leiden | 0.01529 | 0.395 | 199 | evaluation | 0.71429 |
| lipid_inflammation | M1_program_connected | 0.002564 | 0.22 | 199 | evaluation | 0.71429 |
| urate | M0_Leiden | 0.016964 | 0.8 | 199 | evaluation | 0.8 |
| urate | M1_program_connected | 0.0015493 | 0.54 | 199 | evaluation | 0.71429 |

每个匹配HPO输入都重跑本次M0/M1完整选择，用最大模块统计量控制每次搜索，并对8个主假设做BH。模块级最大统计量p值另按全部候选调整。没有继承旧算法的通过状态。

虽然M1每种输入21/22结构稳定，但没有任何模块同时通过表型和结构门槛。程序固定且连接结构稳定较容易，并不证明与血脂/炎症有特定关系。嗅觉受体、RPL/RPS和MT-三种家族已经实际删除全图相关边并复算；这是敏感性检查，不能冒充合法的位点/家族随机检验。LD资料不足，该随机检验仍不可评价。

## 七、公开队列和扰动给了什么支持

| cohort_id | endpoint_id | analysis_role | 检验数 | BH_q小于005 |
| --- | --- | --- | --- | --- |
| GSE43292 | plaque_vs_adjacent_early_lesion | paired_tissue_support_previously_exposed | 90 | 57 |
| MESA | cac | descriptive_timing_not_verified | 91 | 9 |
| MESA | plaque | descriptive_timing_not_verified | 91 | 11 |
| PESA | ordered_pesa_burden | development_folds | 69 | 2 |
| PESA | ordered_pesa_burden | previously_exposed_test_fold0 | 69 | 7 |

共410项固定集合关联、86项BH q≤0.05；成员相同先去重。它们包括原Leiden模块、新连通集合和完整冻结程序。PESA均值/方差只由fold≠0计算；MESA及配对组织是各自队列内描述性评分。PESA调整年龄/性别；MESA调整已有年龄、血细胞比例和racegendersite；GSE43292使用32个真实配对。

PESA斑块程度、MESA冠脉钙化/斑块与配对组织差异不是相同结局；MESA结局时间未完全核实。即使某个集合与斑块有关，也不代表它对输入表型有针对性，不能用这些显著关联补过失败的HPO门槛。

在作者实测扰动总体中，2个集合达到覆盖门槛，0个通过扰动效应富集的BH门槛。内皮培养实验不能替代巨噬细胞验证；作者60套程序的交集仅作描述，不提供新的独立证据。

## 八、新遗传资料与可连接的数据链

| trait | study_id | source_trait | loci_count | status |
| --- | --- | --- | --- | --- |
| lipid | GCST90479662 | low density lipoprotein cholesterol (LDLC, minimum, inv-norm transformed) | 90 | complete_supplementary_source |
| inflammation | GCST90029070 | C-reactive protein levels | 408 | complete_supplementary_source |

尿酸GCST90319904另有297个位点；LDL最大样本量记录GCST90565129只有1个位点，CRP最大样本量记录GCST90020178没有位点；API获取完整不等于生物学覆盖充分。因此额外按“无缺汇总统计标记→样本量最大→ID”选择一次质量备选。选源依据和原性状名称保留；LDL minimum/inv-norm与原始direct LDL测量不完全相同，不能互换效应单位。

| trait | evidence_source | input_rows | mapped_rows | unique_genes | loci | studies | excluded_or_unresolved_rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| inflammation | quality_fallback_L2G | 908 | 892 | 691 | 403 | 1 | 16 |
| lipid | exact_trait_L2G | 3 | 3 | 3 | 1 | 1 | 0 |
| lipid | quality_fallback_L2G | 197 | 195 | 193 | 89 | 1 | 2 |
| urate | exact_trait_L2G | 655 | 650 | 646 | 294 | 1 | 5 |

| trait | unique_genetic_genes | in_programs | in_functional_screen | in_both | independent_evidence_count_is_not_joined_row_count |
| --- | --- | --- | --- | --- | --- |
| inflammation | 691 | 77 | 685 | 77 | True |
| lipid | 196 | 18 | 195 | 18 | True |
| urate | 646 | 59 | 628 | 59 | True |

位点数与L2G有预测的位点数不同：部分位点没有基因预测。映射失败行全部保留；完整下载、可映射、质量合格、独立验证是四件不同的事。PICS/无样本内LD等原始QC仍保留，不把所有记录叫高质量精细定位。CAD旧资料另存，不改名为LDL/CRP/尿酸证据。

[数据组织说明](D:/projects/phenotype-network-v0/outputs/cardio_repair_program/repair_program_20261102_v1/data_organization_zh.md)；[组织后的表目录](D:/projects/phenotype-network-v0/data/processed/cardio_repair_program/repair_program_20261102_v1/organized)。

## 九、大模型/小样本学习为什么本轮没接着训练

作者附件已经检查全部工作表。Table12是显著扰动—程序对；Table10是选出的差异表达记录；Table11是60程序×测序批次关联；Table14是程序前300基因。它们没有构成完整的“扰动基因×程序×重复”的响应矩阵。缺失组合不能填0当阴性，批次相关也不能假装扰动标签。

因此本轮没有训练ridge、元学习或State，也没有声称调用过大型模型API。cNMF本身已经是从数据学习规律的方法；是否使用大语言模型与能否学习是两个问题。下一次训练应先取得可分组的完整扰动计数及guide/重复标签。

## 十、与draft逐项对照和接下来的重点

| draft要求 | 现在做到什么 | 尚未解决 |
| --- | --- | --- |
| 尿酸/LDL/hsCRP结构化表型 | 三类HPO入口与来源明确的遗传证据，保留连续数值入口 | CRP非已校准hsCRP；没有同人组学/IVUS；单表型幅度缩放不改变现有相对排序 |
| 表型全程约束、多层传播 | 固定HPO边界贯穿迭代，原势能复算误差0 | 线性框架不能证明免疫代谢协同；没有时间演化观测 |
| 拓扑＋功能一致的模块收敛 | 新增真实细胞共变程序、实际PPI连通部分、稳定性与完整针对性检验 | 针对性均未通过；固定程序不是由表型学出的模块成员变化 |
| 关键节点、真实路径和可追溯解释 | 当前HiPhive、原势能、CAD证据分列，真实边路径和删点复算 | 删除图节点不是生物学干预；尚无可靠因果机制 |
| 临床严重度与外部验证 | PESA/MESA/配对组织复核，私有接入契约保留 | 无真实IVUS同人结局，不报告患者预测准确率 |

**优先顺序：先收窄到LDL—巨噬细胞—明确功能读出的一条线；取得同一体系的完整扰动响应；再检验表型是否改变候选模块及节点的可测响应。** 新增遗传位点资料用于来源清楚的候选支持，不能再次直接混写HPO；新算法必须胜过当前基线和简单均值参照。

当前最关键的问题已经具体化：程序覆盖的1,495个LDL实验基因仅含75个LDL-rich命中的2个，而LDL-depleted的46个命中全部在程序覆盖之外。这提示所学共变程序与现有功能评价靶点错位；也可能有组织/培养条件差异，不能笼统归为“数据量太小”。继续叠加更大模型不能凭空补回这些未覆盖的真实响应。

## 十一、软件复现、回执与来源

全项目测试与只读核验以full_test_receipt.json、completion_manifest.json为准；技术修正记在technical_execution_notes.json。原始数据和上一轮封存不覆盖。科学默认值不自动替换；本轮完成后相同入口只做核验。

运行：`.venv/python.exe scripts/run_cardio_repair_release.py`。显式只读：追加`--stage verify`。

- [cNMF官方实现](https://github.com/dylkot/cNMF)：表达程序学习及固定谱投影。
- [Open Targets L2G官方说明](https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g)：位点到基因评分，具体QC以下载记录为准。
- [内皮扰动原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC10921916/)：附件及显著性/标签结构的来源。
- [斑块图谱作者代码](https://github.com/heiniglab/reproducibility-plaque-atlas)：公开图谱及研究/供者限制。
- [私有接入契约](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)：保留真实受试者/访视/单位/时间入口。
