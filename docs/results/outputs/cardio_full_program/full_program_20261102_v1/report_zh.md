# 完整程序支持与公开扰动：执行报告

**本轮已执行并完成有限周期。修复了程序截断造成的覆盖损失，但尚未得到足以替换默认算法的效果；目标级扰动学习也未超过简单均值基线。**

## 1. 完整方案与执行状态

[六阶段完整方案](D:/projects/phenotype-network-v0/docs/cardio_full_program_plan_20261102.md)；[目标级学习补充方案](D:/projects/phenotype-network-v0/docs/cardio_full_program_aggregate_plan_20261102.md)。

| 阶段 | 实际完成内容 | 状态 |
| --- | --- | --- |
| S0 冻结 | 上轮封存、draft、程序权重、原图与输入配置核验 | 完成 |
| S1 表示修复 | 使用20程序全部正权重，原分数保留；固定0.25支持强度；无支持者精确回退 | 完成 |
| S2 模块重算 | 两算法使用同一Leiden与真实分子边；按当前表型排序选成员 | 完成 |
| S3 对照和解释 | 1592次匹配HPO选择重算、20边扰动＋20子采样＋10种子、三类家族删边、节点卡与真实路径 | 完成 |
| S4 功能和队列 | 全共同实测域及完整程序域；Huh7、内皮扰动；PESA/MESA/GSE43292固定模块复核 | 完成 |
| S5 公开学习 | 官方完整MAST及作者代码取得；2113目标×60效应，5折目标留出训练Ridge | 完成，未获益 |
| S5 逐细胞及State | 数字行号缺可靠条形码对应；不强拼；State没有兼容输入 | 已审计，条件不满足 |
| S6 交付 | 全项目1112项测试通过；可续跑入口、报告、清单及完成后只读核验 | 完成 |

## 2. 六个模块当前如何工作

| 模块 | 当前算法或方法 | 本轮处理 |
| --- | --- | --- |
| 表型入口 | 连续指标参考编码＋HPO；保留单位、采样时间、受试者接口 | 不把CRP遗传数据当已校准hsCRP；单一表型幅度抵消仍未解决 |
| 候选知识 | 当前输入调用官方HiPhive；PoPS及性状L2G分来源展示 | HiPhive支持候选排序，不承担真实图机制传播 |
| 细胞表示 | 已训练的官方cNMF，巨噬及内皮共20程序 | 使用完整正gene score，不再以每程序前100截断候选 |
| 传播与模块 | 表型持续约束的clamped diffusion＋Leiden | 新增完整程序支持研究对照；默认保留原算法 |
| 节点解释 | 原图电流路径、删点敏感性、HiPhive及遗传证据分列 | 不将网络删点当生物敲除或因果证明 |
| 效果评价与学习 | 实测总体AP/TopK、队列关联、均值对照与Ridge目标留出 | 不合格方法不升级；没有实际运行大型预训练模型 |

## 3. 修复了什么

上轮不是原始数据完全没有这些实验基因，而是每程序只保留前100造成丢失。完整程序支持从1547增至14247个基因，占65692个候选的21.69%；其余51445个基因仍保留原始分数，不会因缺表达程序而归零。

| assay | representation | measured_genes | assay_hits | eligible_source_genes | eligible_source_hits |
| --- | --- | --- | --- | --- | --- |
| neutral_lipid_basal | all_graph | 18578 | 21 | 18578 | 21 |
| neutral_lipid_basal | old_top100_program | 1488 | 3 | 18578 | 21 |
| neutral_lipid_basal | full_program | 12711 | 21 | 18578 | 21 |
| LDL_rich | all_graph | 19314 | 75 | 19314 | 75 |
| LDL_rich | old_top100_program | 1495 | 2 | 19314 | 75 |
| LDL_rich | full_program | 12849 | 68 | 19314 | 75 |
| LDL_depleted | all_graph | 19314 | 46 | 19314 | 46 |
| LDL_depleted | old_top100_program | 1495 | 0 | 19314 | 46 |
| LDL_depleted | full_program | 12849 | 43 | 19314 | 46 |
| endothelial_transcriptome_response | all_graph | 2156 | 300 | 2156 | 300 |
| endothelial_transcriptome_response | old_top100_program | 269 | 24 | 2156 | 300 |
| endothelial_transcriptome_response | full_program | 2032 | 286 | 2156 | 300 |

例如LDL-rich命中覆盖从2/75恢复到68/75；LDL-depleted从0/46恢复到43/46。这说明表示层已修复，不能据此宣称预测准确率提高。

## 4. 算法性能对比

| 输入 | 功能实验 | 原算法AP | 完整权重AP | 上轮截断程序AP | AP差 | 差值区间下限 | 差值区间上限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lipid | LDL_depleted | 0.0064037 | 0.0065924 | 0.0023817 | 0.00018871 | 3.6175e-05 | 0.00037544 |
| lipid | LDL_rich | 0.013385 | 0.01354 | 0.0038122 | 0.00015517 | 1.276e-05 | 0.00033419 |
| lipid | endothelial_transcriptome_response | 0.12851 | 0.1277 | 不可评价 | -0.00080199 | -0.003402 | 0.0021763 |
| lipid | neutral_lipid_basal | 0.0030987 | 0.0034414 | 0.0027584 | 0.00034273 | 1.8607e-06 | 0.00090343 |
| lipid_inflammation | LDL_depleted | 0.005045 | 0.0051812 | 0.0023817 | 0.00013624 | 6.0821e-06 | 0.00028322 |
| lipid_inflammation | LDL_rich | 0.009872 | 0.010018 | 0.0038192 | 0.00014603 | -2.4738e-05 | 0.00031864 |
| lipid_inflammation | endothelial_transcriptome_response | 0.12626 | 0.12566 | 不可评价 | -0.00059489 | -0.0026103 | 0.0016367 |
| lipid_inflammation | neutral_lipid_basal | 0.0018534 | 0.002059 | 0.0023344 | 0.00020559 | -3.0714e-05 | 0.00056458 |

AP衡量命中基因在整个排名中的靠前程度，越大越好；不是患者准确率。上轮截断程序列只作为相同总体的历史参考；完整域和程序域的总体不同，不能跨域直接比较AP。

6项脂质比较均有小幅AP上升，其中4项的逐项描述性bootstrap区间高于0；这些区间未作多终点或基因相关性校正，所有结果此前已暴露。Top100命中数全部未增加，内皮实测响应AP反而略降。不能称获得稳定、普适或独立验证的提升。

[全部性能与区间CSV](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/algorithm_comparison.csv)；[全部域的逐项指标](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/functional_metrics.parquet)；[排除审计](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/functional_domain_audit.parquet)。

## 5. 机制模块仍不合格

| query | method | candidate_modules | structurally_stable | phenotype_pass | both_pass |
| --- | --- | --- | --- | --- | --- |
| inflammation | N0_original | 12 | 3 | 0 | 0 |
| inflammation | N1_full_program_addition | 12 | 3 | 0 | 0 |
| lipid | N0_original | 11 | 1 | 0 | 0 |
| lipid | N1_full_program_addition | 10 | 4 | 0 | 0 |
| lipid_inflammation | N0_original | 10 | 2 | 0 | 0 |
| lipid_inflammation | N1_full_program_addition | 10 | 2 | 0 | 0 |
| urate | N0_original | 17 | 3 | 0 | 0 |
| urate | N1_full_program_addition | 17 | 4 | 0 | 0 |

| query | method | module_count | maximum_statistic | p_value | null_draws | q_value |
| --- | --- | --- | --- | --- | --- | --- |
| inflammation | N0_original | 12 | 0.014835 | 0.485 | 199 | 0.8 |
| inflammation | N1_full_program_addition | 12 | 0.015404 | 0.375 | 199 | 0.8 |
| lipid | N0_original | 11 | 0.018934 | 0.625 | 199 | 0.8 |
| lipid | N1_full_program_addition | 10 | 0.018082 | 0.595 | 199 | 0.8 |
| lipid_inflammation | N0_original | 10 | 0.01529 | 0.395 | 199 | 0.8 |
| lipid_inflammation | N1_full_program_addition | 10 | 0.014299 | 0.375 | 199 | 0.8 |
| urate | N0_original | 17 | 0.016964 | 0.8 | 199 | 0.8 |
| urate | N1_full_program_addition | 17 | 0.015801 | 0.79 | 199 | 0.8 |

新方法有13条结构稳定的查询模块记录，原方法9条；稳定不等于表型针对性。8个主检验BH q均为0.8，两个方法都没有通过表型门槛，更没有已验证机制。不能用稳定模块数量增加替代效果提升。

保存了220条节点卡、134条真实原图路径、24条删点记录。HiPhive是当前查询的独立支持列；路径解释原始传播，不解释额外程序通道内部。家族删边后固定程序仍可能给这些基因支持，因此是网络敏感性，不是完整生物反事实。

## 6. 真正训练了什么，效果如何

官方MAST完整表为2357目标×60程序，共141420条效应；有13条非有限效应。标准NCBI映射后纳入2113目标，每目标20个冻结斑块程序特征，预测60个作者程序log2FC。91目标未映射/歧义，150无正程序特征，3个目标效应不完整。未按p值或FDR筛选训练标签。

使用5折目标基因留出，每折422–423目标；同基因的全部材料只属于同折。缩放只在训练折拟合，Ridge alpha固定10，不搜索。作者全研究细胞参与输出程序学习；这是探索性目标泛化测试，并非完全独立验证。

| method | targets | programs | MSE | pooled_R2 |
| --- | --- | --- | --- | --- |
| training_target_mean | 2113 | 60 | 0.02783 | -0.0009085 |
| ridge | 2113 | 60 | 0.028066 | -0.0093734 |

Ridge误差比均值高0.846%；MSE差为0.00023537，目标级500次bootstrap 95%区间为[0.00017358, 0.00029770]。本轮假设“20个粗粒度斑块程序足以预测另一培养环境中基因敲低的60维响应”没有获得支持。不能由此否定所有学习算法，也不值得在同一暴露结果上继续堆模型。

逐细胞usage有214449行，guide规则选出214462行，且usage只有数字索引。未按行序拼接，未计算伪造的同lane响应，未把技术lane当生物重复。完整MAST分支使用作者已估计的效应，不能冒充原方案的逐细胞实验。

[学习结果](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/aggregate_learning_results.json)；[目标排除审计](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/learning/target_mapping_audit.parquet)；[目标折分](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/learning/target_folds.parquet)；[逐条留出预测](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/learning/out_of_fold_predictions.parquet)。

## 7. 队列支持能说明什么

| cohort_id | endpoint_id | analysis_role | tests | q_below_005 |
| --- | --- | --- | --- | --- |
| GSE43292 | plaque_vs_adjacent_early_lesion | paired_tissue_support_previously_exposed | 67 | 41 |
| MESA | cac | descriptive_timing_not_verified | 67 | 3 |
| MESA | plaque | descriptive_timing_not_verified | 67 | 9 |
| PESA | ordered_pesa_burden | development_folds | 43 | 3 |
| PESA | ordered_pesa_burden | previously_exposed_test_fold0 | 43 | 2 |

共287项既有队列/组织关联检验，58项q≤0.05。它们是不同来源的既有表达关联，不能把“模块与斑块相关”替换为“输入能找准机制”。PESA缩放仅用构建折；MESA时间关系未验证；GSE43292是配对组织比较。均不能补救HPO门槛失败。

## 8. 数据现在如何串起来

HPO/连续表型→原图持续约束→NCBI基因→20个完整细胞程序支持→查询模块→节点及真实图路径；同一个NCBI基因再关联性状位点证据、Huh7功能实验和公开内皮MAST响应。队列内部保留自己的样本/配对键，各研究之间只按基因联系，不制造共同患者。

[数据用途与主键清单](D:/projects/phenotype-network-v0/outputs/cardio_full_program/full_program_20261102_v1/data_role_ledger.json)；[程序基因事实表](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/organized/gene_program_fact.parquet)；[全部扰动效应事实表](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/organized/perturbation_program_effect_fact.parquet)；[模块基因事实表](D:/projects/phenotype-network-v0/data/processed/cardio_full_program/full_program_20261102_v1/organized/module_gene_fact.parquet)。

## 9. 与draft逐项对应

| draft要求 | 当前达到什么 | 未达到什么 |
| --- | --- | --- |
| 尿酸、LDL-C、hsCRP等表型信号 | 现有入口与四组HPO查询、时间单位接口保留 | 没有同人完整化验及IVUS结局；CRP不冒充hsCRP |
| 表型作为传播内生约束 | 每轮持续固定HPO边界，完整重算对照 | 归一化线性单表型幅度仍抵消，不能报告严重度预测 |
| 免疫代谢细胞背景 | 巨噬/内皮完整程序进入查询候选选择 | 细胞环境迁移与方向性规律未学成 |
| 机制模块和关键节点 | 结构稳定性、针对性、真实路径和敏感性均落表 | 无通过针对性检验的机制；不能宣称调控或因果证据 |
| 临床关联与验证 | 公开队列表达关联和未来私有接口保留 | 未形成临床预测性能、IVUS或前瞻验证 |

## 10. 本轮决策与后续优先级

保留原默认传播算法；完整权重作为可选择研究对照保留，Ridge不进入主线。当前最主要瓶颈已经可以具体定位：程序特征粗且跨细胞环境，不能决定某基因敲低方向；表型主检验显示输入仍难产生特异机制；逐细胞身份链不完整，不能复核真实响应；单表型幅度与临床终点仍未解决。

下一独立开发周期应先取得GSE210681可靠条形码对应或资源足够时读取完整RDS，建成同细胞环境的特征—对照—扰动闭环，并先检验响应跨批次能否复现；再固定另一个研究作为外部检验。只有这些条件成立，才有依据比较专门的扰动模型或预训练表示。此轮不在负结果上反复挑参数，也不需要用户反复输入“继续”来完成已列必做阶段。

## 11. 运行、测试与完整性

在项目根目录运行：`.venv/python.exe scripts/run_cardio_full_program_release.py`。阶段有回执可续跑；封存完成后同一命令只读核验。显式核验：`.venv/python.exe scripts/run_cardio_full_program_release.py --stage verify`。

全项目测试1112项通过；仅有原有pytest缓存权限警告。单输出Ridge预测形状的技术错误已修正，原版本和原冻结协议保留，v2记录了修复且核验原排名/模块不变。历史封存及原始文件均保留。

[私有数据接口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)。本轮使用公开数据，没有上传私有患者资料、自动部署或设置持续后台任务。

官方来源：[GEO数据目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210681/suppl/)；[官方样本处理说明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6435414)；[作者代码Zenodo](https://doi.org/10.5281/zenodo.10357454)；[原研究](https://doi.org/10.1038/s41586-024-07022-x)。
