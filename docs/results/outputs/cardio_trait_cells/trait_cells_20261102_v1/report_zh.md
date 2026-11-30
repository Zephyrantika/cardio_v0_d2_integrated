# 公开性状遗传证据与斑块细胞背景：实际执行结果

2026-11-02；仅公开数据。本轮没有得到足以支持统一替换原方案的功能排序提升证据。

## 做了什么

固定比较 A 原受约束传播、B 加入 LDL/尿酸/CRP 对应的 MAGMA 关联、C 再加入三种预设斑块细胞背景。传播、Leiden及模块规模一致；99次分层基因证据置换；20次边扰动、20次子采样、10次算法种子，三臂共有边使用同一扰动。

图谱共259,116细胞，按来源/供者标签/细胞类型抽样20,882细胞，20,623/25,379个特征可映射。其他4,756个保留排除审计。

| reference_role | cells | donor_labels | studies |
| --- | --- | --- | --- |
| development | 16143 | 53 | 8 |
| heldout | 4739 | 20 | 3 |

供者标签可能合并多人或含别名，不能把标签数当作已核实人数。留出研究为 Pauli、Emoto、Slysz；图谱整合和注释由原作者完成，参考构建隔离不等于完全盲态或独立患者验证。

## 遗传与细胞证据覆盖

| query | source_rows | mapped_finite_z | selected_before_mapping | retained_selected |
| --- | --- | --- | --- | --- |
| lipid | 19427 | 16571 | 1000 | 944 |
| urate | 19427 | 16571 | 1000 | 924 |
| inflammation | 19427 | 16571 | 1000 | 940 |

MAGMA来自scDRS作者2022归档，不是最新GWAS；Z值仅表示关联强度，不包含效应方向。CRP不能冒充hs-CRP测定法校准。选择前1000后再映射，不对缺失补位。

| reference_role | query | genes_retained | trait_genes |
| --- | --- | --- | --- |
| development | lipid | 17540 | 837 |
| development | urate | 17540 | 835 |
| development | inflammation | 17540 | 816 |
| heldout | lipid | 14917 | 764 |
| heldout | urate | 14917 | 751 |
| heldout | inflammation | 14917 | 741 |

官方scDRS 1.0.2实际运行，每性状1000组匹配控制；分角色预处理并校正供者及文库大小。下表先供者内平均、再研究内平均、最后研究等权；q值来自所有性状×细胞类型×角色的Monte Carlo控制分数比较，不能当患者层面临床显著性。

| reference_role | query | cell_type | excess_vs_matched_controls | q_all_trait_cell_role_tests |
| --- | --- | --- | --- | --- |
| development | lipid | endothelial cell | -0.014 | 0.9436 |
| development | lipid | macrophage | 0.8658 | 0.048 |
| development | lipid | smooth muscle cell | 0.1375 | 0.8235 |
| development | urate | endothelial cell | 0.2797 | 0.6258 |
| development | urate | macrophage | -0.026 | 0.9436 |
| development | urate | smooth muscle cell | 0.4667 | 0.4316 |
| development | inflammation | endothelial cell | 0.472 | 0.447 |
| development | inflammation | macrophage | 0.9457 | 0.0539 |
| development | inflammation | smooth muscle cell | -0.4298 | 0.999 |
| heldout | lipid | endothelial cell | -0.0716 | 0.9596 |
| heldout | lipid | macrophage | 0.697 | 0.048 |
| heldout | lipid | smooth muscle cell | 0.7838 | 0.2302 |
| heldout | urate | endothelial cell | 0.0058 | 0.9351 |
| heldout | urate | macrophage | 0.0788 | 0.8283 |
| heldout | urate | smooth muscle cell | 0.4612 | 0.5204 |
| heldout | inflammation | endothelial cell | 0.183 | 0.8235 |
| heldout | inflammation | macrophage | 0.9442 | 0.048 |
| heldout | inflammation | smooth muscle cell | 0.2756 | 0.8235 |

完整12类细胞结果在scdrs_celltype_summary.parquet。C固定使用巨噬、内皮、平滑肌等权平均检出率，没有按这些分数挑最佳类型。

LDL—巨噬细胞的控制分数检验在构建集及留出集均达到本轮q<0.05；CRP—巨噬细胞仅留出集达到，构建集略高于0.05。这是一条可复核的性状—细胞关联线索，不是疾病因果或患者级复现。

细胞参考覆盖图中20,623/65,692个基因节点；其余45,069个未测节点的边保留中性。这会造成已测/未测节点处理不对称，仍有覆盖偏倚；当前简单检出率加权也不包含细胞状态或调控方向。

## 算法表现：同一实测基因总体的AP

| query | assay | A_original | B_trait | C_trait_cell |
| --- | --- | --- | --- | --- |
| lipid | LDL_depleted | 0.640% | 0.392% | 0.390% |
| lipid | LDL_rich | 1.338% | 0.693% | 0.686% |
| lipid | neutral_lipid_basal | 0.310% | 0.140% | 0.139% |
| lipid_inflammation | LDL_depleted | 0.504% | 0.379% | 0.377% |
| lipid_inflammation | LDL_rich | 0.987% | 0.597% | 0.593% |
| lipid_inflammation | neutral_lipid_basal | 0.185% | 0.115% | 0.115% |

加入遗传证据的B在6项比较中有0项AP高于A；再加细胞背景的C在6项比较中有0项高于B。具体幅度及区间应一并看，不能只数胜出次数。

AP衡量实验hit能否排在前面，越高越好；不是患者预测准确率。所有臂沿用每个实验同一实测且可映射的基因总体；未hit只是该实验未达到标准。原背景校正周期的可校准总体不同，不可跨周期直接对照AP。

Top100中的实验hit数：

| query | assay | A_original | B_trait | C_trait_cell |
| --- | --- | --- | --- | --- |
| lipid | LDL_depleted | 1 | 0 | 0 |
| lipid | LDL_rich | 3 | 0 | 0 |
| lipid | neutral_lipid_basal | 0 | 0 | 0 |
| lipid_inflammation | LDL_depleted | 1 | 0 | 0 |
| lipid_inflammation | LDL_rich | 2 | 0 | 0 |
| lipid_inflammation | neutral_lipid_basal | 0 | 0 | 0 |

成对基因bootstrap差值及95%区间（500次）：

| query | assay | arm | baseline | AP_difference | difference_ci_low | difference_ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| lipid | neutral_lipid_basal | B_trait | A_original | -0.170个百分点 | -0.471个百分点 | -0.020个百分点 |
| lipid | neutral_lipid_basal | C_trait_cell | A_original | -0.171个百分点 | -0.472个百分点 | -0.021个百分点 |
| lipid | neutral_lipid_basal | C_trait_cell | B_trait | -0.001个百分点 | -0.003个百分点 | +0.001个百分点 |
| lipid_inflammation | neutral_lipid_basal | B_trait | A_original | -0.070个百分点 | -0.188个百分点 | -0.004个百分点 |
| lipid_inflammation | neutral_lipid_basal | C_trait_cell | A_original | -0.071个百分点 | -0.188个百分点 | -0.004个百分点 |
| lipid_inflammation | neutral_lipid_basal | C_trait_cell | B_trait | -0.000个百分点 | -0.002个百分点 | +0.001个百分点 |
| lipid | LDL_rich | B_trait | A_original | -0.646个百分点 | -4.042个百分点 | +0.190个百分点 |
| lipid | LDL_rich | C_trait_cell | A_original | -0.652个百分点 | -4.047个百分点 | +0.176个百分点 |
| lipid | LDL_rich | C_trait_cell | B_trait | -0.006个百分点 | -0.025个百分点 | +0.005个百分点 |
| lipid_inflammation | LDL_rich | B_trait | A_original | -0.390个百分点 | -2.638个百分点 | +0.113个百分点 |
| lipid_inflammation | LDL_rich | C_trait_cell | A_original | -0.394个百分点 | -2.642个百分点 | +0.111个百分点 |
| lipid_inflammation | LDL_rich | C_trait_cell | B_trait | -0.005个百分点 | -0.016个百分点 | +0.005个百分点 |
| lipid | LDL_depleted | B_trait | A_original | -0.248个百分点 | -2.531个百分点 | +0.181个百分点 |
| lipid | LDL_depleted | C_trait_cell | A_original | -0.251个百分点 | -2.531个百分点 | +0.179个百分点 |
| lipid | LDL_depleted | C_trait_cell | B_trait | -0.003个百分点 | -0.010个百分点 | +0.006个百分点 |
| lipid_inflammation | LDL_depleted | B_trait | A_original | -0.126个百分点 | -1.705个百分点 | +0.187个百分点 |
| lipid_inflammation | LDL_depleted | C_trait_cell | A_original | -0.127个百分点 | -1.704个百分点 | +0.187个百分点 |
| lipid_inflammation | LDL_depleted | C_trait_cell | B_trait | -0.002个百分点 | -0.006个百分点 | +0.005个百分点 |

这些是已暴露开发实验的描述区间，基因间相关未建模，也没有对所有差值做确认性多重检验；不能据此宣称独立泛化成功。脂质实验来自肝细胞，不能替代斑块组织、尿酸、炎症或IVUS验证。

## 模块、随机对照与可解释性

| query | arm | candidate_modules | structurally_stable | gene_assignment_pass | stable_and_gene_assignment_pass |
| --- | --- | --- | --- | --- | --- |
| inflammation | A_original | 12 | 5 | 0 | 0 |
| inflammation | B_trait | 1 | 1 | 1 | 1 |
| inflammation | C_trait_cell | 1 | 1 | 1 | 1 |
| lipid | A_original | 11 | 2 | 0 | 0 |
| lipid | B_trait | 1 | 1 | 0 | 0 |
| lipid | C_trait_cell | 1 | 1 | 0 | 0 |
| lipid_inflammation | A_original | 10 | 4 | 0 | 0 |
| lipid_inflammation | B_trait | 1 | 1 | 1 | 1 |
| lipid_inflammation | C_trait_cell | 1 | 1 | 1 | 1 |
| urate | A_original | 17 | 1 | 0 | 0 |
| urate | B_trait | 3 | 0 | 0 | 0 |
| urate | C_trait_cell | 2 | 0 | 0 | 0 |

| query | arm | observed_maximum | null_mean_maximum | p_value | q_value |
| --- | --- | --- | --- | --- | --- |
| inflammation | B_trait | 0.007587 | 0.003466 | 0.01 | 0.02 |
| inflammation | C_trait_cell | 0.007555 | 0.003483 | 0.01 | 0.02 |
| lipid | B_trait | 0.00252 | 0.00103 | 0.22 | 0.22 |
| lipid | C_trait_cell | 0.002558 | 0.000871 | 0.2 | 0.22 |
| lipid_inflammation | B_trait | 0.004351 | 0.001238 | 0.01 | 0.02 |
| lipid_inflammation | C_trait_cell | 0.004333 | 0.001302 | 0.01 | 0.02 |
| urate | B_trait | 0.002969 | 0.0013 | 0.15 | 0.2 |
| urate | C_trait_cell | 0.002988 | 0.001377 | 0.15 | 0.2 |

A没有运行本轮基因指派随机对照，表中0仅表示没有通过记录；其旧HPO检验结论保留。三臂条目总数不能当不同生物机制数。

稳定性只说明网络扰动后可复现；新随机对照检验的是度数/平均表达相近基因中的遗传证据指派特异性，不是旧匹配HPO特异性检验。新图的HPO检验尚未建立，全部结果仍为机制候选。

## 关键异常：计算通过不等于免疫代谢机制

4个同时通过稳定性及新随机对照的条目，去除B/C重复后仅有2个基因集合。炎症组29/29、联合组21/21成员均为嗅觉受体；分别25/29、17/21位于11号染色体。这是本轮最需要解释的异常，不能据此宣称发现了心血管免疫代谢核心模块。

| query | arm | gene_count | olfactory_receptor_genes | dominant_chromosome | dominant_chromosome_genes |
| --- | --- | --- | --- | --- | --- |
| inflammation | B_trait | 29 | 29 | 11 | 25 |
| inflammation | C_trait_cell | 29 | 29 | 11 | 25 |
| lipid_inflammation | B_trait | 21 | 21 | 11 | 17 |
| lipid_inflammation | C_trait_cell | 21 | 21 | 11 | 17 |

同染色体邻近基因的GWAS关联、基因家族以及图中通路结构可能共同放大这类结果；本轮只有基因度数/平均表达分箱，没有匹配LD位点、基因家族或通路大小，因此随机对照尚不能排除这些解释。染色体注释不等于已证明单一LD块，仍需变异级核查。保留全部原始结果，不在看到结果后删除嗅觉受体或更改阈值。所有候选的成员、染色体和参考检出率已输出到module_biology_audit.parquet。

A的四组势能与上一封存版本最大差为0。输出176条实际下降势能路径，259条路径边逐条核验来源；节点删除结果只是模型敏感性。

HiPhive已对当前四组HPO重新调用官方Exomiser 15.1.0/2512，human来源；每组19,813/65,692候选可被服务识别。未识别候选和HPO接受情况逐条审计。分数与本轮节点卡关联，未复制旧CAD分数，也未作为独立验证。HiPhive不读取自定义连续权重，联合查询使用两个HPO集合。

## 与draft的关系及下一步

本轮保留表型输入→持续固定边界→模块→关键节点/实际路径→外部功能评价的顺序；私有接入契约保留在docs/cardio_cohort_gateway.md。当前受归一化传播限制，单一表型的共同强度缩放仍会被抵消，因此不能声称已学习临床化验严重程度。

下一步先做位点层面的证据核查：追溯已接入L2G/PoPS与本轮LDL/CRP的研究及性状是否匹配，获取可用的fine-mapping/共定位证据，把同一关联区域的重复支持作为一个证据单元；新版本加入匹配位点/家族的负对照。遗传优先排序与机制模块评价分别设终点，不再默认把MAGMA前1000按50%直接混入HPO关系。随后用动脉细胞程序/内皮Perturb-seq检验模块。可考虑cNMF程序或已有扰动模型，但必须与均值/线性基线同数据比较；State/TxPert等尚未在本轮运行。尿酸缺少同端点组织功能验证；任何新模型都不能填补这项证据空缺。

本轮固定比较已完成后不自动替换科学默认值，不追加为追求显著性的试验。公开数据可支持通用机制假设与排序评价，目前不能完成个体治疗建议、临床准确率或IVUS闭环。完整测试及封存以full_test_receipt.json和completion_manifest.json为准。

## 来源

- [2025斑块图谱](https://www.nature.com/articles/s41467-025-63202-x)；[作者代码](https://github.com/heiniglab/reproducibility-plaque-atlas)。
- [官方scDRS代码](https://github.com/martinjzhang/scDRS)；[作者归档](https://doi.org/10.6084/m9.figshare.19312583.v1)。
- [内皮Perturb-seq](https://pmc.ncbi.nlm.nih.gov/articles/PMC10921916/)为后续程序检验参考；本地既有记录已接触，不能再称全新盲测。
