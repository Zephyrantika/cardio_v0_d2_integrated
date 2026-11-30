# 证据缺口与排序保护：真实结果与交付

运行：`evidence_resolution_20261124_v1`；日期：2026-11-24。依据冻结方案及执行协议。

本轮保留原任务、家族隔离和完整候选，分开判断证据、排序、机制与独立验证。默认仍为C0持续HPO边界扩散＋Leiden。

## 本轮主要结论

找到并修复了一项实际的数据资格遗漏：原始共享表存在某关系，不代表该关系已经进入合格背景。按实际合格背景扣重后，恢复2,646对可靠来源DG；开发阳性投影支持疾病由684经709增至865，没有丢失旧支持。来源重新资格的收益比仅补153对原始缺失关系更明显，三外折MRR均提高。

| 2,333疾病，同一最大供体语义方法 | MRR | Hit@20 | Recall@500 | 首阳排名中位数 |
| --- | ---: | ---: | ---: | ---: |
| 原扩充背景 | 0.03158168 | 0.07415345 | 0.20199314 | 7,317 |
| 原始关系净增量 | 0.03226158 | 0.07801114 | 0.21185169 | 7,186 |
| 来源重新资格 | 0.03979255 | 0.09858551 | 0.27143163 | 6,518 |

旧支持288组MRR仍从0.13344250略降至0.13319474，未满足预登记的零退化门槛，因此新背景保留为实验结果，不自动替换默认。原缺支持1,649组MRR从0.00011172升至0.01044789；资格修复后仍有1,468疾病无直接阳性投影支持。简明数据说明见`cardio_evidence_resolution_data_findings_20261124.md`。

另一条独立的排序对照在原扩充背景上运行。内层均选中C0前500内语义重排：MRR从纯语义0.03158168变为0.03249060，同时保持C0 Recall@500=0.25939420。但MRR差的家族配对95%区间为[-0.000646, 0.002424]，跨0，451回顾也没有稳定排序优势，未通过默认升级门槛。此成绩没有与新背景混合计算。

机制分支的三类真实稀疏传播合成控制通过，四种真实画像的条件随机池均未通过预定匹配；正式999次全图检验未执行，新机制方法在资格门槛停止。独立验证新增0。没有将疾病排序改善写成机制、细胞或临床效果。

451回顾中的历史一致性错误来自合法缺失首阳排名的None/NaN表示及兼容层表格行迭代，已用单独v2执行协议修复；原冻结科学文件、方法锁及分母保留。最终1,804条基础指标记录逐字段一致，20条双缺失排名均核验全部阳性在候选外。最终全仓测试1,621项通过。

## 排序对照绝对结果

2,333开发疾病、65,692候选；`inner_selected_rule`每个外折只使用其对应内层决定方法。MRR、Hit和Recall为逐疾病宏平均，首阳排名为中位数。

| method | diseases | mrr | hit_at_10 | hit_at_20 | recall_at_500 | median_first_positive_rank |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | 2333 | 0.0096549348 | 0.0180025718 | 0.0325760823 | 0.2593941992 | 2517.0000000000 |
| C0_top500_semantic | 2333 | 0.0324906047 | 0.0595799400 | 0.0745820832 | 0.2593941992 | 2517.0000000000 |
| RRF_60 | 2333 | 0.0259754743 | 0.0501500214 | 0.0690098586 | 0.2572867553 | 3819.0000000000 |
| inner_selected_rule | 2333 | 0.0324906047 | 0.0595799400 | 0.0745820832 | 0.2593941992 | 2517.0000000000 |
| semantic_max | 2333 | 0.0315816762 | 0.0595799400 | 0.0741534505 | 0.2019931419 | 7317.0000000000 |

供体×IC反事实显示：固定IC时阳性最大语义得分未因加入供体下降，旧支持组的名次损失主要来自竞争基因涨分。只改变IC与只改变供体的结果分别见下文，不将该结论外推为全部C0图层或所有聚合特征的原因。

## 阶段完成与停止决定

| 阶段 | 状态 | 原因 |
| --- | --- | --- |
| P0 | complete | All held-out positive pairs traced through independent frozen donor scopes without changing training |
| P1 | complete | four donor/IC arms reproduced old/new scores and audited monotonicity; further fix requires separately frozen evidence-based definition |
| P2 | complete_qualification_and_single_factor_evaluation | qualified_shared_increment_fixed_semantic_evaluated_separately |
| P3 | complete | two frozen ranking rules selected only on original inner family folds; final rule locked before451 |
| P4 | stopped_gate | all_profiles_fail_prespecified_role_matching_SD_and_distance_limits; not_a_unique_draw_count_failure |
| P5 | complete | existing_functional_sources_exposed_roles_and_endpoint_contract_recorded |

## 工程验收与迁移

全仓`pytest -q`：1621 passed；退出码0；收据耗时96.07秒。完整日志与绑定实现集合的收据保存在总输出目录。

完成清单同时登记所有科学子运行和P0–P5决定。raw及旧封存文件不覆盖。研究包由`dist/cardio_evidence_resolution_research_20261124_v1.receipt.json`登记，实际解压查询由`outputs/cardio_evidence_resolution_acceptance/research_20261124_v1.receipt.json`登记；Linux服务器执行另行实测。

已暴露疾病与功能研究是回顾开发；机制资格停止不等于机制成功，疾病MRR也不能替代细胞功能AP、稳定模块或临床效果。完整研究重放须先补齐包清单登记的外部输入。

## 新来源的单因素绝对结果

以下只改变合格来源，不改语义方法、开发标签、候选或划分。旧基线逐疾病精确复现；未将新数据与新排序混在一起归因。

| version | stage | candidate_scope | method | diseases | positive_genes | outside_candidate_positives | mrr | hit_at_10 | hit_at_20 | recall_at_500 | median_first_positive_rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_expanded | development | expanded_65692 | semantic_max | 2333 | 2379 | 1 | 0.0315816762 | 0.0595799400 | 0.0741534505 | 0.2019931419 | 7317.0000000000 |
| frozen_expanded | retrospective_exposed_benchmark | expanded_65692 | semantic_max | 451 | 569 | 1 | 0.0311298805 | 0.0886917960 | 0.1219512195 | 0.2390784013 | 5600.0000000000 |
| frozen_expanded | retrospective_exposed_benchmark | original_16606 | semantic_max | 451 | 569 | 16 | 0.0313734310 | 0.0909090909 | 0.1219512195 | 0.2361220081 | 5088.0000000000 |
| qualified_source_increment | development | expanded_65692 | semantic_max | 2333 | 2379 | 1 | 0.0322615827 | 0.0604372053 | 0.0780111444 | 0.2118516931 | 7186.0000000000 |
| qualified_source_increment | retrospective_exposed_benchmark | expanded_65692 | semantic_max | 451 | 569 | 1 | 0.0312207573 | 0.0909090909 | 0.1241685144 | 0.2370458809 | 5617.0000000000 |
| qualified_source_increment | retrospective_exposed_benchmark | original_16606 | semantic_max | 451 | 569 | 16 | 0.0314637164 | 0.0931263858 | 0.1241685144 | 0.2363067826 | 5099.0000000000 |

### 固定诊断分层

| version | coverage_stratum | diseases | mrr | hit_at_10 | hit_at_20 | recall_at_500 | median_first_positive_rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen_expanded | newly_supported | 396 | 0.0885464355 | 0.1818181818 | 0.2247474747 | 0.6332070707 | 201.5000000000 |
| frozen_expanded | previously_supported | 288 | 0.1334424964 | 0.2326388889 | 0.2916666667 | 0.7656250000 | 80.0000000000 |
| frozen_expanded | still_unsupported | 1649 | 0.0001117181 | 0.0000000000 | 0.0000000000 | 0.0000000000 | 10070.0000000000 |
| qualified_source_increment | newly_supported | 396 | 0.0887547618 | 0.1818181818 | 0.2272727273 | 0.6357323232 | 200.0000000000 |
| qualified_source_increment | previously_supported | 288 | 0.1328383266 | 0.2256944444 | 0.2951388889 | 0.7656250000 | 83.0000000000 |
| qualified_source_increment | still_unsupported | 1649 | 0.0011291381 | 0.0024257126 | 0.0042449970 | 0.0133414190 | 9987.0000000000 |

预登记非劣检查：`{"overall_mrr": true, "overall_hit_at_20": true, "overall_recall_at_500": true, "previously_supported_mrr": false, "newly_supported_mrr": true}`。完整数据保留门槛通过：`False`。这些使用阳性的分层仅用于诊断与验收，不作为推理路由；451为锁定后回顾，不用于选来源。

## 独立实现审阅

# 来源资格与统计对照独立复核

2026-11-24。只读复核`evidence_resolution_qualification.py`、其配置与冻结协议、实际来源审计和固定语义评价，以及`evidence_resolution_controls.py`和实际控制结果。未修改已封存科学文件。

## 范围、来源与泄漏

当前分支相对全部原始`shared_genes`扣重，检验的是“原共享表中没有的关系”，不能据此称所有本地可靠证据已被充分利用。ClinGen、Orphadata等保留来源分类，只作为来源特定背景，未重命名为MENDELIAN监督标签。完整11,885个来源疾病参与MONDO祖先闭包，三外折重新禁用查询、家族、祖先及锚点后代；实际query、embargo及越界贡献重叠均为0。开发阳性总数2,379、候选外1；451回顾阳性569、扩展候选外1及原候选外16均保留。

## 已完成来源增量的实际效果

原始共享表缺失的净增量为153个DG、662个疾病–HPO关系。支持疾病684→709，新增25、丢失0。固定语义算法、开发标签及候选口径不变，三个外折精确复现原基线后评价。

| 同口径 | MRR前→后 | Hit@20前→后 | Recall@500前→后 |
| --- | --- | --- | --- |
| 2,333开发疾病 | 0.031581676→0.032261583 | 0.074153450→0.078011144 | 0.201993142→0.211851693 |
| 451回顾，65,692候选 | 0.031129880→0.031220757 | 0.121951220→0.124168514 | 0.239078401→0.237045881 |

结果支持来源补充有局部效果，也显示451的覆盖没有一致改善。当前分支未自动更改默认模型，不构成新增独立验证。

## 一个尚未被原始pair增量覆盖的资格缺口

背景基表只包含原合格MENDELIAN关系，但增量扣重依据全部原始共享关系。因此，某pair虽只有原不合格断言、却已获得另一可靠来源支持，仍被`already_in_shared_input`排除。按各来源既有资格和原范围核对，这类候选共有2,646个不同DG pair：ClinGen138、Orphadata2,462、HiPhive2,215，各来源有重叠。

独立诊断连接P0冻结证据链发现：393个“其他断言不合格”阳性中，320个有上述可靠来源候选；排除自身答案疾病、当前禁用范围并要求映射表型、原scope、MONDO和冻结IC×频率正权后，124个阳性/124疾病存在合法供体，共91个供体疾病；124个也都有正查询语义支持。其中只有1个疾病已被本轮153增量覆盖，另123个仍未覆盖。按来源覆盖为Orphadata118、HiPhive91、ClinGen6，不能相加。

这只是已查看标签后的资格可行性诊断，不是重新分类结果、排名提升或新模型验收。后续复资格臂须单独登记，保留原分类和来源，保持开发标签不变，并重新进行完整范围审计及固定方法评价。

可复现脚本：`scripts/review_cardio_source_requalification.py`。完整输入/结果清单位于`data/processed/cardio_evidence_resolution/evidence_resolution_20261124_v1/diagnostics/source_requalification/`，含逐来源原行、393阳性摘要、合法供体证据、固定IC语义支持及SHA绑定。

## 机制控制与停止决定

实际控制使用稀疏C0及每个null的完整Leiden重选/最大统计，三个合成case均收敛：植入局部信号p=0.005、核心Jaccard=1；共享hub p=0.565；超大公共模块p=1，且被最大150基因限制排除。它们验证合成条件下的流程行为，不证明真实表型可交换或真实机制成功。

真实条件池在四种查询、三个角色上均未通过固定SD/距离匹配门槛，即使999次MC绘制完成也没有直接进行机制拟合或正式生物学检验。失败来自本次冻结池和抽样规则的匹配质量，不能解释成全体公开数据不存在可用对照。保留原停止决定合理，不以重复draw冒充独立生物学样本。


## 聚合特征解释边界

# 供体增加时的八特征聚合：只读公式审阅

2026-11-24。本审阅补充P1的聚合解释，只检查冻结源码并读取已有资格/allowed表，不训练、不传播、不改变实现或实验选择。以下“固定IC”同时要求查询、旧供体表型谱及旧DG关系保持不变，且新供体集合包含旧集合。

## 统一记号与真实实现

对某个外折训练背景，令`D_g`为与基因g有关联的**不同合格供体疾病**集合，`m_g=|D_g|`。每个疾病的直接HPO集合扩展祖先后得到`A_d`，其向量为`v_d(h)=IC(h)×1[h∈A_d]`；查询同样构造`v_q`。供体相似度`s_d`是两个向量的L2归一化余弦，零范数得到0。

依据：`src/cardio_mechanism_system/shared_supervision.py:286`构造查询与相似度；`:491`以疾病/基因集合建立关系和HPO并集；`:502`归一化疾病谱；`:510`归一化基因并集谱；`:525`返回`disease_gene.sum(axis=0)`作为`gene_degree`。这里的度是**供体疾病数，不是PPI节点度或全异质图度**。

| 特征 | 源码中的精确聚合 | 固定IC下增加供体的行为 |
| --- | --- | --- |
| `semantic_max` | `max(s_d, d∈D_g)`；无供体为0 | 不下降；新增更相似供体才增加 |
| `semantic_top5_mean` | 最高`min(5,m_g)`个`s_d`之和，除以`min(max(m_g,1),5)` | 旧`m_g<5`时可下降；旧`m_g≥5`时不下降 |
| `semantic_weighted_sum` | `sum(s_d)/max(m_g,1)` | 可升可降；实际是供体余弦的**算术平均** |
| `ancestor_profile_cosine` | `cos(v_q, IC×1[h∈∪A_d])` | HPO并集增大改变范数，可升可降 |
| `direct_query_fraction` | 基因直接HPO并集覆盖的直接查询HPO数，除以有效查询HPO数 | 查询固定时不下降 |
| `direct_ic_fraction` | 被覆盖直接查询HPO的IC之和，除以全部直接查询HPO的IC之和 | IC和查询固定时不下降；重算IC后无此保证 |
| `degree_corrected_support` | `semantic_max/log2(2+m_g)` | 最大相似度不变而供体数增加时下降 |
| `C0_normalized` | 该基因原始C0值除以该查询的所有基因最大C0值 | 无供体扩充单调保证；查询内正比例缩放本身不改变C0排序 |

特征计算位置依次为`shared_supervision.py:303`、`:314`、`:315`、`:316`、`:317`、`:319`、`:321`、`:323`；最终在`:324`组合，`:328`裁到[0,1]。`semantic_weighted_sum`没有额外的来源置信度或表型频率加权；IC已经进入余弦向量，不能把字段名理解成多来源加权和。

## 为什么有些分数会降低

- **均值分母**：原只有一个相似度0.8的供体，新增相似度0.1的合法供体，top5均值和全供体均值都从0.8变为0.45。最高相似度仍为0.8。当原供体数已经达到5，top5分母固定为5，新增供体不能挤走更高分项使其下降。
- **并集范数**：查询向量为(1,0)，原基因HPO并集向量为(1,0)，新增与查询不重叠的HPO后变为(1,1)，余弦从1变为`1/√2`。这是归一化后的特征变化，不能据此把真实新增表型认定为错误记录。
- **供体数惩罚**：最大相似度0.8不变，`m_g=1→2`时度校正分从`0.8/log2(3)≈0.5047`变为`0.8/log2(4)=0.4`。
- **排名竞争**：即使固定IC下阳性自己的max没有降低，新增其他基因供体仍可能提高竞争基因分数，使阳性排名下降。得分单调不保证MRR、Hit或Recall单调。

同一疾病–基因关系的重复原始行在构图前去重；直接HPO按集合合并、频率取同疾病同HPO最大值。因此，完全重复的原始source行不会自动增加`m_g`。**不同疾病ID**下的相同表型谱仍是不同供体：固定IC时不改变max或HPO并集，但可改变均值、top5和供体数惩罚。这两种重复不能混为一谈。

## 已有数据中分母变化的范围

只读取`qualified_positive_pairs.parquet`和D0/D1三个`outer_*/validation_background/allowed_diseases.parquet`，按基因统计不同疾病数；D0为`shared_supervision_20261124_v4`，D1为`expanded_donor_supervision_20261124_v1`。

| 外折 | D0供体数 | D1供体数 | 供体数增加的基因 | 旧m在1–4且增加 | 旧m≥5且增加 | 新获供体基因 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1555 | 5232 | 2880 | 300 | 1 | 2579 |
| 1 | 1555 | 5232 | 2880 | 305 | 0 | 2575 |
| 2 | 1556 | 5233 | 2880 | 289 | 1 | 2590 |

这些是**发生聚合分母变化的基因数**，不是实际下降的分数数量，也不是下降的疾病数。它们说明这一机制确实可能触及旧支持基因，但本审阅没有逐查询重算其top5、均值或并集余弦，不能量化这些机制分别造成了多少MRR变化。

## IC和C0必须单独解释

`src/phenotype_network_v0/data/fold_builder.py:243`按训练疾病计算`IC(h)=-log((n_h+1)/(N+1))`。扩充训练背景会同时改变`N`与各`n_h`，因此IC、查询方向、旧供体方向及其范数都可能变化。最大值的单调性仅适用于固定IC的供体扩充；真实D0I0→D1I1结果不能直接套用。

投影公式在`fold_builder.py:276`至`:309`：同疾病同HPO频率取最大值、DG去重后，每个疾病对边(h,g)贡献`frequency(h,d)×IC(h)/(|H_d|×|G_d|)`，再跨疾病求和，取`log1p`、0.99分位裁剪和全局最大值缩放。改变同疾病HPO数或基因数、相对频率、IC及裁剪阈值，均可改变相对边权；不能仅依据max语义断言投影单调。

还需区分可抵消与不可抵消的归一化：`src/phenotype_network_v0/graph/graph_builder.py:135`先逐关系行归一化并按可用关系预算组合；`src/cardio_mechanism_system/joint_model.py:33`对称化，再于`:46`按加权度行归一化。**若只是整张关系矩阵统一乘同一正数，该全局因子会在关系行归一化中抵消**，所以不能把投影“除以全局最大值”单独认作C0退步原因。分位裁剪、非线性变换、相对邻接分布及新邻居不具有这种简单抵消性。C0采用持续正HPO边界，其他HPO仍自由更新，也不是只在PPI层传播。

## 可以和不可以据此归因

本审阅证明八特征中若干聚合公式允许合法供体增加后降分，且部分旧支持基因确实经历了分母变化。它没有证明这些因素造成了某个实际指标差值，也没有据此筛除来源或重训权重。

历史八特征线性排序使用`shared_supervision.py:729`的`features @ weights`，因而会受到这些特征和拟合系数变化影响。**本轮固定语义单因素及排序补充采用max语义，未使用top5、供体均值或基因并集余弦来生成semantic_max**；这些机制不能拿来解释本轮max-only来源对照的指标变化。本轮P1四臂对max的供体/IC解释、C0图层影响、历史多特征排序的变化应分别报告。


## audit：完整分支结果

# P0：逐阳性证据缺口审计

本轮只诊断，不添加测试答案、不改变模型。

完整2379对阳性、2333疾病；有效投影支持703阳性对，
对应684疾病，仍无投影阳性支持1649疾病。

## 阳性对主因（互斥）

```csv
main_reason,positive_weight_projection,positive_pairs,diseases,genes

no_other_source_disease_gene_assertion,False,1118,1113,1118

other_assertions_not_qualified_mendelian,False,393,393,393

other_donors_all_current_query_family_ancestor_embargoed,False,162,159,78

other_donors_without_reliable_mondo_root_path,False,2,2,2

outside_registered_candidate_universe,False,1,1,1

positive_projection_and_query_semantic_support,True,703,684,515
```

## 疾病分层主因

```csv
coverage_stratum,missing_main_reason,diseases,positive_pairs,full_graph_reachable_positive_pairs

newly_supported,all_positive_pairs_projected,388,394,394

newly_supported,mixed_missing_causes,1,3,3

newly_supported,no_other_source_disease_gene_assertion,4,10,10

newly_supported,other_assertions_not_qualified_mendelian,1,3,3

newly_supported,other_donors_all_current_query_family_ancestor_embargoed,1,2,2

newly_supported,outside_registered_candidate_universe,1,2,1

previously_supported,all_positive_pairs_projected,283,291,291

previously_supported,mixed_missing_causes,1,6,5

previously_supported,no_other_source_disease_gene_assertion,2,5,5

previously_supported,other_donors_all_current_query_family_ancestor_embargoed,2,5,5

still_unsupported,mixed_missing_causes,4,9,9

still_unsupported,no_other_source_disease_gene_assertion,1104,1106,1035

still_unsupported,other_assertions_not_qualified_mendelian,388,388,378

still_unsupported,other_donors_all_current_query_family_ancestor_embargoed,151,153,151

still_unsupported,other_donors_without_reliable_mondo_root_path,2,2,2
```

每条阳性都保留其他源断言、资格、表型、原五折范围、MONDO根路径、当前家族/祖先禁用、正权投影、实际供体语义相似等链条。
donor_evidence_trace保留原始疾病/基因ID、来源表与行号。真实查询自己的答案只作来源诊断，永远不算其他可用供体。

“无投影阳性”并非“查询没有相似供体”。query_maximum_allowed_donor_similarity可来自错误基因供体；
这些使用阳性的缺口分层只用于解释和事后分层报告，不能在预测时用作路由条件。

PPI/分子可达性指从直接查询投影的起点出发；全异质图可达性另包含自由传播的非输入HPO。
连通可达是拓扑上限，不等于在有限收敛容差下的分数或生物效应。
独立重建的逐查询正例语义支持与旧特征精确复现；完整图可达范围包含所有冻结C0正分阳性。

原始家族隔离造成的缺口不能用镜像知识库绕回训练。候选外阳性保留分母与审计；本轮不是新增独立验证。

## ranking：完整分支结果

# IC/供体反事实与有限排序修复

运行：`evidence_resolution_ranking_20261124_v1`。

两候选在重算前冻结：C0Top500内部语义重排、固定等权RRF(k=60)。零参数，原3外折/9内折与供体/IC/图不变；每外折只由其内层选择，最后全部内层锁定后再跑451回顾。没有用真实阳性覆盖路由，没有训练门控，没有增加第三候选。

Top500内部重排为完整候选的序位值，不是生物支持强度；RRF对语义或C0零分不给该通道贡献。两候选均完整保留候选，历史缺图基因的基础通道为零，两个候选口径各自融合，不把全候选融合序位误映射到旧候选。

## 2×2供体与IC诊断

```csv
arm,coverage_stratum,diseases,mrr,hit_at_10,hit_at_20,recall_at_500,median_first_positive_rank

D0I0,newly_supported,396,0.00020332787252708446,0.0,0.0,0.0,6259.0

D0I0,previously_supported,288,0.15391785003185302,0.2604166666666667,0.3333333333333333,0.8489583333333334,57.5

D0I0,still_unsupported,1649,0.0001597969256599598,0.0,0.0,0.0,9054.0

D0I1,newly_supported,396,0.00020222226510422953,0.0,0.0,0.0,6259.0

D0I1,previously_supported,288,0.1634099348685189,0.2777777777777778,0.3368055555555556,0.8420138888888888,57.5

D0I1,still_unsupported,1649,0.00015971564238051803,0.0,0.0,0.0,9054.0

D1I0,newly_supported,396,0.09089853225166232,0.17676767676767677,0.2297979797979798,0.6458333333333334,202.0

D1I0,previously_supported,288,0.12844465797227098,0.22569444444444445,0.2743055555555556,0.7586805555555556,78.0

D1I0,still_unsupported,1649,0.00011175898616898622,0.0,0.0,0.0,10070.0

D1I1,newly_supported,396,0.0885464354743052,0.18181818181818182,0.22474747474747475,0.6332070707070707,201.5

D1I1,previously_supported,288,0.133442496399946,0.2326388888888889,0.2916666666666667,0.765625,80.0

D1I1,still_unsupported,1649,0.0001117180741800885,0.0,0.0,0.0,10070.0
```

## 真实三折开发

```csv
method,diseases,mrr,hit_at_10,hit_at_20,recall_at_500,median_first_positive_rank

C0,2333,0.009654934794109985,0.018002571795970854,0.03257608229747107,0.2593941991713102,2517.0

C0_top500_semantic,2333,0.03249060465670336,0.05957993999142735,0.0745820831547364,0.2593941991713102,2517.0

RRF_60,2333,0.025975474325063152,0.05015002143163309,0.0690098585512216,0.2572867552507501,3819.0

inner_selected_rule,2333,0.03249060465670336,0.05957993999142735,0.0745820831547364,0.2593941991713102,2517.0

semantic_max,2333,0.03158167617459592,0.05957993999142735,0.07415345049292756,0.20199314187741105,7317.0
```

## 锁定后451疾病两候选口径

```csv
candidate_scope,method,diseases,mrr,hit_at_10,hit_at_20,recall_at_500,median_first_positive_rank

expanded_65692,C0,451,0.006278041063056769,0.017738359201773836,0.028824833702882482,0.2279876627437603,1802.0

expanded_65692,C0_top500_semantic,451,0.031063396048504804,0.08425720620842572,0.11751662971175167,0.2279876627437603,1802.0

expanded_65692,RRF_60,451,0.02815373422967212,0.06430155210643015,0.10864745011086474,0.2339231906305077,2579.0

expanded_65692,inner_selected_rule,451,0.031063396048504804,0.08425720620842572,0.11751662971175167,0.2279876627437603,1802.0

expanded_65692,semantic_max,451,0.03112988047186524,0.08869179600886919,0.12195121951219512,0.23907840127352323,5600.0

original_16606,C0,451,0.016841134160076283,0.03325942350332594,0.06430155210643015,0.2451716982204787,1626.0

original_16606,C0_top500_semantic,451,0.031044142767508706,0.08425720620842572,0.1197339246119734,0.2451716982204787,1626.0

original_16606,RRF_60,451,0.031033451266219134,0.07095343680709534,0.11529933481152993,0.2447140258115868,2254.0

original_16606,inner_selected_rule,451,0.031044142767508706,0.08425720620842572,0.1197339246119734,0.2451716982204787,1626.0

original_16606,semantic_max,451,0.03137343101295648,0.09090909090909091,0.12195121951219512,0.23612200807322759,5088.0
```

## 家族描述重采样

```csv
comparator,metric,difference,ci_low,ci_high,bootstrap_draws,family_groups,seed,retrospective_development_only

semantic_max,mrr,0.0009089284821074397,-0.0006461337700171631,0.0024243143909246498,1000,1916,20261124,True

C0,mrr,0.022835669862593368,0.01823627252159096,0.02791360854171969,1000,1916,20261124,True
```

## 决策与范围

状态：`no_supported_default_upgrade`。默认C0保持。
原有288、新增396、仍缺1649分层只用于诊断；1,649不等于没有所有背景知识。2×2实验比较供体最大语义，不能以此直接解释C0投影归一化或其他特征分母。
候选并集使用实际大小，oracle上限使用标签仅作诊断，不称Recall@500或可部署模型。旧开发和451均已暴露，本轮是回顾开发，不能视为新增独立验证。
没有读取Emmer/Goedeke功能标签，没有由疾病指标推导功能、模块或临床改善。IC四臂不因已见外折结果直接成为新默认，进一步IC修复需要独立冻结训练参考定义。

## qualification：完整分支结果

# 公开来源增量、机制对照资格与验证角色

运行：`evidence_resolution_qualification_20261124_v1`。

## 来源资格

已有来源的可靠断言相对当前共享输入核对，保留原分类与出处；ClinGen等合格断言仅作来源特定的背景证据，不静默改写为MENDELIAN开发标签。所谓增量是进入本轮共享背景的增量，不是新发现生物学知识或新独立验证。

```csv
source,kind,input_records,source_eligible_rows,unique_eligible_pairs,output_records,output_unique_pairs,removed_records,unresolved_identifiers

Orphadata_DG,gene,8503,6427,6397,65,65,8438,496

Orphadata_HPO,phenotype,116664,114816,114753,658,658,116006,849

ClinGen,gene,3707,2847,2813,89,89,3618,22

G2P_cardiac,gene,179,79,70,0,0,179,3

G2P_cardiac_HPO,phenotype,514,297,297,4,4,510,198

HiPhive_DG,gene,14047,11734,9524,2,2,14045,618

HiPhive_HPO,phenotype,269490,248361,230125,0,0,269490,2374
```

```json
{
  "after_supported_diseases": 709,
  "before_supported_diseases": 684,
  "development_labels_changed": false,
  "lost_supported_diseases": 0,
  "newly_supported_diseases": 25,
  "positive_support_gate": true,
  "qualified_donor_universe": 6041,
  "source_specific_background_evidence_not_mendelian_relabelling": true,
  "source_unique_gene_increments": 153,
  "source_unique_hpo_increments": 662
}
```

## 条件随机池可行性

保持原SD2、0.95与中位距离2.5门槛，128/16/999各角色作固定有限池有放回MC抽样，分别报告draw、唯一profile、重复和有效覆盖。细分语义锚点有DAG重叠时先合并整簇再分角色；只依据本体和图描述量，不查看模块q或功能命中。保留同代谢大类，排除目标等价、祖先及后代。

```csv
query,role,requested_profiles,available_terms,available_fine_clusters,generated_draws,unique_profiles,repeated_profiles,effective_sampled_profile_count,fraction_within_component_limit,median_distance,passes_matching,outcome_labels_used,formal_nulls_run

lipid,calibration,128,237,1,128,99,29,84.45360824742268,0.3125,3.6804185459722065,False,False,False

lipid,development,16,82,1,16,13,3,11.636363636363637,0.25,3.878679450238729,False,False,False

lipid,evaluation,999,901,92,999,607,392,476.3727923627685,0.4184184184184184,3.4695016212505676,False,False,False

urate,calibration,128,237,1,128,99,29,83.59183673469387,0.2734375,3.6640656438935038,False,False,False

urate,development,16,82,1,16,10,6,8.533333333333333,0.25,3.652854151956541,False,False,False

urate,evaluation,999,901,92,999,603,396,469.2059238363893,0.4074074074074074,3.4889384045619107,False,False,False

inflammation,calibration,128,237,1,128,105,23,91.02222222222223,0.1015625,4.934980530915445,False,False,False

inflammation,development,16,82,1,16,15,1,14.222222222222221,0.0,4.871557733246254,False,False,False

inflammation,evaluation,999,901,92,999,604,395,468.76514795678725,0.2132132132132132,4.629689711666023,False,False,False

lipid_inflammation,calibration,128,237,1,128,128,0,128.0,0.046875,4.934032803714599,False,False,False

lipid_inflammation,development,16,82,1,16,16,0,16.0,0.0,4.9316563084414895,False,False,False

lipid_inflammation,evaluation,999,901,92,999,999,0,999.0,0.09309309309309309,4.640808731215537,False,False,False
```

```json
{
  "biological_outcomes_used": false,
  "clinical_data_required": false,
  "conditional_profile_gate": {
    "inflammation": false,
    "lipid": false,
    "lipid_inflammation": false,
    "urate": false
  },
  "formal_nulls_run": 0,
  "full_propagation_module_detection_control_completed": false,
  "input_matching_feasible": false,
  "new_mechanism_fit_allowed": false,
  "old_new_p_values_not_comparable": true,
  "statistical_selfcheck": true,
  "stop_reason": "no_query_has_complete_role_separated_unique_matched_null_population",
  "zero_hypothesis": "same_broad_metabolic_root_with_fine_cluster_separated_roles"
}
```

有放回MC重复是合法抽样，但不能声称999个draw就是999个独立生物学profile；不以唯一数少于999单独停止，也不降低匹配门槛。新条件零假设与旧跨语义族零假设不同，不比较新旧p/q来声称算法提高。

## 验证与解释

合成注入信号及无信号控制只验证统计流程；不构成生物学验证。既有Emmer/Goedeke与其他已查看的资料仅开发复核。血清LDL-C、细胞摄取和斑块IVUS端点独立登记；无同人数据不伪造临床精度。默认不变，新增独立验证0。

## source_requalification：资格补充对照

# 可靠来源重新资格：固定语义补充结果

## 修复内容

代码审阅发现原净增量分支按raw共享DG扣重，但真实背景只有qualified DG；本补充按实际qualified背景扣重，恢复有可靠来源合同支持的关系。原运行保持封存；此项不是根据451结果选择的模型或来源。表型沿用已封存背景，方法仍为原IC加权祖先余弦加最大供体，不训练新权重。来源等级不改写为MENDELIAN，开发标签不变。

## 来源资格与范围

```json
{
  "after_supported_diseases": 865,
  "before_supported_diseases": 684,
  "development_labels_changed": false,
  "phenotype_background_unchanged_from_sealed_increment": true,
  "positive_support_gate": true,
  "qualified_donor_universe": 6705,
  "sealed_increment_supported_diseases": 709,
  "source_assertion_rows": 4851,
  "source_specific_background_not_mendelian_relabelling": true,
  "source_unique_gene_increments": 2646,
  "total_qualified_background_pairs": 9255
}
```

```csv
source,input_records,output_records,output_unique_pairs,restored_raw_shared_rows,removed_records,unresolved_identifiers

Orphadata_DG,8503,2480,2462,2480,6023,496

ClinGen,3707,139,138,139,3568,22

G2P_cardiac,179,0,0,0,179,3

HiPhive_DG,14047,2232,2215,2232,11815,618
```

全部来源疾病重建MONDO祖先闭包，并执行原五折共同范围、原embargo、451禁入及每外折当前查询/家族/祖先/锚点后代禁入。原始和拒绝断言保留逐行审计。

## 完整绝对指标（三版本）

frozen_expanded为原扩充基线；sealed_raw_pair_increment为已封存153对净增量分支；source_requalification为本补充。回顾451仍为已暴露数据，不能称独立验证。

```csv
version,stage,candidate_scope,method,diseases,positive_genes,outside_candidate_positives,mrr,hit_at_10,hit_at_20,recall_at_500,median_first_positive_rank

frozen_expanded,development,expanded_65692,semantic_max,2333,2379,1,0.03158167617459592,0.05957993999142735,0.07415345049292756,0.20199314187741105,7317.0

frozen_expanded,retrospective_exposed_benchmark,expanded_65692,semantic_max,451,569,1,0.03112988047186524,0.08869179600886919,0.12195121951219512,0.23907840127352323,5600.0

frozen_expanded,retrospective_exposed_benchmark,original_16606,semantic_max,451,569,16,0.03137343101295648,0.09090909090909091,0.12195121951219512,0.23612200807322759,5088.0

sealed_raw_pair_increment,development,expanded_65692,semantic_max,2333,2379,1,0.032261582711188876,0.060437205315045005,0.07801114444920702,0.21185169309901414,7186.0

sealed_raw_pair_increment,retrospective_exposed_benchmark,expanded_65692,semantic_max,451,569,1,0.03122075730088369,0.09090909090909091,0.12416851441241686,0.23704588094831996,5617.0

sealed_raw_pair_increment,retrospective_exposed_benchmark,original_16606,semantic_max,451,569,16,0.03146371636030324,0.09312638580931264,0.12416851441241686,0.23630678264824606,5099.0

source_requalification,development,expanded_65692,semantic_max,2333,2379,1,0.039792546634608815,0.07415345049292756,0.09858551221603086,0.2714316330904415,6518.0

source_requalification,retrospective_exposed_benchmark,expanded_65692,semantic_max,451,569,1,0.03706782899266077,0.08869179600886919,0.1352549889135255,0.2741301381545284,4996.0

source_requalification,retrospective_exposed_benchmark,original_16606,semantic_max,451,569,16,0.037113515397171754,0.09534368070953436,0.1352549889135255,0.2729475808744102,4690.0
```

## 原288/396/1649分层

仅依据原冻结分层描述和验收，不作部署路由。

```csv
version,coverage_stratum,diseases,positive_genes,outside_candidate_positives,mrr,hit_at_10,hit_at_20,recall_at_500,median_first_positive_rank

frozen_expanded,newly_supported,396,414,1,0.0885464354743052,0.18181818181818182,0.22474747474747475,0.6332070707070707,201.5

frozen_expanded,previously_supported,288,307,0,0.133442496399946,0.2326388888888889,0.2916666666666667,0.765625,80.0

frozen_expanded,still_unsupported,1649,1658,0,0.0001117180741800885,0.0,0.0,0.0,10070.0

sealed_raw_pair_increment,newly_supported,396,414,1,0.08875476180541202,0.18181818181818182,0.22727272727272727,0.6357323232323232,200.0

sealed_raw_pair_increment,previously_supported,288,307,0,0.13283832658874387,0.22569444444444445,0.2951388888888889,0.765625,83.0

sealed_raw_pair_increment,still_unsupported,1649,1658,0,0.001129138103518654,0.002425712553062462,0.004244996967859308,0.013341419041843541,9987.0

source_requalification,newly_supported,396,414,1,0.09405896622000082,0.17424242424242425,0.23484848484848486,0.6748737373737373,172.0

source_requalification,previously_supported,288,307,0,0.13319473576399707,0.2361111111111111,0.3020833333333333,0.7690972222222222,77.0

source_requalification,still_unsupported,1649,1658,0,0.01044789373886651,0.021831412977562158,0.030321406913280776,0.08762886597938144,9487.0
```

## 预登记验收与决定

```csv
gate,reference,observed,passed

overall_mrr,0.03158167617459592,0.039792546634608815,True

overall_hit_at_20,0.07415345049292756,0.09858551221603086,True

overall_recall_at_500,0.20199314187741105,0.2714316330904415,True

previously_supported_mrr_noninferiority,0.133442496399946,0.13319473576399707,False

newly_supported_mrr_noninferiority,0.0885464354743052,0.09405896622000082,True
```

```json
{
  "absolute_comparison": [
    {
      "candidate_scope": "expanded_65692",
      "diseases": 2333,
      "hit_at_10": 0.05957993999142735,
      "hit_at_20": 0.07415345049292756,
      "median_first_positive_rank": 7317.0,
      "method": "semantic_max",
      "mrr": 0.03158167617459592,
      "outside_candidate_positives": 1,
      "positive_genes": 2379,
      "recall_at_500": 0.20199314187741105,
      "stage": "development",
      "version": "frozen_expanded"
    },
    {
      "candidate_scope": "expanded_65692",
      "diseases": 451,
      "hit_at_10": 0.08869179600886919,
      "hit_at_20": 0.12195121951219512,
      "median_first_positive_rank": 5600.0,
      "method": "semantic_max",
      "mrr": 0.03112988047186524,
      "outside_candidate_positives": 1,
      "positive_genes": 569,
      "recall_at_500": 0.23907840127352323,
      "stage": "retrospective_exposed_benchmark",
      "version": "frozen_expanded"
    },
    {
      "candidate_scope": "original_16606",
      "diseases": 451,
      "hit_at_10": 0.09090909090909091,
      "hit_at_20": 0.12195121951219512,
      "median_first_positive_rank": 5088.0,
      "method": "semantic_max",
      "mrr": 0.03137343101295648,
      "outside_candidate_positives": 16,
      "positive_genes": 569,
      "recall_at_500": 0.23612200807322759,
      "stage": "retrospective_exposed_benchmark",
      "version": "frozen_expanded"
    },
    {
      "candidate_scope": "expanded_65692",
      "diseases": 2333,
      "hit_at_10": 0.060437205315045005,
      "hit_at_20": 0.07801114444920702,
      "median_first_positive_rank": 7186.0,
      "method": "semantic_max",
      "mrr": 0.032261582711188876,
      "outside_candidate_positives": 1,
      "positive_genes": 2379,
      "recall_at_500": 0.21185169309901414,
      "stage": "development",
      "version": "sealed_raw_pair_increment"
    },
    {
      "candidate_scope": "expanded_65692",
      "diseases": 451,
      "hit_at_10": 0.09090909090909091,
      "hit_at_20": 0.12416851441241686,
      "median_first_positive_rank": 5617.0,
      "method": "semantic_max",
      "mrr": 0.03122075730088369,
      "outside_candidate_positives": 1,
      "positive_genes": 569,
      "recall_at_500": 0.23704588094831996,
      "stage": "retrospective_exposed_benchmark",
      "version": "sealed_raw_pair_increment"
    },
    {
      "candidate_scope": "original_16606",
      "diseases": 451,
      "hit_at_10": 0.09312638580931264,
      "hit_at_20": 0.12416851441241686,
      "median_first_positive_rank": 5099.0,
      "method": "semantic_max",
      "mrr": 0.03146371636030324,
      "outside_candidate_positives": 16,
      "positive_genes": 569,
      "recall_at_500": 0.23630678264824606,
      "stage": "retrospective_exposed_benchmark",
      "version": "sealed_raw_pair_increment"
    },
    {
      "candidate_scope": "expanded_65692",
      "diseases": 2333,
      "hit_at_10": 0.07415345049292756,
      "hit_at_20": 0.09858551221603086,
      "median_first_positive_rank": 6518.0,
      "method": "semantic_max",
      "mrr": 0.039792546634608815,
      "outside_candidate_positives": 1,
      "positive_genes": 2379,
      "recall_at_500": 0.2714316330904415,
      "stage": "development",
      "version": "source_requalification"
    },
    {
      "candidate_scope": "expanded_65692",
      "diseases": 451,
      "hit_at_10": 0.08869179600886919,
      "hit_at_20": 0.1352549889135255,
      "median_first_positive_rank": 4996.0,
      "method": "semantic_max",
      "mrr": 0.03706782899266077,
      "outside_candidate_positives": 1,
      "positive_genes": 569,
      "recall_at_500": 0.2741301381545284,
      "stage": "retrospective_exposed_benchmark",
      "version": "source_requalification"
    },
    {
      "candidate_scope": "original_16606",
      "diseases": 451,
      "hit_at_10": 0.09534368070953436,
      "hit_at_20": 0.1352549889135255,
      "median_first_positive_rank": 4690.0,
      "method": "semantic_max",
      "mrr": 0.037113515397171754,
      "outside_candidate_positives": 16,
      "positive_genes": 569,
      "recall_at_500": 0.2729475808744102,
      "stage": "retrospective_exposed_benchmark",
      "version": "source_requalification"
    }
  ],
  "acceptance_gates": [
    {
      "gate": "overall_mrr",
      "observed": 0.039792546634608815,
      "passed": true,
      "reference": 0.03158167617459592
    },
    {
      "gate": "overall_hit_at_20",
      "observed": 0.09858551221603086,
      "passed": true,
      "reference": 0.07415345049292756
    },
    {
      "gate": "overall_recall_at_500",
      "observed": 0.2714316330904415,
      "passed": true,
      "reference": 0.20199314187741105
    },
    {
      "gate": "previously_supported_mrr_noninferiority",
      "observed": 0.13319473576399707,
      "passed": false,
      "reference": 0.133442496399946
    },
    {
      "gate": "newly_supported_mrr_noninferiority",
      "observed": 0.09405896622000082,
      "passed": true,
      "reference": 0.0885464354743052
    }
  ],
  "additional_method_or_source_search": false,
  "baseline_reproduction_exact": true,
  "default_background_eligible": false,
  "default_changed": false,
  "development_labels_changed": false,
  "independent_validation_added": 0,
  "reason": "preregistered_data_noninferiority_gate_failed",
  "source_scope_complete": true,
  "status": "complete_fixed_semantic_requalification_comparison",
  "stratum_comparison": [
    {
      "coverage_stratum": "newly_supported",
      "diseases": 396,
      "hit_at_10": 0.18181818181818182,
      "hit_at_20": 0.22474747474747475,
      "median_first_positive_rank": 201.5,
      "mrr": 0.0885464354743052,
      "outside_candidate_positives": 1,
      "positive_genes": 414,
      "recall_at_500": 0.6332070707070707,
      "version": "frozen_expanded"
    },
    {
      "coverage_stratum": "previously_supported",
      "diseases": 288,
      "hit_at_10": 0.2326388888888889,
      "hit_at_20": 0.2916666666666667,
      "median_first_positive_rank": 80.0,
      "mrr": 0.133442496399946,
      "outside_candidate_positives": 0,
      "positive_genes": 307,
      "recall_at_500": 0.765625,
      "version": "frozen_expanded"
    },
    {
      "coverage_stratum": "still_unsupported",
      "diseases": 1649,
      "hit_at_10": 0.0,
      "hit_at_20": 0.0,
      "median_first_positive_rank": 10070.0,
      "mrr": 0.0001117180741800885,
      "outside_candidate_positives": 0,
      "positive_genes": 1658,
      "recall_at_500": 0.0,
      "version": "frozen_expanded"
    },
    {
      "coverage_stratum": "newly_supported",
      "diseases": 396,
      "hit_at_10": 0.18181818181818182,
      "hit_at_20": 0.22727272727272727,
      "median_first_positive_rank": 200.0,
      "mrr": 0.08875476180541202,
      "outside_candidate_positives": 1,
      "positive_genes": 414,
      "recall_at_500": 0.6357323232323232,
      "version": "sealed_raw_pair_increment"
    },
    {
      "coverage_stratum": "previously_supported",
      "diseases": 288,
      "hit_at_10": 0.22569444444444445,
      "hit_at_20": 0.2951388888888889,
      "median_first_positive_rank": 83.0,
      "mrr": 0.13283832658874387,
      "outside_candidate_positives": 0,
      "positive_genes": 307,
      "recall_at_500": 0.765625,
      "version": "sealed_raw_pair_increment"
    },
    {
      "coverage_stratum": "still_unsupported",
      "diseases": 1649,
      "hit_at_10": 0.002425712553062462,
      "hit_at_20": 0.004244996967859308,
      "median_first_positive_rank": 9987.0,
      "mrr": 0.001129138103518654,
      "outside_candidate_positives": 0,
      "positive_genes": 1658,
      "recall_at_500": 0.013341419041843541,
      "version": "sealed_raw_pair_increment"
    },
    {
      "coverage_stratum": "newly_supported",
      "diseases": 396,
      "hit_at_10": 0.17424242424242425,
      "hit_at_20": 0.23484848484848486,
      "median_first_positive_rank": 172.0,
      "mrr": 0.09405896622000082,
      "outside_candidate_positives": 1,
      "positive_genes": 414,
      "recall_at_500": 0.6748737373737373,
      "version": "source_requalification"
    },
    {
      "coverage_stratum": "previously_supported",
      "diseases": 288,
      "hit_at_10": 0.2361111111111111,
      "hit_at_20": 0.3020833333333333,
      "median_first_positive_rank": 77.0,
      "mrr": 0.13319473576399707,
      "outside_candidate_positives": 0,
      "positive_genes": 307,
      "recall_at_500": 0.7690972222222222,
      "version": "source_requalification"
    },
    {
      "coverage_stratum": "still_unsupported",
      "diseases": 1649,
      "hit_at_10": 0.021831412977562158,
      "hit_at_20": 0.030321406913280776,
      "median_first_positive_rank": 9487.0,
      "mrr": 0.01044789373886651,
      "outside_candidate_positives": 0,
      "positive_genes": 1658,
      "recall_at_500": 0.08762886597938144,
      "version": "source_requalification"
    }
  ]
}
```

新增来源仅为进入合格背景的证据，不是新增生物学发现；本补充独立验证新增0，不证明因果，也不完成机制研究部分。不追加其他数据或模型搜索。


## 固定拓扑控制

# 固定拓扑统计能力检查

使用实际C0稀疏传播、Leiden完整重选和选择后最大统计。三个固定case为植入局部信号、公共枢纽、超大公共模块；199次有放回Monte Carlo抽样不冒充199个独立生物profile。

```csv
case,nodes,genes,observed_modules,observed_maximum,p_value,planted_core_jaccard,null_draws,unique_null_profiles,null_sampling,repeated_draws_not_independent_biological_profiles,gene_prediction_symmetry_error,oversized_rejections,converged,boundary_error,maximum_residual,passed,synthetic_only,biological_validation

planted_local_signal,96,32,2,1.317274258755045,0.005,1.0,199,59,independent_with_replacement_from_63_fixed_HPO_profiles,True,0.5381852168753559,0,True,0.0,6.19232781370882e-11,True,True,False

shared_hub,96,32,1,0.07490769811759519,0.565,0.1875,199,59,independent_with_replacement_from_63_fixed_HPO_profiles,True,5.551115123125783e-17,0,True,0.0,5.763187496676814e-11,True,True,False

oversized_common_module,224,160,0,0.0,1.0,0.0,199,59,independent_with_replacement_from_63_fixed_HPO_profiles,True,2.949029909160572e-17,1,True,0.0,5.307682418576043e-11,True,True,False

```

仅验证这一组合流程在受控合成图中的行为，不证明真实画像可交换或具有生物机制，也不替代真实匹配池资格。

