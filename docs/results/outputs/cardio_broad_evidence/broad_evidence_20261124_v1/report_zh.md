# 条件证据与全疾病背景收束：实测结果

运行：`broad_evidence_20261124_v1`。原C0默认保留。

## 做了什么

整理全部功能事实、条件/来源族、质控未知与命中缺口；重审已有全疾病范围；新增独立目录的Complex Portal背景试验；准备五折共同隔离的全疾病预训练输入（未训练模型）。

新增复合体原始文件取得=True，字节=5362905。原始记录=2533，合格复合体=816，任务收束复合体=39。

主通道只接受人类物理实验证据、PMID引文、唯一HGNC映射；整个排除与功能论文引文重叠的复合体。原GO/BioGRID/GTEx外部资产未回流。复合体背景不等于直接LDL功能证据，原图数据库间来源重叠仍未知。

## 主终点绝对结果

脂质HPO输入，完整实测背景：Emmer19,353/75命中；Goedeke19,322/314降低命中。无功能种子，不与11月21日移除已输入种子的诊断AP比较。

| 终点 | 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LDL_rich/any | C0 | 0.01337812 | 2 | 2 | 3 | 9 | 0.120000 | 6.0 | 9712.0 |
| LDL_rich/any | C0_complex_all | 0.01335451 | 2 | 2 | 3 | 9 | 0.120000 | 6.0 | 10002.0 |
| LDL_rich/any | C0_complex_task | 0.01332850 | 2 | 2 | 3 | 9 | 0.120000 | 6.0 | 9743.0 |
| goedeke2021/decrease | C0 | 0.01928292 | 1 | 1 | 2 | 13 | 0.041401 | 7.0 | 8902.0 |
| goedeke2021/decrease | C0_complex_all | 0.01931005 | 1 | 1 | 2 | 13 | 0.041401 | 7.0 | 8866.0 |
| goedeke2021/decrease | C0_complex_task | 0.01926005 | 1 | 1 | 2 | 13 | 0.041401 | 7.0 | 8868.0 |

所有5研究、13条件、两个输入与各作者方向完整指标见functional_metrics.csv；连续终点见continuous_metrics.csv，不改造二元标签。没有根据最好研究调权重，没有新独立验证。

## 复合体去留与覆盖

| 原因 | 记录数 |
| --- | ---: |
| not_physical_experimental_evidence | 1376 |
| included | 816 |
| unresolved_participant | 160 |
| fewer_than_two_distinct_genes | 124 |
| no_resolvable_PMID_reference | 57 |

| 终点 | 命中 | 原孤立 | 新复合体覆盖 | 收束后覆盖 | 原孤立获新连接 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LDL_rich | 75 | 0 | 16 | 1 | 0 |
| goedeke2021 | 314 | 53 | 21 | 2 | 0 |

## 全疾病已有范围

以下计数是已有来源重新审计，不算新增疾病。

| 指标 | 数量 |
| --- | ---: |
| phenotype_source_input_rows | 280138 |
| gene_source_input_rows | 15517 |
| phenotype_source_retained_rows | 280138 |
| gene_source_retained_rows | 15517 |
| phenotype_source_diseases | 10608 |
| gene_source_diseases | 8370 |
| all_source_diseases | 11358 |
| diseases_with_both_source_types | 7620 |
| source_HPO_terms | 11537 |
| source_genes | 5446 |
| source_unique_disease_gene_pairs | 12979 |
| allowed_background_diseases | 7390 |
| embargo_identifiers | 581 |
| current_graph_contributing_diseases | 7388 |
| current_HPO_gene_edges | 272014 |
| current_HPO_gene_genes | 5156 |
| current_HPO_terms | 10394 |
| lineage_contribution_records | 314258 |
| lineage_leak_rows | 0 |
| lineage_invalid_rows | 0 |
| malformed_source_rows | 0 |
| benchmark_diseases | 451 |
| candidate_genes | 65692 |
| source_gene_rows_outside_candidates | 8 |

## 可共享的全疾病预训练输入

取五折允许疾病交集，并排除五折禁用集合并集，仅保留同时有HPO和DG的疾病。不能把每折训练集简单混合，否则留出疾病会从其他折进入模型。原始来源字段保留，无新模型、无深度学习或GPU。

| 指标 | 数量 |
| --- | ---: |
| folds | 5 |
| input_source_diseases | 11358 |
| intersection_allowed_diseases | 7119 |
| union_embargo_identifiers | 1361 |
| shared_scope_before_source_completeness | 7119 |
| shared_diseases | 7119 |
| input_phenotype_records | 280138 |
| output_phenotype_records | 210891 |
| removed_phenotype_records | 69247 |
| input_gene_records | 15517 |
| output_gene_records | 12630 |
| removed_gene_records | 2887 |
| unresolved_source_rows | 0 |
| unique_shared_disease_HPO_pairs | 194788 |
| unique_shared_disease_gene_pairs | 10217 |
| shared_genes | 5037 |
| shared_HPO_terms | 10175 |
| duplicate_phenotype_assertion_rows | 16103 |
| duplicate_gene_assertion_rows | 2413 |

这些数据以单基因病知识为主，不等于更多心血管功能实验。预训练适用于共享表型/基因表示，具体方案仍需来源/家族留出评价，再收束到心血管任务。

## 决策与下一步

两个主终点AP均提升且Top500均不下降的复合体通道：[]。这只是未来重算模块的触发条件，不自动升级默认。
条件缺口与功能命中队列是回顾审计，不得反馈成测试种子。严格匹配功能来源不足时保留未知；不会通过随意改标签获得提升。新增复合体通道若未通过就停止本轮加权支线，保留数据解释与覆盖产物。

符合draft的持续表型边界已保留；本轮没有重验模块针对性、稳定性、贡献与路径，不能据排序变化宣称机制完成。

## 验收与迁移

完整pytest：1528 passed, 1 warning in 105.21s (0:01:45)。C0两输入全节点精确复现，全部求解收敛；相对路径哈希封存后，重复入口只读核验。
运行：python scripts/run_cardio_broad_evidence.py；核验：同命令加--stage verify。Python3.11/CPU，无新增安装；迁移时复制manifest登记相对路径并重建环境，不复制Windows虚拟环境。

来源许可独立核验尚不完整，不将raw打包公开再分发；可交付代码、清洗规则、源URL与哈希。完整资源核对见docs/cardio_public_resource_review_20261124.md。
