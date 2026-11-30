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
