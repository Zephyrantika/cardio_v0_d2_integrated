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
