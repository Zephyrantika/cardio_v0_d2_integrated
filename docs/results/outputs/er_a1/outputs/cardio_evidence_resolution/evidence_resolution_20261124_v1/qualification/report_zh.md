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
