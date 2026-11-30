# 模块组合原型：实际运行结果

本轮用于公开数据开发比较。所有队列已被研究过，因此不是未接触过的最终外部测试。

PESA共391人，四类斑块负担；按人分为5折，所有算法使用相同划分。分子特征组均包含年龄、性别。
原始RSEM完整文库按样本转为log2(CPM+0.5)；低表达过滤、PCA、基因中心化和标准化均只用各折训练部分。

## 同划分的真实比较

| features                      | head                       |   balanced_accuracy |   macro_f1 |   multiclass_log_loss |   ordinal_mae |
|:------------------------------|:---------------------------|--------------------:|-----------:|----------------------:|--------------:|
| age_sex                       | HistGradientBoosting_fixed |              0.3448 |     0.3169 |                1.1951 |        1.1995 |
| age_sex                       | L2_logistic_C1             |              0.3292 |     0.2784 |                1.2133 |        1.2020 |
| age_sex                       | TabPFN_v2_official         |              0.3343 |     0.2806 |                1.1693 |        1.1969 |
| expression_pca32              | HistGradientBoosting_fixed |              0.3044 |     0.2949 |                1.5040 |        1.3018 |
| expression_pca32              | L2_logistic_C1             |              0.3568 |     0.3433 |                1.2873 |        1.1049 |
| expression_pca32              | TabPFN_v2_official         |              0.3324 |     0.2800 |                1.1624 |        1.1841 |
| expression_pca32_plus_modules | HistGradientBoosting_fixed |              0.3201 |     0.3107 |                1.5020 |        1.2788 |
| expression_pca32_plus_modules | L2_logistic_C1             |              0.3537 |     0.3389 |                1.2894 |        1.0870 |
| expression_pca32_plus_modules | TabPFN_v2_official         |              0.3343 |     0.2805 |                1.1593 |        1.1918 |
| frozen_modules                | HistGradientBoosting_fixed |              0.3347 |     0.3293 |                1.4152 |        1.2455 |
| frozen_modules                | L2_logistic_C1             |              0.3249 |     0.2940 |                1.2285 |        1.2583 |
| frozen_modules                | TabPFN_v2_official         |              0.3327 |     0.2787 |                1.1740 |        1.1995 |
| regulatory_activities         | HistGradientBoosting_fixed |              0.3027 |     0.2849 |                1.4858 |        1.2660 |
| regulatory_activities         | L2_logistic_C1             |              0.3334 |     0.3258 |                2.2561 |        1.1407 |

balanced accuracy为四类召回率平均值，越高越好；四类均匀随机参考为0.25。log loss和ordinal MAE越低越好。
上述数字是斑块负担分类结果，不能称为机制发现准确率、IVUS预测精度或临床疗效。

## 分清表示和预测器各自的收益

| candidate_features            | candidate_head             | reference_features            | reference_head             | purpose                                  |   difference |   ci_low |   ci_high |
|:------------------------------|:---------------------------|:------------------------------|:---------------------------|:-----------------------------------------|-------------:|---------:|----------:|
| age_sex                       | TabPFN_v2_official         | age_sex                       | L2_logistic_C1             | head_replacement_same_representation     |       0.0051 |  -0.0123 |    0.0227 |
| age_sex                       | HistGradientBoosting_fixed | age_sex                       | L2_logistic_C1             | head_replacement_same_representation     |       0.0156 |  -0.0192 |    0.0559 |
| expression_pca32              | TabPFN_v2_official         | expression_pca32              | L2_logistic_C1             | head_replacement_same_representation     |      -0.0244 |  -0.0696 |    0.0183 |
| expression_pca32              | HistGradientBoosting_fixed | expression_pca32              | L2_logistic_C1             | head_replacement_same_representation     |      -0.0525 |  -0.0973 |   -0.0083 |
| expression_pca32_plus_modules | TabPFN_v2_official         | expression_pca32_plus_modules | L2_logistic_C1             | head_replacement_same_representation     |      -0.0194 |  -0.0626 |    0.0213 |
| expression_pca32_plus_modules | HistGradientBoosting_fixed | expression_pca32_plus_modules | L2_logistic_C1             | head_replacement_same_representation     |      -0.0336 |  -0.0778 |    0.0159 |
| frozen_modules                | TabPFN_v2_official         | frozen_modules                | L2_logistic_C1             | head_replacement_same_representation     |       0.0078 |  -0.0234 |    0.0375 |
| frozen_modules                | HistGradientBoosting_fixed | frozen_modules                | L2_logistic_C1             | head_replacement_same_representation     |       0.0098 |  -0.0390 |    0.0606 |
| regulatory_activities         | HistGradientBoosting_fixed | regulatory_activities         | L2_logistic_C1             | head_replacement_same_representation     |      -0.0307 |  -0.0776 |    0.0129 |
| expression_pca32              | HistGradientBoosting_fixed | age_sex                       | HistGradientBoosting_fixed | added_molecular_representation_same_head |      -0.0404 |  -0.0942 |    0.0130 |
| frozen_modules                | HistGradientBoosting_fixed | age_sex                       | HistGradientBoosting_fixed | added_molecular_representation_same_head |      -0.0101 |  -0.0641 |    0.0479 |
| regulatory_activities         | HistGradientBoosting_fixed | age_sex                       | HistGradientBoosting_fixed | added_molecular_representation_same_head |      -0.0421 |  -0.0910 |    0.0041 |
| expression_pca32_plus_modules | HistGradientBoosting_fixed | expression_pca32              | HistGradientBoosting_fixed | added_fixed_modules_same_head            |       0.0158 |  -0.0034 |    0.0375 |
| expression_pca32              | L2_logistic_C1             | age_sex                       | L2_logistic_C1             | added_molecular_representation_same_head |       0.0276 |  -0.0135 |    0.0755 |
| frozen_modules                | L2_logistic_C1             | age_sex                       | L2_logistic_C1             | added_molecular_representation_same_head |      -0.0043 |  -0.0332 |    0.0286 |
| regulatory_activities         | L2_logistic_C1             | age_sex                       | L2_logistic_C1             | added_molecular_representation_same_head |       0.0042 |  -0.0421 |    0.0546 |
| expression_pca32_plus_modules | L2_logistic_C1             | expression_pca32              | L2_logistic_C1             | added_fixed_modules_same_head            |      -0.0031 |  -0.0184 |    0.0093 |
| expression_pca32              | TabPFN_v2_official         | age_sex                       | TabPFN_v2_official         | added_molecular_representation_same_head |      -0.0018 |  -0.0122 |    0.0084 |
| frozen_modules                | TabPFN_v2_official         | age_sex                       | TabPFN_v2_official         | added_molecular_representation_same_head |      -0.0016 |  -0.0086 |    0.0038 |
| expression_pca32_plus_modules | TabPFN_v2_official         | expression_pca32              | TabPFN_v2_official         | added_fixed_modules_same_head            |       0.0018 |  -0.0054 |    0.0107 |

差值为前者减后者；95%区间来自同人配对、按类别分层的OOF重采样，仅用于开发结果的不确定性描述。
它没有计入选择最佳组合的乐观偏差，不能替代新的独立队列验证。

## 数据如何连接

公开队列→样本/受试者→完整表达→NCBI基因→固定机制模块/调控靶基因→年龄性别加分子特征→同折预测评价。
L2G和PoPS通过同一NCBI基因表连接到模块；研究与位点谱系仍在原始已封存来源中。
不同队列通过基因、通路、模块联系，不能拼成同一个人的多组学病例。新表均在本轮processed/integration目录。

## 成熟组件的实际状态

{
  "ULM_adapter_check": {
    "maximum_absolute_error": 2.6645352591003757e-15,
    "official_package": "2.2.0",
    "status": "passed"
  },
  "bulkformer": {
    "author_cardiovascular_data": "Zenodo_download_failed_no_label_or_pretraining_overlap_audit_possible",
    "checkpoint_id": "v1plus-stage1-epoch17-update126055",
    "features_computed": false,
    "missing_files": [
      "model.pt",
      "model_config.json",
      "gene_vocab.csv",
      "edge_index.pt",
      "edge_weight.pt",
      "manifest.json"
    ],
    "reason": "Google_Drive_config_connection_timed_out;no_random_weights_substituted",
    "status": "blocked_official_bundle_unavailable"
  },
  "collectri": {
    "conflicting_weight_rows": 0,
    "mapped_edges": 42973,
    "resource_rows": 43175,
    "scoring": "ULM_tvalue_signed_targets_exact_symbol_to_NCBI",
    "status": "ready",
    "unresolved_or_ambiguous_rows": 202
  },
  "environment": {
    "decoupler": "2.2.0",
    "numpy": "2.4.6",
    "pandas": "2.3.3",
    "scikit-learn": "1.9.1",
    "tabpfn": "9.2.0",
    "torch": "2.15.0"
  },
  "official_stimulus_example": {
    "TGFb_effect_expected_positive": true,
    "TGFb_stimulus_minus_control_ULM": 6.020599318751303,
    "cardiovascular_validation": false,
    "pathways": 14,
    "preprocessing": "per_sample_logCPM_no_differential_fit;not_exact_DESeq2_tutorial_reproduction",
    "samples": 6,
    "status": "executed_official_decoupler"
  },
  "progeny": {
    "conflicting_weight_rows": 0,
    "mapped_edges": 1313,
    "resource_rows": 1400,
    "scoring": "ULM_tvalue_signed_targets_exact_symbol_to_NCBI",
    "status": "ready",
    "unresolved_or_ambiguous_rows": 87
  },
  "TabPFN": {
    "checkpoint_sha256": "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f",
    "fold_arms": 20,
    "heads": "TabPFN_v2_official",
    "latest_3_5_used": false,
    "predictions_computed": true,
    "status": "evaluated_official_v2",
    "unsupported_arms": [
      {
        "features": "regulatory_activities",
        "fold": 0,
        "n_features": 786,
        "predictions_computed": false,
        "status": "outside_official_v2_feature_limit_500"
      },
      {
        "features": "regulatory_activities",
        "fold": 1,
        "n_features": 786,
        "predictions_computed": false,
        "status": "outside_official_v2_feature_limit_500"
      },
      {
        "features": "regulatory_activities",
        "fold": 2,
        "n_features": 786,
        "predictions_computed": false,
        "status": "outside_official_v2_feature_limit_500"
      },
      {
        "features": "regulatory_activities",
        "fold": 3,
        "n_features": 786,
        "predictions_computed": false,
        "status": "outside_official_v2_feature_limit_500"
      },
      {
        "features": "regulatory_activities",
        "fold": 4,
        "n_features": 786,
        "predictions_computed": false,
        "status": "outside_official_v2_feature_limit_500"
      }
    ],
    "unsupported_feature_handling": "no_override_no_posthoc_label_selection;other_heads_keep_full_activity_features",
    "uploaded_samples": 0
  },
  "cross_cohort_activity_analysis": {
    "MESA_age": "Exam1_proxy_for_Exam5_expression;time_alignment_unresolved",
    "counts": [
      {
        "FDR_pass": 504,
        "cohort_id": "GSE43292",
        "tests": 762
      },
      {
        "FDR_pass": 4,
        "cohort_id": "MESA",
        "tests": 1524
      },
      {
        "FDR_pass": 2,
        "cohort_id": "PESA",
        "tests": 762
      }
    ],
    "graph_changed_using_endpoints": false,
    "same_direction_and_both_FDR_features": 0,
    "scope": "different_cohorts_endpoints_and_tissues_not_paired_clinical_multiomics",
    "shared_measured_genes": 17272,
    "status": "completed_exploratory_analysis"
  }
}

无法下载的模型不生成随机权重结果、不填补性能数值。现有科学默认值保持由原有证据决定。

## 与draft的对应与未完成科学问题

HiPhive/三分支HPO承担表型表达；固定边界传播维持约束；weighted Leiden及既有扰动结果提供候选模块；
节点贡献和实际图路径提供解释。本轮加入表达状态与预计算遗传证据的连接及预测评价。
分子特征能预测斑块负担，也不能单独证明模块由传播动力学自然产生、表型约束不可替代或模块具有因果意义。
PESA缺少完整的LDL-C、尿酸、hs-CRP同人组合，公开研究仍无法验证draft的全部临床闭环。
原模块跨人群证据弱的问题仍须如实保留；不能用分类得分替代外部机制复核。

## 使用与后续

运行 `.venv/python.exe scripts/run_cardio_modular_pilot.py`；已完成后只读核验封存清单。
未下载资源的官方URL、失败原因和模型配套清单已保存。补齐资源须另开release，先冻结再比较；本次结果不被静默覆盖。
首版按资源可用性将原作者BulkFormer任务复现暂缓，先在已有PESA完成可运行比较。DOMINO仍为下一阶段成模对照候选，本轮没有运行或替换。
先以本表判断哪条表示值得继续，再在新研究冻结验证；不在这391人上反复调参当作独立提升。
私有数据仍通过docs/cardio_cohort_gateway.md进入，未上传外部服务。

## 原始资源入口

- [CollecTRI作者数据与校验码](https://zenodo.org/records/8192729)
- [PROGENy作者模型](https://github.com/saezlab/progeny)
- [decoupler官方分析教程](https://decoupler.scverse.org/en/latest/notebooks/bulk/rna.html)
- [TabPFN官方软件与版本](https://github.com/PriorLabs/TabPFN)
- [BulkFormer完整配套清单](https://github.com/KangBoming/bulkformer-latest)
- [CVD Atlas官方数据](https://ngdc.cncb.ac.cn/cvd/download)
