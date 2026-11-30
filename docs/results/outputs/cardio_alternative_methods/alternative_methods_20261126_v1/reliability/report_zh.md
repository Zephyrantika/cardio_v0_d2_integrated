# 扰动效应可靠性与条件差异：真实结果

limma实际运行：True；方法：official_limma_lmFit_contrastsFit_eBayes_trend_TRUE_robust_FALSE。

三靶点为全部primary KO，培养孔不是独立供者。逐一删除孔和不共享孔拆分仅描述重复敏感性，不产生新外部验证。

 target  input_genes  output_genes  removed_genes  unresolved_identifiers  controls  treatment_wells  median_abs_mean_difference  fraction_direction_stable_under_all_six_deletions  median_disjoint_split_spearman  minimum_disjoint_split_spearman  maximum_disjoint_split_spearman                                                         role
CYP51A1        18288         18288              0                       0         3                3                    0.131475                                           0.610072                        0.283210                         0.128075                         0.326224 descriptive_culture_well_sensitivity_not_external_validation
 DHCR24        18288         18288              0                       0         3                3                    0.140280                                           0.637522                        0.331380                         0.293905                         0.368875 descriptive_culture_well_sensitivity_not_external_validation
   SC5D        18288         18288              0                       0         3                3                    0.148933                                           0.626586                        0.312495                         0.258947                         0.371415 descriptive_culture_well_sensitivity_not_external_validation

## 条件比较

    study_id                  left_assay                 right_assay  paired_genes  continuous_qualified  spearman_effects  median_effect_difference  decrease_hit_discordant_genes  interaction_p_value_generated
   Emmer2021                    LDL_rich                LDL_depleted         19353                  True          0.162861                  -0.03413                             66                          False
Hamilton2023    hamilton_17K_SER_b12_t12     hamilton_17K_SS_b12_t12          2529                 False               NaN                       NaN                             16                          False
Hamilton2023    hamilton_17K_SER_b37_t37     hamilton_17K_SS_b37_t37          2529                 False               NaN                       NaN                             13                          False
Hamilton2023    hamilton_17K_SER_b12_t12    hamilton_17K_SER_b37_t37          2529                 False               NaN                       NaN                              9                          False
Hamilton2023     hamilton_17K_SS_b12_t12     hamilton_17K_SS_b37_t37          2529                 False               NaN                       NaN                              8                          False
Hamilton2023 hamilton_7k_hTF_SER_b12_t12  hamilton_7k_hTF_SS_b12_t12          1790                 False               NaN                       NaN                             45                          False
Hamilton2023 hamilton_7k_hTF_SER_b37_t37  hamilton_7k_hTF_SS_b37_t37          1790                 False               NaN                       NaN                             53                          False
Hamilton2023 hamilton_7k_hTF_SER_b12_t12 hamilton_7k_hTF_SER_b37_t37          1790                 False               NaN                       NaN                              7                          False
Hamilton2023  hamilton_7k_hTF_SS_b12_t12  hamilton_7k_hTF_SS_b37_t37          1790                 False               NaN                       NaN                             25                          False

Emmer只计算相同作者LFC的描述性差异，无原始重复，未生成interaction p值。Hamilton的minFDR signed proxy不适合连续相减，全部8个预定条件对保留资格失败和作者命中差异。

经验贝叶斯若成功运行主要调节方差而非改变均值logFC；不能据此宣称效应方向变得更可重复。结果没有用于选择下游模型或改变图/排序。
