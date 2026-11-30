# BulkFormer下载恢复与真实对照结果

魔戒启动后，通过本地代理127.0.0.1:17890成功连接官方Google Drive；六个配套文件的大小和SHA256均与作者清单一致。
下载失败得到解决，不能据此推断预测精度提升。

已使用冻结模型为PESA的391人生成768维表达特征。词表最低覆盖率97.53%；真实零表达与缺测分开编码。
输入使用原始完整RSEM计数和官方ln(TPM+1)处理。编码器不读取结局标签；预测器沿用原来的5折、年龄性别、固定模块及超参数，没有搜索参数。

## 完整比较

| features                      | head                       |   balanced_accuracy |   macro_f1 |   multiclass_log_loss |   ordinal_mae |
|:------------------------------|:---------------------------|--------------------:|-----------:|----------------------:|--------------:|
| age_sex                       | HistGradientBoosting_fixed |              0.3448 |     0.3169 |                1.1951 |        1.1995 |
| age_sex                       | L2_logistic_C1             |              0.3292 |     0.2784 |                1.2133 |        1.2020 |
| age_sex                       | TabPFN_v2_official         |              0.3343 |     0.2806 |                1.1693 |        1.1969 |
| bulkformer                    | HistGradientBoosting_fixed |              0.3173 |     0.2949 |                1.5484 |        1.2123 |
| bulkformer                    | L2_logistic_C1             |              0.2888 |     0.2825 |                1.9786 |        1.2941 |
| bulkformer_plus_modules       | HistGradientBoosting_fixed |              0.3259 |     0.3021 |                1.5527 |        1.1893 |
| bulkformer_plus_modules       | L2_logistic_C1             |              0.2787 |     0.2718 |                1.9781 |        1.3146 |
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

四类平均召回率balanced accuracy越高越好；log loss和ordinal MAE越低越好。分子组均含年龄、性别。

## 与同一预测器、同一批人的配对差值

| features                | head                       | reference_features   |   difference |   ci_low |   ci_high |
|:------------------------|:---------------------------|:---------------------|-------------:|---------:|----------:|
| bulkformer              | L2_logistic_C1             | age_sex              |      -0.0404 |  -0.0852 |    0.0061 |
| bulkformer              | L2_logistic_C1             | expression_pca32     |      -0.0680 |  -0.1178 |   -0.0226 |
| bulkformer              | HistGradientBoosting_fixed | age_sex              |      -0.0275 |  -0.0783 |    0.0175 |
| bulkformer              | HistGradientBoosting_fixed | expression_pca32     |       0.0129 |  -0.0345 |    0.0606 |
| bulkformer_plus_modules | L2_logistic_C1             | age_sex              |      -0.0505 |  -0.0946 |   -0.0057 |
| bulkformer_plus_modules | L2_logistic_C1             | expression_pca32     |      -0.0781 |  -0.1275 |   -0.0335 |
| bulkformer_plus_modules | HistGradientBoosting_fixed | age_sex              |      -0.0189 |  -0.0709 |    0.0307 |
| bulkformer_plus_modules | HistGradientBoosting_fixed | expression_pca32     |       0.0215 |  -0.0250 |    0.0702 |

95%区间仅描述已接触开发数据上的不确定性，未包含最佳组合选择偏差，不能视为独立外部优越性检验。
本轮不自动修改科学默认值。TabPFN-v2完整768维组合超过其500特征上限，未强行绕过；未做见分数后的特征筛选。

## 与draft的关系

BulkFormer承担“从表达提取特征”，现有持续表型约束传播、稳定模块、关键节点和解释路径仍承担机制主线。
分类分数不等于因果机制证据，也不能代替三项化验与IVUS的临床闭环；预训练来源重叠未解决，因此本轮只作开发比较。

## 复算

启动魔戒后运行 `.external_envs/cardio_modular/Scripts/python.exe scripts/acquire_cardio_bulkformer_bundle.py` 下载/校验。
运行 `.external_envs/cardio_modular/Scripts/python.exe scripts/run_cardio_bulkformer_recovery.py` 完成提取和比较；封存后只读核验。
上一轮modular_pilot_20261031_v1原始报告保留当时状态；新结论在本轮报告中记录。

来源：[作者下载说明](https://github.com/KangBoming/bulkformer-latest/blob/main/model/README.md)。
