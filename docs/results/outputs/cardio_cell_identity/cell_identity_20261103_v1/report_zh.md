# 真实细胞身份与同环境扰动：完整执行报告

**本轮读取了官方带名称的完整计数矩阵，打通了细胞—guide—目标—lane—对照关系，并完成同环境特征和固定算法比较。严格质量门槛仍无可用目标，学习属于低细胞数探索实验；默认算法保留。**

[完整执行方案](D:/projects/phenotype-network-v0/docs/cardio_cell_identity_plan_20261103.md)；运行标识cell_identity_20261103_v1，日期2026-11-03。

## 1. 这次解决了什么

官方文件为双层gzip的稠密R长向量，实际36601基因×214449细胞，展开约62.8GB。分块读取转成648741377个非零计数，不把全矩阵装入内存。基因和细胞Dimnames来自同一RDS，不继承上一轮数字usage行的未知身份。

总214449个真实名称细胞，214449个通过CBC、目标一致和作者guide单细胞规则；199438个进入有可映射目标/显式对照的分析。全部排除原因保存在逐细胞表，未把冲突改成正确标签。

| 排除/纳入原因 | 细胞数 |
| --- | --- |
| included | 199438 |
| unmapped_or_unmeasured_target | 15011 |

## 2. 数据量和数据质量是两件事

| 采集组 | 原严格20细胞门槛合格目标 | 探索5细胞门槛合格目标 | 目标lane记录 | 目标合格lane数中位数 | 目标总细胞数中位数 |
| --- | --- | --- | --- | --- | --- |
| 11AMDox | 0 | 431 | 1842 | 4 | 28 |
| 2PMDox1 | 0 | 973 | 4296 | 4 | 29 |
| 2PMDox2 | 0 | 1470 | 7325 | 5 | 33 |

原要求“每目标每lane至少20细胞且至少3lane”在所有采集组均无目标可用。本轮仅看guide计数、尚未计算表达响应时，才修订探索门槛为5细胞/lane、至少3lane、合计至少20细胞/目标/采集组；原20门槛保留审计。不能把这项修订包装成满足原质量条件。

这说明虽然总细胞超过20万，分散到两千余目标、20个lane和不同采集处理组后，每个目标的同背景重复仍稀疏。标签身份已修复，采样误差仍需用复现结果判断。

## 3. 响应是怎样算的

原始计数按全基因总量转每万计数再log1p；映射不到标准基因的转录本仍进入总量分母。用独立斑块构建集的20套固定正权重计算加权表达程序分数，缺失权重不偷偷重归一化。它不是官方cNMF usage，也不是作者MAST的log2FC。

这种读出仍是相对表达，可能受到测序深度、dropout与总RNA变化影响；每目标lane的目标/对照平均UMI另存用于审计，不能据此声称绝对表达或方向因果规律。

20程序中有20个在本计数矩阵中保留至少80%的权重；各程序完整覆盖见named_response_audit.json。每目标lane响应为目标细胞平均分数减同lane明确safe-targeting/negative-control平均分数。每个目标的自身基因贡献从两侧都扣除；不能用自身被敲低这一事实获得平凡预测。跨lane按lane等权聚合，每目标一行。

## 4. 响应能否重复

| collection | scope | 程序数 | 共同目标数 | 程序相关中位数 | 正相关程序数 | 符号一致率中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 11AMDox | within_collection_odd_even_technical_lanes | 20 | 341 | 0.024411 | 15 | 0.5132 |
| 11AMDox_vs_2PMDox1 | different_collection_or_processing_not_biological_replicates | 20 | 345 | 0.070643 | 18 | 0.51884 |
| 11AMDox_vs_2PMDox2 | different_collection_or_processing_not_biological_replicates | 20 | 383 | 0.094799 | 18 | 0.51958 |
| 2PMDox1 | within_collection_odd_even_technical_lanes | 20 | 767 | 0.017462 | 15 | 0.49935 |
| 2PMDox2 | within_collection_odd_even_technical_lanes | 20 | 1313 | 0.014021 | 18 | 0.5099 |

各采集组按奇偶lane比较有至少4个合格lane的目标，相关与符号均逐程序保留。技术lane不是独立生物重复；不同采集/处理组的差异不能强称复现失败或成功。看全结果，不能仅凭均值误差下降声称学到稳定规律。

[逐程序复现](D:/projects/phenotype-network-v0/data/processed/cardio_cell_identity/cell_identity_20261103_v1/response_repeatability.parquet)；[逐目标配对](D:/projects/phenotype-network-v0/data/processed/cardio_cell_identity/cell_identity_20261103_v1/response_repeatability_pairs.parquet)。

## 5. 固定算法比较

实际纳入50目标，20个固定程序读出，5折按基因分组；每折同一目标的全部guide/细胞/lane都在同一组。两个Ridge的alpha固定10；训练缩放和均值只用训练目标。主任务为11AMDox；后两采集组只读取留出目标结局，不用它们拟合。主任务2项模型比较有0项97.5%目标bootstrap描述性区间低于0，见全部结果，不能只挑最好的一行。

| collection | method | targets | MSE | pooled_R2 | relative_MSE_reduction | difference_97_5_CI_low | difference_97_5_CI_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11AMDox | control_context_ridge | 408 | 3.9824e-05 | -0.080045 | -0.076901 | 1.39e-06 | 4.4233e-06 |
| 11AMDox | plaque_ridge | 408 | 3.9284e-05 | -0.06538 | -0.062278 | 1.1038e-06 | 3.589e-06 |
| 11AMDox | training_target_mean | 408 | 3.698e-05 | -0.0029202 | 不可评价 | 不可评价 | 不可评价 |
| 2PMDox1 | control_context_ridge | 332 | 3.6854e-05 | -0.11045 | -0.059675 | 8.4591e-07 | 3.4816e-06 |
| 2PMDox1 | plaque_ridge | 332 | 3.6407e-05 | -0.096971 | -0.046816 | -1.1992e-08 | 3.0059e-06 |
| 2PMDox1 | training_target_mean | 332 | 3.4779e-05 | -0.047912 | 不可评价 | 不可评价 | 不可评价 |
| 2PMDox2 | control_context_ridge | 364 | 2.849e-05 | -0.10685 | -0.071358 | 4.4675e-07 | 3.2974e-06 |
| 2PMDox2 | plaque_ridge | 364 | 2.8729e-05 | -0.11611 | -0.08032 | 8.747e-07 | 3.364e-06 |
| 2PMDox2 | training_target_mean | 364 | 2.6593e-05 | -0.033128 | 不可评价 | 不可评价 | 不可评价 |

MSE越小越好，R²相对各程序总体均值计算。相对降幅基于同一行对应的训练均值基线，不与上一轮60个MAST程序的误差跨任务比较。97.5%区间针对本轮两个主模型作Bonferroni描述性调整；跨采集组只是次要开发检查。基因相关、共享对照及同研究表示仍限制其独立性。

对照环境特征只用显式对照细胞的基因协变：每lane最多150细胞，合计最多3000，选细胞只看ID hash；中心化Gram特征分解得到每基因20维。没有用扰动响应、FDR或测试基因效应拟合表示。使用了各采集组对照，属于对照适配，不是完全未见新环境。

[算法比较CSV](D:/projects/phenotype-network-v0/outputs/cardio_cell_identity/cell_identity_20261103_v1/algorithm_comparison.csv)；[目标折分](D:/projects/phenotype-network-v0/data/processed/cardio_cell_identity/cell_identity_20261103_v1/target_folds.parquet)；[逐条留出预测](D:/projects/phenotype-network-v0/data/processed/cardio_cell_identity/cell_identity_20261103_v1/out_of_fold_predictions.parquet)。

## 6. 跟上一轮有什么不同

| 项目 | 上一轮 | 本轮 |
| --- | --- | --- |
| 细胞身份 | usage仅数字行号，禁止顺序拼接 | 从完整RDS取真实细胞名，CBC核对guide |
| 输出标签 | 作者60程序MAST估计log2FC | 独立斑块20程序的目标−同lane对照表达分数，去自身表达贡献 |
| 输入表示 | 20个斑块程序 | 同一固定斑块输入，另比较对照细胞协变20维特征 |
| 重复性 | 缺逐细胞对应，无法复核 | 真正计算奇偶lane与采集组差异 |
| 效果解释 | 2113目标Ridge比均值误差高0.85% | 见本轮任务表，因输出任务不同不能直接宣称超过上一轮 |

## 7. 对draft意味着什么

本轮补的是“细胞环境—模块程序—实际扰动复核”这一段。表型持续约束的传播、HiPhive支持、原图真实路径和尿酸/LDL/炎症接口继续使用；没有用表达预测取代整个机制主线。

上一轮8组表型针对性检验均未通过，单表型归一化幅度抵消也仍未解决；本轮结果不能自动让这些模块变成已验证机制。没有同人私有化验或IVUS，无法给临床患者准确率或因果结论。私有数据入口继续保留。

## 8. 决策与后续

plaque_ridge的MSE相对均值增加6.23%；control_context_ridge的MSE相对均值增加7.69%。

即使出现开发误差收益，也需同时查看响应复现和跨处理结果，暂不替换默认算法。若响应复现弱，最优先是目标细胞数、guide/处理批次重复与测量可靠性；若响应足够复现而模型仍失败，再考虑更丰富的调控/功能特征及专门扰动模型。不要直接在同一暴露数据上不断调模型。

针对draft主线的下一项独立工作应保留固定匹配HPO验收，研究更有针对性的表型约束或关系证据；当前新分支首先提供真实扰动验证的基础，不能代替主检验。

## 9. 复现与核验

全项目pytest：1119项通过。原始数据、旧封存和协议保留；新周期有阶段回执和散列。运行`.venv/python.exe scripts/run_cardio_cell_identity_release.py`可续跑；完成封存后仅只读核验，显式核验加`--stage verify`。

[私有入口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)；[源数据与程序审计](D:/projects/phenotype-network-v0/outputs/cardio_cell_identity/cell_identity_20261103_v1/named_response_audit.json)；[逐细胞身份审计](D:/projects/phenotype-network-v0/data/processed/cardio_cell_identity/cell_identity_20261103_v1/cell_identity_audit.parquet)。

官方来源：[GEO完整处理目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210681/suppl/)；[样本处理说明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6435414)。
