# 原论文方法重建：完整结果

本轮已完成有名计数重投影、真正R MAST批次调整、公开效应比较、奇偶lane及空比较，并接回已有模块。结果服务于机制候选的功能复核，不能表述为临床准确率。

使用214,449个真实核验细胞、17,472个作者谱基因、60个作者程序。作者multiTarget展开后229,962分析行，仍仅214,449个物理细胞。合格2,572个目标，主分析154,320/154,320目标×程序拟合有限。

| 检查 | 本轮结果 | 含义 |
|---|---:|---|
| 对官方目标效应的Spearman中位数 | 0.9694 | 已暴露的同研究复现 |
| 奇偶lane目标效应Spearman中位数 | 0.0443 | 同研究内部重复性 |
| 奇偶lane方向一致率中位数 | 0.5167 | 单个小效应仍可能不稳定 |
| 全家族FDR<0.05目标×程序数 | 432 | 跨全部主分析检验校正 |
| 存在显著程序响应的目标数 | 212 | 包括非单基因目标，接回时另筛 |
| 非批次程序的显著目标×程序数 | 409 | 作者表13标记的10个批次程序不作机制支持 |
| 对照空比较显著程序数 | 0/60 | 仅一次固定hash拆分，不能全面校准假阳性 |

已知阳性：MAP2K5→K60_15，官方效应-0.7373，本轮-0.7474，全家族FDR 0.0000；方向复现：True。这个例子来自已读论文，不是新发现。

## 方法与偏差

按作者CLI的Frobenius loss，以原始计数样本SD缩放、固定官方H，使用等价Gram/Cholesky降维后的SciPy NNLS求解，并逐块检查KKT；没有重新训练/旋转程序或新增正则。作者Python内部函数默认KL，但命令行默认Frobenius，workflow未显式覆盖，本轮依据调用链选择Frobenius。精确原始gene标签全部匹配。

预定512个细胞的公开数字usage候选同位置cos中位数1.0000、最小1.0000、最大相对误差0.0033；置换cos中位数0.5002。预设样本对齐标准通过：True。正式分析全部使用有名计数重建值；样本匹配不能证明全部公开行身份。

先每细胞usage和为1，再照源码逐程序跨展开行归一化为百万，log2(x+1)。以R MAST的zlm(~condition+lane)拟合，H为hurdle检验，logFC为效应，二者不混用。合并两类显式对照；总20细胞、3lane，保留所有合格目标细胞，避免每lane5门槛丢样本。作者正则展开逐行保留来源，任何目标内物理细胞不重复；不同展开目标间存在共享细胞，不能视为独立重复。

## 如何接回draft

99个冻结候选模块中，79个含本轮实测目标，22个含至少一个全家族FDR支持的单基因目标。已落到模块—NCBI基因—作者程序效应表，并连接节点卡和真实图路径；“作者K60程序”和“斑块K10程序”是不同体系，不按编号强行对应。

功能支持只说明在该内皮细胞模型中扰动目标改变了某个程序。先前8组HPO针对性q=.8、单HPO线性幅度抵消、缺少私有患者/IVUS及跨环境泛化问题仍在；通过完整机制验收仍为0。HiPhive和表型持续约束传播继续承担原来的候选与路径工作，功能结果不写入训练图，不自动替换默认算法。

作者表13的10个批次程序保留在60程序拟合与完整FDR家族中，但排除在生物机制支持之外。原作者展开重复记录16,535行已剔除（分母仍按作者完整展开）；具体数量和逐行来源见审计。完整性以实际回执为准。

下一步优先使用有稳定方向和实测支持的单基因候选，逐一检查其表型针对性与分子路径，缩小可实验验证的候选集。效应不稳定的目标标低可信，不能为了凑阳性继续换模型。公开数据的研究边界保留；私有数据接口仍在docs/cardio_cohort_gateway.md。

[完整执行方案](D:/projects/phenotype-network-v0/docs/cardio_author_reproduction_plan_20261103.md) · [全部MAST结果](D:/projects/phenotype-network-v0/data/processed/cardio_author_reproduction/author_reproduction_20261103_v1/MAST_all_results.parquet) · [模块功能覆盖](D:/projects/phenotype-network-v0/data/processed/cardio_author_reproduction/author_reproduction_20261103_v1/module_functional_coverage.parquet) · [方法比较表](D:/projects/phenotype-network-v0/outputs/cardio_author_reproduction/author_reproduction_20261103_v1/method_comparison.csv)

来源：[原论文](https://www.nature.com/articles/s41586-024-07022-x)、[官方GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210681)、[作者代码](https://github.com/EngreitzLab/cNMF_pipeline)、[MAST](https://bioconductor.org/packages/release/bioc/html/MAST.html)。
