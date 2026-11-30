# NE、GeneMANIA参考赋权与PCSF分模块比较

运行：network_methods_20261118_v3。三条路线分别运行；默认版本未改。

## 1. PPI单因素NE

只改gene_gene边权；其余六种关系、HPO输入、候选全集、传播参数和关系预算不变。NE64/128为按连通分量的谱近似，局部K=20，alpha=0.9；仅给原有PPI边重新赋权，负的近似值/极小值排除并逐边记录。小分量精确计算。
采用论文的T=P diag(1/column_sum(P)) P.T和f(lambda)=(1-alpha)lambda/(1-alpha lambda²)。原始支持约束、截负和谱截断是本项目的工程适配，不是官方完整NE复现；最终PPI不保持DSM。每个秩有保留完全相同边集合、使用原边权的support_control，检验单纯删边效应。完整图计算使用SciPy稀疏矩阵。

| 谱秩 | 大分量最大截断误差谱范数上界（截负/限边前） | 保留无向PPI对数 |
| --- | ---: | ---: |
| 64 | 0.344902 | 232863 |
| 128 | 0.298330 | 232649 |

该上界用于揭示近似程度，不能把近似版本的结果外推为完整NE的优劣。

## 2. GeneMANIA参考的权重学习

构造STRING综合、非转移实验支持、Reactome共通路三个基因核。用输入HPO直接关联的已有基因，20%作为结构检查留出，最多80个种子；正种子对与PPI连接度分层匹配的随机基因对做非负ridge对齐，向等权先验收缩。随机对是拓扑参照，不是已证实阴性基因。未使用Emmer/Goedeke/其他筛选读数，也未使用外部验证GO注释。
GM_prior为三个核等权对照；GM_learned为学习权重。两个PPI核按权重混合；保持gene→HPO原预算0.15，其余0.85分配给PPI和通路。将基因核权重转成异质图预算是本项目适配，与官方GeneMANIA的二分类回归、偏置和传播不完全相同。种子留出仍共享背景知识，只用于结构诊断。

| 输入 | 方法 | 综合PPI | 实验PPI | 共通路 |
| --- | --- | ---: | ---: | ---: |
| lipid | GM_prior | 0.333333 | 0.333333 | 0.333333 |
| lipid | GM_learned | 0.905109 | 0.001862 | 0.093029 |
| lipid_inflammation | GM_prior | 0.333333 | 0.333333 | 0.333333 |
| lipid_inflammation | GM_learned | 0.902363 | 0.048993 | 0.048643 |

## 3. 绝对实验结果

完整实测基因总体内排序；作者未检出不称确定阴性。以下脂质输入为主；两种输入、13个条件、方向与排除跨研究已知命中的敏感性结果均在functional_metrics.csv。AP是筛选检出排序的平均精确率。

| 终点 | 方法 | 实测基因 | 作者阳性 | AP | Top500命中 | Recall@500 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LDL_rich/any | C0 | 19353 | 75 | 0.01337812 | 9 | 0.120000 |
| LDL_rich/any | GM_learned | 19353 | 75 | 0.01307069 | 9 | 0.120000 |
| LDL_rich/any | GM_prior | 19353 | 75 | 0.01247378 | 8 | 0.106667 |
| LDL_rich/any | NE128 | 19353 | 75 | 0.01371064 | 9 | 0.120000 |
| LDL_rich/any | NE128_support_control | 19353 | 75 | 0.01337951 | 9 | 0.120000 |
| LDL_rich/any | NE64 | 19353 | 75 | 0.01361779 | 9 | 0.120000 |
| LDL_rich/any | NE64_support_control | 19353 | 75 | 0.01337810 | 9 | 0.120000 |
| goedeke2021/decrease | C0 | 19322 | 314 | 0.01928292 | 13 | 0.041401 |
| goedeke2021/decrease | GM_learned | 19322 | 314 | 0.01942275 | 13 | 0.041401 |
| goedeke2021/decrease | GM_prior | 19322 | 314 | 0.01944173 | 15 | 0.047771 |
| goedeke2021/decrease | NE128 | 19322 | 314 | 0.01931666 | 13 | 0.041401 |
| goedeke2021/decrease | NE128_support_control | 19322 | 314 | 0.01928387 | 13 | 0.041401 |
| goedeke2021/decrease | NE64 | 19322 | 314 | 0.01935874 | 13 | 0.041401 |
| goedeke2021/decrease | NE64_support_control | 19322 | 314 | 0.01928283 | 13 | 0.041401 |

paired_bootstrap.csv记录与C0配对的AP差及区间；基因重采样是开发性描述，不能替代按研究外推或新的盲测。support_control只控制边集合，不能证明被排除的边是假边。

## 4. PCSF独立模块比较

固定原版C0分数、原图、前300基因+80通路候选；NE和学习权重均不参与。PCSF以固定前50基因作有奖终端，其余节点可作连接节点；边成本=0.05+1-边权/max边权，奖赏为相对候选90%分位数的分数，截顶5。beta=1、omega=2；dummy根仅连接终端。SciPy HiGHS求解真正PCSF目标，不声称复现OmicsIntegrator的msgsteiner或深度约束。
优化目标为边成本+omega×树数-beta×已收集奖赏。MILP状态、时间上限、相对gap逐次保存；有可行解不等于已证最优。5–150基因范围外的组件保留审计。

| 输入 | 方法 | 合格模块 | 不重复基因 | 固定分数边噪声Jaccard均值 |
| --- | --- | ---: | ---: | ---: |
| lipid | Leiden | 10 | 296 | 0.934649 |
| lipid | PCSF | 1 | 65 | 0.672637 |
| lipid_inflammation | Leiden | 12 | 268 | 0.929710 |
| lipid_inflammation | PCSF | 2 | 62 | 0.386965 |

PCSF基础及扰动求解共12次，其中0次达到声明gap。每个输入做5次、sigma=0.1的共享边噪声比较，只检验模块算法在固定分数下的稳定性。尚未完成HPO删减、重算全图分数、匹配随机输入等完整机制验证；不能继承历史模块的验证结论。module_functional_overlap.csv仅描述覆盖作者命中，不用于选参，不是独立验证。

## 5. 验收与决策

全套测试：1451 passed, 1 warning in 58.05s。C0分数精确复现；所有65,692个基因仍输出；未覆盖原始数据及默认入口。

当前不自动替换默认算法。先看NE与相同边集合对照、两个谱秩是否一致；权重学习需超过等权对照；PCSF根据目标、求解gap和独立稳定性决定是否进入下一轮。任何单个已暴露筛选的改善都不能作为独立泛化或因果机制证明。

## 方法来源

- NE：Nature Communications (2018), DOI 10.1038/s41467-018-05469-x，PMID 30082777，PMCID PMC6078978。
- GeneMANIA：Genome Biology (2008), DOI 10.1186/gb-2008-9-s1-s4，PMID 18613948，PMCID PMC2447538。
- Omics Integrator / PCSF：PLOS Computational Biology (2016), DOI 10.1371/journal.pcbi.1004879，PMID 27096930，PMCID PMC4838263。

复现：python scripts/run_cardio_network_methods.py；核验：追加 --stage verify。路径相对于仓库，可迁移服务器；不需要GPU。
