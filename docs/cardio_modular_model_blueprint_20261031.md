# 心血管项目：成熟模型与配套数据的模块组合方案

日期：2026-10-31。状态：选型与设计；本文件不代表新模型已经安装、训练或取得提升。

## 建议采用的结构

将项目划分为六个模块，先固定输入输出，再分别复现成熟组件，随后接入统一流程。外部模型提供知识、表达特征或预测能力；项目自己的核心问题仍是：表型持续约束能否产生有针对性、稳定且有外部支持的机制模块。

| 模块 | 负责什么 | 第一版采用什么 | 输出 |
| --- | --- | --- | --- |
| 1. 数据与表型入口 | 统一三项化验、HPO、队列、单位和来源 | 现有公共/私有入口；HPO；Open Targets作为遗传证据主入口，CVD Atlas用于定位心血管研究 | 表型画像、来源表、标识映射、数据用途登记 |
| 2. 表型候选与遗传证据 | 给出已知关联候选及遗传支持 | 现有HiPhive、PoPS；新增Open Targets L2G结果适配 | 逐基因分来源证据，不混成临床概率 |
| 3. 分子状态与表达特征 | 从表达中得到调控活动和可供预测的特征 | decoupler + CollecTRI/PROGENy；BulkFormer作为冻结表达编码器候选 | 有名字的TF/通路活动，以及另存的样本/基因表示 |
| 4. 表型持续约束与成模 | 传播、形成模块、检验扰动稳定性 | 现有固定边界传播和weighted Leiden为基线；RWR与DOMINO分别作传播和成模对照 | 模块成员、稳定核心、收敛与来源敏感性 |
| 5. 节点排序与解释 | 组织候选和可追溯解释 | HiPhive+PoPS现有排序作参照；模块贡献、实际图路径与分来源证据 | 候选表、路径、支持与反证清单 |
| 6. 预测与外部评价 | 衡量表示与机制特征是否有用 | 正则化线性模型作为基线；TabPFN作为强预测候选；队列和功能终点分别评价 | 同一划分下的性能表、置信区间、跨研究复核 |

模块1、2、4、5保留当前可运行实现。模块3增加成熟的表达分析组件；模块6增加表格基础模型候选。没有哪一个外部模型直接完成draft全部要求。

## 已核实的模型和数据资源

### Open Targets：优先复用其数据组织和预计算遗传结果

Open Targets L2G把GWAS可信位点集合与候选基因连接，综合距离、共定位和功能基因组特征。它解决位点对应基因的优先级问题，与HiPhive的表型检索不同。平台提供API和批量下载；先读取指定性状、指定版本的结果，避免从头运行完整Gentropy平台。

数据组织沿用“性状→研究→位点集合→候选基因→证据”，每条记录保留study、release和原始标识。Open Targets采用EFO/Ensembl等标识时，保留原ID并映射到项目HPO/MONDO/NCBI Gene；不强行建立不可靠的一对一对应。L2G用于构图或排序的记录不能再次作为相同任务的独立验证标签。

来源：[L2G说明](https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g)、[数据访问](https://platform-docs.opentargets.org/data-access)。

### CVD Atlas：使用其研究目录定位合适队列

论文描述的平台版本整合652个数据集。官方网站提供关联表、显著差异基因表和数据集元数据。它适合建立疾病、组织、平台、研究和原始accession的索引；652个数据集不等于652个独立患者队列，也不等于一个逐人配对的多组学总表。

差异基因摘要不能代替全部实测表达矩阵。先选冠状动脉粥样硬化相关疾病、合适组织和测量平台，再回到原研究获取表达与样本资料。与Open Targets重复的论文、GWAS和样本按谱系登记。

来源：[原论文](https://doi.org/10.1093/nar/gkae848)、[官方数据下载](https://ngdc.cncb.ac.cn/cvd/download)。

### BulkFormer：模型与配套表达数据一起试用

原论文模型针对human bulk RNA-seq，在581,503份表达谱上预训练。作者Zenodo数据页列出`cvd_adata.h5ad`（约275 MB）、演示数据、基因信息和`PreBULK.h5ad.zip`（约35.3 GB）。第一轮优先审计心血管任务文件和演示数据；使用预训练权重不要求先下载全部预训练语料。

这里已核实的是文件存在和作者说明。心血管文件的具体疾病标签、样本来源、患者重复、预训练重叠及原论文划分仍需读取文件与方法后确定。它首先用于复现和开发，尚未被证明适合作为我们的独立最终测试。

来源：[原论文](https://doi.org/10.1016/j.cels.2026.101657)、[作者数据包](https://zenodo.org/records/15744294)、[原模型仓库](https://github.com/KangBoming/BulkFormer)。

作者2026-10-09另发布`bulkformer-latest`，有不同的架构、19,973基因词表和768维表示。新模型及资源需要成套锁定；原论文心血管任务得分、旧模型结果和新仓库结果不能混为同一试验。新仓库明确说明，其保留的部分评测源集合可与预训练来源重叠，且未附完整样本级复跑材料。

来源：[新模型仓库](https://github.com/KangBoming/bulkformer-latest)、[评测范围说明](https://github.com/KangBoming/bulkformer-latest/blob/main/benchmarks/phenotype/README.md)。

输入须匹配模型的自然对数TPM表达尺度和完整词表。新模型建议尽量达到90%以上词表覆盖；缺测和真实零表达分开编码。PESA已保存未过滤RSEM expected-count矩阵，可先审计编码基因覆盖并检查与作者归一化的适配。当前PESA过滤后的11,218个映射基因表不应直接当作完整模型输入。MESA和GSE43292在本地GEO元数据中均为表达芯片，它们优先用于可接受相应标准化表达的活动/模块复核，不能直接冒充RNA-seq输入。

来源：[输入规范](https://github.com/KangBoming/bulkformer-latest/blob/main/docs/usage.md)。本地核对文件：`GSE221615_rsemCounts.tsv.gz`、`GSE56045_series_matrix.txt.gz`、`GSE43292_series_matrix.txt.gz`。

### decoupler：优先增加可解释的调控活动

先采用一种方法ULM，结合CollecTRI有方向的TF–靶基因关系和PROGENy的通路响应权重。输出TF或通路的活动估计，与“成员表达均值”作开发对照。两者回答不同问题，须保留各自含义，不能把预测活动当作直接实验测量或因果效应。

作者有完整bulk示例，使用GSE151251的TGF-β刺激实验；可用来核对流程是否复现。该示例不是心血管疾病验证队列。PROGENy提供特定信号通路的响应模型，不能代替所有免疫代谢通路；Reactome等现有资源继续承担更广的通路覆盖。

来源：[官方bulk教程](https://decoupler.scverse.org/en/latest/notebooks/bulk/rna.html)、[CollecTRI接口](https://decoupler.scverse.org/en/latest/api/generated/decoupler.op.collectri.html)、[PROGENy接口](https://decoupler.scverse.org/en/latest/api/generated/decoupler.op.progeny.html)。

### DOMINO：作为模块算法的单一替代候选

DOMINO输入基因网络和活动信息，输出候选活跃模块。用统一候选范围、预先固定的活动定义和同一扰动评价与Leiden比较。知识传播支持不是表达差异的p值，不能将前者直接伪装为统计显著性输入。若所选实现要求二值活跃集合，应在开发阶段固定转换规则并保持候选数量可比。

DOMINO只替换模块提取环节。即使表现改善，也需要继续检验持续表型约束的作用；模块数量增多和富集条目增多都不是独立成功标准。

来源：[作者网站](https://acgt.cs.tau.ac.il/Domino/)。

### TabPFN：强预测头，不能替代机制推断

官方2026-09-15发布TabPFN-3.5，并报告TabArena与BeyondArena领先结果，提供本地软件及API途径。可作为固定表达特征、调控活动或模块分数之上的预测候选。版本、权重、推断预算须固定；通用表格基准成绩不能移用为本项目成绩。

它仍需有标签的目标任务。其合成预训练数据提供通用表格学习先验，并不提供成套的心血管患者化验、组学和IVUS记录。研究原型优先本地运行；将来私有数据继续进入既有本地网关。云客户端会上传输入，接入方式应按实际数据范围选择。

来源：[3.5官方报告](https://priorlabs.ai/technical-reports/tabpfn-3-5)、[本地实现](https://github.com/PriorLabs/TabPFN)、[API客户端](https://github.com/PriorLabs/tabpfn-client)。

## 先做什么雏形

### 第一阶段：原作者数据上的可复现小原型

1. 审计BulkFormer心血管任务数据的标签、疾病、组织、平台、来源和可用划分；固定一个模型版本及其完整资源包。
2. 用官方演示输入复现特征提取，记录数值范围、基因覆盖、缺失和资源消耗。
3. 在合格任务上比较标准表达特征与冻结BulkFormer特征，先共用一个正则化线性预测器，以识别表达编码器的增益。
4. 使用相同特征与划分比较线性预测器和TabPFN，单独识别预测器的增益。
5. 复现decoupler官方刺激示例，随后对原型表达计算有名称的TF/通路活动。

本阶段交付可运行适配器、来源清单、特征表和性能对照；原作者数据复现本身不算新增独立泛化证据。若原心血管文件不符合任务或缺少分组资料，仍可完成官方推断示例，但应转到合格bulk公开队列后开展性能比较。

### 第二阶段：接入现有心血管研究

PESA继续是公开机制开发主队列；MESA承担单核细胞背景下的模块/活动复核；配对组织承担局部病变支持；NHANES承担三项指标输入和独立结局分析。各队列保留自己的sample_id和终点，通过基因、调控因子、通路和模块比较，不合并成虚假的同人记录。

PESA与MESA终点不同，不能直接把PESA四分类器的分数当作MESA同一终点的预测。跨队列优先比较预先说明的模块/活动假设。两者都已查看，继续优化时属于开发数据。

### 第三阶段：将成熟组件接入draft核心

统一知识证据支撑网络，HPO及连续输入持续约束传播；表达活动作为开发队列中的可选情境证据，另保留只用知识网络的版本。冻结后用未参与构图或选择的数据评价，避免同一表达既定义模块又证明其正确。

核心对照：无情境网络与有情境网络；RWR与固定边界传播；真实表型与连接数量匹配的打乱表型；Leiden与一个模块替代算法。按顺序每次改变一个环节，不将所有组合同时搜索后只报告最好者。

预测层比较基础特征、机制特征、预训练表示及两者组合。所有比较使用相同患者/研究分组，特征选择、降维、标准化和参数选择只在训练部分完成。对于共享来源或预训练重叠未解决的数据，报告为开发或来源不完全独立的验证。

## 让模块能够连接的接口

| 对象 | 至少保存哪些字段 | 连接边界 |
| --- | --- | --- |
| phenotype_profile | profile_id、HPO、raw_value、unit、harmonized_value、research_signal、missing_reason | 未配对的队列不能共享患者键 |
| gene_evidence | 原始ID、NCBI Gene、trait_id、study_id、PMID、source、release、score_type、score | 模型分数与实验证据分开记录 |
| sample_features | cohort_id、sample_id、model_id、feature_id、value、input_hash、coverage | 仅与本队列本样本标签连接 |
| regulatory_network | source_id、target_gene、sign/weight、evidence、resource_version | TF、PROGENy与Reactome采用明确命名空间 |
| mechanism_result | phenotype_profile、graph_version、module_id、member_gene、stability、source_sensitivity | 编号仅在本次运行/方法内有效 |
| endpoint_table | cohort_id、sample_id、endpoint、time、definition、split | 标签由评价器读取，不回灌验证网络 |

适配层负责ID和格式转换，外部模型使用独立环境。项目主环境保持Python 3.11和既有封存；外部组件的依赖与权重单独固定。本地只读硬件检查发现RTX 5060 Laptop GPU约8 GB显存，可先按batch size 1测量实际推断内存；显存与CUDA兼容性尚未实测，不能保证全部模型配置直接可跑。

## 验收与停止条件

- 能运行：相同输入和固定资源可复算，各模块的输出能被下游实际读取。
- 有预测增益：同一任务和划分下，相比简单基线报告主指标、差值和不确定性；不将基因筛选命中率当患者准确率。
- 有机制增益：真实表型优于匹配对照，模块通过扰动与来源检验，并得到适用背景中的外部支持。
- 满足draft：持续表型约束、模块收敛/稳定性、节点贡献和实际解释路径都有可审计结果。单纯分类成绩提高不足以完成此项。
- 某个新组件没有增益时保留其完整结果，不进入默认组合；若主要来源删除后结果消失，明确记录适用限制。
- 新泛化主张需要新的合格研究或事先明确的留出；已经暴露的历史队列不能重新标记为未见最终测试。

建议首先交付“官方数据审计 + 冻结表达编码器 + 简单预测头 + 调控活动”这一可运行原型，再逐步接入已有表型约束核心。当前文件是这条路线的评审稿；新模型性能需要执行后才能填写。
