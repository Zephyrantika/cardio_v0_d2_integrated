# 肝细胞公开证据补充：本轮实际结果

已保存3篇原文，提取25条带来源定位的功能事实（含对照和未检出变化），为原有4个独立候选补上部分证据，覆盖8条查询—基因卡。原141条卡、104个独立基因完整保留。

| 原有候选 | 本轮补到什么 | 仍缺什么 |
|---|---|---|
| PLTP | HepG2稳定shRNA敲低：LDL摄取增加67±16%（均值±SD，3次独立实验）；LDLR mRNA增加27%；总LDLR蛋白约1.9倍，来自代表性免疫印迹。 | 未取得完整扰动转录组；未做LDLR阻断/救援，不能证明蛋白变化中介了摄取；现有遗传记录是CRP相关，不能替代LDL遗传支持。 |
| LIPG | 过表达在LDLR缺失HepG2中促进摄取，作者描述接近2倍；肝素酶和泛脂肪酶抑制剂可降低该条件下摄取。 | 正常HepG2摄取反而下降16%；摄取速率在正常细胞中未检出变化（p=0.37）。尚未取得原始重复，文本未明确重复数；当前来源是预印本。 |
| SORT1 | 20名原代肝细胞供者中，6名位点杂合子相对14名主要等位基因纯合子表达10.5倍；编辑rs12740374次要等位基因序列后表达下降11%。 | 编辑位点不是敲低SORT1；同位点还影响PSRC1；未测同批样本的LDL摄取或完整程序。 |
| PSRC1 | 同一个原代肝细胞位点编辑实验中表达下降20%。 | 这是被测表达基因，不是被直接敲低的靶基因；不能据此认定其为位点的唯一功能基因。 |

PLTP的摄取、mRNA和蛋白来自同一论文中的平行实验，不是三项独立研究，也不是同一细胞的联合测量。蛋白数字是总蛋白，不是细胞表面受体数。论文中的PCSK9剂量响应未检出PLTP敲低改变外源PCSK9敏感性（p=0.2）；不能把PLTP结果写成已证实的PCSK9介导机制。

SORT1/PSRC1的位点编辑来自6名供者、共19对培养观察，19对不是19名独立患者。iPSC来源类肝细胞中的对应qPCR比较未检出相同强度：SORT1为1.7倍、p=0.15；PSRC1 p=0.94。说明细胞背景会影响能否复现，不能只保留显著的原代结果。两基因共享位点与实验，不增加独立研究数。

LIPG的细胞表面LDL结合未检出随过表达改变；HSPG阻断也会影响未过表达细胞的残余摄取，THL是泛脂肪酶抑制剂。因此可作为条件依赖的功能支持，不能宣称已经唯一锁定受体或证明完整中介。原文结果段部分图号与图注不一致，事实表保留相应提示。

## 和旧数据如何衔接

新增资料只作为外部补充层：原表型输入→原网络模块/路径→原候选→按细胞、干预和终点分开的公开支持。补充不回填训练图、不改变排名、不解除原表型门槛；联合脂质—炎症查询中的补充只覆盖脂质这一项。

| 基因 | 现有LDL遗传优先级L2G | 原核心筛选的二元检出 / 提供二元判定的研究 | 新增来源篇数 |
|---|---:|---:|---:|
| PLTP | 现有来源无匹配记录 | 0/2；另1项只提供连续分数 | 1 |
| LIPG | 现有来源无匹配记录 | 0/2；另1项只提供连续分数 | 1 |
| SORT1 | 0.9906 | 0/2；另1项只提供连续分数 | 1 |
| PSRC1 | 0.4829 | 0/2；另1项只提供连续分数 | 1 |

L2G是不带方向的基因优先级，不能推断升高或降低基因表达是否改善LDL。SORT1/PSRC1的原文给出位点调控表达方向，但本轮未做GWAS与QTL共定位。PLTP在联合查询中曾有0.8728的遗传分数，对应炎症/CRP，脂质表中不能借用。

原有核心筛选没有为这4个基因提供作者定义的二元检出。Lucero为连续分数，没有二元检出规则；未检出也不等于确认无功能。新文献与旧筛选干预方式、细胞背景及条件不同，因此分别保留。此次不是全基因组复筛，不能计算或声称算法精度提高。

## 本轮没有接错的数据

- GSE202265：标题含PLTP，但实际RNA测序是p53变异、nutlin处理的淋巴细胞，排除为肝细胞PLTP扰动RNA。
- GSE156857：SORT1相关RNA来自STARR/MPRA报告载体，排除为内源基因的完整扰动转录组。
- LIPG论文的Figshare链接本轮未取得可解析的原始数值文件。保留原文报告值，不把流式1万个事件当生物学重复。

PubMed一次有界查询取得27条元数据及摘要，另通过论文入口补充原文。未对27篇全部完成全文资格评审，不声称系统综述、穷尽检索，或证明其他数据不存在。

## 按draft目前推进到哪里

这次补上了两种有用的局部连接：PLTP“干预—中间蛋白—LDL摄取”，以及SORT1/PSRC1“调控位点—原代肝细胞表达”；LIPG提供条件依赖的摄取与阻断支持。完整扰动转录组新增0份，完整机制仍为0，原模块表型针对性门槛仍未通过；尚未把遗传、细胞程序和摄取串成完整一致链。

下一项最有价值的输入是覆盖PLTP/LIPG或该调控位点、对照与重复明确的肝细胞完整转录组，或PLTP敲低后进行LDLR阻断/救援且同时测摄取的实验。若继续使用公开数据，应先取得这样的匹配材料再开下一轮计算；更换排序算法目前无法补上这些测量。私有数据接入入口继续使用docs/cardio_cohort_gateway.md。

## 复核与文件

所有数字是作者报告值；没有重新运行这些湿实验，也没有用缺失的重复估计p值。分析完成后执行独立来源/数值复核和全项目pytest；完成状态以completion_manifest.json及pytest_receipt.json为准。

- functional_supplement.csv：原文定位、数值、细胞、干预、对照和重复解释。
- candidate_cards.csv：完整141条候选卡，新增补充字段。
- existing_uptake_crosscheck.csv：这4个基因的旧功能数据逐条件交叉核对。
- focus_genetic_facts.csv：遗传支持按脂质与炎症性状分开。
- source_eligibility_audit.csv / pubmed_search_hits.csv：数据适用性与本轮检索档案。

原文：
- [PLTP2016：An Unbiased Mass Spectrometry Approach Identifies Glypican-3 as an Interactor of Proprotein Convertase Subtilisin/Kexin Type 9 (PCSK9) and Low Density Lipoprotein Receptor (LDLR) in Hepatocellular Carcinoma Cells](https://pmc.ncbi.nlm.nih.gov/articles/PMC5114417/)，peer_reviewed，DOI 10.1074/jbc.M116.746883。
- [LIPG2025：Endothelial lipase facilitates low-density lipoprotein (LDL) uptake in LDL receptor deficiency by a heparan sulfate proteoglycan-dependent mechanism](https://pmc.ncbi.nlm.nih.gov/articles/PMC12154949/)，preprint，DOI 10.1101/2025.03.02.640965。
- [SORT12017：Interrogation of the Atherosclerosis-associated SORT1 Locus with Primary Human Hepatocytes, iPSC-hepatocytes, and Locus-humanized Mice](https://pmc.ncbi.nlm.nih.gov/articles/PMC5746470/)，peer_reviewed_online2017_issue2018，DOI 10.1161/ATVBAHA.117.310103。
