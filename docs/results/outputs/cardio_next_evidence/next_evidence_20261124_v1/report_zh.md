# 有限公开证据资格核对

运行：`next_evidence_20261124_v1`。

## 结论

本轮实际获取了公开文献元数据和Open Targets原始遗传断言，不只是列资源网站。没有找到满足完整实测总体、条件和独立性要求的新LDL摄取验证研究；新遗传样本保留为外部候选，不写入训练图，不据此声称性能改善。

## 固定预算和资料用途

功能研究检索两轮、每轮至多3个候选结果；保留跨轮重复。遗传接口另限定3个预定性状、每性状25个关联靶点样本及25条原始断言，不是完整数据库，也不是75项独立研究。文献MCP未挂载，采用nature-academic-search的OpenAlex备用发现及官方CrossRef、Open Targets结构化核对。

功能发现6行、4个DOI；CrossRef确认4个出版物身份。

| DOI | 决定 |
| --- | --- |
| 10.1161/atvb.42.suppl_1.117 | conference_abstract_without_measured_universe |
| 10.1161/atvb.44.suppl_1.1024 | different_lipoprotein_endpoint |
| 10.1371/journal.pgen.1009285 | existing_publication_family |
| 10.1101/2022.09.20.507601 | followup_of_existing_screen_not_new_universe |

会议摘要没有完整基因测量总体；Lp(a)摄取不是LDL摄取；PROX1/CHD7后续研究摘要明确回溯既有screen，不能当新的全基因组验证。Lucero会议摘要也不在未核实研究族前升级为独立。上述排除不代表论文无生物学价值。

## 实际遗传数据

取得75条原始`gwas_credible_sets`断言，涉及14个性状—基因对、51个study ID、25个PMID。保留原始证据ID、性状、HGNC获准NCBI映射、研究/位点/PMID/祖源、p值、beta缺失、fine-mapping方法与QC。

| 性状 | 全资源关联靶点数（接口返回） | 本轮原始断言 |
| --- | ---: | ---: |
| LDL cholesterol measurement | 3457 | 25 |
| urate measurement | 2971 | 25 |
| C-reactive protein measurement | 1972 | 25 |

相对既有CAD/精确性状L2G台账，1条为已存在的精确研究—位点—基因断言，74条不在该台账；后者只是新增候选断言，不能都算独立研究或可入图证据。25条与既有资料共享PMID，75条带位点QC提示，10条无可用汇总统计。

样本由官方关联顺序截取，有选择偏向，不能用它估计全库覆盖或证明补齐了389个命中。血液LDL-C、urate、CRP遗传关联不等于特定细胞KO/RNAi的LDL摄取功能；普通L2G不等于共定位，也不是因果结论。CRP测量不自动等于经过临床标定的hs-CRP输入。

## 取舍与交付

图新增0条，模型参数未改变，新独立验证0项，没有新AP/MRR。按预定停止条件结束本轮获取，不追加整库和同类弱证据。保留这些资料用于后续逐研究、队列重叠、汇总统计和共定位核查。

所有原始响应和失败schema请求有不可覆盖receipt；处理表包含完整去留决定和输入/输出/移除/未解析计数。原始响应许可没有独立核清，不纳入公开训练包。迁移保留相对路径；Python3.11和CPU即可只读verify。

命令：`python scripts/run_cardio_next_evidence.py --stage verify`。
