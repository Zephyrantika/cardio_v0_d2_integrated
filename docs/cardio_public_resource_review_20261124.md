# 全疾病背景到心血管任务：公开资源核对

核对日期：2026-11-24。本说明区分可访问性、数据用途和可纳入本轮的证据，不把资源名称或全库规模当作新增实验结果。

## 结论与接入顺序

可以从跨疾病的通用生物知识收束到心血管查询。但现图已使用大量全疾病供体，不能把再次汇入同源疾病记录当作新的功能支持。本轮更合适的小规模增量是人类人工整理的蛋白复合物：先保留明确物理证据与原文来源，再由固定 HPO 输入激活相关部分。复合物共成员关系仍不等于 LDL 摄取功能或心血管致病关系。

| 资源 | 补充什么 | 本轮建议 |
| --- | --- | --- |
| HPO 疾病注释及基因注释 | 跨疾病表型与已知基因知识 | 先核对现有版本、重复和隔离；不是直接摄取终点 |
| Complex Portal 人类 ComplexTab | 有来源的复合物及物理证据 | 作为新增功能背景的单因素试验；保留证据码与文献 |
| Open Targets | 多来源疾病—靶点、性状和功能证据入口 | 后续按原始证据类别与来源拆分，避免重复综合分数 |
| Monarch KG | 跨物种/跨疾病整合与原始来源定位 | 先查真正新增来源；整库混入易重复已有 HPO、PPI 和疾病知识 |

## 本次实际核对

- [HPO phenotype.hpoa](https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa)：HTTP 200，响应长度 35,816,037 字节，仅读取小段样例。样例版本 `2026-09-02`，包含疾病、HPO、参考文献、证据、频率等字段；其头部描述为罕见病注释，不能称为覆盖所有常见病的完整临床数据。没有完整下载或据此重新统计唯一疾病数。
- [HPO genes_to_phenotype](https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt)：本次 urllib 请求 SSL 握手超时，未据此宣称可直接导入。使用聚合注释前仍须能追溯到疾病和文献，排除测试疾病及等价重复来源。
- [Complex Portal 人类 TSV](https://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/9606.tsv)：Windows curl HEAD 返回 HTTP 200，长度 5,362,905 字节，Last-Modified 为 2026-10-17 15:40:44 GMT。urllib 多次 SSL 失败，curl 可作为已有系统下载工具；真正纳入的行数、文件哈希和来源版本以本轮下载清单为准。
- [Complex Portal REST](https://www.ebi.ac.uk/intact/complex-ws/) 及 [搜索说明](https://www.ebi.ac.uk/intact/complex-ws/search/) 返回 HTTP 200。官方人类过滤语法为 `filters=species_f:("Homo sapiens")`，分页使用 `first`、`number`。REST 搜索总数不作为本轮严格整理后的复合物数。
- [CPX-376 导出样例](https://www.ebi.ac.uk/intact/complex-ws/export/CPX-376)：HTTP 200，显示 `ECO:0000353`（人工断言中的物理互作证据）、人类 PDHA1/PDHB、化学辅因子以及 Reactome 交叉引用。说明必须区分蛋白、化学实体和分子集合，且与已有通路存在来源或成员重叠，不能默认全部为新边。
- [Open Targets 数据集文档](https://platform-docs.opentargets.org/data-access/datasets)：HTTP 200；本次仅核对入口，未下载完整证据集，未估计可新增覆盖。
- [Monarch KG 发布目录](https://data.monarchinitiative.org/monarch-kg/latest/)：HTTP 200，目录可见 `2026-11-11` 发布指针与 TSV/QC 等子目录；未下载整图。

## 本轮功能背景的资格边界

1. 只选人类、物理互作人工证据支持的复合物；正交推断、计算推断分开保留，不能按同等级进入。
2. UniProt 到 NCBI Gene 采用已有获准映射；多义、缺失、未解析参与者写审计。不能从名称猜基因或把分子集合默认为单个基因。
3. 以原始 PMID/来源标识排除本次评价研究及已知重复来源。没有文献可隔离的条目不自动获得严格验证资格。
4. 排序输入继续是 HPO，原功能终点只评价。复合物不能用隐藏命中选择，不能根据本轮 AP 调整来源过滤。
5. GO 已被项目冻结为外部资料，不因找到新下载地址就改入训练图。ComplexTab 的 GO 描述可保留作来源字段，但本轮不以这些注释扩展训练边或筛选命中。
6. 复合物节点、共成员支持与两两直接互作不同；展开时保留原复合物身份和大小处理规则，不把展开边说成作者逐对证实的直接互作。

## 其他入口与实际限制

[NCBI gene2go.gz](https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2go.gz) HEAD 200，但长度为 1,395,429,231 字节（约 1.30 GiB），不是轻量人类增量。[官方 README](https://ftp.ncbi.nlm.nih.gov/gene/DATA/README) 确认它保留 GeneID、GO、证据码、Qualifier、PubMed、Category，并整合上游 GO 注释。它与人类 GOA 不是可直接相加的独立来源。

QuickGO 实验性注释查询可返回结果，但本次使用的 `goAspect` 参数未实际限制方面，样例仍返回 cellular_component；不能只看到 HTTP 200 就认定过滤正确。更重要的是，本项目 GO 资料仍应遵循既有训练/外部角色。

[MaveDB API 文档](https://api.mavedb.org/docs) 可访问，但主要服务变异效应测量，不是即插即用的全基因疾病标签。[IGVF 门户](https://data.igvf.org/) 的本次小查询握手超时，未验证可用数据矩阵。旧 GWAS REST `https://www.ebi.ac.uk/gwas/rest/api/studies?size=1` 返回 HTTP 410，应重新按官方最新接口接入，不能靠旧地址推断数据缺失。

上述可访问性不等于重发布许可核验。本次没有在官网动态页面中确认每项资源的完整许可文本；交付原始整包前须保留资源与上游来源条款，不能把公开可下载统一标成 CC0。本轮保存来源 URL、下载时间和哈希，用于本地可复现分析。

## 检索说明

采用 `nature-academic-search` 的来源核对流程。当前未挂载其文献 MCP；备用 OpenAlex 查询返回 HTTP 429，随后以官方发布目录、格式说明与服务样例核对，未使用第三方抓取结果补全缺失事实。此次为数据接入可行性核对，不是完整系统综述或新增独立验证。
