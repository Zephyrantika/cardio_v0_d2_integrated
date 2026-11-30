# 候选身份与范围：正式验收结果

## 结论

日期：2026-10-23；正式运行：`candidate_scope_20261023`。
准备阶段自检和另行执行的离线 `--stage verify` 均通过，`gate_passed=true`。
协议、候选政策及迁移命令见 [实施说明](candidate_scope.md)。

上轮不能确认的 202 个旧 ID 已全部核实为非人类实体，未解决数为 0。
已冻结下一轮主候选池和纯蛋白编码池，但**没有替换默认图、训练模型或运行新排名**，
因此没有新 MRR / Recall，也不能把候选扩充数量解释为准确率提升。
未读取疾病–基因测试答案或外部验证。

## 候选范围绝对数量

| 项目 | 数量 |
|---|---:|
| 上游当前人类 GeneID 目录 | 193,953 |
| 排除的 biological-region 条目 | 128,261 |
| 主候选池（保留其他白名单类型） | 65,692 |
| 其中 protein-coding 敏感性集合 | 20,575 |
| 原始旧候选 ID | 16,606 |
| 直接有效的旧 ID | 16,402 |
| 唯一历史替换的旧 ID | 2 |
| 确认非人类、从后续候选范围排除 | 202 |
| 保留的旧原始 ID 记录 | 16,404 |
| 规范化后旧候选唯一 ID | 16,403 |
| 规范化产生的重复合并记录 | 1 |
| 主池超出规范旧候选的 ID | 49,289 |
| 小鼠 MP–gene 边：输入 / 保留 / 排除 | 37,255 / 37,255 / 0 |
| 小鼠证据人类基因：输入 / 保留 | 7,113 / 7,113 |

历史替换为 `111064648 → 101927367`、`9220 → 399687`。
规范旧范围中包括 protein-coding 16,352、pseudo 29、other 10、
ncRNA 9、unknown 2、rRNA 1。全量原始 ID 决策保留，没有删除历史记录。

主候选池类型分布：

| 类型 | 数量 |
|---|---:|
| ncRNA | 22,747 |
| protein-coding | 20,575 |
| pseudo | 17,512 |
| snoRNA | 1,200 |
| unknown | 1,197 |
| other | 846 |
| rRNA | 781 |
| tRNA | 655 |
| snRNA | 175 |
| scRNA | 4 |

这些候选未必有表型、PPI 或通路证据。零证据候选仍保留，
未标注候选不视为确认阴性。

## 202 个 ID 为什么混入旧池

NCBI Gene ESummary 五个冻结批次均得到有效身份响应，
202 个 ID 分布于 19 个 taxon：

| 实体物种 / taxon | ID 数 |
|---|---:|
| Human betaherpesvirus 5（10359） | 130 |
| Mycobacterium canettii CIPT 140010059（1048245） | 34 |
| SARS-CoV-2（2697049） | 9 |
| Human immunodeficiency virus 1（11676） | 8 |
| Bacillus anthracis Ames Ancestor（261594） | 3 |
| Salmonella enterica Typhimurium LT2（99287） | 3 |
| Candida albicans SC5314（237561） | 2 |
| Shigella flexneri 2a 301（198214） | 2 |
| 其余 11 个 taxon（各 1） | 11 |
| 合计 | 202 |

它们在旧清洗 Reactome 中有 936 条关系；原始来源追溯到 1,634 条，
其中 1,599 条的通路物种标签为 `Homo sapiens`。
问题是**人类通路标签被当成了参与基因的人类身份依据**；
感染等人类通路中也可以出现病原体实体。
实体物种应由 GeneID 对应的 taxonomy 核实，不能只看通路标签或数字 ID。

本轮身份解析不抽取响应中的疾病说明、MIM 或功能摘要；
每项身份记录保存响应文件及 JSON 定位，每条通路支持保存原行号。

## 单独保留的原始数据问题

旧文件 `data/raw/reactome/NCBI2Reactome_All_Levels.v97.txt` 共扫描 534,483 行。
末行（GeneID `51363`、通路 `R-HSA-71387`）仅 4 列，预期为 6 列，
且通路名中断，说明存在尾部不完整问题。该异常涉及的 ID 不属于本次 202 个目标。

原文件 66,605,765 字节，SHA256：
`c947d6523180840ef5dfd1fd514705ed805f9a83284805123ac5466b72ce6bfd`。
未修补、重写或覆盖原文件；原始异常行保存在 `reactome_trace_audit.parquet`。
目标 ID 格式异常数为 0，因此候选身份门槛通过；
同时 `reactome_full_source_certified=false`、
`reactome_malformed_source_requires_review=true`。
**这次不能宣称整份旧 Reactome 数据已经完整验收，也没有推算未知缺失行数。**

后续已另立 `reactome_v97_complete_20261023_final` 完成同版本完整快照修复、
同规则对照及独立复算，见 [Reactome 修复结果](reactome_snapshot_results.md)。
旧文件、上述历史结论及候选验收契约保持原样。

## 验证、产物与下一步

完整测试为 **573 passed**，另有 1 条既有 Windows pytest 缓存目录权限警告。
新增 29 项测试覆盖身份解析、类型政策、历史合并、异常审计、
不读取答案的端到端运行、目录迁移、篡改拒绝与拒绝覆盖既有运行。

正式产物：

- `data/processed/candidate_scope/candidate_scope_20261023/`
- `outputs/candidate_scope/candidate_scope_20261023/`

`summary.json` 保存转换计数，`contract.json` 冻结来源和代码，
`manifest.json` 保存完整产物指纹。独立核验重算全部决策与追溯表。

下一步先处理 Reactome 完整来源问题：在新目录取得完整快照并单独清洗，
保留旧源和历史实验。随后冻结评分与聚合策略，在相同候选池、相同隔离规则下，
比较仅人类、仅小鼠和双通道，并分别报告规范旧范围与扩充范围。
此前 16,606 池的历史成绩不能当作新口径的匹配对照。
