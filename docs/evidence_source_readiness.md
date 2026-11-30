# Orphadata / G2P 接口与字段核查

后续状态（2026-10-20）：Orphadata 已另外完成完整快照和五折严格增量审计，
见 `docs/orphadata_audit.md`。以下保留此前“仅接口核查”的原始范围和发现；
它不再代表 Orphadata 的最新接入状态。G2P Cardiac 也已于同日完成完整快照、
断言级清洗与五折增量审计，见 `docs/g2p_cardiac_audit.md`：
79 条合格断言、相对既有联合来源新 DG 3 对，每折新支持 4–60 对，
新增注释候选及 998 对重点缺口恢复均为 0。以下“尚未完成/本轮不导入”
均指此前接口核查，不是最新状态；两来源仍未并入默认训练图。

核查日期：2026-10-20。范围仅为官方入口、响应完整性和字段，不导入训练数据，
不清洗并发布 raw 快照，不生成新图，不承诺有效新增数量或排名提升。

## 本次实际检查

| 来源 | 已核实 | 尚未完成 |
|---|---|---|
| G2P Cardiac | 官方 API 与 CSV 返回 HTTP 200；179 行、24 列，0 行列数异常 | 许可确认、可靠映射、来源重叠/冲突及严格五折有效增量审计 |
| Orphadata HPO | 官方页面、完整 XSD、XML 开头实际字段可读 | 完整且校验通过的 product4 快照 |
| Orphadata DG | 官方页面、完整 XSD、XML 开头实际字段可读 | 完整且校验通过的 product6 快照、HGNC/NCBI 与 MONDO 映射 |

G2P 首次单独连接曾返回空响应，后续正式有界核查已完整成功；
不能据单次网络失败认定来源不可用。两次完整 Cardiac CSV 的本地 SHA256 相同。
Orphadata 两个 XML 本次忽略 Range，25 秒到期时只收到部分内容；
仅用作字段样本，未发布为 raw。观察到的 XML 根日期均为 2026-06-23，
不称其为 2026-10-20 新发布快照。

元数据：

- `outputs/evidence_source_readiness/source_readiness_20261020/`
- `outputs/evidence_source_readiness/orphadata_gene_schema_20261020/`
- `outputs/evidence_source_readiness/g2p_field_audit_20261020/`

JSON 保存 URL、HTTP 状态、curl 错误、字节数、观察内容 SHA256、完整性与字段。
本地 SHA256 不是官方发布校验和，部分内容 SHA256 不能验证完整数据集。

## G2P 接入要求

官方端点：

```text
https://www.ebi.ac.uk/gene2phenotype/api/panels/
https://www.ebi.ac.uk/gene2phenotype/api/panel/Cardiac/download/
```

Cardiac 面板更新日期为 2026-09-18；179 条记录对应 112 个基因，
不是 179 对有效新增 DG。分类：definitive 69、strong 5、moderate 8、
limited 47、disputed 49、refuted 1。前三类仅有 82 条候选记录，
仍需映射、去重、冲突隔离与 embargo，不能当作最终增量。

关键输入：`g2p id`、`hgnc id`、`disease MONDO`、`disease mim`、
`allelic requirement`、`confidence`、`phenotypes`、`publications`、
`molecular mechanism`、`date of last review`。
本次样本 HGNC 为裸数字（如 `6240`），MONDO 带前缀；
`phenotypes` 为分号分隔 HPO。保留原值，再可靠映射 HGNC→NCBI。

**表型列表包含遗传方式（如 HP:0000007），不可全部作为疾病表现。**
应通过冻结 HPO 本体限制到 Phenotypic abnormality 子树，并单独保留 MOI。
LGMDE 线程、机制和遗传方式不可丢弃；不同数据库可能复用同一论文或 ClinGen
断言，不能增加来源票数，也不能当作独立外部验证。

## Orphadata 接入要求

官方页面：

```text
https://sciences.orphadata.com/phenotypes/
https://sciences.orphadata.com/genes/
https://www.orphadata.com/data/xml/en_product4.xml
https://www.orphadata.com/data/xml/en_product6.xml
```

两个官方页面均指向 CC BY 4.0；正式接入需保存当次许可与来源归属。
product4 表型与 product6 DG 按同一 OrphaCode 身份连接，再做可靠 MONDO 映射；
不通过疾病名称模糊匹配强行纳入。歧义或无可靠映射的记录进入审计表。

product4 实际包含 `OrphaCode`、`HPOId`、`HPOFrequency`、
`DiagnosticCriteria`、`ValidationStatus`、`ValidationDate`。
**旧 product4 XSD 列出 OrphaNumber，当前实际 XML 使用 OrphaCode**，
不能只按旧模式硬编码。频率类别须保留并预先定义数值转换，不能猜测。

product6 包含 `DisorderGeneAssociationType`、`DisorderGeneAssociationStatus`、
`SourceOfValidation` 和 `ExternalReference/Source/Reference`。
应区分致病关联、易感关联和其他作用；保留验证状态、基因原始引用，
不得把所有基因条目无差别投影到全部 HPO。

## 继续执行顺序

1. 完整冻结 Orphadata 两份快照与许可；校验完整性，不发布截断 raw。
2. 先做同身份连接、频率、映射、来源去重及 embargo 审计。
3. 根据“严格隔离后新正边/新覆盖阳性”决定是否值得再跑固定 RWR 对照。
4. G2P 单独接入与评价，不把不同来源增量直接相加；GenCC 不作前置阻塞。

本轮不自动执行以上完整导入，以免把接口核查扩张成未经审计的新训练集。
重跑检查使用新目录，命令例如：

```powershell
.\.venv\python.exe -B scripts/check_evidence_source_readiness.py --output-dir outputs/evidence_source_readiness/NEW_RUN_ID
```
