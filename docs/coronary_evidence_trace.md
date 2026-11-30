# 冠状动脉案例：HiPhive 证据去了哪里

## 本轮做了什么

2026-10-22，将冻结官方 HiPhive 响应中的证据逐条连接到本地原始断言审查、
MONDO/HPO 映射、fold 0 疾病划分、疾病家族 embargo 和当前训练边。
详细列出前100名，并统计全部16,606候选；802个未映射候选保留在尾部。

固定目标 `MONDO:0021661`、输入 `HP:0001677`，沿用
`coronary_20261022_final` 同输入对照。这是疾病级单表型研究案例，
不是患者、完整表型谱或严格未知关系发现。13个待审表型、扩展场景和GWAS
仍未批准使用；没有读取留出DG标签文件或外部验证集。

本轮只新增审计文件：不下载、不启动服务、不补边、不改默认图/模型/排名，
不计算MRR或Recall。知识库来自同版官方JAR与2512表型资源的冻结本地导出；
资源身份依赖保存的本地运行记录，不是远程服务认证。

## 实际覆盖

| 基因覆盖项 | 前100 | 全16,606 |
| --- | ---: | ---: |
| 官方成功映射 | 100 | 15,804 |
| 有自身人类疾病模型 | 86 | 3,276 |
| 自身人类模型精确命中查询HPO | 40 | 40 |
| 精确命中且原始来源审查合格 | 33 | 33 |
| 有自身小鼠模型 | 93 | 9,633 |
| 有自身斑马鱼模型 | 43 | 2,482 |
| 有PPI邻居模型 | 87 | 12,415 |
| 当前图有直接查询HPO边 | 3 | 3 |
| 有合格、隔离允许、当前缺边的自身精确支持 | 13 | 13 |
| 有合格但被疾病/家族隔离的自身证据 | 26 | 188 |

这些是重叠覆盖，不能相加或直接相减。33个合格精确命中的基因中，
20个涉及隔离来源，13个涉及范围外且允许审查的来源，2个有同来源训练边；
后2个还各有其他被隔离来源，因此合计不是35个独立基因。
直接查询边的3个基因为 LOX、MYH11、BRCC3；这是独立统计口径。

共保留47,774条匹配记录，结构异常审计0条；其中3,276条是跨展示字段
完全相同的重复匹配，已标记而非当独立研究。另有相同模型的非完全一致
记录，仍保留原遗传方式等字段。完整来源中37个自身人类模型基因涉及
疾病映射未解决；它们没有被静默删掉。

## 缺口不只是“数据库没下载全”

| 基因 | 官方来源疾病 | 本地情况 | 当前没有相应边的原因 |
| --- | --- | --- | --- |
| APOB | OMIM:144010 → MONDO:0007751；ORPHA:391665 → MONDO:0018328 | 同疾病DG、正HPO断言已存在且合格 | 不在当前451病种的训练范围内 |
| LDLR | OMIM:143890 → MONDO:0007750 | 同疾病DG、正HPO断言已存在且合格 | 同上；未受本次扩充embargo禁止 |
| MYH11 | OMIM:132900 → MONDO:0007568 | 属于训练疾病且已有查询边 | 不需要重复补边 |
| MYH11 | ORPHA:91387 → MONDO:0019625 | 另一个来源疾病在cohort外 | 同时有 `heldout_ancestor` 禁令，不能补回 |

LDLR的官方原始名称是“LDL cholesterol level QTL2”，审计保留原文，
不根据当前名称印象自行改标。APOA2等部分高分人类模型标为
`SUSCEPTIBILITY`，不满足当前TYPE D保守门控，不能直接升级为确认阳性。

在本次官方返回匹配、当前门控和训练图范围内，没有发现
`permitted_training_assertion_missing_edge`。这不是证明所有数据都没有错误。
自身人类证据的前100基因中，59个涉及训练范围外来源、26个涉及隔离来源、
21个涉及不合格来源；这些原因也可重叠。

## 后续可审查清单，不是导入批准

15条去重原始疾病–基因–HPO支持涉及13个基因：
APOB、ESR1、LDLR、ABCA1、CELA2A、LMNA、ABCG8、ZNF687、
LDLRAP1、PCSK9、PPARG、SMPD1、ABCC6。
这些支持在本地旧DG/疾病表型中已存在，不是本轮发现的新数据库增量。

清单按**具体来源断言**保留，不是整基因放行。LMNA等基因的其他疾病来源
仍可能受隔离；也不能把来源疾病的表型直接转成目标病标签。
PPI邻居的疾病关系不属于候选自身直接证据；动物模型另列，不当作直接人类HPO边。
模型分数不是最终分数的可加贡献，不能据此计算人类/动物/PPI贡献百分比。

合理的下一步是单独建立“全疾病背景、沿用疾病/家族隔离”的同规则对照，
先比较查询证据与网络覆盖，再在预先固定的合法评价集上比较排名。
这一步尚未执行；不能从当前单案例推断MRR会提升，也不能据此放松隔离。

## 产物与复现

最终报告：`outputs/cases/evidence_tracing/coronary_trace_20261022_final/REPORT.md`。
对应表格位于 `data/processed/case_evidence_trace/coronary_trace_20261022_final/`：

- `evidence_match_trace.parquet`：完整逐匹配来源、原字段定位、重复、资格、隔离与边贡献疾病。
- `structural_audit.parquet`：异常记录与原始内容；空表也写出。
- `candidate_coverage.parquet`、`top100_*.parquet`：全候选和前100详细索引。
- `reviewable_exact_assertions.parquet`：15条去重待审支持，未导入。
- `referenced_parent_assertions.parquet`：引用的5,837条父记录；其余396,425条
  按未被案例引用记录过滤计数，完整父库保持不变。

输出还包括输入/代码SHA256、处理计数、执行契约与完成manifest。
独立核验重查原始响应定位、映射、来源资格、疾病隔离、实际边、覆盖标志、
前100完整性和输入不变；它是计算一致性检查，不是生物学独立验证。

```powershell
.\.venv\python.exe scripts/trace_coronary_evidence.py `
  --comparison-dir outputs/cases/coronary_comparisons/coronary_20261022_final/comparison `
  --hiphive-store outputs/cases/coronary_comparisons/coronary_20261022_minimal/hiphive_store `
  --run-id NEW_TRACE_ID
.\.venv\python.exe scripts/verify_coronary_evidence_trace.py `
  --trace-dir outputs/cases/evidence_tracing/NEW_TRACE_ID
.\.venv\python.exe -m pytest -q
```

服务器使用Python 3.11重建环境，不复制Windows `.venv`。
复制冻结案例、分数库、知识审计/导出及其依赖的数据树，使用 `--data-root`、
`--comparison-dir`、`--hiphive-store` 和 `--output-root` 指定新路径。
入口不安装依赖或启动官方服务，run ID拒绝覆盖。旧契约绝对路径只是历史记录；
应在新根目录重新追踪生成当前路径契约，再运行独立核验，不手改旧manifest。
