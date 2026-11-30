# Orphadata 完整快照与严格增量审计

执行日期：2026-10-20。运行 ID：`orphadata_20261020`。
本阶段只补充和审计数据，不改变传播算法、默认图或历史结果，不读取外部验证集。

## 完整性与许可

已完整冻结官方 `en_product4.xml`（47,893,357 字节、4,357 个疾病）、
`en_product6.xml`（22,612,034 字节、4,245 个疾病），以及两个 XSD 和两个许可页面。
XML 根日期分别是 **2026-06-23 07:57:18 / 07:57:31**；10 月 20 日是获取日期，
不是新发布日，不构成时间独立验证。

保存 Orphadata / Orphanet、INSERM 归属及 CC BY 4.0 证据、URL、HTTP 头、
版本、数量和本地 SHA256。SHA256 并非官方发布校验和。
下载使用 HTTPS、压缩传输、有界大小/时长；失败部分只留 interim。
完整 XML 必须闭合、声明疾病数正确、Orpha 身份唯一；导入还核对每个关联列表数量。
不宣称通过完整 XSD 验证：旧 product4 XSD 的 OrphaNumber 与实际 OrphaCode 不一致。

## 预先固定的纳入规则

- 复用冻结 MONDO 唯一 ID/xref 映射，不按疾病名称匹配，不升级本体。
- HPO 只接受冻结 Phenotypic abnormality 子树；唯一旧词替换保留原值。
- 表型必须已验证且在线；Excluded (0%)、未知频率及原身份冲突不能作正表型。
  冻结 HPOA 的阴性/未知父断言也会保守否决对应 canonical disease/HPO。
- 频率作为确定性权重：100%→1；80–99%→0.895；30–79%→0.545；
  5–29%→0.17；1–<4%→0.025；0%→0。区间中点不是测得的真实患病频率；
  不沿用旧 HPOA 分类权重，后续加权实验需单独检验。
- DG 只接受 Assessed 的胚系致病、胚系致病 LOF、胚系致病 GOF 三类；
  易感、候选、修饰、融合、体细胞和生物标志物条目保留审计，但不纳入。
- HGNC 必须通过冻结 approved HGNC→NCBI 映射；不用 gene symbol 猜测。
  已知 ClinGen Disputed/Refuted canonical pair 保守隔离。
- Orphadata 自身表型/DG **先按同一 OrphaCode 连接**；跨数据库只允许可靠
  同一 canonical 疾病，不把父病/子型表型相互转移，不把同源重复当独立投票。
- 严格复用五折候选、训练 IC、原家族/上下位 embargo；测试 DG 标签不读取。
  不将未标注基因当作已确认阴性。

## 实测结果

| 数据层 | 输入记录 | 合格来源记录 | 合格 canonical 关系 | 相对原来源真正新增 |
| --- | ---: | ---: | ---: | ---: |
| 疾病–HPO | 116,664 | 114,816 | 114,753 | 1,015 |
| 疾病–基因 | 8,503 | 6,427 | 6,397 | 101 |

不合格记录分别 1,848 / 2,076，全部保留决定和原始 XML；
其中未解决/歧义标识分别 834 / 478。来源行不等于去重后的关系数。
原始频率为 Excluded 的 733 行没有一行成为正表型；其中 723 行以
negative_or_zero_frequency 排除，其余被更早的标识/表型门控排除。
15 条 DG 因 ClinGen 反证冲突隔离。

重点追查的 **998 对 ClinGen 缺表型 DG、398 个疾病，恢复为 0**。
这些疾病与本快照 product4 经冻结可靠映射的疾病集合交集本来就是 0，
不是折间 embargo 才把它们删掉。这支持“缺少同疾病可用表型”的诊断，
不支持用亚型表型直接填充广义疾病。

下面的“新支持”是具有正训练 IC 的候选 HPO–gene 集合增量，**不是新图的边权或排序成绩**。
控制为 ClinGen 实验的正父断言门控 matched control；
“联合”包含 ClinGen＋Orphadata，因此不能把两来源的单独数字相加。

| 折 | 联合相对控制新支持 | Orphadata 超出 +ClinGen 新支持 | 联合新增注释候选 | 超出 +ClinGen 新注释候选 | 允许恢复缺口 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,823 | 2,692 | 9 | 8 | 0 |
| 1 | 10,774 | 2,750 | 9 | 9 | 0 |
| 2 | 10,705 | 2,784 | 9 | 9 | 0 |
| 3 | 10,694 | 2,742 | 11 | 9 | 0 |
| 4 | 10,718 | 2,684 | 10 | 8 | 0 |

五折禁止来源投影均为 0。独立 Python 集合复算通过：
39 个清单内产物、2,732,830 条带来源投影的连接、scope、IC/候选门控和新增覆盖一致。
全量测试 **384 passed**，仅有既存 pytest 缓存权限警告。

## 结论与下一步边界

完成了非零但有限的证据扩充，**没有解决 998 对重点缺口，也没有证明 MRR 改善**。
不自动构图或再跑 RWR，不升级默认图。
优先下一步是独立审计 G2P Cardiac 的同疾病表型/机制证据；若仍不足，
应针对具体病型补充可追溯数据或调整研究任务层级，而不是继续增加重复数据库。
G2P、GenCC 合并和新的性能实验本轮均未实施。

若以后构图，必须消费已批准、保留来源角色的投影；不要把全部 Orpha P/G
丢进仅按 canonical MONDO 交叉连接的普通构图器，否则可能重新混合 Orpha 别名。
Orphanet 与 HPOA/ClinGen 存在知识和文献重叠，不能作独立验证。

## 产物、复现与迁移

- 配置：`configs/orphadata_audit.yaml`。
- raw：`data/raw/orphadata/orphadata-2026-10-20/`（禁止覆盖）。
- processed：`data/processed/orphadata/orphadata_20261020/`。
- 输出：`outputs/orphadata/orphadata_20261020/`。
- 全局逐行表：`phenotype_decisions.parquet`、`gene_decisions.parquet`、
  `disease_mapping.parquet`、`hgnc_mapping_audit.parquet`、`gap_recovery.parquet`。
- 每折：四类 scope 决策、`projection_decisions.parquet`、`qc.json`。
- 合约和摘要：`contract.json`、`summary.json`、`manifest.json`。

```powershell
.\.venv\python.exe -B scripts/fetch_orphadata.py
.\.venv\python.exe -B scripts/audit_orphadata.py --run-id NEW_RUN_ID
.\.venv\python.exe -B scripts/verify_orphadata.py --run-id NEW_RUN_ID
.\.venv\python.exe -B -m pytest -q
```

已有 raw 时跳过 fetch；抓取新快照必须改为新 raw 目录，不能覆盖。
代码、输入、输出均有指纹，改变处理规则需新 run ID。
服务器以 Python 3.11 CPU 运行，路径用 `Path` 与环境数据根，不需 GPU。
同步代码之外还要同步忽略于 Git 的冻结数据、ClinGen 父审计、
匹配对照准备产物、五折/本体及本轮快照。使用 `PHENOTYPE_NETWORK_*_DIR`
重定位；只 clone 代码不能重现本次真实审计。
