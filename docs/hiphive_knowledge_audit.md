# HiPhive 人类知识库差异审计

日期：2026-10-20。导出与审计运行 ID：`hiphive_knowledge_20261020`。

## 结论与决策

**本地 HiPhive 库可以提供检索线索，但本轮没有确认超出现有联合来源的新训练支持，
也没有修复目标 998 对疾病–基因的表型缺口。暂不据此重新构图或运行 RWR。**

这里的“0”是按照冻结映射、证据确认和严格五折隔离得到的结果，不是说库内没有
额外列举，也不是说 HiPhive 的知识辅助检索没有价值。未知来源不能直接升级为正证据。

| 核查项 | 真实结果 |
| --- | ---: |
| 数据库疾病–基因模型行 | 14,047 |
| 疾病 HPO 列表 | 12,690 |
| 列表逐项展开，包括非异常项 | 269,490 |
| 已映射原始 DG 对，尚未完成证据门控 | 11,137 |
| 超出现有联合来源的原始 DG 对 | 105 |
| 超出现有联合来源的原始疾病–异常 HPO 对 | 2,346 |
| 核验合格后新增 DG / 疾病–HPO 对 | 0 / 0 |
| 原缺口 DG 对 / 疾病 | 998 / 398 |
| 缺口中有同疾病原始 HPO 列举的 DG 对 | 1 |
| 缺口中存在精确疾病–基因模型的 DG 对，门控前 | 0 |
| 经确认恢复的缺口 / 五折有效恢复 | 0 / 0 |

“现有联合来源”指冻结 HPOA/原有 DG、ClinGen、Orphadata 和 G2P。
G2P 的断言表型没有转成可分配给其他基因的通用疾病谱。
998 对是此前全疾病 ClinGen 补证审计的缺口，不全属于 451 个心血管评估疾病。

## 来源清单、版本和读取边界

使用现有本地 `exomiser-rest-prioritiser-15.1.0.jar` 和 `2512_phenotype.mv.db`，
无需安装、启动服务或重新下载大型数据库。数据库大小 21,757,693,952 字节。
H2 使用 `ACCESS_MODE_DATA=r;IFEXISTS=TRUE;DB_CLOSE_ON_EXIT=FALSE` 打开；
导出前后数据库大小、修改时间和完整 SHA256 一致：

```text
ac2565cfd2d40985ce0411499645a0949951f30c5eeb92ebd07598f5a223b51a
```

| 库表 | 实测导出行数 | 保留信息 / 局限 |
| --- | ---: | --- |
| `DISEASE` | 14,047 | 原始疾病、名称、NCBI Gene、OMIM gene、TYPE、遗传方式 |
| `DISEASE_HP` | 12,690 | 原始疾病和聚合 HPO 列表；没有逐项 qualifier、频率、文献 |
| `ENTREZ2SYM` | 44,059 | 库内基因标识与符号；不使用符号猜测规范 ID |
| `HP_ALT_IDS` | 23,037 | 库内别名快照；不替换项目冻结映射 |
| `HPO` | 19,177 | 库内 HPO 标识与名称 |
| `METADATA` | 0 | 不能据此确认各上游数据发布版本 |

DG 行来自 OMIM 7,404、ORPHA 6,643；HPO 列表来自 OMIM 8,362、
ORPHA 4,281、DECIPHER 47。DECIPHER 列表展开 296 项，完整保留但不纳入本次
预定 OMIM/ORPHA 映射范围；表内决定名 `malformed_original_disease`
在此包含“不支持的命名空间”，不能据此称 DECIPHER ID 本身有误。

包内 `hp.obo` 声明版本 **2025-05-06**，迁移历史为 **2025-09-02**。
两者均不能证明疾病注释版本；`2512` 只是使用的包标签，不称其为最新数据。
只读取小型人类证据表及 schema，没有扫描庞大的 `HP_HP/MP/ZP_MAPPINGS`；
这些表主要存放预计算匹配记录，库文件大不等于人类正断言数量大。

冻结了官方 tag `15.1.0` 的 builder README、配置、表型 reader 和
Orphanet gene factory，以及请求结果和 SHA256；DG builder 请求超时，
OMIM terms 返回 403，Monarch 页面返回站点壳，未据此认定许可已经核清。
代码 tag 也不能证明它正是该数据库包实际使用的 builder。

## 清洗和逐行差异

所有输入保留原始字段、行号和排除原因。疾病只使用冻结 MONDO 的唯一可靠映射，
基因只使用冻结 approved HGNC→NCBI 映射；不通过名称、共享基因、祖先或亚型转移表型。
HPO 使用冻结本体和唯一 obsolete replacement，只接受 Phenotypic abnormality 子树。

表型正证据必须能回溯到同一**原始疾病 ID** 的冻结 HPOA/Orphadata 正断言；
负、零频率、未知和 canonical 冲突单独隔离。DG 限于预定 TYPE `D`、
已被既有来源接受的同 canonical DG，并否决 ClinGen/G2P 反证对。
TYPE `?/C/N/S` 不自行解释成确认致病。

| 转换 | 输入 | 合格输出 | 排除但保留审计 | 未解决标识计数 |
| --- | ---: | ---: | ---: | ---: |
| DG 模型清洗 | 14,047 | 11,734 | 2,313 | 358 |
| HPO token 清洗 | 269,490 | 248,361 | 21,129 | 1,059 |
| 精确原始疾病 DG×HPO 连接 | 286,909 | 236,103 | 50,806 | 0 |

最后一行的未解决数按转换决定名统计；连接保留的父记录仍可能含未映射字段，
不能将其解释成所有原始标识均已解决。所有阶段未记账记录为 0。
合格去重 canonical DG 为 9,524，疾病–异常 HPO 为 230,125，
不是独立数据源数或临床病例数。

原始新增 105 个 DG 对对应 108 行：57 行缺少既有来源确认、27 行 TYPE
不符合预定范围、24 行无法映射 approved NCBI Gene。
原始新增 2,346 个疾病–HPO 对对应 2,349 行：1,619 行缺少同原始疾病正断言，
698 行对应冻结负/零频率断言，32 行存在正负冲突。
行数与唯一对数分开记录，不将原始新增数当作确认可用增量。

全表还发现 704 行仅有同身份负/零断言、99 行正负冲突、
7 行 canonical 反证冲突。官方 tag 的 reader 按频率排除，但没有检查
qualifier 列；这提示需要逐条审查，**不能据不同版本快照就判定当前官方库有同一构建错误**。
17,032 个非异常项（包括遗传方式）也没有转为病理表型。

逐行差异位于 `gene_decisions.parquet`、`phenotype_decisions.parquet`，
使用 `existing_old_*` / `existing_all_prior_*` 标记区分重叠，
使用 `decision` 和 `corroborating_parent_keys` 追溯排除与父断言。
`triple_decisions.parquet` 保留两个父表行号；无基因模型或无表型列表的父记录
仍在各自完整表中，不因 inner join 静默丢失。

## 998 对缺口为什么没有恢复

997 对在可靠同疾病映射下既没有 HPO 列举，也没有精确 DG 模型。
仅 **MONDO:0015517（common variable immunodeficiency）–Gene 29851**
出现同疾病列举：`ORPHA:1572` 的 26 个 HPO。但它们无法在冻结正断言中确认，
而库中也不存在该精确 DG 模型；因此不能算恢复。
这个线索不是心血管疾病补证成果。

所以本轮“0”不只是训练 embargo 或严格证据确认把新增数据全部挡掉：
在门控之前，目标 998 对在数据库里就没有任何精确 DG 模型。
不能把亚型谱或同一基因的其他病型谱改挂到广义疾病上来制造恢复。

## 严格五折实测

固定 451 个疾病、16,606 候选、训练 IC 和原有家族/祖先/后代 embargo。
不读取测试 DG 标签或外部验证数据。以下仅为正 IC 候选的**无权 HPO–gene 支持集合差**，
不是新图边权、独立证据票数或排序指标。

| 折 | 合格来源投影行 | 相对匹配控制新支持 | 超出 +ClinGen | 超出现有全部来源 | 新候选（相对全部来源） | 缺口恢复 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 220,450 | 112 | 34 | 0 | 0 | 0 |
| 1 | 220,583 | 108 | 34 | 0 | 0 | 0 |
| 2 | 222,913 | 108 | 34 | 0 | 0 | 0 |
| 3 | 222,673 | 108 | 34 | 0 | 0 | 0 |
| 4 | 219,870 | 112 | 34 | 0 | 0 | 0 |

禁止来源的合格投影均为 0。相对旧控制每折可多注释 2 个候选，但已包含于
此前扩充来源，不能再次计作本轮新增。五折数字不能相加作为独立证据数。
联合支持仅用于集合比较，尚未重新协调所有旧来源之间的冲突。

没有改动默认图、模型或历史排名，没有新 MRR/Recall 结果。
之前 HiPhive 的高分属于保留人类疾病知识的 knowledge-assisted 检索，
不是本次严格屏蔽等价关系后的发现成绩。

## 下一步的止损与补证入口

1. 暂停继续搬运整个人类库和重跑 RWR；本轮没有足以支撑该实验的新证据增量。
2. 如继续追溯，优先处理未确认但无已知反证的 1,619 个 HPO 原始行和
   57 个 TYPE D DG 原始行：补齐原始发布版本、正负极性、精确疾病、文献和使用条件，
   不能仅凭数据库列举升级为正例。
3. 心血管补证从固定队列的精确病型和原始文献入手，
   把广义疾病与具体亚型的关系作为单独作用范围保留，不自动合并正标签。
   对本轮唯一缺口线索免疫疾病不投入心血管优先清洗资源。
4. 若后续希望使用亚型相似性，应另行预注册分层匹配/排序实验，
   不作为“清洗修复”偷偷写回标签。检索与严格未知关联发现继续分开验收。

## 产物、复现和迁移

- 配置：`configs/hiphive_knowledge_audit.yaml`。
- 导出：`data/interim/hiphive_knowledge/hiphive_knowledge_20261020/`；
  含完整小表 CSV/Parquet、schema、迁移历史、来源请求记录和只读哈希合同。
- 清洗：`data/processed/hiphive_knowledge/hiphive_knowledge_20261020/`；
  含 DG/HPO/triple 决定、映射、父断言、998 对逐条恢复表及每折投影、gap 和 QC。
- 汇总：`outputs/hiphive_knowledge/hiphive_knowledge_20261020/`；
  含 contract、summary、manifest，独立验证记录另存 `verification.json`。

独立验证已通过：24 个审计产物、14,047 行 DG 原始字段、
269,490 个表型 token、286,909 行精确原始身份连接、998 对缺口，
以及五折共 1,434,545 行投影决定均完成守恒/作用范围/集合差复算。
其中合格来源投影共 1,106,489 行；这些跨折计数不是独立证据数。
全仓库测试 **416 passed**，包括本轮新增 13 项合成测试；
唯一警告为既存 pytest 缓存目录写权限警告，无测试失败。

复现必须使用新运行 ID；已完成目录禁止覆盖。示例使用现有 Python 3.11 环境：

```powershell
.\.venv\python.exe -B scripts/export_hiphive_knowledge.py `
  --run-id NEW_EXPORT_ID --resource-root PATH_TO_COMPARATORS `
  --java-file PATH_TO_EXISTING_JAVA
.\.venv\python.exe -B scripts/audit_hiphive_knowledge.py `
  --run-id NEW_AUDIT_ID --export-id NEW_EXPORT_ID
.\.venv\python.exe -B scripts/verify_hiphive_knowledge.py --run-id NEW_AUDIT_ID
.\.venv\python.exe -B -m pytest -q
```

服务器可用相同 Python 3.11/CPU 和现有 Java JRE，资源路径由命令行传入，
数据根由 `PHENOTYPE_NETWORK_*_DIR` 重定位；不搬 Windows `.venv`，不需要 GPU。
除代码外还需要受许可允许的数据库、本体、固定 folds、前置审计与匹配控制数据；
只 clone Git 不足以复现。数据与 JAR 保持在 Git 忽略目录，不打包再分发。
AGPL 软件许可不等于 OMIM/Orphadata 等上游数据的统一授权；
本次审计未授予再分发权限，未把许可未知简单等同于生物学证据为假。
