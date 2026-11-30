# G2P Cardiac：定向补证与五折增量审计

日期：2026-10-20；运行：`g2p_cardiac_20261020`。
本轮完成完整快照、保守清洗、五折隔离与独立复算，**未构图、未运行新 RWR，
未修改默认图，也不声称 MRR 提升**。

## 来源与使用边界

官方 Cardiac 导出为 179 条记录、112 个基因、24 列；面板更新日期为
**2026-09-18**，不是下载日。CSV 行数、基因数与各置信等级数量均与同次
官方 panels API 一致，无行列数异常。所有原始列、响应头、下载元数据、
本地 SHA256、站点页面及站点许可代码包均已保存。

官方站点明确区分代码许可与数据许可：本次冻结的页面代码中，G2P **数据**
为 CC BY 4.0，并要求发表使用数据的工作时引用最新 G2P 论文。保留
Gene2Phenotype、EMBL-EBI 与专家策展者归属；本地哈希不是官方发布校验和。
此数据与 ClinGen/HPOA 可共享论文，不是独立外部验证或时间留出数据。

## 清洗规则与逐行结果

- 预先接受 `definitive / strong / moderate`，不把 limited、disputed、
  refuted 当正证据，也不将未标注基因当确认阴性。
- HGNC 裸数字先规范化，再使用冻结的 approved HGNC→NCBI 映射；不用符号猜测。
- 所有提供的 MONDO/OMIM 必须在冻结 MONDO 中可靠且一致；缺失可选 OMIM
  不影响已有可靠 MONDO，已提供但冲突的标识不能静默回退。
- G2P/ClinGen 已映射 disputed/refuted 对保守否决同 canonical pair 的
  G2P 正断言，跨遗传方式不另行放行。保持原有默认来源不变。
- 保留稳定 G2P ID、原始行、遗传方式、变异后果、机制及支持、论文、
  日期和评论。机制只属于原断言，不分配给同疾病的所有基因。
- HPO 限于冻结 Phenotypic abnormality 子树；遗传方式单独保留。
  处理唯一 obsolete replacement，并否决既有负/未知父断言。
- **G2P 自带表型只支持本断言的基因**。另允许冻结 HPOA/Orphadata
  合格的同疾病表型支持 G2P DG，保留 profile 身份和来源；不转移上下位疾病表型。

179 条断言中，97 条不属预定正等级，3 条存在疾病标识冲突，79 条合格，
对应 **70 对**去重疾病–基因。相对原来源新增 8 对；相对
原来源＋ClinGen＋Orphadata，只新增 **3 对**。

3 条冲突为 FHL1/G2P03293、CRYAB/G2P03443、TTR/G2P03517：
各自导出的 MONDO 与 OMIM 在冻结本体中落在不同疾病。它们已隔离，
不能由此直接断言 G2P 错误，也不能不经复核就替换冻结本体。

| 表型展开决定 | 行数 |
| --- | ---: |
| 合格断言级正表型 | 297 |
| 合格断言但表型为空 | 67 |
| 非表型异常项（包括遗传方式） | 13 |
| 父断言不合格 | 137 |
| 总输入 / 合格 / 排除 | 514 / 297 / 217 |

原始 179 条中 **164 条表型列表为空**；合格 79 条中只有 **12 条**
提供可用表型。297 个去重断言三元组中，对比既有来源有 73 对新的
canonical 疾病–HPO 列举；**不将这些列举发布成可任意转给其他基因的疾病谱**。
合格机制字段为 loss of function 22、gain of function 9、
undetermined 48；未把变异后果、评论或 undetermined 推断为已证实机制。

## 五折实测

固定既有 451 疾病分折、16,606 候选、训练 IC 以及家族/祖先/后代 embargo；
不读取留出 DG 标签或外部验证集。下表都是正 IC 候选的**无权支持集合**
增量，不是新图边权、独立来源票数或排序结果。

| 折 | G2P 相对匹配控制新支持 | 超出 +ClinGen | 超出既有 ClinGen＋Orphadata 支持 | 新注释候选 | 缺口恢复 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 41 | 29 | 7 | 0 | 0 |
| 1 | 75 | 26 | 4 | 0 | 0 |
| 2 | 131 | 82 | 60 | 0 | 0 |
| 3 | 93 | 81 | 59 | 0 | 0 |
| 4 | 38 | 26 | 4 | 0 | 0 |

五折禁止来源投影均为 0。每折数字不能相加作为全局独立证据数。
既有联合支持用于集合差，不代表完成了 G2P 反证对所有旧来源的重新协调；
以后若正式合并构图，仍须先重审跨来源冲突与机制作用范围。

## 为什么仍未补上重点缺口

998 对 ClinGen 缺表型 DG（398 疾病）中：
同疾病可用表型列举恢复 **0**，精确 DG 断言恢复 **0**，
五折有效支持恢复 **0**。并非单纯被 embargo 清除：
G2P 合格断言虽命中其中 5 个疾病，但这些断言的表型列本来就是空的。

| 命中疾病 | G2P 基因 | G2P ID | 表型列表 |
| --- | --- | --- | --- |
| MONDO:0005021 | FLNC | G2P03270 | 空 |
| MONDO:0044970 | SLC25A4 | G2P03447 | 空 |
| MONDO:0018943 | BAG3 | G2P03448 | 空 |
| MONDO:0000591 | ACTN2 | G2P03717 | 空 |
| MONDO:0005045 | FHOD3 | G2P03718 | 空 |

其中 FLNC、BAG3、FHOD3 是原缺口中的精确 DG，仍无可用 HPO。
真正新于既有联合来源的三对为 TNNT2–MONDO:0007267、
SLC25A4–MONDO:0044970、ACTN2–MONDO:0000591；三条均无自带 HPO。
TNNT2 可借已有合格同疾病谱在 fold 2/3 生成支持，但并非覆盖新的未注释基因。

结论：Cardiac 面板提供了有限的机制元数据和证据增量，**未解决主要表型缺口**。
不据这些小增量自动再跑 RWR。下一步应优先核对上述精确病型的可追溯
同疾病表型和三条标识冲突；新增来源仍应先验收精确身份/表型增量，
而不是累加数据库条数或把广义疾病、亚型与不同机制混为一类。

## 产物、验证与服务器迁移

- 配置：`configs/g2p_audit.yaml`。
- raw：`data/raw/g2p/cardiac-2026-10-20/`，禁止覆盖。
- processed：`data/processed/g2p/g2p_cardiac_20261020/`。
- 输出：`outputs/g2p/g2p_cardiac_20261020/`。
- 逐行表：`assertion_decisions.parquet`、`phenotype_decisions.parquet`、
  `malformed_rows.parquet`、`disease_mapping.parquet`、`gap_recovery.parquet`。
- 每折：scope 表、`existing_qualified_profiles.parquet`、
  `projection_decisions.parquet`、`qc.json`。
- 独立验证通过 38 个产物、179 条原始记录字段守恒和 7,139 行投影；
  使用 Python 集合重算来源、作用范围、候选/IC 门控及增量。
- 全仓库测试 **403 passed**，只有既存 pytest 缓存权限警告。

```powershell
.\.venv\python.exe -B scripts/fetch_g2p.py
.\.venv\python.exe -B scripts/audit_g2p.py --run-id NEW_RUN_ID
.\.venv\python.exe -B scripts/verify_g2p.py --run-id NEW_RUN_ID
.\.venv\python.exe -B -m pytest -q
```

已有快照时跳过 fetch；新快照必须改 raw 目录，新规则必须使用新 run ID，
不要修改已完成审计的指纹代码后沿用旧成绩。服务器使用 Python 3.11 CPU，
无需 GPU 或新依赖。除代码外，应同步本轮快照、processed/outputs、
Orphadata 与 ClinGen 父审计、固定 RWR 匹配对照准备数据、本体和五折数据；
只 clone Git 不能复现真实审计。数据根用 `PHENOTYPE_NETWORK_*_DIR`
重定位，不搬运 Windows `.venv`。
