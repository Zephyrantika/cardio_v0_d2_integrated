# 冠状动脉粥样硬化案例：输入与证据准备

日期：2026-10-22。本次只完成案例准备，不改默认模型、不运行新排名、
不增加训练标签，也不声称指标改善。

## 本次整理结果

目标是冻结 MONDO 的 `MONDO:0021661`（coronary atherosclerosis）。
它不同于更宽的 `MONDO:0005010`（coronary artery disorder），不能把所有
CAD GWAS 或早发单基因疾病表型直接搬进来。

| 项目 | 实际结果 |
| --- | --- |
| 候选 HPO | 14 项，均能映射至冻结本体 |
| 最小研究查询 | 1 项：HP:0001677，仅作疾病定义性输入 |
| 隔离表型 | 13 项，区分影像、症状、危险因素、并发症、亚型等 |
| 未批准扩展场景 | 3 个：伴狭窄、斑块钙化、伴心绞痛 |
| 无可靠 HPO 等价项 | 1 项：低衰减非钙化斑块负荷，保留出处与审计 |
| 来源 | 2 个本地冻结本体；6 篇文章经 CrossRef/Europe PMC DOI、PMID 交叉核对 |
| 精确名称 GWAS 候选 | PheCode 411.4：88 条、56 个不同基因，全部待审 |
| 更宽 CAD GWAS 候选 | 1,607 条、536 个不同基因，不能等同目标病种 |
| 批准的独立验证 | 0 条；两篇候选遗传学论文已在本地 GWAS 中出现 |
| 当前精确疾病标签 | 表型记录 0 条、已知基因 0 个；未借亚型伪造标签 |

基因数是候选记录的去重计数，不是已确认致病基因数。基因符号解析
不等于变异到基因的功能映射。未观测不是阴性，不能编造患者或出现频率。

文献整理把“文献说了什么”“HPO 表示什么”“能否进入输入/验证”分开保存。
这里只核对书目信息和摘要，不声称完成全文及补充材料评审。
SCOT-HEART 与其斑块事后分析共享队列，不当作两组独立验证。

## 文件与复现

当前交付目录：

```text
outputs/cases/coronary_case_packets/coronary_case_20261022_final/
  README.md                 # 可直接阅读的清单和六项待确认问题
  minimal_query.yaml        # 兼容现有接口；不是完整表型谱
  disease_scope.json        # MONDO 原始定义、xref、上位关系
  manifest.json             # 计数、源/产物/生成器哈希、使用边界
data/processed/coronary_case_packets/coronary_case_20261022_final/
  phenotypes.parquet
  source_registry.parquet
  review_scenarios.parquet
  unmapped_features.parquet
  gwas_mapping_proposals.parquet
  quarantined_gwas_records.parquet
  input_audit.parquet
```

源登记和人工整理规则在 `configs/coronary_case_packet.yaml`；
生成命令（仓库根目录，Python 3.11）：

```powershell
.\.venv\python.exe scripts/prepare_coronary_case.py --run-id new_case_review --fetch-sources
```

不联网复现，用已保存的 API 响应：

```powershell
.\.venv\python.exe scripts/prepare_coronary_case.py --run-id new_case_offline --source-cache data/interim/coronary_case_sources/coronary_review_20261022_verified
```

每次必须用新 run-id，旧产物和失败下载记录不会覆盖。API 下载仅取元数据，
保留检索时间及哈希；Python TLS 失败时可用系统 curl 的证书校验 HTTPS，
不关闭证书验证。没有可用连接时保留失败状态，不伪装已核验。
服务器上使用新建的 Python 3.11 环境和新 run-id，不复制 Windows `.venv`。
可用 `--data-root` 指向迁移后的数据根目录，配置相对路径不依赖 shell 目录。
历史 manifest 中的绝对输入路径仅为原运行 provenance，不承诺原地恢复。
这些大数据与运行产物被 Git 忽略，交接时需另行复制；不能只交代码。

## 下一步需要确认的不是算法，而是案例范围

先确定广义冠脉粥样硬化或预先限定的影像亚型，再确认是否有实际观测。
没有患者数据时，可以做明确标注的疾病级研究，不能称患者级验证。
3 个扩展场景未批准，不会自动生成可运行查询。

输入、参数、候选全集和证据版本确定后，再比较 HiPhive、
HiPhive 加普通通路分析、表型约束网络。先冻结预测和模块，再读取留出的
独立证据；已经阅读的文献只作背景或探索证据。与 HiPhive 知识源未核清
重叠时保留“知识辅助”表述，不声称严格未知关系发现或因果机制。

## 检查

新增合成测试覆盖标识解析、过时项替换、去重、畸形记录审计、
危险因素/结局隔离、训练病种保护、缓存核验、失败保留、禁止覆盖、
路径迁移及确定性。不需要下载大文件或启动 HiPhive。

```powershell
.\.venv\python.exe -m pytest -q
```

2026-10-22 完整测试：**438 passed，1 warning**。警告是既有 Windows
pytest 缓存目录写入权限问题，不影响测试通过。本次新增 22 项合成测试。
另以只读脚本独立复查 20 个输入哈希、10 个产物哈希及生成器哈希，均一致；
最小查询通过既有规范化接口和 fold 0 图节点兼容检查。没有运行新的基因
排名、机制实验或 HiPhive 服务，因而本包没有新增性能结果。
