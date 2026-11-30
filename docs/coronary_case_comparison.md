# 冠状动脉粥样硬化：同输入最小对照

## 本轮实际结果（2026-10-22）

最终离线复现目录：`outputs/cases/coronary_comparisons/coronary_20261022_final/`。
原始官方响应和精确分数库保留在
`outputs/cases/coronary_comparisons/coronary_20261022_minimal/hiphive_store/`；
迁移时两者需一起保留或通过新运行显式指定迁移后的分数库路径。

三组均使用 16,606 个候选，HiPhive 成功映射 15,804 个；
802 个未映射候选保留在排名尾部并写入审计，没有静默删除。

| 分析层 | 普通 Top-K 基因数 | 通路/功能检验数 | 描述性 q≤0.05 条目数 | 网络模块数 |
| --- | ---: | ---: | ---: | ---: |
| 官方 HiPhive | — | — | — | — |
| 加普通通路分析 | 300 | 8,720 | 331 | — |
| 加独立表型机制网络 | — | 52,320 | 1,207 | 6 |

这里不是三种排序算法的准确率对比：主排名完全相同，第三组新增的是
独立网络分析层。检验族规模不同，不能用 1,207 比 331 多来宣称提升。
普通分析中 Reactome/GO 分别为 1,816/6,904 次检验；
网络中分别为 10,896/41,424 次模块–条目检验。

HiPhive 前列包括 APOA2、APOB、LDLR、ABCA1、APOA1 等；
其普通 Reactome 分析出现血浆脂蛋白组装、重塑和清除
（14 个重叠基因，描述性 q=6.06×10⁻¹⁰）。
独立网络前列为 MYH11、BRCC3、LOX 等，模块涉及肌肉收缩、
细胞外基质、轴突导向及细胞周期等，不能统一称作免疫代谢机制。
两条路线正分 Top-300 重叠 33 个基因，不是准确率或验证成功率。

| 模块 | 基因数 | 50 次有效扰动平均 Jaccard | 仅网络抽样平均 Jaccard |
| --- | ---: | ---: | ---: |
| M001 | 84 | 0.786 | 0.626 |
| M002 | 88 | 0.556 | 0.372 |
| M003 | 56 | 0.780 | 0.528 |
| M004 | 30 | 0.453 | 0.415 |
| M005 | 14 | 0.527 | 0.226 |
| M006 | 23 | 0.682 | 0.338 |

模块共含 295 个不同基因。部分模块对网络抽样敏感；
这六个是待验证的计算模块，不是六个已证实的稳定机制。
单 HPO dropout 没有有效扰动，不计入上表的 50 次。

关键限制已经定位到具体输入：唯一 HPO 在当前训练图中只有 3 条直接
HPO–gene 边，连接 LOX、MYH11、BRCC3，均来自其他训练疾病，
不是目标病的已知标签。HiPhive 前10中仅1个在当前限宽路径搜索中找到
网络支持路径；搜索不是穷举，不能把其余9个说成绝对不可达。
这支持优先核查表型–脂质相关基因的证据覆盖，而不是立即再换传播算法；
它本身还不能证明补数据就一定改善排序。

本轮没有可用的批准标签或独立留出证据，MRR/Recall 和生物学有效性
仍不可评价。下一步是按来源、疾病适用范围、重复/泄漏风险整理缺失证据，
经审阅后再接入；不得为匹配结果自行批准13个待审表型或GWAS候选。

## 范围与预先固定设置

2026-10-22，在已冻结案例包上比较三个分析层：
官方 HiPhive、HiPhive 加普通通路分析、HiPhive 加独立表型约束机制网络。
疾病固定为 `MONDO:0021661`，只使用定义性 `HP:0001677`，fold 0。
它是疾病级最小研究演示，不是患者、完整表型谱或独立验证。
13 个待审表型、3 个扩展场景、GWAS 候选仍隔离，不作为输入或评价标签。

采用本仓库数据，不沿用另一数据根目录的 16,992 候选实验分数。
每次从当前 fold 候选全集重新核验。官方评分只接收 HPO 与基因 ID；
不传疾病 ID、标签、GWAS 或临床数值。原始响应、候选顺序和分数冻结后，
既有系统再从精确匹配的分数库读取。

- 普通分析：固定 Top-300 已映射正分基因，不补零分；同分按数值基因 ID。
  记录截止同分及选择/排除审计，不按富集结果修改 K。
- 网络：沿用 `cardio_system_v0_2.yaml`，300 基因、80 通路，
  Leiden seed=42，反馈为零。模块不以 HiPhive 分数为种子。
- 两组采用同版 Reactome/GO、相同有注释候选背景、最少5基因条目。
  BH 分别覆盖各资源全部条目，网络则覆盖全部模块×条目。
  不以显著条目数量比较优劣。
- 边噪声和网络抽样各20次、Leiden seed 10次；单 HPO dropout 无效，
  不计为有效稳定性。每模块200次度数匹配对照。

三组共享一份 HiPhive 主排名；第三组增加机制分析，不是提升后的新排序器。
零反馈网络排名必须与同输入 RWR 完全一致。模块、路径与删除贡献
不解释 HiPhive 内部决策，也不是生物因果或独立机制验证。

## 运行与迁移

入口不安装软件、不下载数据、不自动启动服务。使用已有 Python 3.11 环境；
服务器重建环境，不复制 Windows `.venv`。必须复制代码外的数据/资源，
并为数据、官方服务及输出设置服务器路径。旧结果不能覆盖。

首次评分需由操作者使用已验证本地官方 JAR/知识库管理服务，并提供
`service_provenance.json`、`asset_verification.json`；后者由现有
`scripts/run_hiphive_source_ablation.py` 的 `verify_resources` 核对 JAR/ZIP
SHA256 和解压内容 CRC/长度。它不远程证明 endpoint 的实际资源身份。

```powershell
.\.venv\python.exe scripts/run_coronary_case_comparison.py `
  --case-packet outputs/cases/coronary_case_packets/coronary_case_20261022_final `
  --run-id new_coronary_comparison --live-hiphive `
  --service-provenance outputs/cases/coronary_comparison_20261022_service/service_provenance.json `
  --resource-verification outputs/cases/coronary_comparison_20261022_service/asset_verification.json
```

无服务复现可改为 `--hiphive-store <上次运行的hiphive_store目录>`，去掉
三个 live 参数，并使用新 run ID。`--data-root` 指向仓库式数据根目录，
`--output-root` 指向新输出目录；配置中的 `graph_root` 或 `CARDIO_GRAPH_ROOT`
控制图产物目录。候选集合、顺序、HPO、来源参数或资源版本不匹配会报错，
不会回退到旧病种分数。历史 manifest 的绝对路径仅作原运行记录；
离线重放生成新的当前路径，原运行独立验收脚本仍需原数据路径。

## 产物与检查

输出根目录为 `outputs/cases/coronary_comparisons/<run-id>/`：

```text
hiphive_store/                     # 首次 live 调用的原始响应、分数、审计、来源
coronary_ontology_defining_only/   # 现有系统完整排名、模块、贡献、路径、HTML报告
comparison/
  contract.json                   # 评分前固定参数、图输入、代码与查询哈希
  README.md                       # 三组实际结果和解释边界
  method_summary.parquet
  ordinary_enrichment.parquet      # 完整条目族，含零重叠
  ordinary_*audit.parquet
  gene_concordance.parquet         # 完整候选双排名、模块归属
  direct_train_seed_evidence.parquet
  diagnostics.json
  manifest.json
```

```powershell
.\.venv\python.exe scripts/verify_coronary_case_comparison.py --comparison-dir <comparison目录>
.\.venv\python.exe -m pytest -q
```

独立脚本核对文件哈希、完整候选、零反馈一致性、普通选择、背景、
超几何检验、完整族 BH、Top-K 重叠、直接边训练来源，以及 live 原始响应分数。
它验证计算一致性，不验证生物学有效性；校验输出另存，不覆盖旧验收。
没有批准的标签与留出独立证据，因此本对照不计算 MRR/Recall，
也不据此选择新默认参数。
