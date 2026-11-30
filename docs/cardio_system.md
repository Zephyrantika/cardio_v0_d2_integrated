# Cardio Mechanism System 0.1：使用与迁移

这是按心血管 draft 研究链实现的独立研究原型，保留原 V0/V1 代码和结果。
它不是临床诊断软件，也不是“用 HiPhive 代替整个项目”：
官方 HiPhive 负责知识辅助候选排序，独立机制引擎负责表型持续约束的网络分析。

## 1. 本版做了什么

```mermaid
flowchart TD
  Q[规范化 HPO、权重和来源] --> H[官方 HiPhive：冻结库或显式 REST]
  Q --> S[训练折 IC 加权、持续 HPO restart]
  G[核验训练来源后重建稀疏异质图] --> S
  S --> M[传播与信号加权 Leiden 模块交替]
  M --> F[模块内部边反馈、关系重新归一化]
  F --> M
  M --> A[扰动稳定性、节点与边删除贡献、支持路径]
  H --> R[冻结候选排序]
  R --> E[冻结后评价与外部证据]
  A --> E
  E --> O[中文 HTML、Markdown、完整 Parquet、审计与校验和]
```

- HPO 废弃词替换、权重最大值去重、未知 ID 和图外记录审计。
- 校验疾病/家族分离、训练边贡献疾病、旧泄漏报告；不直接使用旧图缓存。
- 固定 HPO restart；RWR → 信号加权 Leiden → 模块内部关系反馈 → RWR。
- HPO 丢弃、边权噪声、网络抽样，每种默认 3 次，重新执行完整机制算法。
- 节点删除重新计算机制；响应量排除被删除节点自身，保存正负贡献。
- 有界路径搜索，支持直接 HPO–gene、PPI 和通路路径；不是穷举。
- 预测冻结后读取已知标签、GWAS/GTEx 和可选独立证据。
- 保存实际运行环境、随机种子、有效参数及输入/输出 SHA-256。

全图使用 SciPy 稀疏矩阵，Leiden 仅在默认最多 300 基因、80 通路的候选子图上运行。
本版没有训练深度学习模型，没有 GPU、患者数据或新增安装步骤。

## 2. 直接启动

在仓库根目录，使用已有 Python 3.11 环境：

```powershell
.venv/python.exe scripts/run_cardio_system.py `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --disease MONDO:0012586 --evaluate --run-id my_cad2_run
```

`--data-root` 指向已有 V1 清洗数据所在的仓库根，不是 `data/processed` 目录。
本机已使用上述 V1 数据及冻结 HiPhive 库运行验收。每次指定新的 `--run-id`；
已有结果和失败运行均不会覆盖。运行后打开相应 `report.html`。

纯训练图排序可显式选择：

```powershell
.venv/python.exe scripts/run_cardio_system.py `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --disease MONDO:0012586 --engine rwr --run-id rwr_cad2
```

它不需要 HiPhive，但**不承诺与官方排序相同的恢复能力**；排序器失败不会自动降级。
整折批量报告使用 `--all-test --fold 0 --evaluate --run-id fold0_reports` 替代 `--disease`。
默认完整机制分析逐疾病运行，耗时和磁盘开销会增加；本轮未执行全部五折。

## 3. 查询输入接口

自定义输入：`--query-file examples/cardio_query.yaml --engine rwr`。
示例是合成接口演示，不是真实患者或已审定病例。

```yaml
query_id: deidentified_case_001
fold: 0
# disease_id: MONDO:0012586  # 可省略；填写时不得属于该折训练疾病
phenotypes:
  - id: HP:0001644
    weight: 1.0
    source: curated_public_annotation
clinical_measurements: []
```

`fold` 为非负整数，必须有对应已核验折文件；权重为有限正数。
仅接受 `query_id/disease_id/fold/phenotypes/clinical_measurements`，不接受姓名、病历号等字段。
机制种子为 `weight × training_IC` 归一化，全部 IC 为零时退回查询权重。
HiPhive 使用 HPO 集合，**不使用这些权重**。

已有冻结库只允许疾病 ID、HPO 集合、候选基因顺序及校验和完全匹配的查询。
新查询或改动后的 HPO 需自行管理官方 REST 服务，并显式加 `--live-hiphive`；
配置 `ranking.endpoint` 和真实资源版本，不会自动下载、启动 Java 或发送临床指标。

临床扩展端口接受 `feature/value/unit/source`：

| feature | 允许单位 |
| --- | --- |
| `ldl_c` | `mmol/L`、`mg/dL` |
| `uric_acid` | `umol/L`、`mg/dL` |
| `hs_crp` | `mg/L` |

指标只做单位/数值校验与保存，`used_by_models=False`，不自动转换为 HPO。
IVUS、斑块负荷预测和患者级风险模型尚未实现；将来需要独立结局、时间点、
伦理许可、标定规则及按患者/中心划分的验证，不能直接沿用疾病级指标。

## 4. 所需已清洗数据

路径相对于数据仓库根：

| 路径 | 必需内容 |
| --- | --- |
| `data/processed/hpo_nodes.parquet` | `hpo_id/hpo_name/is_obsolete/replaced_by` |
| `data/processed/hpo_edges.parquet` | `child_hpo_id/parent_hpo_id` |
| `data/processed/string_gene_edges_700.parquet` | `gene_a/gene_b/weight` |
| `data/processed/reactome_gene_pathway.parquet` | `gene_id/pathway_id/weight` |
| `data/processed/reactome_pathways.parquet` | `pathway_id/pathway_name/included_in_primary_graph` |
| `data/processed/reactome_pathway_hierarchy.parquet` | `parent_pathway_id/child_pathway_id` |
| `data/folds/disease_fold_assignments.parquet` | `disease_id/disease_family_id/fold` |
| `data/folds/fold_N/` | train/val/test 文本清单、candidate universe、HPO–gene edges、training IC、leakage report |
| `data/processed/cardiovascular_disease_phenotypes.parquet` | 自动疾病查询需要 `disease_id/hpo_id/frequency_weight/source_database` |
| `data/processed/cardiovascular_disease_genes.parquet` | 仅 `--evaluate` 冻结后读取 |
| `data/processed/v1/hiphive/default/` | 默认官方排序所需 `manifest.json/scores.parquet` |

折内表沿用 V0/V1 schema；HPO–gene 边必须有 `contributing_disease_ids`，
候选基因为规范 NCBI Gene ID，IC 表包含 `hpo_id/ic`。来源不满足要求时拒绝运行。
可选显示名称、免疫代谢注册表和组织背景分别来自
`external_gene_symbol_mapping.parquet`、`immunometabolic_pathway_registry.parquet`、
`gtex_cardiovascular_expression.parquet`，不参与本版排序/模块拟合。

## 5. 外部验证端口

默认不猜测 MONDO–GWAS trait 对应关系。`evidence.gwas_disease_map` 指向 Parquet，
字段为 `disease_id/trait/mapping_method`，疾病 ID 规范、疾病–trait 对唯一、
方法非空，trait 必须与已清洗 GWAS 表精确匹配。默认显著性阈值为 `5e-8`。
未配置映射时标记不可评价；GTEx 仅为组织表达背景。

`evidence.independent_table` 指向 Parquet：

```text
disease_id, gene_id, source_database, source_version, evidence_id,
used_in_graph, used_in_ranking
```

后两列必须为无缺失布尔型且全部为 false。图来源复用会被拒绝。
使用者须核对证据也未进入官方排序知识库；这里只记录操作者独立性声明，
不等于自动证明所有知识资源互不重叠。两种外部输入均在预测冻结后读取，
不能用来反复挑选参数后仍称“独立验证”。

## 6. 输出与解释

默认输出：`outputs/cardio_system/<run_id>/<query_id>/`。

| 文件 | 含义 |
| --- | --- |
| `report.html`、`REPORT.md` | 可直接阅读的中文报告 |
| `primary_ranking.parquet`、`rwr_ranking.parquet` | 冻结的完整主排序/训练图对照 |
| `ranking.parquet` | 主排序附机制分数、独立机制排名、名称、路径搜索状态 |
| `modules.parquet`、`stability_runs.parquet` | 模块成员和逐次扰动结果 |
| `node_contributions.parquet`、`edge_contributions.parquet` | 有限数量删除实验的正负影响 |
| `paths.parquet` | 支持路径、类型、转移概率和分数 |
| `external_evidence.parquet`、`module_annotations.parquet` | 外部支持与复用图注释，明确区分 |
| `query_phenotypes.parquet`、`clinical_measurements.parquet`、`node_labels.parquet` | 实际输入和显示名称 |
| `*_audit.parquet` | 未映射、替换、重复、图外、范围外等记录 |
| `metrics.json`、`evaluation_audit.parquet` | 可选单疾病评价及图外阳性 |
| `manifest.json` | 完成/失败状态、版本、来源、有效参数、校验和 |

新图另存 `data/graphs/cardio_system/<run_id>/<query_id>/`，不覆盖旧图。
图不一致时从当前源重建并记录移除计数，不将旧缓存与新输入混用。

评价保存 MRR、Recall/Hit@1/5/10/20、首个阳性排名、AP/AUPRC 和候选覆盖率。
MRR 由首个阳性决定，**MRR=1 不等于找到了全部相关基因**。
图外阳性单独记录，AUPRC 仅为不完整标注下的探索性已知标签评价。
`path_searched=False` 不能解释为“该基因没有机制路径”。

节点贡献为其他模块基因质量的删除前后差值；负值表示删除后质量增加，不是程序错误。
累计轨迹流量依赖传播迭代数，不是归一化概率，不能直接跨查询比较。
模块划分固定点和 RWR 数值收敛分开记录；达到轮数上限不冒充模块收敛。
免疫代谢注释是 Reactome 集合重叠，不是统计富集或独立验证。
所有机制解释都是网络支持假设，**不是 HiPhive 内部解释或生物学因果结论**。

## 7. 迁移到 Linux 服务器

复制源代码、配置、示例、`pyproject.toml` 和所需清洗数据/折文件/冻结资源；
不要复制 Windows `.venv`。在服务器已有 Python 3.11 环境中运行：

```bash
export CARDIO_DATA_ROOT=/srv/cardio_data
export CARDIO_OUTPUT_ROOT=/srv/cardio_results
export CARDIO_GRAPH_ROOT=/srv/cardio_graphs
export CARDIO_HIPHIVE_STORE=/srv/cardio_data/data/processed/v1/hiphive/default
python scripts/run_cardio_system.py \
  --disease MONDO:0012586 --evaluate --run-id server_cad2
```

CLI 参数优先于同名环境变量；相对配置路径以配置文件的项目根为基准。
源代码启动不要求安装本项目；环境需有 `pyproject.toml` 中 `all` 依赖，
测试还需 `dev`。这次没有执行安装命令。实际版本在每次 manifest 中记录。
本版默认 CPU；若选择 live 官方服务，其 Java/数据库需要独立部署和版本核验。

仅复制取得使用许可的数据。第三方官方程序、分数库和数据库遵循其各自许可证，
本仓库没有打包这些资源；使用 Exomiser 前核对官方 LICENSE 及数据库发布条款，
不要把第三方资源默认当成本项目可自由再分发的文件。

## 8. 已验收和待补齐

自动化测试只使用小合成数据、模拟 HTTP 响应，不下载外部数据库：

```powershell
.venv/python.exe -m pytest -q -o cache_dir=.codex_tmp/pytest_cache
```

真实单疾病验收见 `docs/cardio_system_acceptance.md`。
三个 draft 核心疾病的精确 ID 当前缺少可用 HPO/标签，不能用冠心病亚型冒充。
全五折新系统评测、严格时间切分外部验证、患者/IVUS 数据及生物实验验证尚未完成。
后续模型可替换排序接口或模块优化器，但必须保持冻结预测、来源审计和解释边界。
