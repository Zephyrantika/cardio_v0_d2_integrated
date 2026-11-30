# Phenotype Network V0

> 历史文档归档（2026-11-28）。下文保留历次说明、V0 Milestone 0–13 和原始运行步骤；当前系统入口与最新结果请阅读 [README.md](README.md)。各节的版本、资源规模和测试数属于当时记录。

2026-11-28：完整项目代码、配置、测试与文档已整理供GitHub交付。
最新实验见[本科生方向二完整五折复现](docs/cardio_undergraduate_full_reproduction_results_20261128.md)，
运行与数据恢复见[GitHub交付及服务器迁移](docs/github_delivery.md)。
公开结果快照保存在[`docs/results/`](docs/results/README.md)；原始数据、完整运行产物和本地环境按现有规则独立保存。

2026-11-25 当前推荐系统入口：[HiPhive主排序与C0机制分析](CARDIO_PRIMARY_ENTRY.md)。运行 `python scripts/query_cardio_primary.py`，官方HiPhive完整模式提供主排名，独立C0保留表型约束传播、候选模块和网络解释；不混合两类分数。查询需指定本地官方资源目录。当前画像重新评分与功能评价见 `outputs/cardio_primary/primary_20261125_v1/acceptance/`；451疾病结果为既有知识恢复的独立重放。下方入口保留其历史算法和结果合同。

2026-11-14 当前整合版：[使用/输入表型/迁移](CARDIO_INTEGRATED_GUIDE.md)、[方案](docs/cardio_integrated_plan_20261114.md)、[验收与完整对照](docs/cardio_integrated_acceptance_20261114.md)。保留旧C0计算核心，整合新版输入审计、节点解释和完整验收；四情景精确复现、1253项测试通过。默认运行/核验入口 `python scripts/run_cardio_integrated.py`；可选反馈单列实验，不自动替换默认。下方为保留的历史版本记录。

2026-11-14 上一轮共同求解对照：[完整方案](CARDIO_NEXT_VERSION_PLAN.md)、[验收与绝对结果](docs/cardio_joint_acceptance_20261114.md)、[交接及服务器迁移](CARDIO_JOINT_DELIVERY.md)。表型与模块共同求解的两轮对照、背景/稳定性检查和1237项测试已完成。新模型未建立整体优势，保留原默认方法；完整执行/封存后核验入口为 `python scripts/run_cardio_joint_release.py`。当前状态见 [CARDIO_CURRENT_ENTRY.md](CARDIO_CURRENT_ENTRY.md)，下方保留各历史周期说明。

项目持续执行入口：[完整总方案](CARDIO_CONTINUOUS_EXECUTION_PLAN.md)、
[当前进度](CARDIO_PROJECT_STATE.json)、[中断后接续](CONTINUE_HERE.md)。
用户已授权在当前任务运行期间完成可执行周期，阶段之间无需逐次回复“继续”。
未来P1—P6的真实完成状态以产物和核验回执为准；原公开评价入口只负责上一轮冻结运行。

面向心血管免疫代谢研究的表型驱动异质网络疾病基因排序与机制模块发现原型。

2026-10-27 已执行公开数据持续周期 P1—P6：[结果与后续执行说明](docs/cardio_source_repair_cycle_results.md)。
断点续跑入口为 `.venv/python.exe scripts/run_cardio_source_repair_cycle.py`；
执行完成后该入口只读核对封存文件。逐来源台账、配对模块稳定性、来源删除和98项开发比较
均保存在 `outputs/cardio_source_repair/source_repair_cycle_20261027_v1/`，完整归档为同名 ZIP。
本轮确认重复记录已由原聚合公式吸收，没有证据支持修改算法默认值或声称精度提升。

2026-10-20 已完成独立 Orphadata 完整快照与五折严格增量审计：
真正新增疾病–HPO 1,015 对、DG 101 对；相对已有 +ClinGen，每折新增
HPO–gene 支持 2,684–2,784 对、无注释候选覆盖 8–9 个。
但重点 998 对缺少同疾病表型的 ClinGen 关系恢复为 0，未证明排名提升，
不改变默认图。原始/排除记录、完整计数、复算和服务器迁移见
[Orphadata 审计](docs/orphadata_audit.md)。

新增独立 **Cardio Mechanism System 0.1**：官方 HiPhive 候选排序 + 持续
HPO 约束的传播–模块反馈 + 稳定性/删除贡献/证据路径 + 中文 HTML 报告。
保留原 V0/V1，不覆盖旧结果；无患者数据时先做疾病级研究原型。
使用与服务器迁移见 [新系统指南](docs/cardio_system.md)，
任务状态见 [独立实施方案](CARDIO_SYSTEM_IMPLEMENTATION_PLAN.md)。

当前升级 **Cardio Mechanism System 0.2**：同输入五折对照、验证集反馈选择、
增强扰动与成员保留频率、Reactome/GO 描述性富集、度数匹配对照，
以及三个核心疾病最小查询的机制报告。运行需显式指定
`--config configs/cardio_system_v0_2.yaml`。
见 [0.2 实施方案](CARDIO_SYSTEM_V0_2_IMPLEMENTATION_PLAN.md)、
[运行与迁移](docs/cardio_system_v0_2.md)、
[实际验收与未完成项](docs/cardio_system_v0_2_acceptance.md)。
2026-10-14 已完成 451 疾病、16,992 候选基因的完整五折评价和结果独立复核。
五折均选择零模块反馈；HiPhive 成绩仅代表知识辅助的已知基因恢复，
不代表严格新基因发现或独立临床验证。

2026-10-22 新增冠状动脉粥样硬化的同输入最小案例对照：
HiPhive、加普通通路分析、加独立表型机制网络；三组共享主排名。
当前仅使用1个定义性HPO，没有患者数据或批准的独立验证标签。
运行、实际结果与限制见 [案例对照](docs/coronary_case_comparison.md)。

新增独立排序诊断：固定扩充实验五折与 16,606 候选基因，
比较 Recall@500、基因 HPO 谱的 Resnik/BMA 语义基线，以及 PPI/通路/本体关系消融。
不覆盖默认系统或旧结果。见 [运行与方法](docs/ranking_diagnostics.md)、
[实测结果](docs/ranking_diagnostics_results.md)。

新增独立热核扩散实验：保持扩充图与评价数据不变，验证集选择扩散时间，
与冻结及同样重选参的 RWR 对照，不替换系统默认算法。
见 [运行与评价协议](docs/heat_kernel_experiment.md)。
五折热核未改善 MRR，默认 RWR 保留；完整绝对指标见
[热核实测报告](docs/heat_kernel_experiment_results.md)。

新增独立 QDGP-HPO 量子游走实验：使用严格训练 HPO–gene 证据生成代理基因，
与相同代理种子、相同 PPI 的 RWR 及直接证据基线比较。
不使用测试疾病已知基因作种子，不等同于原论文复现，也不替换默认算法。
运行、恢复和服务器迁移见 [实验说明](docs/qdgp_experiment.md)。
五折 QDGP-HPO 未改善 MRR，同种子 PPI-RWR 对照也优于该适配版；
保留默认 RWR，完整绝对指标见 [实测报告](docs/qdgp_experiment_results.md)。

本项目第一版用于验证以下核心假设：

> 将疾病 HPO 表型转换为网络种子信号，在由表型、基因、蛋白互作和 Reactome 通路构成的异质网络中传播，能否比纯表型语义相似度更准确、更稳定地恢复疾病相关基因，并形成可解释的机制模块与传播路径。

第一版强调：

- 可解释；
- 可复现；
- 防止数据泄漏；
- 可审计的数据清洗；
- 稀疏矩阵传播；
- 模块稳定性；
- 路径级解释。

第一版不使用深度学习、图神经网络、大语言模型或 GPU。

> V0 历史验收：Milestone 0-13 均已实现；当时完整测试为 `82 passed`，跨里程碑验证为 15/15 通过。新增系统的验收单独记录，不混入 V0 历史结果。

---

## 1. 当前功能范围

V0 计划实现：

1. HPO 本体解析；
2. 心血管疾病–表型、疾病–基因基准集及临床特征注册表；
3. STRING 主 PPI 与可选 BioGRID 敏感性网络清洗；
4. Reactome 免疫代谢通路与可选 GO 功能注释清洗；
5. MONDO 疾病家族不重叠五折划分；
6. 标签泄漏检查；
7. Resnik / BMA 语义基线；
8. 异质网络 Random Walk with Restart；
9. 节点度数偏差校正；
10. 冻结 GWAS/GTEx/GO 外部验证与 Leiden / DIAMOnD 模块识别；
11. 模块扰动稳定性分析；
12. 表型到候选基因的解释路径；
13. 冠状动脉粥样硬化、心肌梗死和心力衰竭案例及临床特征桥接。

详细设计见：

- `AGENTS.md`
- `IMPLEMENTATION_PLAN.md`
- `docs/milestone_flow.md`
- `docs/server_migration.md`

---

## 2. 项目结构

```text
phenotype-network-v0/
├── AGENTS.md
├── IMPLEMENTATION_PLAN.md
├── README.md
├── pyproject.toml
├── .gitignore
│
├── configs/
│   ├── data.yaml
│   ├── graph.yaml
│   └── experiment.yaml
│
├── data/
│   ├── raw/
│   │   ├── hpo/
│   │   ├── mondo/
│   │   ├── string/
│   │   ├── reactome/
│   │   └── gene_mapping/
│   ├── interim/
│   ├── processed/
│   ├── folds/
│   └── graphs/
│
├── src/
│   └── phenotype_network_v0/
│
├── scripts/
├── tests/
│   └── fixtures/
│
├── outputs/
│   ├── qc/
│   ├── rankings/
│   ├── modules/
│   ├── paths/
│   ├── metrics/
│   └── cases/
│
└── docs/
```

---

## 3. 环境要求

推荐环境：

```text
Python 3.11
```

Milestone 0 基础依赖：

```text
numpy
PyYAML
```

可选依赖按用途分组：`data` 提供 pandas、PyArrow、Pronto 和 tqdm；`graph`
提供 SciPy、scikit-learn、NetworkX、igraph、Leidenalg 和 statsmodels；`dev`
提供 pytest 与 pytest-cov；`all` 包含 `data` 和 `graph`。

---

## 4. 安装

### 4.1 克隆或进入项目目录

```bash
cd phenotype-network-v0
```

### 4.2 创建虚拟环境

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 4.3 安装项目

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

按后续任务安装可选功能：

```bash
pip install -e ".[data,dev]"
pip install -e ".[graph,dev]"
pip install -e ".[all,dev]"
```

### 4.4 配置

统一配置入口为：

```text
configs/default.yaml
```

该文件按顺序包含 `data.yaml`、`graph.yaml` 和 `experiment.yaml`。配置路径相对于
声明它的配置文件解析，不依赖当前工作目录。数据和输出目录可通过环境变量覆盖，
例如 `PHENOTYPE_NETWORK_RAW_DIR` 和 `PHENOTYPE_NETWORK_OUTPUTS_DIR`。

## 5. 运行测试

运行全部测试：

```bash
pytest -q
```

运行某个测试目录：

```bash
pytest tests/data -q
```

运行某个具体测试：

```bash
pytest tests/models/test_rwr.py -q
```

所有自动测试必须只依赖 `tests/fixtures/` 中的小型人工数据，不得依赖完整外部数据库。

---

## 6. 数据放置

原始数据库文件由用户手动下载并放入 `data/raw/`。

原始文件不得被脚本修改或覆盖。
`data/raw/`、中间数据、处理结果和 `outputs/` 默认被 Git 忽略；仅目录占位文件进入版本库。

### 6.1 HPO

```text
data/raw/hpo/hp.obo
data/raw/hpo/phenotype.hpoa
data/raw/hpo/genes_to_disease.txt
data/raw/hpo/genes_to_phenotype.txt
```

### 6.2 MONDO

```text
data/raw/mondo/mondo.obo
```

### 6.3 STRING

```text
data/raw/string/9606.protein.links.full.txt.gz
data/raw/string/9606.protein.aliases.txt.gz
```

### 6.4 Reactome

```text
data/raw/reactome/NCBI2Reactome_All_Levels.txt
data/raw/reactome/ReactomePathwaysRelation.txt
data/raw/reactome/ReactomePathways.txt
```

### 6.5 基因映射

推荐放置 NCBI Gene、HGNC、Ensembl 或 UniProt 的标识符映射文件：

```text
data/raw/gene_mapping/
```

实际文件名通过 `configs/data.yaml` 配置。

---

## 7. 数据目录规则

```text
data/raw/
```

保存原始下载文件，永远不修改。

```text
data/interim/
```

保存中间解析、映射、未解决 ID 和审计文件。

```text
data/processed/
```

保存完成标准化、去重和质量控制的数据表。

```text
data/folds/
```

保存 disease-disjoint 交叉验证划分及 fold 特异的 HPO–Gene 边。

```text
data/graphs/
```

保存节点索引、关系稀疏矩阵和转移矩阵。

---

## 8. 计划执行顺序

完整 V0 计划按以下顺序执行：

```bash
python scripts/01_parse_hpo.py --config configs/default.yaml
python scripts/02_build_cardiovascular_benchmark.py --config configs/default.yaml
python scripts/03_clean_ppi.py --config configs/default.yaml
python scripts/04_clean_pathways.py --config configs/default.yaml
python scripts/05_make_disease_folds.py --config configs/default.yaml
python scripts/06_build_graph.py --config configs/default.yaml
python scripts/07_run_semantic_baseline.py --config configs/default.yaml
python scripts/08_run_rwr.py --config configs/default.yaml
python scripts/09_calibrate_scores.py --config configs/default.yaml
python scripts/10_prepare_external_validation.py --config configs/default.yaml
python scripts/10_run_ablations.py --config configs/default.yaml
python scripts/10_evaluate_and_validate.py --config configs/default.yaml
python scripts/11_detect_modules.py --config configs/default.yaml
python scripts/12_build_explanations.py --config configs/default.yaml
python scripts/13_build_case_reports.py --config configs/default.yaml
```

`01_parse_hpo.py` 至 `13_build_case_reports.py` 均已实现；正式运行状态与验收结果见 `docs/milestone_*_acceptance.md`。

---

## 9. 里程碑

### Milestone 0：工程初始化

目标：

- 创建 Python 3.11 项目；
- 建立 `src` 布局；
- 创建配置加载、日志和随机种子工具；
- 创建测试框架；
- 创建数据目录；
- 完成基础 README 和 `.gitignore`。

### Milestone 1：HPO 解析

输入：

```text
data/raw/hpo/hp.obo
```

输出：

```text
data/processed/hpo_nodes.parquet
data/processed/hpo_edges.parquet
data/interim/obsolete_hpo_mapping.parquet
data/interim/unresolved_hpo_terms.tsv
outputs/qc/hpo_qc.json
```

### Milestone 2：心血管疾病与表型基准集

输出：

```text
data/processed/cardiovascular_disease_phenotypes.parquet
data/processed/cardiovascular_disease_genes.parquet
data/processed/cardiovascular_disease_samples.parquet
data/processed/cardiovascular_negative_phenotypes.parquet
data/processed/clinical_feature_registry.parquet
data/interim/conflicting_phenotype_annotations.tsv
outputs/qc/cardiovascular_benchmark_qc.json
```

### Milestone 3：心血管 PPI 网络

输出：

```text
data/processed/string_gene_edges_400.parquet
data/processed/string_gene_edges_700.parquet
data/processed/string_gene_edges_900.parquet
outputs/qc/ppi_qc.json
```

### Milestone 4：免疫代谢通路与功能注释

输出：

```text
data/processed/reactome_gene_pathway.parquet
data/processed/reactome_pathway_hierarchy.parquet
data/processed/reactome_pathways.parquet
data/processed/immunometabolic_pathway_registry.parquet
outputs/qc/pathway_qc.json
```

### Milestone 5：心血管疾病家族不重叠划分

每个 fold 输出：

```text
data/folds/fold_0/
├── train_diseases.txt
├── val_diseases.txt
├── test_diseases.txt
├── train_hpo_ic.parquet
├── phenotype_gene_edges.parquet
├── candidate_gene_universe.parquet
└── leakage_report.json
```

### Milestone 6：心血管异质图

输出：

```text
data/graphs/fold_0/node_map.parquet
data/graphs/fold_0/*.npz
data/graphs/fold_0/graph_qc.json
```

### Milestone 7：心血管表型语义基线

每个 fold 输出三种 Resnik/BMA 聚合方法的完整候选基因排序：

```text
outputs/rankings/fold_0/semantic/rankings.parquet
outputs/rankings/fold_0/semantic/semantic_qc.json
```

### Milestone 8：表型驱动 RWR

每个 fold 输出验证集参数选择、测试集完整排名和收敛审计：

```text
outputs/rankings/fold_0/rwr/rankings.parquet
outputs/rankings/fold_0/rwr/validation_metrics.json
outputs/rankings/fold_0/rwr/rwr_qc.json
```

### Milestone 9：网络偏差校正

每个 fold 使用仅来自训练疾病的 1,000 次匹配 null bootstrap，输出完整校正排名、匹配记录、表型特征审计和度数相关性：

```text
outputs/rankings/fold_0/calibrated/rankings.parquet
outputs/rankings/fold_0/calibrated/null_query_matches.parquet
outputs/rankings/fold_0/calibrated/profile_audit.parquet
outputs/rankings/fold_0/calibrated/bias_correlations.parquet
outputs/rankings/fold_0/calibrated/calibration_qc.json
```

### Milestone 10–13

依次完成正式评价、消融及冻结外部验证，机制模块发现，路径解释，以及三个预注册心血管案例与临床特征桥接。详见 `IMPLEMENTATION_PLAN.md`。

---

## 10. 数据泄漏原则

本项目最重要的规则之一是：

> 测试疾病及其已知疾病–基因标签不能进入训练传播图。

具体要求：

- train、validation、test 疾病必须互斥；
- HPO–Gene 边只能由训练疾病构建；
- 测试疾病–基因关系不得存在于背景图；
- 测试标签不能进入节点特征；
- 等价的重复数据库关系也必须排除；
- 外部验证数据不得参与训练。

每个 fold 必须生成：

```text
leakage_report.json
```

所有关键检查通过后才能运行模型。

---

## 11. 核心模型

### 11.1 表型种子

对疾病 \(d\) 的表型 \(\phi\)：

\[
w_{d,\phi}
=
frequency(d,\phi)\times IC(\phi)
\]

归一化：

\[
s_d^{(0)}[\phi]
=
\frac{w_{d,\phi}}
{\sum_{\phi'\in\Phi_d}w_{d,\phi'}}
\]

Gene 和 Pathway 节点初始值为 0。

### 11.2 Random Walk with Restart

使用列向量：

\[
s^{(t+1)}
=
\alpha s^{(0)}
+
(1-\alpha)P^\top s^{(t)}
\]

默认参数：

```text
restart_probability = 0.30
tolerance = 1e-10
max_iterations = 500
```

### 11.3 偏差校正

对随机匹配表型查询构建每个基因的背景分布：

\[
Z_g
=
\frac{s_g^{real}-\mu_g}
{\sigma_g+\epsilon}
\]

最终同时保留：

- raw score；
- null mean；
- null standard deviation；
- Z-score；
- empirical percentile；
- corrected rank。

---

## 12. 评价指标

主要排序指标：

```text
Recall@1
Recall@5
Recall@10
Recall@20
MRR
Average Precision
AUPRC
```

模块指标：

```text
模块大小
内部边密度
已知疾病基因富集
功能富集
扰动稳定性
```

偏差指标：

```text
Spearman(raw score, gene degree)
Spearman(corrected score, gene degree)
```

解释指标：

```text
路径长度
路径证据覆盖
路径删除后的目标分数变化
路径重复稳定性
```

---

## 13. 质量控制

每个数据脚本必须生成 QC JSON，至少包含：

```text
input_records
output_records
removed_records
duplicate_records
unmapped_records
obsolete_records
replaced_records
unresolved_records
```

图构建还应报告：

```text
nodes_by_type
edges_by_relation
isolated_nodes
connected_components
largest_component_fraction
degree_summary
matrix_shape
matrix_nnz
row_sum_error
```

任何无法映射或删除的数据都必须可追踪。

---

## 14. 编码规范

- 使用 Python 3.11；
- 公共函数必须有类型注解；
- 公共函数必须有简洁 docstring；
- 使用 `pathlib.Path`；
- 禁止硬编码绝对路径；
- 使用结构化日志，不使用零散 `print`；
- 所有随机操作必须接受 seed；
- 处理后表格优先使用 Parquet；
- 原始文件不可覆盖；
- 不静默丢弃异常数据；
- 不创建无法运行的空 TODO 模块；
- 不提前实现后续里程碑。

---

## 15. Git 工作流

初始化：

```bash
git init
git add .
git commit -m "Initial project specification"
```

每完成一个里程碑：

```bash
git status
git diff
pytest -q
git add .
git commit -m "Complete milestone X"
```

建议每个 Codex 任务只完成一个里程碑，并在合并前审查全部 diff。

---

## 16. Codex 使用建议

每次任务开头要求 Codex 阅读：

```text
AGENTS.md
IMPLEMENTATION_PLAN.md
README.md
```

推荐提示：

```text
本次只实现当前 Milestone，不要提前实现后续模块。
完成后运行目标测试和 pytest -q。
如果测试失败，修复实现，不要删除测试或降低断言。
最后报告修改文件、运行命令、测试结果和遗留限制。
```

不要一次要求 Codex 完成整个项目。

---

## 17. 当前限制

V0 不是临床诊断系统，也不是因果推断系统。

当前版本不会：

- 处理患者级 IVUS 原始影像；
- 直接预测临床结局；
- 给出治疗建议；
- 证明某个基因是疾病因果基因；
- 直接整合全部代谢组和单细胞数据；
- 使用深度学习。

模型输出应被解释为：

- 候选疾病基因；
- 候选机制模块；
- 可追溯传播路径；
- 可供外部验证的机制假设。

---

## 18. 后续升级

V0 验证有效后，再逐步升级：

```text
V1 将固定关系权重 RWR 逐步升级为表型条件化的可学习长距离传播；
APPNP 只是一个可能的基础实现，不是 V0 依赖。
```

每次升级必须保持原有数据划分和评价框架，并与上一版本进行消融比较。

---

## 19. License

在正式公开代码前，需要根据项目归属、数据库许可和合作协议确定许可证。

在未明确之前，不建议自动添加 MIT、Apache-2.0 或 GPL 等许可证。

---

## 20. Citation

项目尚处于开发阶段，目前没有正式引用格式。

后续发布论文或软件版本后，在本节补充 BibTeX。

## 21. 全疾病背景扩充实验

新增独立的数据扩充与五折对照入口，保留原始 V0 数据与结果。
在严格排除留出 MONDO 家族后，为 RWR 引入其他疾病的公开 HPO–基因知识，
并输出未扩充严格对照、扩充组和历史 V0 的绝对指标与覆盖率。

```powershell
$env:PYTHONPATH = "src"
.\.venv\python.exe scripts/expand_disease_background.py --stage all
```

运行、泄漏规则、指标口径和服务器迁移见
[扩充实验说明](docs/background_expansion.md)；
实测结论见 [结果报告](docs/background_expansion_results.md)。

## 22. 小鼠实验表型补充

在相同严格扩充背景上，新增 IMPC 实验表型 → MGI 一对一人类同源基因 →
人工 MP–HPO 等价映射的固定五折对照。只新增证据，不替换 RWR 或放松标签隔离，
不覆盖历史数据，不自动修改新版系统默认排序。

```powershell
.\.venv\python.exe scripts/run_mouse_phenotype_expansion.py --stage all
```

前提、冻结快照、审计、来源混合与迁移见
[小鼠补充实验说明](docs/mouse_phenotype_expansion.md)；
结果见 [实测报告](docs/mouse_phenotype_expansion_results.md)。

两项固定的数据修复消融均已完成真实五折验收：
[清洗规则与复现](docs/mouse_data_repair.md)、
[完整绝对结果与限制](docs/mouse_data_repair_results.md)。
修复增加了覆盖，但没有明确排序增益，因此没有替换默认图。

## 23. HiPhive 来源消融

提供 human_only、no_human、no_ppi 的独立官方服务计算入口，
与冻结的 all 在同一批正权重 HPO、候选基因和疾病上比较。
来源变化强制重算，禁止复制 all 分数。指标含 Recall@500、
Hit@1/10/20 和配对家族 Bootstrap。
复现、资源验证、断点恢复及知识辅助/严格发现的区别见
[来源消融说明](docs/hiphive_source_ablation.md)。

四个来源的完整 451 疾病评价及独立复算已完成：
[绝对结果、来源依赖与同分诊断](docs/hiphive_source_ablation_results.md)。
去人类来源后 MRR 明显下降，去 PPI 几乎不变；这是知识辅助检索诊断，
不等于完成严格未知关系发现，也不据测试结果自动改选默认来源。

## 24. 人类知识增量与疾病级表型谱

提供同版本 HPO `genes_to_phenotype.txt` 的逐行重叠审计和原始 HPOA
正/负断言核对，避免将派生文件丢失的 `NOT` 当作新增正证据。
独立实验固定严格五折、16,606 候选及训练 IC，比较疾病级最大 BMA、
混合基因谱 BMA 与冻结扩充 RWR，不修改默认图或隔离规则。
下载、复现及服务器迁移见 [方法与命令](docs/human_knowledge_audit.md)。
真实五折已完成：[完整绝对结果与审计发现](docs/human_knowledge_audit_results.md)。
表面新增的 819 个三元组全部对应原始 `NOT`，有效新增为 0；
疾病谱最大 BMA MRR 为 `0.048830552`，未超过扩充 RWR 的 `0.067728145`，
因此未替换默认算法。这不代表 GenCC、ClinGen 等其他新来源已完成导入。
独立文件/来源/指标核验通过；完整测试为 `313 passed`。

## 25. GenCC＋ClinGen 受控增量审计

新增可靠疾病–基因断言导入、源版本/同源去重/争议隔离及严格五折增量核验，
不替换 RWR、不修改默认图、不读取外部验证集。运行、断点恢复和迁移见
[方法与命令](docs/gene_validity_audit.md)。

2026-10-20 已完成 **ClinGen＋HGNC 单源审计**：全局新增 1,207 对 DG，
严格隔离后每折新增 8,033–8,249 对派生 HPO–gene，但无注释候选只新增覆盖 2–4 个。
GenCC 因官方限流尚未下载完整，不能宣称两源合并完成或排序效果提升。
独立核验通过，完整测试 `337 passed`；
完整计数、未完成项及继续命令见 [阶段结果](docs/gene_validity_audit_results.md)。

## 26. 新增 DG 缺少表型的逐项追溯

已追溯 ClinGen 新增关系中无同疾病 HPO 的 998 对：884 对为具体亚型有表型，
23 对只有上位疾病表型，91 对在冻结来源中无同疾病或上下位表型。
未发现可可靠补回的同身份映射遗漏，新增覆盖为 0；没有把上下位关系当等价，
也没有修改默认图或生成新的排名成绩。
逐项数据、7 个未解决 MONDO、五折已有亚型支持与复现见
[缺表型审计](docs/phenotype_gap_audit.md)。

## 27. ClinGen 固定 RWR 匹配对照与新来源接口

已将单源审计的允许增量实际构图并完成真实五折，保持候选、IC、embargo、
查询种子、非 HPO–gene 图关系和历史验证 alpha 不变。
两组采用同一正父断言门控，因此直接对照是重建背景，而非清洗规则不同的历史图。

```powershell
.\.venv\python.exe -B scripts/run_clingen_rwr_experiment.py --run-id NEW_RUN_ID --stage all
```

MRR：同规则对照 `0.06815621`，ClinGen `0.06799778`；
Recall@500：`0.58711979` → `0.58305475`。MRR 配对区间跨零，
没有明确增益，故不修改默认图。完整测试 `370 passed`。
[协议与迁移](docs/clingen_rwr_experiment.md)、
[完整绝对结果](docs/clingen_rwr_results.md)。

同时完成 Orphadata、G2P 的官方接口/字段核查：
G2P Cardiac 完整 CSV 为 179 行，其中 82 条为前三档候选记录（不是最终新增）；
Orphadata 完整 XSD 与 XML 字段已核对，但本次未取得完整 XML 快照。
两者均尚未并入训练图，GenCC 不作为前置阻塞。
详见 [核查证据与接入注意事项](docs/evidence_source_readiness.md)。

## 28. Orphadata 与 G2P 完整增量审计

上述接口核查之后，已于 2026-10-20 分别完成两源的完整快照、保守清洗、
严格五折和独立复算，不修改默认训练图：

- Orphadata：新疾病–HPO 1,015 对、新 DG 101 对；超出 +ClinGen
  每折新 HPO–gene 支持 2,684–2,784 对、新注释候选 8–9 个。
  [完整协议与结果](docs/orphadata_audit.md)。
- G2P Cardiac：179 条中 79 条合格，超出已有 ClinGen＋Orphadata 新 DG
  3 对；每折新支持 4–60 对，新注释候选 0 个。
  164 条原始断言没有表型，合格断言仅 12 条提供可用 HPO。
  [断言级清洗、完整结果与迁移](docs/g2p_cardiac_audit.md)。

两源均未补回重点 998 对 ClinGen 缺表型关系；这些是支持增量诊断，
不是 MRR 改善结论。G2P 表型只用于原断言，不任意转给同疾病其他基因。
默认图、历史排名和隔离规则均保持不变；最新完整测试 `403 passed`。

## 29. 冠状动脉案例的 HiPhive 证据追踪

在冻结的同输入最小对照上，逐条核对官方响应与本地来源审查、疾病划分、
家族隔离和当前训练边，保留全部16,606候选及前100详细索引。
APOB、LDLR的合格来源本地已有，但未进入当前451病种的训练范围；
另有来源受留出疾病/家族规则禁止，不能直接补回。
13个基因的15条允许进一步审查的缺边支持已单列，未自动导入。
本轮不改图/排名，不计算MRR或Recall；结果与迁移命令见
[证据去向与复现](docs/coronary_evidence_trace.md)。

## 30. 同规则的背景疾病范围对照

新增`cohort_only`与`all_disease`独立实验，沿用相同正父断言门控、
严格训练IC、疾病/家族embargo、候选和RWR参数，不修改默认系统。
全疾病组重建边与旧ClinGen匹配对照完全一致；不是重新宣称新增数据库成果。
冠心病单HPO案例比较覆盖与排名；原451疾病冻结五折另行评价准确率。
病例没有批准的阳性标签，也不是针对该目标建立的新家族留出测试。
2026-10-22正式五折：MRR `0.04496785` → `0.06815621`，
Recall@500 `48.4328%` → `58.7120%`，首个阳性排名中位数 `388` → `190`。
冠心病精确查询连接基因 `3` → `29`，13个已审查基因的15条允许支持全部补回。
全疾病成绩复现旧匹配对照，不是新的历史最优；逐病仍有216个MRR下降，
本轮只证明范围扩充有整体收益，不等于案例准确率或独立验证。
协议、完整产物、运行和服务器迁移见
[背景范围对照](docs/background_scope_comparison.md)。

## 31. 背景扩充后的逐病失败诊断

在上述冻结五折上完成证据覆盖、有向种子可达性和216个下降疾病的配对诊断，
不训练、不改图或默认系统、不读取外部验证。复现及逐项结果见
[失败分层与下一步](docs/background_scope_failures.md)。

全疾病背景下，92个疾病前20命中、185个首阳性在21–500、164个在500名外、
10个无候选内阳性。164个500名外疾病中，106个的阳性都无背景HPO注释，
58个已有注释；553条候选内参考关系全部从查询种子可达，不能把低排名都归为断连。
216个下降疾病中108个始终无注释、41个新获注释、67个前后已有注释，
证据增加不保证排名改善。上述是事后开发集定位，不是新的成绩或因果归因。

正式运行`failures_20261023`的父实验/指标复算与产物指纹核验通过，
完整测试`497 passed`；1条Windows pytest缓存权限警告不影响执行。

## 32. 无注释失败疾病的原始证据追溯

对上述106个“无背景HPO注释且首阳性在500名外”的疾病完成逐来源核对：
55个只剩自身有效知识，7个还涉及其他留出疾病，44个还涉及被隔离的家族/祖先。
173条有效规范来源支持全部被embargo，未发现允许却漏掉的有效来源；
这不是106个基因在原始公共库里均无记录。

另保留TNNT2的1条未解决Orphanet映射：废弃MONDO只有`consider`提示，
不自动当作等价映射，其提示目标也仍被本折隔离。
原始DG/HPOA逐行分账、正父断言门控重算和五折实际来源重建均通过。
默认图、隔离规则和排名不变，没有新的准确率提升。
正式产物`outputs/background_gap_trace/gaps_20261023_final/`；
逐项结论、运行命令、审计边界和服务器迁移见
[原始证据与隔离原因追溯](docs/background_annotation_gap_trace.md)。
正式产物和上游来源核验通过；完整测试`517 passed`，
1条既有Windows pytest缓存权限警告。

## 33. 全局候选与原始 MP 跨物种证据

新增独立的数据覆盖实验：统一规范全体当前人类 NCBI Gene ID，保留没有人工精确
HPO 映射的小鼠 MP 实验，并通过固定版本 uPheno 的可追溯关系建立语义通道。
每折只用通过疾病/家族隔离的训练表型计算 IC，排除根和过泛匹配。
不打开疾病–基因测试答案或外部验证，不修改默认图和历史排名。

```powershell
.\.venv\python.exe -B scripts/prepare_cross_species_evidence.py --stage all --run-id NEW_RUN
```

`all` 只表示下载、准备和覆盖验收，不表示训练或评价排名。
算法边界、审计产物、断点处理和服务器迁移见
[跨物种证据实验](docs/cross_species_evidence.md)。

2026-10-23 正式五折覆盖验收及独立核验通过：人工精确通道有支持的疾病
`195/451`，新语义通道 `449/451`。每病语义支持基因数中位数为 `5,493`，
因此这不是准确率结论，也尚无新 MRR / Recall。
全局目录含 `128,261` 个 biological-region 条目，不能直接作为排名池；
另有 `202` 个来自 Reactome 的旧候选 ID 在该轮运行时尚不能在人类目录或历史中确认；
其后续身份结论见第 34 节。
完整绝对数字、候选口径门槛和审计边界见
[覆盖验收结果](docs/cross_species_evidence_results.md)。完整测试 `544 passed`。

## 34. 候选实体身份与基因类型验收

正式运行 `candidate_scope_20261023` 已完成准备与独立复算。
202 个旧 ID 均经 NCBI Gene 身份响应确认是非人类实体，未解决数为 0；
它们出现在人类 Reactome 通路中，但通路物种标签不能作为实体物种证明。

下一轮主候选池固定为 `65,692` 个当前人类 GeneID，排除 `128,261` 个
biological-region；另存 `20,575` 个蛋白编码候选。
清洗后旧候选唯一 ID 为 `16,403`，小鼠 `37,255` 条边及 `7,113` 个基因全部保留。
没有替换默认图或运行新排名，尚无新 MRR / Recall。

```powershell
.\.venv\python.exe -B scripts/prepare_candidate_scope.py --stage verify --run-id candidate_scope_20261023
```

另发现旧 Reactome 原始文件末行只有 4 列，异常已保留且未覆盖 raw。
不涉及本轮 202 个 ID，但整份通路源尚未获完整性认证；重建通路图前须另行处理。
政策、产物与服务器迁移见 [实施说明](docs/candidate_scope.md)，
全部绝对数量和下一步门槛见 [验收结果](docs/candidate_scope_results.md)。
完整测试 `573 passed`，1 条既有 Windows pytest 缓存权限警告。

## 35. Reactome v97 完整快照修复

`reactome_v97_complete_20261023_final` 已完成准备和独立复算。
新归档主文件为 98,024,930 字节、788,194 行，格式异常为 0；
旧 66,605,765 字节文件确为其截断前缀，两份辅助表与旧版完全一致。
新源独立保存，未覆盖旧 raw、历史图、排名或默认配置。

在固定 65,692 候选及同一清洗规则下，旧源与完整源对照：
有通路支持的基因 `5,995 → 11,060`，
规范基因–通路边 `52,894 → 102,202`，
合格通路 `1,791 → 2,136`。
新增 56,849 条边，同时 21 个通路补齐后超过原定大小上限，
使 7,541 条旧边被排除；不是所有关系都只增不减。

已确认非人类 202 个 ID 的 1,599 行排除；
另有 201 个数字 ID 身份未确认、232 行非 GeneID accession 全部隔离审计。
这次仅完成数据修复，未读取疾病答案或外部验证，没有新 MRR / Recall。

```powershell
.\.venv\python.exe -B scripts/prepare_reactome_snapshot.py --stage verify --run-id reactome_v97_complete_20261023_final
```

来源认证边界、同规则对照和迁移见 [实施说明](docs/reactome_snapshot.md)，
逐项绝对结果、异常和首次未通过尝试见 [验收结果](docs/reactome_snapshot_results.md)。
完整测试 `607 passed`，1 条既有 Windows pytest 缓存权限警告。

## 36. 同候选人类 / 小鼠通道排名实验

新增独立实验 `channels_20261023`：比较旧 Reactome 同规则人类 RWR、
完整 Reactome 人类 RWR、原生 MP 语义匹配以及固定等权双通道。
主候选固定 65,692，另给出 16,403 规范旧候选和 20,575 蛋白编码候选的敏感性分析。
不按本轮测试成绩调参，不替换默认系统。

```powershell
.\.venv\python.exe -B scripts/run_evidence_channels.py --stage verify --run-id channels_20261023
```

公式、来源、隔离边界和服务器执行见 [实验说明](docs/evidence_channels.md)，
实际绝对结果及验收记录见 [结果文档](docs/evidence_channels_results.md)。
该五折已反复用于开发，不是新的独立验证；通路覆盖增加不自动等于准确率提高。

451 个疾病的五折预测及全量复算已完成。主候选下，旧源人类、完整源人类、
仅小鼠、双通道的 MRR 分别为 `0.067616 / 0.065602 / 0.003218 / 0.063972`；
Recall@500 分别为 `58.3055% / 57.5497% / 7.2709% / 46.6240%`。
双通道比完整人类 Top-10 多命中 3 个疾病，但 Top-500 少命中 47 个疾病，
因此不升为默认模型。小鼠仅为 `175/569` 条阳性关系提供非零分，
下一步先追查目标基因侧覆盖与语义匹配缺口。完整测试 `621 passed`。

## 37. 小鼠证据缺口逐来源审计

`mouse_gaps_20261023` 已完成正式诊断和独立重建核验。
569 条参考关系中，300 条的合格同源基因在冻结 IMPC 正向导出中无断言，
29 条不在冻结蛋白编码同源表，16 条的原始断言全部被过滤；
另 49 条虽有原生 MP，但无正权重且通过特异性门槛的查询匹配。
其余 175 条具有非零小鼠分数。

“导出无记录”不是阴性或未做实验的证明。11 条缺失关系涉及仅 sex
字段不符合当前规则的记录，但 `not_considered` 语义尚未核实，
本轮未放宽过滤；不能直接宣称已经恢复。
已追踪全部 224 条受支持参考关系的 45,861 个 HPO × MP 配对，
原分数逐项复算一致，没有新排名或 MRR / Recall 提升。

```powershell
.\.venv\python.exe -B scripts/audit_mouse_evidence_gaps.py --stage verify --run-id mouse_gaps_20261023
```

这是事后开发集诊断，失败清单不回填训练或用于定向补测试答案。
来源分账、逐关系解释和后续优先级见 [实际结果](docs/mouse_gap_audit_results.md)，
输入契约、服务器迁移和命令见 [实施说明](docs/mouse_gap_audit.md)。
完整测试 `628 passed`，1 条既有 Windows pytest 缓存权限警告。

## 38. 更广 MGI 实验表型证据

`mgi_evidence_20261023` 已完成完整来源获取、保守清洗和独立重建核验。
使用无疾病标签列的 `MGI_GenePheno.rpt`，按全体固定 65,692 候选统一处理，
不定向补失败答案，不更改原 IMPC 过滤规则。

| 指标 | 原 IMPC | IMPC + MGI |
|---|---:|---:|
| 有小鼠表型支持的候选基因 | 7,113 | 12,436 |
| 去重 MP–基因关系 | 37,255 | 194,767 |
| 不同 MP 词条 | 598 | 10,584 |

新增覆盖 5,323 个基因、新增 157,512 条关系；两源重叠关系不重复加权。
283,483 行源记录保留 201,646 行，拒绝的 81,837 行全部有审计。
下载中断残片保留，完整文件经同强 ETag 的逐段校验后独立冻结。
未计算新排名或 MRR，不宣称性能提升，不替换默认系统。

```powershell
.\.venv\python.exe -B scripts/prepare_mgi_evidence.py --stage verify --run-id mgi_evidence_20261023
```

来源、固定规则与迁移见 [实施说明](docs/mgi_evidence.md)，
完整绝对数量、拒绝原因及验收见 [结果文档](docs/mgi_evidence_results.md)。
完整测试 `676 passed`，1 条既有 Windows pytest 缓存权限警告。

## 39. MGI 扩充前后排名对照

独立实验 `mgi_ranking_20261024` 固定 451 个疾病、65,692 个候选及原五折；
只将原 IMPC 小鼠证据切换为 IMPC + MGI 二值并集。
人类 RWR 分数原样继承 `channels_20261023`，本轮不重跑 RWR；
原小鼠与融合分数要求逐浮点值完全复现，再比较扩充结果。
全量语义/分数核验通过后才读取开发答案；外部验证不读取。

```powershell
.\.venv\python.exe scripts/run_mgi_ranking.py --stage verify --run-id mgi_ranking_20261024
```

五组对照、固定公式、未知词条审计与服务器迁移见
[实验说明](docs/mgi_ranking.md)，实际绝对指标见
[验收结果](docs/mgi_ranking_results.md)。
这些五折已经反复用于开发，不是独立验证，不根据本轮结果自动改默认模型。

真实五折及完整报告复算验收已通过，原三个实验臂的分数与父级精确一致。
小鼠非零支持的阳性关系从 `175/569` 增加到 `484/569`；
固定融合 MRR `0.063971844 → 0.070700799`，
Recall@500 `46.6240% → 66.4249%`，
首阳性排名中位数 `507 → 152`。
仍有 101 个疾病 MRR 退步，融合 Hit@10 增量区间跨零；
完整绝对指标、同分敏感性和各折结果均见上述验收文档。
完整测试 `688 passed`，1 条既有 Windows pytest 缓存权限警告。

## 40. 扩充数据接入机制系统

`mechanism_case_20261024` 已完成病例输入冻结记录审核、
三组机制系统运行及真实数据独立复算。
HiPhive 原候选分数、映射状态及排名逐值不变；
仅扩充允许的人类背景和 Reactome，保留疾病/家族隔离。
小鼠 MP 证据独立输出，不进入主排序或机制图。

| 指标 | 原队列＋旧通路 | 全疾病＋旧通路 | 全疾病＋完整通路 |
| --- | ---: | ---: | ---: |
| 正权 HPO–基因边 | 8,792 | 261,430 | 261,430 |
| 查询直接支持基因 | 3 | 29 | 29 |
| 基因–通路边 | 52,894 | 52,894 | 101,634 |
| HiPhive Top-10 有界路径覆盖 | 1/10 | 10/10 | 10/10 |
| 模块数 | 5 | 8 | 7 |

这是网络证据覆盖增加，不是准确率提升。
本次只有一个本体定义查询 HPO，13 条待审候选继续隔离；
未读取疾病–基因答案或外部验证。没有批准的病例独立验证，
7 个模块中 M002 稳定性较弱。原始 16,606 候选仅用于保持历史主排序一致，
不等同于已清洗的人类候选池。

```powershell
.\.venv\python.exe -B scripts/run_mechanism_background.py --stage verify --run-id mechanism_case_20261024
```

输入、冻结契约及服务器迁移见 [实施说明](docs/mechanism_background.md)，
完整绝对数字、稳定性和验收见 [实际结果](docs/mechanism_background_results.md)。
独立复算核验 213 项产物；完整测试 `708 passed`，
1 条既有 Windows pytest 缓存权限警告。历史默认配置和结果保持原样。

## 41. 机制验证准备与模块边界诊断

正式审计 `mechanism_review_20261024_verified` 已完成：
扫描 1,188,619 条原始 GWAS 关联，保留冻结的两个 trait 共 2,270 条；
旧 1,695 条基因记录全部追溯成功，旧清洗逐原始行重放差异为 0。
按当前唯一人类官方现名映射，同一原排名池内的显著关联候选基因：
精确 PheCode 411.4 `56 → 60`，广义 CAD `432 → 454`。
这只是证据覆盖恢复，不是准确率提升，也未回填模型。

精确 trait 中 87 条缺符号记录全部来自 PMID 39024449，
原文件仅有 `chr:位置`、没有基因字段；下一步先确认坐标版本再补功能关联。
7 模块的稳定性已按扰动拆分，M002/M005 没有各模式均达 80% 复现的成员。
HiPhive 排名、机制图、模块成员及参数未改，批准的独立验证仍为 0。

```powershell
.\.venv\python.exe -X utf8 -B scripts/audit_mechanism_validation.py --run-id mechanism_review_20261024_verified --stage verify
```

核验会重扫 raw 并重算 13 张 Parquet、汇总和报告，共 15 项产物。
完整测试 `735 passed`，1 条既有 Windows pytest 缓存权限警告。
输入隔离、全部绝对结果、模块边界、服务器迁移及下一步门槛见
[实施与验收说明](docs/mechanism_validation_audit.md)。

## 42. 公开数据完整执行周期与断点续跑

当前授权采用完整周期持续推进：来源审计 → 冻结排名和协议 → 公开功能终点评价 → 独立复算 → 全项目测试 → 报告、封存和打包。
执行中常规步骤不需要用户逐次回复“继续”。命令只执行当前有界周期；已封存时核验现有结果，不改写历史，不表示应用关闭后仍会后台运行。

```powershell
.venv/python.exe scripts/run_cardio_public_cycle.py
```

完整路线见 [持续执行方案](docs/cardio_autonomous_execution_20261027.md)，
本轮结果、算法取舍及 draft 对应见 [公开数据完整执行报告](docs/cardio_new_sources_results.md)。
阶段状态保存在 `outputs/cardio_new_sources/new_sources_20261027_v1/execution_status.json`；
交付报告和压缩包位于 `outputs/cardio_public_cycle_delivery/new_sources_20261027_v1`。

实验主排名保留 HiPhive＋PoPS 等权 RRF(k=60)，历史默认 CLI 尚未统一为这一实验主排名。
新的 Lp(a) 数据按可获得的预印本版本单独报告；洛伐他汀细胞存活与 LDL/Lp(a) 摄取不合并成临床精度。
NCBI 别名修复作为结果暴露后的数据处理敏感性分析，保留原冻结主评价。
本轮不因单个双阳性实验或结构稳定性升级默认模型，也未获得患者/IVUS 临床验证。
