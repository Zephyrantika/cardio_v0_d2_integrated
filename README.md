# Cardio Mechanism System

面向心血管免疫代谢研究的表型驱动基因优先级排序与候选机制分析系统。

本项目已从最初的 **V0 RWR 基线**发展为多模块研究系统。当前推荐流程为 **官方 HiPhive 完整模式主排序 + 独立 C0 表型约束网络传播 + Leiden 候选模块与证据解释**，并配套数据审计、功能筛选评价和复现工具。

更新日期：2026-11-28。仓库沿用 `phenotype-network-v0` 名称；历史 V0/V1 算法和封存结果继续保留。当前默认流程使用 CPU，无需 GPU 或大模型服务。

## 系统流程

```mermaid
flowchart TD
    A[带来源和权重的 HPO 表型] --> B[标识校验、去重与输入审计]
    B --> C[官方 HiPhive：主基因排序]
    B --> D[C0：持续表型约束网络传播]
    K[本地官方 Exomiser 知识库] --> C
    G[HPO / 基因 / Reactome 异质图] --> D
    D --> E[加权 Leiden 候选模块]
    D --> F[网络路径与节点贡献研究]
    C --> H[两路排名、模块、审计与报告]
    E --> H
    F --> H
    H --> I[功能筛选、模块稳定性与人体数据评价]
```

HiPhive 和 C0 使用同一套清洗后的 HPO；HiPhive 使用表型集合，连续权重只进入 C0。两路分数独立发布，C0 路径说明本地网络支持。HiPhive 使用本地官方资源，评分失败时明确退出。

## 方向二完整整合

方向二（v1d2）的完整流程已随仓库发布在 `v1d2_full/`，含 Python 包、61 个脚本、五折分数矩阵与扰动划分、26 组候选结果、最终选点模块与 A/B/C 分级。入口为 `scripts/run_v1d2_full.py`，说明见 `docs/v1d2_full_integration.md`。

原有 `undergraduate_integration.py` 只保留核心邻居交换，作算法片段使用。
## 当前模块与数据

| 模块 | 方法与作用 |
| --- | --- |
| 数据整合 | HPO、MONDO、NCBI Gene、Reactome 标识统一；保留来源、未映射及移除记录 |
| 异质图 | 分关系 SciPy 稀疏矩阵、关系内归一化与固定类型预算 |
| 主排序 | Exomiser 15.1.0 / 2512 phenotype 数据库的官方 HiPhive 完整模式 |
| 网络分析 | C0 持续固定查询 HPO 的扩散；加权 Leiden 提取候选模块 |
| 机制解释与检验 | 真实网络路径、节点删除贡献、扰动稳定性及随机表型对照；按实验单独运行 |
| 多层评价 | 疾病知识恢复、Emmer/Goedeke 等功能筛选、PESA/MESA 等人体关联 |
| 扩展接口 | 带来源的临床表型输入与单位、时间审计，为未来私有数据保留接口 |

默认图含 **87,664 个节点**：19,836 个 HPO、65,692 个基因、2,136 条通路，共七类有向关系矩阵。核心来源为 HPO、NCBI、MONDO、STRING 和 Reactome；ClinGen、Orphadata、G2P、小鼠等扩充数据按各实验的来源资格使用。HiPhive 官方知识库与本地构图资产分别管理。

数据规模、来源用途及各研究分支的实际状态见[各模块算法、数据与结果汇总](docs/项目各模块算法数据与结果汇总_20261126.md)。

## 实验结果

### 疾病知识恢复

固定 **451 个疾病、216 个家族、16,992 个候选基因、567 个唯一阳性对**。以下为历史结果的独立复核，属于知识辅助的已知基因恢复。

| 方法 | MRR | Hit@10 | Hit@20 | Recall@500 | 首个阳性排名中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史 RWR | 0.055420 | 0.093126 | 0.150776 | 0.520013 | 339 |
| 官方 HiPhive 完整模式 | 0.756742 | 0.842572 | 0.869180 | 0.936426 | 1 |

官方数据库可能包含对应疾病知识，这组结果不能代表严格未知基因预测。另行开展的家族隔离实验采用不同候选集和供体禁入规则，详见模块汇总。

### LDL 摄取功能筛选

固定脂质表型画像，在各研究完整实测基因范围内评价。这与上面的疾病知识恢复是不同任务。

| 功能研究 | 方法 | AP | Top500 命中 | Recall@500 |
| --- | --- | ---: | ---: | ---: |
| Emmer：19,353 基因，75 命中 | C0 | 0.01337812 | 9/75 | 0.120000 |
| Emmer | HiPhive | 0.00981090 | 5/75 | 0.066667 |
| Goedeke：19,322 基因，314 命中 | C0 | 0.01928292 | 13/314 | 0.041401 |
| Goedeke | HiPhive | 0.01729393 | 8/314 | 0.025478 |

HiPhive 的疾病知识恢复较强；在这两项功能筛选中，C0 的 AP 与 Top500 覆盖更好。完整条件、排名口径与审计见[主排序接入和实际效果](docs/cardio_primary_ranking_results_20261125.md)。

### 最新独立实验：机制模块精修

已在 [cvd_v1_d2](https://github.com/Zephyrantika/cvd_v1_d2) 的固定版本上完成 **452 疾病、五折**模块主线复现。与约 25 基因的截断基线相比，精修模块平均大小 24.99 → 24.44，已知关联命中 **30/556 → 48/556**，宏 Recall **6.0426% → 9.8655%**，独立扰动平均复现率 **0.730549 → 0.852387**。

未截断原模块仍命中 52/556，精修模块也仍有连通性问题；该方法保留为候选压缩研究组件。完整结果、作者数字差异及使用方式见[五折复现结论](docs/cardio_undergraduate_full_reproduction_results_20261128.md)和[复现说明](docs/cardio_undergraduate_reproduction_usage_20261128.md)。

## 安装与测试

需要 **Python 3.11**。在仓库根目录执行：

```bash
git clone https://github.com/ChenMj-work/phenotype-network-v0.git
cd phenotype-network-v0
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
pytest -q
```

Windows 使用 `py -3.11 -m venv .venv` 和 `.venv\Scripts\Activate.ps1` 替代创建、激活命令。自动化测试使用小型合成数据，无需下载大型数据库。最近一次完整验收为 **1,716 passed**。

## 运行当前系统

### 1. 准备本地资产

GitHub 包含代码、配置、测试、文档及轻量结果快照。真实查询还需要单独恢复：

- **C0 图资产**：按 [cardio_next_inference.json](configs/cardio_next_inference.json) 中 `assets` 的相对路径及 `asset_hashes` 恢复节点表、HPO 层级和七个关系矩阵。
- **官方资源**：Java 21、Exomiser 15.1.0 JAR 与 2512 phenotype 数据库；目录结构和固定哈希见 [cardio_primary_ranking.json](configs/cardio_primary_ranking.json)。

安装 Python 包不会生成这些资产。迁移已有项目时应单独复制并校验它们；历史数据准备步骤保存在 [README_HISTORY.md](README_HISTORY.md)，交付范围见[GitHub 交付与服务器迁移](docs/github_delivery.md)。

### 2. 提供表型输入

输入为 JSON 列表，包含有效 `hpo_id`、正数 `weight` 和 `source`，例如 [cardio_integrated_query.json](examples/cardio_integrated_query.json)：

```json
[
  {"hpo_id": "HP:0003141", "weight": 0.5, "source": "public_research_scenario_LDL_C"},
  {"hpo_id": "HP:0011227", "weight": 0.5, "source": "public_research_scenario_CRP"}
]
```

原始化验值需先经过有依据的表型映射与审计。

### 3. 执行查询

Linux / 服务器示例（资产就绪后）：

```bash
export CARDIO_EXOMISER_HOME=/srv/biomed/exomiser
python scripts/query_cardio_primary.py \
  --input examples/cardio_integrated_query.json \
  --output outputs/my_primary_query \
  --java /usr/bin/java
```

PowerShell：

```powershell
$env:CARDIO_EXOMISER_HOME = 'D:/biomed/exomiser'
python scripts/query_cardio_primary.py --input examples/cardio_integrated_query.json --output outputs/my_primary_query
```

资源目录可通过 `--resource-root` 传入，Java 可通过 `--java` 指定。输出目录必须新建或为空。仅运行独立 C0 时使用 `scripts/query_cardio_next.py`；完整参数与验收命令见[当前主入口](CARDIO_PRIMARY_ENTRY.md)。Linux 示例用于迁移参考，当前尚未完成 Linux 实跑验收。

### 4. 查看输出

| 输出 | 内容 |
| --- | --- |
| `gene_rankings.parquet`、`top100_genes.csv` | HiPhive 主排名及前 100 基因 |
| `ranking_concordance.parquet` | HiPhive 与 C0 全量排名对照 |
| `mechanism/` | C0 排名、候选模块与网络路径 |
| `accepted_phenotypes.parquet`、`input_audit.parquet` | 实际使用表型和输入清洗记录 |
| `ranking_audit.parquet`、`query_manifest.json` | 官方映射审计、输入及资源哈希 |

## 目录与复现约定

```text
src/                 核心 Python 代码：历史基线与当前系统
scripts/             数据准备、查询、实验、评价和交付入口
configs/             方法参数、来源合同与资产哈希
examples/            查询输入示例
tests/               小型合成数据自动化测试
docs/                方法、结果、迁移与交接说明
docs/results/        可在 GitHub 查看的轻量结果快照
data/{raw,interim,processed,folds,graphs}/  分层科学数据
outputs/             完整本地运行产物
```

原始数据不可覆盖；处理表使用 Parquet，大图使用 SciPy 稀疏矩阵。严格本地评估按疾病家族隔离，并检查测试标签及等价关系泄漏；外部评价标签与构图输入分开。随机操作记录种子，封存运行记录 SHA256，改变参数应建立新运行 ID。贡献规则见 [AGENTS.md](AGENTS.md)。

官方资源、原始数据、完整输出和机器环境独立保存。当前本地 `data/` 约 32.1 GiB、`outputs/` 约 12.0 GiB，另有官方知识库和研究环境；迁移容量需按实际资产清单估算。

## 结果解释与文档导航

当前系统提供可追溯的研究候选。默认四画像得到 52 个模块候选；尚未建立同时满足结构稳定和表型特异性要求的完整机制。新查询的模块需单独检验，已有公开功能资料的开发比较也不等于新的盲测。模型节点删除贡献、网络路径及候选模块均不构成生物学因果结论；当前尚无私有患者数据验收。

- [当前主排序与查询入口](CARDIO_PRIMARY_ENTRY.md)
- [各模块算法、数据与结果汇总](docs/项目各模块算法数据与结果汇总_20261126.md)
- [主排序接入与完整功能对照](docs/cardio_primary_ranking_results_20261125.md)
- [最新模块精修五折复现](docs/cardio_undergraduate_full_reproduction_results_20261128.md)
- [公开结果快照与哈希清单](docs/results/README.md)
- [GitHub 交付与服务器迁移](docs/github_delivery.md)
- [V0 与历次版本说明、历史运行步骤](README_HISTORY.md)
