# Cardio Mechanism System 0.2：运行与迁移

0.2 是独立 0.1 系统的工程与评价升级，不覆盖历史 V0/V1。
默认 CPU；保留已有 HiPhive 主排序，新增同输入五折对照与机制稳健性统计。
实施协议见根目录 `CARDIO_SYSTEM_V0_2_IMPLEMENTATION_PLAN.md`；
真实成绩及未完成项见 `cardio_system_v0_2_acceptance.md`。
旧输入表的完整 schema、临床端口和独立证据端口见 `cardio_system.md`。

## 1. 本版新增

- 正权重 HPO 查询冻结：匹配旧库则复用，否则显式使用相同官方资源重算。
- 451 疾病共享候选基因的五折评测，逐病/折结果与疾病家族 Bootstrap 区间。
- 验证集选择反馈强度；保留零反馈和固定 `0.5` 消融。
- 三类扰动各 20 次、Leiden seed 10 次；保存有效次数与成员保留频率。
- Reactome/GO 描述性富集、完整检验族 BH、每模块 200 次度数匹配对照。
- 三个核心疾病最小本体查询与中文机制报告；GWAS 待审映射独立隔离。
- 知识源消融 readiness 检查；缺资源库时不生成消融性能。

## 2. 五折评价

在仓库根目录，使用已有 Python 3.11 环境与只读 V1 清洗数据：

```powershell
.venv/python.exe scripts/run_cardio_system.py `
  --config configs/cardio_system_v0_2.yaml `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --hiphive-store D:/projects/phenotype-network-v0/outputs/cardio_system/cardio_system_v0_2_positive_hpo/hiphive_store `
  --benchmark --run-id my_v0_2_benchmark
```

必须显式指定 0.2 配置；CLI 默认仍保留历史 0.1 配置。
`--hiphive-store` 建议使用绝对路径，相对路径以 **data-root** 为基准，
不是以当前工作目录为基准。它必须包含 `manifest.json` 和 `scores.parquet`，
查询 HPO 集合、候选顺序、来源模式与校验和均须匹配。

工程 smoke：添加 `--folds 0 --limit 1` 并使用新 run-id；
此结果标为 partial，不能当作完整验收。完整运行默认 fold 0–4。
中断后的同机器恢复，在相同命令后添加 `--resume`；不要更改输入、
配置或包代码。若崩溃遗留 `run.lock`，须先确认原进程已经结束，
再仅移除该运行的锁；禁止在仍运行时启动第二个恢复进程。
失败结果保留，新的实验使用新的 run-id。

评价方法为 `rwr/hiphive/feedback_0/feedback_0.5/feedback_selected`。
每折验证集只选择反馈强度，测试预测冻结后才读标签；
同一疾病的失败会记入 `query_errors.parquet`，不静默删除。
HiPhive 使用 HPO 集合，网络使用训练 IC 权重，所以“同输入”不等于“同权重”。

## 3. 重建匹配输入的冻结库

历史库中有零频率 HPO，不能直接用于新正权重查询。
以下步骤不改旧库、不读取疾病–基因标签：

```powershell
.venv/python.exe scripts/run_cardio_system.py `
  --config configs/cardio_system_v0_2.yaml `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --prepare-hiphive --live-hiphive `
  --service-provenance /absolute/path/service_provenance.json `
  --run-id my_positive_hpo_store
```

只在自行管理的官方本地 REST 服务已就绪时使用 `--live-hiphive`。
`service_provenance.json` 必须与旧库的 `provenance` 完全一致，
且操作者须核验实际 JAR/数据库版本与 SHA-256；声明不是远程服务认证。
本轮用 Exomiser 15.1.0、phenotype 2512。服务和数据库不随仓库发布。
不允许把零权重改成正数、关闭输入核验或排除受影响的疾病。

输出在 `<run_id>/hiphive_store/`，包括逐病 checkpoint、审计、
`preparation_counts.json`、合同、冻结分数和校验和。恢复同样使用 `--resume`。

## 4. 核心疾病与机制报告

```powershell
.venv/python.exe scripts/run_cardio_system.py `
  --config configs/cardio_system_v0_2.yaml `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --prepare-core --run-id my_core_inputs
```

对生成的 YAML 使用 `--query-file <绝对路径> --engine rwr`、
0.2 配置和新的 run-id。三个查询分别为冠状动脉粥样硬化、心肌梗死、
充血性心衰的单个定义性 HPO，**不是完整病例或患者数据**；
充血性心衰的范围也不代表全部心衰。缺标签时不要加 `--evaluate`。
查询内容需由领域专家扩充，不能将本轮背景 fold 0 报告当作三病五折性能。

报告新增 `module_enrichment.parquet`、`enrichment_audit.parquet`、
`degree_controls.parquet`、`degree_null_runs.parquet`、
`membership_consensus.parquet`。原有完整排序、模块、删除贡献、
路径、HTML/Markdown、输入审计、环境与校验和仍保留。
单 HPO dropout 无效，报告保留其记录但不算入有效稳定性次数。
五折 benchmark 只保存排序评价，不为全部疾病生成昂贵的机制报告。

## 5. 知识源与独立证据

```powershell
.venv/python.exe scripts/run_cardio_system.py `
  --config configs/cardio_system_v0_2.yaml `
  --data-root D:/projects/CardioMechanism_Model-main-fixed `
  --source-ablation `
  --benchmark-dir D:/projects/phenotype-network-v0/outputs/cardio_system/cardio_system_v0_2_full/benchmark `
  --run-id my_source_readiness
```

配置模板 `configs/cardio_hiphive_ablation.yaml` 定义
`all/human_only/no_human/no_ppi`。实际消融前须给每种模式分别计算并冻结
相同正权重 HPO 集合、同候选基因、同程序/数据库身份的分数库；
将模板的 `all` 路径指向新正权重库，不能继续用旧 HPO 输入库。
本轮缺后三种库，只进行 readiness 审计。
模式是显式来源配置，不证明所有官方知识重叠都已排除。

GWAS 建议见核心准备输出 `gwas_mapping_proposals.parquet`，未接入评价。
符号解析不等于审定 variant-to-gene；独立证据必须核查未进入图
和 HiPhive 知识库，并在预测冻结后读取。没有这些数据就标记不可评价。
患者指标仍仅为受校验接口，不参与本版模型。

## 6. 统计解释边界

- HiPhive 成绩是知识辅助已知标签恢复，不是严格无泄漏新基因发现。
- 机制路径和删除响应不代表因果，也不代表 HiPhive 内部解释。
- Reactome/GO q 值来自已选模块，仅供描述；不是独立疾病验证。
- 度数匹配尾比例是偏差诊断，成员频率是扰动保留频率；
  二者不是生物学真实性概率。
- Bootstrap 区间只反映当前疾病家族队列的抽样不确定性。
- 历史 V0 的候选为 16,606，新系统为 16,992；历史成绩不是受控提升对照。

## 7. Linux 迁移与测试

复制源代码、配置、文档、所需清洗数据/折文件和新冻结分数库；
不要复制 Windows `.venv`。第三方数据须遵循原许可证。
完整评测只消费冻结库，无需启动 Java；重算时才单独部署官方服务。

```bash
export CARDIO_DATA_ROOT=/srv/cardio_data
export CARDIO_OUTPUT_ROOT=/srv/cardio_results
export CARDIO_GRAPH_ROOT=/srv/cardio_graphs
export CARDIO_HIPHIVE_STORE=/srv/cardio_scores/positive_hpo
python scripts/run_cardio_system.py \
  --config configs/cardio_system_v0_2.yaml \
  --benchmark --run-id linux_v0_2_001
python -m pytest -q
```

使用 Python 3.11 与 `pyproject.toml` 的 `all`、`dev` 依赖；本轮未新增安装。
迁移后使用新运行 ID，因为恢复合同包含原机器解析后的绝对路径，
不承诺跨路径恢复。已有完成结果可只读查看和校验。
全图始终稀疏，模块只在小子图上运行；批量任务按折顺序处理，
本轮本机完成情况以验收文档为准，不等于 Linux 实机验收。
