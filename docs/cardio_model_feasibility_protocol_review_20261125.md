# 冻结特征与机制校准：独立输入及协议核查

日期：2026-11-25。仅核查已有文件、模式及数据角色；未训练、修改默认或重跑功能实验。当前资料均已用于开发，重新封存不构成新盲测。

## 1. 查询、背景与完整排名

- 查询以 `configs/cardio_integrated.json` 为准：脂质 `HP:0003141`、尿酸 `HP:0002149`、炎症 `HP:0011227`；脂质联合炎症权重各0.5。
- 候选目录：`data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet`，65,692行，主键 `gene_id`，含 `gene_symbol`、`type_of_gene`。
- 固定C0图及文件哈希：`configs/cardio_next_inference.json`。全图矩阵使用 `node_map.parquet` 的 `node_index`，不可按基因目录顺序直接切片。
- 允许背景中的HPO投影：`data/processed/evidence_channels/channels_20261023/fold_0/phenotype_gene_edges.parquet`，272,014行，含 `hpo_id`、`gene_id`、`weight` 和贡献疾病来源。直接正权锚分别为脂质28、尿酸32、炎症99基因。它们来自疾病知识，不是新的功能真值。
- 最新全C0排名：`outputs/cardio_primary/primary_20261125_v1/acceptance/{query}/mechanism/gene_rankings.parquet`，每画像65,692行；字段 `gene_id`、`score`、`rank`。相邻上层的 `gene_rankings.parquet` 为HiPhive，不能混淆。

## 2. 功能评价和简单对照

当前完整功能事实为 `data/processed/cardio_condition_recovery/condition_recovery_20261117_v2/repaired_facts.parquet`：111,976行、5研究13条件。关键字段为 `assay_id`、`gene_id`、`study_id`、`cell_context`、`perturbation`、`condition`、`binary_kind`、`detected_decrease`、`detected_increase`、`effect`、`previously_exposed`、`confirmed_biological_negative`。

| 条件 | 实测基因 | 降低命中 | 增加命中 |
| --- | ---: | ---: | ---: |
| LDL_rich | 19,353 | 75 | 0 |
| LDL_depleted | 19,353 | 45 | 1 |
| goedeke2021 | 19,322 | 314 | 1,039 |

Hamilton八条件为同一研究，两个筛选库各1,790或2,529基因，须保留条件及温度；不能当八项独立研究。Lucero和Kraehling的 `binary_kind=none`，保留连续读数，不制造二元阈值。

对照特征为 `data/processed/cardio_context_effect/context_effect_20261116_v1/context_features.parquet`：65,692行，含 `PPI_degree`、HuH7/HepG2表达百分位和按度数条件化百分位、原代肝表达参照。此表不含 `C0_score`，需按 `gene_id` 连接对应画像排名。HepG2只能作为HuH7任务的代理/错配背景。

可复用 `cardio_mechanism_system.context_effect.complete_metrics(genes, labels, scores, *, top_k)`；内部使用原 `ranking_metrics`，并补充确定性NCBI-ID同分排名、阳性排名中位数和TopK边界同分期望。HiPhive还有已评分/未映射分段，须按其发布 `rank` 计算TopK，不能简单套用一个改变分段规则的新排序。

## 3. 扰动表达与验证出口

GSE229650实际表达为 `data/processed/cardio_bridge_cycle/bridge_cycle_20261106_v1/expression.parquet`，8,776个响应基因、145数值列；它不是8,776个干预靶点。35个来源靶点及排除信息在同目录 `target_mapping.parquet`。优先采用 `data/processed/cardio_data_completion/data_completion_20261118_v1/all_batch_sample_design.parquet` 的150行列审计，字段包括批次、条件、干预、重复、所选对照及排除原因。

资格表为 `data/processed/cardio_seed_recovery/seed_recovery_20261121_v1/RNA_program_qualification.parquet`：448程序行；同时满足 `evaluable`、`culture_condition_verified` 的352行对应23个不同靶点、44个靶点×条件×批次组合。这些是HepG2开发响应；同批次对照不可混用。程序行或响应基因数不能充当独立样本量。

GSE221582实际表达为 `data/processed/cardio_perturbation_transcriptome/perturbation_transcriptome_20261106_v1/gene_expression_author_RMA.parquet`，18,288基因×15样本；配套 `sample_design.parquet`。Native、CYP51A1、DHCR24、SC5D各3培养孔进入主分析，HSD17B7被主分析排除。原值是作者RMA log2微阵列，不是RNA-seq计数；培养孔不是独立供者或克隆。同批无LDL摄取测量，不能直接形成完整中介链。

现有ULM资源可以提供TF活动输入，但CollecTRI/PROGENy不自动构成完整信号PKN。STRING/Reactome成员关系不提供可自行补造的激活/抑制方向。CARNIVAL需要另行核实有符号PKN、求解器和可验证出口，不原生满足持续HPO约束。

## 4. 最小有效试验与停止条件

先固定代码、资源、覆盖资格、允许锚、缺失规则和全部预测，再由评价器读取功能事实。仅计算结局文件哈希不能改变该资料已经暴露的状态。预测必须保留全部65,692候选；功能主评价保留各研究完整实测总体，共同覆盖子集只能补充报告。

PINNACLE资格通过后，仅做一个预登记的冻结HPO锚相似度适配，不用功能命中选锚或调权；对锚基因明确处理自身相似度，缺失表示保留状态及确定排序规则。与C0、度数、表达及可得错配细胞分别比较。无覆盖或无超过简单对照的增量时停止，不继续换头搜索。

CARNIVAL先做已知干预的流程校准。若把靶点作为输入，不得把找回该靶点当发现。用于计算TF活动的响应不能再整体充当独立验证；留出读数须核查与输入TF靶集合、参数选择的重叠。没有合格独立出口时，止于开发校准，不称可靠机制或新验证。

本审阅不要求为当前未获资源的候选生成排名，也不据已有功能结果选择下一种模型。完整实验及测试由主执行入口统一封存。
