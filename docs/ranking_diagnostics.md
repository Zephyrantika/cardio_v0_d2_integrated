# 排序诊断：Recall@500、语义基线与关系消融

本实验回答两个问题：阳性是否已被召回但排得靠后，以及网络关系是否改善排序。
这是独立诊断，不替换历史 V0、新系统或扩充实验的默认算法与输出。
不新增深度学习、安装、下载或患者数据。

## 1. 固定评价协议

- 451 个疾病，原 V0 的 16,606 个候选基因，原五折测试查询。
- 新方法使用扩充实验的严格疾病 embargo、允许疾病、正权重 HPO–基因注释。
  所有验证/测试疾病、已登记关联家族等的排除沿用扩充实验。
- IC 仍仅来自严格心血管训练疾病，候选、查询频率、其他网络来源不变。
- 每折 RWR alpha 沿用扩充实验冻结值；容差 `1e-10`、最多 500 次。
  不根据本轮测试成绩重新调参或选出默认“获胜算法”。
- 先生成全部新方法的五折预测，随后才读参考疾病–基因标签计算指标。
  标签文件可预先校验 SHA256，但其值不参与预测。
- 该队列已在历史实验中反复观察，结果属探索性；
  后续确认需要新留出集或时间切分，而不是继续在同一测试集上调参。

## 2. 预先指定的方法

| 输出名称 | 含义 |
|---|---|
| `historical_rwr` | 历史 V0，仅作描述性参照，不是同一严格 embargo |
| `strict_control_rwr` | 严格未扩充对照，复用冻结排名 |
| `expanded_rwr` | 完整扩充 RWR，消融的主要对照 |
| `rwr_hpo_gene` | 只有双向 HPO–基因边 |
| `rwr_hpo_gene_ontology` | HPO–基因边 + 双向 HPO 本体边 |
| `rwr_no_pathways` | 上述关系 + PPI，移除全部通路相关边 |
| `rwr_no_ppi` | HPO–基因、本体、通路关系，移除 PPI |
| `semantic_bma` | 基因注释谱的对称 Resnik best-match-average |
| `semantic_query_weighted` | 按查询频率×训练 IC 加权的单向 Resnik 匹配 |

消融保留相同节点，用零矩阵移除指定关系，沿用原关系预算，
在每个节点的剩余可用关系之间重新归一化；无出边节点采用自环。
因此效果是“移除关系并重新分配预算”的组合效果，不是边类型的独立因果贡献。
本次不为不同消融单独寻找最优 alpha，也不做耗时的权重网格搜索。

## 3. 语义分数的准确含义

对基因 g，将允许训练背景中正权重边的唯一 HPO 集合记为 A(g)。
Resnik(q,a) 为 q、a 的最具信息量共同祖先的训练 IC。

`semantic_bma`：

```text
0.5 × [
  mean_q(max_a Resnik(q,a)) +
  mean_a(max_q Resnik(a,q))
]
```

`semantic_query_weighted`：

```text
sum_q(normalized_frequency_times_IC(q) × max_a Resnik(q,a))
```

这里只使用已允许的注释，不读官方 HiPhive 或额外疾病标签。
没有注释的基因分数为零。基因注释边的数值仅用于判断是否大于零，
不把多条来源证据直接累加为语义强度。
查询只保留正频率项，重复 HPO 取最大频率；全零 IC 权重使用均匀查询权重。
未知标识符和非法频率直接报错，不静默丢弃；非正频率项保存在审计表。

计算使用 SciPy 稀疏祖先闭包，不创建完整 HPO×HPO 稠密相似度矩阵。
合成 DAG 测试逐项对照原 `SemanticSimilarity.bma`，包含多重继承。
IC 对跨疾病注释的适用性没有重新优化，因此负面结果不能否定所有语义方法。

## 4. 诊断指标与解读

保存 MRR、Hit/Recall@10/20/100/500/1000、首个阳性排名中位数。
Recall 分母包含候选外阳性；无候选阳性的疾病保留为零。
排名中位数只针对有候选阳性的疾病，并报告有效数。

- **Recall@500**：已知疾病–基因关系中有多少被前 500 恢复，按疾病宏平均。
- **Hit@500**：多少疾病至少有一个阳性进入前 500；不等于 Recall@500。
- **首阳性位于 21–500 的疾病数**：重排序有潜力改善的病例数，
  不是保证能被学习模型改善的病例数。
- **正分候选数及正分阳性数**：区分真实匹配信号与零分排序。
- **并列分数诊断**：正式排名按 NCBI Gene ID 数值升序打破并列；
  另存 Hit@500 乐观/保守并列边界，防止把零分偶然命中解释为匹配成功。
- **分层**：按正频率唯一 HPO 数（0–5、6–15、16–30、>30）和
  候选阳性有无直接背景注释分组；是描述性分析，不作为筛选测试病例的规则。
- **逐阳性记录**：保存 1–20、21–100、101–500、501–1000、>1000、
  候选外六档，以及直接注释状态和缺失原因。

新方法对完整扩充 RWR 的配对差值采用原疾病家族聚类 bootstrap，
seed=42、2,000 次。家族可能存在生物学重叠，各折训练也重叠；
区间仅作探索性不确定性描述，未作多重比较校正。
这些不是严格未见基因发现、独立临床验证或因果机制证据。

## 5. 运行、恢复与迁移

从仓库根目录使用已有 Python 3.11 环境：

```powershell
$env:PYTHONPATH = "src"
.\.venv\python.exe scripts/run_ranking_diagnostics.py --run-id my_diagnostics_001
.\.venv\python.exe scripts/verify_ranking_diagnostics.py --run-id my_diagnostics_001
.\.venv\python.exe -m pytest -q
```

相同代码和输入下中断恢复，追加 `--resume`。
若预测文件已写完而完成 QC 尚未写完，使用新 run-id 重跑；
不能将不完整文件当作成功结果。不要并发使用同一 run-id。
更改输入、代码、配置或依赖后须新建 run-id。
独立复核脚本不修改已完成运行，在同级写入 `<run-id>_verification.json`，
检查源/代码/产物哈希、逐病与汇总指标、逐阳性排名、查询移除审计，
并用独立祖先集合算法抽查五折真实语义分数。

Linux 使用 `PYTHONPATH=src python scripts/run_ranking_diagnostics.py --run-id linux_001`。
配置继承原项目路径环境变量；输出根可通过 `PHENOTYPE_NETWORK_OUTPUTS_DIR` 修改。
需同时迁移已有扩充数据、各折图、冻结排名和原始输入供校验；
不要复制 Windows `.venv`，也不承诺跨机器依赖版本变化后的原地恢复。

运行不改 `data/raw`，不重建原始数据；输出只能写入独立目录。
合同保存源文件、包代码、依赖、Git 状态、配置和输出 SHA256。

## 6. 产物

默认目录：`outputs/ranking_diagnostics/<run-id>/`。

- `manifest.json`：完成状态、复现合同及产物哈希。
- `fold_N/<方法>/rankings.parquet`、`qc.json`：完整排名、收敛/来源检查。
- `fold_N/semantic_query_audit.parquet`：语义查询移除项。
- `comparison.json`、`comparison.md`：绝对指标、区间和方法说明。
- `per_disease_metrics.parquet`、`per_fold_metrics.parquet`：逐病/逐折结果。
- `stratified_metrics.parquet`：表型数量和注释覆盖分层。
- `positive_gene_diagnostics.parquet`、`rank_buckets.parquet`：逐阳性和排名分档。

实测结果与局限见 `ranking_diagnostics_results.md`。
