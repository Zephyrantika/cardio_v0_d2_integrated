# 同候选人类 / 小鼠通道排名实验

## 目标与边界

检验候选身份、Reactome 完整快照及原生小鼠语义证据能否带来排名收益。
这是独立开发实验，不替换默认 HiPhive、历史 RWR、机制模块或外部验证。
五折疾病已经多次参与开发，不能称为新的独立验证集。
不新增深度学习、GPU、患者数据或在线检索依赖。

## 冻结来源

- 背景：`scope_20261022_final` 的 `all_disease`，逐折使用原允许疾病与 embargo。
- 目录及 MP 证据：`cross_species_20261023`；IMPC 实验证据经唯一一对一同源映射。
- 候选：`candidate_scope_20261023`，主集合 65,692，规范旧集合 16,403，
  protein-coding 集合 20,575。零证据候选不删除。
- 通路：`reactome_v97_complete_20261023_final`，并使用其旧源同规则重清洗结果作匹配对照。
- HPO IC、频率、五折划分、历史验证选定 alpha、关系预算、500 次迭代上限不变。
- 所有已冻结父源码保持不变。本实验新增独立适配器，未替换实施方案中的 RWR 算法。

## 事前固定四臂

| 实验臂 | 计算方式 | 对照目的 |
|---|---|---|
| `human_legacy` | 原允许疾病背景 + 旧 Reactome 源同规则结果，稀疏 RWR | 修复前匹配对照 |
| `human_complete` | 相同背景 + 完整 Reactome，稀疏 RWR | 仅改变通路源 |
| `mouse_only` | 每个 query HPO 对每个基因的最佳 MP Resnik，按 query 权重加权平均 | 小鼠证据独立区分力 |
| `dual_channel` | 完整人类与小鼠分数分别 L1 归一化，活跃通道等权平均 | 无调参融合是否有效 |

“人类臂”指不额外加入本轮 MP 分数的人类节点网络，
不代表 STRING 原有整合证据全部来自人类直接实验。

query 权重与人类 RWR 完全相同：逐疾病/HPO 取最大频率乘严格训练 HPO IC，
归一化；全零时等权。小鼠不累加 MP 数量，不在“匹配到的 HPO 子集”上重新归一化。
未匹配 query 的权重仍保留在分母；无小鼠证据保持零。
双通道单臂全零时只使用另一活跃臂，不添加伪计数。

分数降序、数字 GeneID 升序确定同分。另报告首阳性同分位置的乐观 /
悲观 MRR 边界、最大同分集合、非零分候选数，避免把 GeneID 排序当成生物学区分力。
同分边界并非置信区间。

## 身份与隔离

仅接受当前冻结人类目录或父级已固定的唯一历史替换。
逐条来源关系保存身份决策；不能解析的疾病–基因来源先隔离，
已解析但候选外的来源保留在训练权重分母，再记录候选外边。
不能据此声称已穷尽全量 gene_history。
重复规范疾病–基因不重复计权；STRING 规范重复无向边取最大权重，
不求和，并隔离规范自环及无效端点。

不读取外部验证。`prepare`、`run`、`verify` 不打开疾病答案表。
`report` 先重建全部训练边、图矩阵、种子与所有预测，
逐值核验后才读取冻结开发标签；标签中的未知 ID 保留分母并审计，
同一规范疾病–基因关系只计一次。无候选阳性的疾病不从 MRR / Recall 分母删除。

## 指标

主集合、规范旧集合和 protein-coding 敏感性分析均使用同一全局分数重排，
不是分别重建子图，不能将其视为候选扩充的纯消融。
报告 MRR、Hit / Recall@1/10/20/100/500、首阳性排名中位数、
绝对命中疾病数、阳性关系覆盖、逐折及逐病结果。
中位数仅针对存在候选阳性的疾病，同时给出分母。
家族锚点簇配对 bootstrap 为探索性不确定性估计，不用于选融合参数；
家族多继承、公共知识非独立及反复开发仍然限制解释。

## 本机及服务器执行

```powershell
.\.venv\python.exe -B scripts/run_evidence_channels.py --stage prepare --run-id channels_20261023
.\.venv\python.exe -B scripts/run_evidence_channels.py --stage run --run-id channels_20261023
.\.venv\python.exe -B scripts/run_evidence_channels.py --stage report --run-id channels_20261023
.\.venv\python.exe -B scripts/run_evidence_channels.py --stage verify --run-id channels_20261023
```

Python 3.11、SciPy CPU 稀疏传播，默认 batch=16。
分数按疾病写入 Parquet row group，宽表保存四臂，避免四份冗长完整排名。
独立复算会再运行一次全部 RWR，因此需要额外时间。
完整复制输入与父运行目录后，使用 `--data-root /server/copied-project`；
契约与 manifest 使用相对路径及 SHA256。
已有 run 拒绝覆盖，完整折允许校验后续跑，半成品折须选择新 run ID。

产物位于 `data/processed/evidence_channels/<run>/`、
`data/graphs/evidence_channels/<run>/`、`outputs/evidence_channels/<run>/`。
不自动提交 Git，不改写 `data/raw`。
