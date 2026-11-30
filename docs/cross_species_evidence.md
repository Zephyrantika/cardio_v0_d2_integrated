# 候选目录与原始 MP 跨物种证据实验

## 本轮范围

这是独立的**数据覆盖验收**，不是新的排名模型。解决旧流程“人类候选目录受 PPI /
通路限制、小鼠实验必须先有人工精确 MP–HPO 映射”的两个瓶颈。
不改变 V0 默认图、传播算法、旧契约或历史排名，不引入深度学习或 GPU。
原方案的 HPO 规范 ID 不变；原生 MP 只存于独立的跨物种证据层，不冒充人类 HPO 实验。

## 固定方法

1. 从冻结的 NCBI `Homo_sapiens.gene_info.gz` 选择所有有效的当前人类 Gene ID，
   包含非编码及假基因，不根据测试答案选基因。不代表每个候选都有可用于评分的证据。
   旧候选和 MGI 同源记录通过 `gene_history` 的唯一替换链规范化；
   无替代、循环、多替代和缺失 ID 均审计，不强行合并。
2. 使用原有 IMPC release-24.0 实验和 MGI 双向唯一一对一同源记录。
   不读人类疾病模型匹配分数，不要求人工 MP–HPO exactMatch。
   非零 p 值须 ≤ `1e-4`；缺失/零 p 的 `Supplied as data` 只有实验来源字段完整时
   才作为上游二值断言保留，不解释成统计显著性。未核实的其他统计方法零 p 值排除。
   同一 MP–gene 的重复性别、等位基因和检测参数只产生一条权重为 1 的边，
   每条原始实验行仍保留。
3. 冻结 MP `v2026-09-23`、uPheno `v2026-10-19`，核对官方 SHA256。
   读取具名 `is_a` / `equivalent_to`，以及带逻辑或人工依据的
   `vocab:crossSpeciesExactMatch` 到 UPHENO 的**有向语义投影**。
   后者不是人鼠实验等价，也不转成人类 exact 边。
   不通过名称猜映射，不自行解释 OWL 限制/交集表达式；未解释公理另行审计。
4. SciPy 稀疏图压缩强连通分量，按子类→父类查祖先。
   每折只使用冻结全疾病背景中通过正父断言和疾病/家族隔离的 HPO 谱计算
   `IC(a) = -ln(支持 a 的训练疾病数 / 训练疾病数)`。
   有效共同 UPHENO 祖先须至少有 2 个训练疾病支持、训练患病谱出现比例 ≤ 50%、
   且 IC > 0。排除根或过泛匹配；不按测试成绩调整阈值。
5. 查询 HPO 与原始 MP 按最具信息量共同祖先计算 Resnik 支持，
   保留全部合格匹配、不用 Top-K 隐藏未命中。另保留人工精确映射通道作覆盖对照。
   输出路径、具名公理原行号和来源文件指纹。

## 输入边界与结果解释

输入白名单只有全局基因目录、原始实验/同源/映射、本体、疾病表型、冻结划分、
训练表型来源及背景边。不会打开疾病–基因答案表、失败基因名单或外部验证数据。
测试疾病的查询 HPO 可以用于覆盖统计，但不进入该折 IC。

“支持某查询的基因数”不等于正确基因数。即使小鼠通道填补无**人类**注释基因，
也不能直接推断其疾病关联、因果关系、MRR 或 Recall 改善。
扩充候选会增加排序难度；后续比较需同时报告原候选匹配对照和扩充候选对照，
保留零证据候选，不把未标注基因当作确认阴性。
MP/uPheno 更新晚于旧数据，后续结果属于不同知识快照，不能称时间外部验证。

## 运行与迁移

```powershell
.\.venv\python.exe -B scripts/prepare_cross_species_evidence.py --stage download
.\.venv\python.exe -B scripts/prepare_cross_species_evidence.py --stage prepare --run-id NEW_RUN
.\.venv\python.exe -B scripts/prepare_cross_species_evidence.py --stage verify --run-id NEW_RUN
.\.venv\python.exe -B -m pytest -q
```

Linux 对应使用 Python 3.11 虚拟环境中的 `python`。下载固定本体还需系统 `curl`；
它不是训练依赖。GitHub 下载采用带固定总大小/最终 SHA 的分块传输，
失败块保留，重试不覆盖 raw。NCBI 是取得时的滚动快照，不声称固定历史版本。
下载后再次运行只校验已冻结文件，不更新它们。

迁移时复制代码、虚拟环境依赖清单以及完整的相关 `data/`、`outputs/` 上游树，
在服务器重建虚拟环境，不复制 Windows `.venv`。使用：

```bash
python -B scripts/prepare_cross_species_evidence.py --data-root /srv/project --stage verify --run-id NEW_RUN
```

`--data-root` 指仓库式数据树根，而非 `data/` 本身；契约仅保存根相对路径。
测试中已覆盖复制到新目录后直接核验。预备运行目录已存在时拒绝覆盖；
失败运行保留并换新的 run ID，不修改历史契约。

## 产物和验收

- `data/processed/cross_species_evidence/<run>/candidates.parquet`：全局人类目录。
- `gene_id_decisions.parquet`、`*_audit.parquet`：ID 决策、格式修复及排除分账。
- `mouse_evidence.parquet`、`mouse_mp_gene_edges.parquet`：原始实验行和去重二值边。
- `upheno_nodes.parquet` / `upheno_edges.parquet`：具名语义关系及原始公理行号。
- `fold_N/neutral_ic.parquet`、`hpo_mp_matches.parquet`、`query_coverage.parquet`：
  每折训练 IC、匹配和测试查询的支持覆盖。
- `semantic_paths.parquet`：分量级解释路径；原术语/公理通过本体边表追溯。
- `outputs/cross_species_evidence/<run>/contract.json`、`summary.json`、`manifest.json`：
  来源/代码/策略冻结、完整计数和产物指纹。

核验会重算目录范围、训练 IC、语义匹配和查询覆盖，检查疾病隔离、二值去重及指纹。
通过后再决定是否运行固定参数的双通道排名对照；本脚本不会自动训练或改默认模型。

2026-10-23 正式运行及独立核验已完成；绝对覆盖、候选实体类型限制、
旧 ID 审计与下一步门槛见 [覆盖验收结果](cross_species_evidence_results.md)。
