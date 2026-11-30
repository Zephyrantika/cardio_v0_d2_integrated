# 小鼠实验表型补充：固定 RWR 对照方案

## 范围与事先冻结的选择

本实验只检验：独立小鼠实验表型能否补充严格疾病隔离后缺失的背景证据。
不替换 RWR，不放松人类疾病家族隔离，不改默认系统，不引入深度学习。
在查看本次排序指标前固定一个增强臂，不根据测试结果搜索权重。

- 主对照：已有全疾病扩充实验的 `expanded`，不是隔离协议不同的历史 V0。
- 保持 451 个疾病、16,606 个候选、原五折、严格训练 IC 和查询种子。
- alpha 沿用原验证选择 `[0.2, 0.1, 0.1, 0.2, 0.1]`；
  容差 `1e-10`、最多 500 次迭代。STRING、Reactome、关系预算不变。
- 新规则统一作用于全部候选，不以审计中缺注释的阳性基因来挑选补充对象。

## 来源及处理

配置：`configs/mouse_phenotype_expansion.yaml`，包含 URL 和 SHA256。
首次运行只新增原始快照；以后校验字节，不覆盖已有文件。

1. IMPC release 24.0 的 `genotype-phenotype-assertions-IMPC.csv.gz`。
   仅用实验基因型–表型关系；不用人类疾病匹配、Phenodigm 或已知致病答案。
   保留统计方法非空、非 `Supplied as data` 且 `0≤p≤1e-4` 的记录。
   本实验保守排除定性 supplied 记录，即使原源文件将其列为显著。
   MPATH 病理术语不属于本次 MP–HPO 映射的命名空间，也予以审计排除。
2. MGI `HOM_ProteinCoding.rpt`：官方说明为小鼠蛋白编码基因与人类的一对一同源表。
   使用 MGI ID → 人类 NCBI Gene ID；双向歧义和不合规 ID 均排除。
   上游滚动更新，本地为 2026-10-19 字节快照，不假称固定历史 release。
3. MGI 人工策划的 `mp_hp_mgi_all.sssom.tsv`。
   仅 `MP subject → HP object`、`skos:exactMatch`、人工策划、置信度 ≥0.9。
   broad/narrow/related/close 不当作等价；过期 HPO 只按唯一 `replaced_by` 替换。
   不扩展 MP 祖先，不用文本相似度猜映射。
   该映射由若干主题策划而成，覆盖不完整，不能视作全本体对齐。
   通过公开 CDN 获取 master 文件并锁定实际字节；不是固定 Git commit。
   映射文件声明 CC-BY-4.0，原始元数据及作者信息保留在快照中。

每个输入行均保留来源行号。格式不合规、未映射、候选外以及重复映射记录写入
`source_audit.parquet`；缺少预期尾部字段的映射行也不静默修补。
同一人类基因–HPO 的不同性别、等位基因、实验中心重复仅形成一条二值边。
`evidence.parquet` 保留全部贡献行，`p=0` 不生成无限权重。

## 来源混合与可解释性

沿用原节点与关系。只改变 `hpo_gene`、`gene_hpo`：
每个方向分别对人类背景、小鼠证据按行归一化。
某源节点两类证据都存在时，分配 80% 人类、20% 小鼠；
只有一类存在时，该类占该关系的全部份额；两类都没有则没有该关系。
之后仍用原关系预算组合转移矩阵。

20% 是 HPO–gene 关系内部的来源份额，不是整个图 20% 的边或全部概率质量。
该改动用于避免人鼠样本量、重复实验次数或原始权重尺度主导混合，
并不表示小鼠证据的生物可信度已校准到 20%。

## 运行与服务器迁移

需要原全疾病扩充实验的数据、各折图和完整排名；脚本会核对输入及控制结果哈希，
不会凭目录存在就复用旧结果。使用 Python 3.11 和已有项目依赖，无 GPU 或新依赖。
在仓库根目录：

```powershell
.\.venv\python.exe scripts/run_mouse_phenotype_expansion.py --stage all
.\.venv\python.exe -m pytest -q
```

可分阶段运行 `--stage download|prepare|run|report`；
`--stage run --fold 2` 仅运行一折。完成的折经过哈希校验后跳过；
未完成结果不自动覆盖，需使用新的实验目录处理真正的输入变更。

Linux 同样支持 `python scripts/run_mouse_phenotype_expansion.py --stage all`。
通过现有 `PHENOTYPE_NETWORK_{RAW,PROCESSED,GRAPHS,OUTPUTS,FOLDS,INTERIM}_DIR`
环境变量迁移数据根目录。需携带被冻结的 raw 目录和下载清单；
若滚动上游已变，校验会拒绝新字节，不能静默替换。
数据目录默认 Git 忽略，交付时需另行打包。

独立产物：

- `data/raw/mouse_phenotype_expansion/2026-10-19/`：三份原始快照及下载清单。
- `data/processed/mouse_phenotype_expansion/`：边、证据、映射、审计、manifest。
- `data/graphs/mouse_phenotype_expansion/fold_*/`：稀疏关系矩阵与转移图。
- `outputs/mouse_phenotype_expansion/`：完整排名、收敛、逐疾病/逐折指标及对照。

## 评价边界

报告绝对 MRR、Hit@10/20、Recall@10/20/500、首阳性排名中位数；
Recall 分母保留候选外阳性，无候选阳性的疾病以 MRR=0 纳入。
配对原 MONDO 家族聚类 bootstrap：seed=42、2,000 次。
同一基准已经反复使用，家族和各折训练集也可能重叠，区间仅供探索性解释。

缺注释的 209 个阳性关系只在 report 阶段事后分析，不进入证据构建或选参。
小鼠来源可能与 HiPhive 等工具共享；本地官方分数库不存在，逐条重叠尚未核验，
不能将本次补充视作 HiPhive 的独立验证。没有混入外部验证数据。
小鼠敲除异常不等于人类致病，更不等于已经发现因果机制或得到临床验证。
