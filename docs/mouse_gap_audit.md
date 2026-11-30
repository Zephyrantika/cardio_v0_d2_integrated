# 小鼠证据缺口逐来源审计

## 目标与边界

追查 `channels_20261023` 中小鼠分数为零的参考疾病–基因关系，
区分原始来源缺记录、同源映射未通过、实验记录被过滤以及语义匹配不足。
这是**评价后的开发集诊断**，不是新训练、调参、独立验证或准确率提升。
诊断表及失败基因清单不得回填训练或作为定向补答案的依据。

不修改 raw、父级冻结源码、默认模型、历史图或排名；
不读取外部验证，不下载数据，不放宽过滤规则。
实际结果见 [验收记录](mouse_gap_audit_results.md)。

## 输入与执行顺序

先核验排名实验及 `cross_species_20261023` 的契约、源码和产物指纹，
再逐行核对冻结 IMPC release 24.0 正向断言导出、
MGI 蛋白编码同源表、规范人类目录和原生 MP–gene 边。
在打开参考标签前，为全目录建立无标签的基因侧来源覆盖表。

随后读取父实验已冻结的开发参考关系，规范去重，保留候选外及未解决 ID，
从冻结疾病分折表取得 fold，不因没有候选内阳性而删除疾病。
使用原 `build_seed_matrix` 重建查询权重，沿冻结 uPheno 追踪
每个受支持参考基因的全部 HPO × MP 配对，并复算其原有小鼠分数。
不重新计算全候选排名。

## 固定分类与语义门槛

基因侧依次区分：已有原生 MP、蛋白编码同源快照无记录、
同源关系未获唯一一对一接受、正向导出无断言、全部断言被过滤。
“导出无记录”不等于没有做实验，也不等于阴性。
原始多映射只能用于来源诊断，不能升级为可信同源边。

语义侧保留原训练 IC、至少 2 个训练疾病支持、训练流行率不超过 0.5
以及原查询权重。分别审计未知 HPO、没有共享祖先、只有过泛祖先、
支持不足和零权重匹配。`MPATH` 不冒充 `MP`；
`sex=not_considered` 不自动改成 `both`，也不自动恢复记录。

## 命令与迁移

```powershell
.\.venv\python.exe -B scripts/audit_mouse_evidence_gaps.py --stage run --run-id NEW_RUN --parent-run channels_20261023
.\.venv\python.exe -B scripts/audit_mouse_evidence_gaps.py --stage verify --run-id NEW_RUN
```

Python 3.11、CPU，无新增依赖。已有 run 拒绝覆盖；失败后选新 ID。
服务器复制所需父运行、原始输入及代码，使用
`python scripts/audit_mouse_evidence_gaps.py --stage verify --run-id NEW_RUN --data-root /server/copied-project`。
`--data-root` 指包含 `data/` 和 `outputs/` 的项目数据根，不是单独的 `data/`。
契约采用相对路径和 SHA256；源码仍须与冻结版本一致。

## 产物与核验

`data/processed/mouse_gap_audit/<run>/` 保存 7 张 Parquet 表：

| 表 | 用途 |
|---|---|
| `global_gene_coverage` | 全目录基因的阶段、原始鼠 ID、源行号与断言决策 |
| `ortholog_identity_audit` | 原始同源行、身份映射与接受状态 |
| `assertion_decisions` | 每条原始断言的最终去留、全部 provenance 失败字段 |
| `source_format_audit` | 源文件格式异常，不静默丢弃 |
| `reference_relation_audit` | 参考关系的来源阶段与原分数复算 |
| `semantic_pair_trace` | 全部查询 HPO × 基因 MP 的共同祖先和门槛 |
| `query_weights` | 冻结查询权重的逐项重建 |

`outputs/mouse_gap_audit/<run>/` 保存 `contract.json`、`summary.json`、
`manifest.json`。汇总记录输入、输出、排除及未解决数量。
`verify` 不仅检查哈希，还独立重建全部表与汇总并逐值比较；
即使错误产物被重新计算哈希，也应被发现。验证结论写日志，
不另行生成 `verification.json`。
