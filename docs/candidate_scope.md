# 候选实体身份与基因类型验收

## 范围与固定政策

本轮只处理候选身份，不训练、不排名、不改默认图。上游为冻结的
`cross_species_20261023`；不打开疾病–基因答案、失败基因名单或外部验证表。
政策见 `configs/candidate_scope.yaml`，先冻结代码、输入指纹和政策，再生成结果。

- 主候选池使用上游当前人类 NCBI GeneID 目录，排除 `biological-region`。
  显式保留 protein-coding、ncRNA、pseudo、rRNA、scRNA、snRNA、snoRNA、
  tRNA、other、unknown；出现未列出的新类型则报错，不默认放行。
- 单独保存纯 protein-coding 集合，供后续敏感性分析。
- 没有 PPI、通路或表型证据的合格基因仍保留。未标注不等于确认阴性，
  不根据测试阳性决定候选去留。
- 旧候选按原 ID 逐条记账，保留唯一历史替换和规范 ID 合并信息。
  匹配旧范围指“旧候选经身份清洗后的唯一集合”，不是原封不动的历史候选池。
- 只有在人类目录及人类历史中未确认的旧 ID 才查询 NCBI Gene ESummary。
  解析仅使用 uid、name、organism、status、currentid 和来源定位，
  不抽取疾病说明、MIM 或功能文本。在线返回 human 但冻结目录缺失时，
  隔离待查，不自动加入候选。

## Reactome 追溯边界

人类通路可以包含病原体实体；`Homo sapiens` 通路标签不证明参与者是人类基因。
对待核实 ID 保存其原始 Reactome 行号、通路、物种标签、证据码，
以及是否进入旧清洗表。物种结论来自冻结的 NCBI 身份响应，而非通路名称猜测。

发现格式异常时保留原始字段及行号。涉及目标 ID 的异常阻断身份门槛；
非目标异常仍审计，并显式标记整份通路来源未获完整性认证。
**身份验收通过不等于旧 Reactome 完整源验收通过。**
后续重建通路图之前应取得新目录中的完整官方快照并独立清洗，
不得补写或覆盖旧 `data/raw` 文件。

## 执行与服务器迁移

```powershell
.\.venv\python.exe -B scripts/prepare_candidate_scope.py --stage download
.\.venv\python.exe -B scripts/prepare_candidate_scope.py --stage prepare --run-id NEW_RUN
.\.venv\python.exe -B scripts/prepare_candidate_scope.py --stage verify --run-id NEW_RUN
.\.venv\python.exe -B -m pytest -q
```

下载阶段只获取身份元数据，保存原响应及 receipt；已有文件只校验，不覆盖。
准备阶段拒绝覆盖既有运行。失败运行保留，修正后使用新 run ID。
核验可离线执行，重算所有身份决策、追溯表与汇总，并检查来源、代码和产物指纹。
`status=passed` 表示复算一致；还必须检查 `gate_passed=true` 才是身份门槛通过。

服务器重建 Python 3.11 环境，保留相同代码和配置，复制相关原始数据、
父实验完整 `data/` / `outputs/` 树及本轮产物，不复制 Windows `.venv`。
契约保存根相对路径，数据可与代码分开：

```bash
python -B scripts/prepare_candidate_scope.py --data-root /srv/project \
  --stage verify --run-id candidate_scope_20261023
```

`--data-root` 是仓库式数据树的根，不是 `data/` 目录本身。

## 产物与后续比较

`data/processed/candidate_scope/<run>/` 保存：

- `candidates.parquet`、`protein_coding_candidates.parquet`：主池与蛋白编码池。
- `catalogue_decisions.parquet`、`legacy_decisions.parquet`：全目录和旧 ID 逐项决策。
- `gene_metadata.parquet`、`metadata_audit.parquet`：身份及未解决响应。
- `reactome_source_trace.parquet`、`reactome_trace_audit.parquet`：来源追溯与格式异常。
- `mouse_endpoint_decisions.parquet`：小鼠证据人类基因端点是否仍在候选范围。

`outputs/candidate_scope/<run>/` 保存 `contract.json`、`summary.json`、
`manifest.json`。绝对数量见 [本轮结果](candidate_scope_results.md)。

这套候选定义尚未替换默认排名池。后续人类、小鼠及双通道比较必须使用同一
候选口径重跑，同时报告清洗后旧范围和扩充范围，保留零证据候选。
历史 16,606 池的成绩不能直接充当新池的匹配对照。
已用于覆盖诊断的五折属于开发证据，不能改称新的独立验证。
