# Reactome v97 完整快照修复

## 范围与完整性边界

本轮只修复通路来源，不构图、不训练、不计算排名、不修改默认输入。
旧 `data/raw/reactome/`、历史清洗表及实验原样保留。
新文件来自 Reactome 官方 **97 版归档**，不是升级到新版本。
下载地址、预期字节数与版本记录在 `configs/reactome_snapshot.yaml`；
快照独立保存到 `data/raw/reactome_snapshot/v97_2026-10-23/`。

下载保存来源 receipt 和本地 SHA256。准备阶段再次检查实际字节数与 receipt，
逐行严格核对 TSV 列数、末尾换行及全部行决策。
名称、层级文件另有固定 SHA；主映射没有取得出版方独立 SHA，
不能将本地哈希称为出版方校验认证。
此外要求两份辅助表与旧版完全一致，旧主文件是完整文件的精确字节前缀。
这里的完整性指固定归档传输与格式检查，不是 Reactome 生物学知识完备性。

## 身份清洗与匹配对照

- 候选固定使用 `candidate_scope_20261023` 的 65,692 个人类 GeneID。
  保留无通路证据候选，不把未标注基因视为阴性。
- 人类通路的参与者仍须经冻结人类目录或唯一人类历史链确认。
  已确认非人类 ID 排除；其他不明身份隔离审计，不能直接称为非人类。
- 按规范 `(gene_id, pathway_id)` 去重；保留全部原 ID、原始行号和证据码。
  不因多个证据码或历史替换而重复加权。
- 通路大小按合格的唯一人类基因计算，沿用 5–500 阈值和
  `1/sqrt(gene_count)` 权重。免疫代谢分类沿用原规则。
- 格式异常、非人类关系、类型排除、重复、大小排除及未知层级端点均保留审计。
  三份完整源非空、无格式异常且末尾完整，才通过格式门槛。

分别用同一规则重清洗旧 raw 和完整 raw，输出两个对照：

1. 历史清洗表 → 旧 raw 重清洗：反映身份、去重和大小等清洗政策差异。
2. 旧 raw 重清洗 → 完整 raw：反映文件补齐影响，不混入版本变化。

第二个对照同时报告新增/移除/保留边，以及主候选池和规范旧范围的逐基因覆盖。
完整文件可能使通路超过 500 基因，因此文件补齐也可能移除旧有合格通路边。
不读取疾病–基因答案、失败名单或外部验证，覆盖变化不等于排序改善。

## 执行与产物

```powershell
.\.venv\python.exe -B scripts/prepare_reactome_snapshot.py --stage download
.\.venv\python.exe -B scripts/prepare_reactome_snapshot.py --stage prepare --run-id NEW_RUN
.\.venv\python.exe -B scripts/prepare_reactome_snapshot.py --stage verify --run-id NEW_RUN
.\.venv\python.exe -B -m pytest -q
```

已有 raw 只核验，不覆盖；已有运行拒绝覆盖。失败目录保留，重试使用新 run ID。
`all` 仅下载和准备；独立复算须另外执行 `verify`。
`status=passed` 表示复算一致，还须检查 `gate_passed=true`。

`data/processed/reactome_snapshot/<run>/` 保存规范基因–通路边、通路、
层级、分类、身份决策/审计、各源逐行决策与格式审计。
旧源同规则结果带 `legacy_recleaned_` 前缀；
`edge_changes.parquet` 和 `candidate_coverage.parquet` 保存完整对照。
`outputs/reactome_snapshot/<run>/` 保存冻结政策/输入/代码的 `contract.json`、
全部计数的 `summary.json` 和完整产物指纹的 `manifest.json`。
独立核验重算所有表，拒绝政策、来源、代码或产物改动及额外文件。

## 服务器迁移

服务器使用 Python 3.11 重建环境，不复制 Windows `.venv`。
保留相同代码、配置、所有契约列明的原始输入、
两个父运行及其来源完整树、本轮 `data/` / `outputs/`。
契约只保存根相对路径，可使用不同的数据根：

```bash
python -B scripts/prepare_reactome_snapshot.py --data-root /srv/project \
  --stage verify --run-id reactome_v97_complete_20261023_final
```

`--data-root` 是包含 `data/` 和 `outputs/` 的根，不是 `data/` 本身。
这套快照尚未自动接入默认图；后续排名实验必须另行冻结候选口径和评分策略。
