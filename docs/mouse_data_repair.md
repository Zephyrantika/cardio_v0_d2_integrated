# 小鼠数据修复：第一阶段

2026-10-19。只修复现有冻结数据，不更换 RWR，不修改默认系统。
此次是四步数据方案的第一步，不表示 MP 本体扩展、MGI 新来源或人类 ID
人工复核已经完成。

## 事先确定的两个消融

1. `mouse_data_repair_format.yaml`：只恢复已知 SSSOM schema 中缺少最后一个
   可选 `other` 字段的行。必须验证表头、ID、方向、谓词、置信度、人工策划、
   ORCID 和日期的位置；中间缺字段、额外字段或无法确定的记录仍排除。
   原始行及操作写入 `row_repair_audit.parquet`。修复不代表接受该映射：
   仍须精确匹配、置信度 ≥0.9、有效 HPO 和去重检查。
2. `mouse_data_repair_supplied.yaml`：在格式修复上，允许冻结的 IMPC 24.0
   关联导出中的 `Supplied as data` 上游实验断言。必须有可解析的
   等位基因、实验群体、procedure、parameter、性别和非野生型合子状态。
   空值或零 p 不当作统计显著性；明确非零 p 仍须 ≤1e-4，异常值仍排除。
   所有 supplied 行的 `statistical_p_value` 为空，原 p 字段和证据类别保留。
   不宣称它们是独立复核的定量统计检验，未关联表型也不代表阴性。

两组均对全部候选采用同一规则，保留原一对一同源、exact 映射、
来源内部归一化后的 80:20 人鼠预算。重复性别、等位基因或中心不增加边权。
不根据测试基因筛选证据，不读取人类疾病模型匹配。

## 来源依据与边界

官方 release-24.0/results/README.md 将 genotype–phenotype assertions 定义为
关联导出，并与包含显著/非显著结果的 statistical-results 导出区分。
文档检查时 HTTPS 连接重置，HTTP 同域发布说明可以读取；这只是文档核查，
没有通过 HTTP 替换实验数据。三个实际数据输入继续使用原冻结 SHA256。

官方文档地址：
`https://ftp.ebi.ac.uk/pub/databases/impc/all-data-releases/release-24.0/results/README.md`

该说明不足以证明每一个 supplied 断言均有定量统计依据。因此该组是明确分离的
探索性数据臂，而非修正后的唯一真值。它可能与 HiPhive 共享来源，不作为独立验证。
原统计-only 实验及其 raw、图、排名、manifest 全部保留。

## 复现与迁移

使用现有 Python 3.11 环境，不安装新依赖：

```powershell
.\.venv\python.exe scripts/run_mouse_phenotype_expansion.py --config configs/mouse_data_repair_format.yaml --stage all
.\.venv\python.exe scripts/run_mouse_phenotype_expansion.py --config configs/mouse_data_repair_supplied.yaml --stage all
.\.venv\python.exe scripts/verify_mouse_data_repair.py --config configs/mouse_data_repair_format.yaml
.\.venv\python.exe scripts/verify_mouse_data_repair.py --config configs/mouse_data_repair_supplied.yaml
.\.venv\python.exe -m pytest -q
```

也可按 `prepare|run|report` 分段，`run --fold 0` 单折运行。
输出分别位于 `data/processed`、`data/graphs`、`outputs` 下的
`mouse_data_repair/{format_v1,supplied_v1}/`，绝不覆盖原试点。
继承现有数据根环境变量；Linux 新建环境，不复制 Windows `.venv`。
输入、配置和清洗代码哈希进入运行合同，变化时拒绝复用旧目录。

报告恢复记录、接受/剔除和未解决标识数、查询相关覆盖，以及完整绝对指标和探索性区间。
原451疾病已反复查看，不能把本次结果称为新留出确认。
