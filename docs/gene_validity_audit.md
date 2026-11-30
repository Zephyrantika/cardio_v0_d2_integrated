# GenCC＋ClinGen 受控增量审计

## 本轮范围

只检验新增人类疾病–基因断言能否补充严格发现任务中的背景证据。
不替换 RWR、不训练新模型、不改默认图、不读取外部验证数据，不声称排序提升。
本轮不是 HPO `genes_to_phenotype.txt` 的重复导入，也不将疾病–基因断言当作直接 HPO 注释。

## 冻结的来源与纳入规则

- GenCC：官方推荐新 TSV，保留 `sgc_id`、`version_number`、机构、遗传方式、等级、
  原始/提交标识、日期、文献、报告及备注。旧 UUID 格式不作为本实现输入。
- ClinGen：官方 Gene Disease Validity CSV，保留报告、GCEP、SOP、等级与分类日期。
- HGNC：官方 complete set，仅用 Approved 且唯一的 HGNC ↔ NCBI Gene 映射；
  不按 symbol 猜测，不用不明确的历史编号替换。
- 主分析预先固定为 **Definitive / Strong / Moderate**。其他等级逐行留表，
  不把 Limited、Supportive 或 No Known Disease Relationship 当作正关系，
  也不把缺少已知关系当作已确认负例。
- 同一 SGC 仅使用最高有效整数版本；同版不同内容隔离，完全重复只保留一条。
  当前导出不含撤回状态列，不能宣称恢复了完整撤回历史。
- 疾病沿用冻结 MONDO 的唯一 ID/xref/可靠 `replaced_by`；`consider` 不作为可靠替换。
  一个提交的多个可映射疾病身份若互相矛盾，则隔离，不任选其一。
- 当前映射一致的同一疾病–基因对，只要同时存在纳入等级和 Disputed/Refuted，
  主分析保守隔离整个 pair（跨遗传方式）；这是保守规则，不是所有遗传方式都已被否定。
  GenCC 的 `Disputed Evidence`/`Refuted Evidence` 与 ClinGen 短名称显式统一。
- ClinGen 直接导出与 GenCC 中的 ClinGen 提交属于同一来源族。规范疾病–基因–遗传方式
  相同只留一份，优先直接 ClinGen。跨源等级不一致另存核对表；
  机构数也不等于独立研究数，不能据此声称独立验证。

## 增量与泄漏检查

全局先与冻结 HPO 疾病–基因表比较唯一 MONDO–NCBI Gene pair。
逐折保持原 451 疾病划分、16,606 候选、训练 IC 和严格 MONDO 家族 embargo。
重新计算 embargo 并核对历史版本，测试/验证疾病及其等价、家族和祖先来源不得绕道补回。

仅纳入允许疾病的已有正 HPOA，按**原始疾病身份**核对正/负/零频率及冲突。
心血管训练疾病用原训练处理表，非队列疾病用全疾病来源。
不要求新疾病预先在旧 allowed 列表中：若新 DG 为已有 HPO 的疾病补齐基因，
只要不受 embargo 限制便可计入，并单列这类疾病。

逐折输出：允许/隔离/无正 HPO/候选外 pair；已有及新增 DG pair；
新增疾病–基因–HPO 派生三元组；训练 IC 为正且旧图没有的唯一 HPO–gene 对；
原来无正边、现在获注释的候选数。已有 DG 的重复支持不算新派生知识。
原始正 HPO 行若与 `NOT` 冲突不参与新增推导；历史图保持原样。
本轮投影仅用于增量计数，没有实现新边权或重算排名。

## 命令与迁移

```powershell
.\.venv\python.exe -B scripts/run_gene_validity_audit.py --stage fetch
.\.venv\python.exe -B scripts/run_gene_validity_audit.py --stage audit --run-id gencc_clingen_20261020
.\.venv\python.exe -B scripts/verify_gene_validity_audit.py --run-id gencc_clingen_20261020
.\.venv\python.exe -B -m pytest -q
```

Linux 使用 Python 3.11 虚拟环境，将 `.\.venv\python.exe` 换成 `.venv/bin/python`。
沿用仓库已安装的数据依赖，不新增安装要求。全部路径来自 YAML/环境变量，
无 Windows 绝对路径。迁移原始快照及其 manifest、冻结输入和新处理/结果目录，
离线服务器只运行 audit，无须再次 fetch。
新快照和运行目录必须使用新名称；拒绝覆盖原始文件和历史审计。

原始来源位于 `data/raw/gene_validity/2026-10-20/`，下载先暂存 interim，
三个文件都完成且长度通过检查后才排他发布；manifest 保存官方 URL、
ETag/Last-Modified/响应长度、访问时间、条款及**本地计算** SHA256。
本地哈希用于快照身份和迁移校验，不是官方发布的校验和。
网络不稳定时可重复运行 fetch：完整 interim 文件须哈希一致才复用；
支持范围下载的来源串行分段恢复（避免官方限流），逐段校验 Content-Range，
前后核对同一 ETag 和总长度。分段及其内容指纹均留在 interim，
不将一次失败的截断文件当成完整输入。
GenCC 当前配置使用系统自带 `curl` 传输分段，以应对本机 Python TLS 超时；
不关闭证书验证，不绕过官方限流。未装 curl 的服务器可在新快照配置中改为
`range_transport: urllib`，或直接迁移已完成快照进行离线审计。
处理表在 `data/processed/gene_validity/<run-id>/`，报告在
`outputs/gene_validity/<run-id>/`。输入、实现和产物均有内容指纹。
独立核验不用 `audit_fold`，以集合重新构造允许关系、派生三元组和覆盖计数。

## 正确性与限制

这三类资源的官方条款允许公开复用（CC0），仍需按要求标注来源和访问日期；
GenCC 下载不包含受限制的 OMIM 原始内容。本项目整体许可证不因此自动改变。
获取日期是快照日期，不等于断言首次可用时间；本轮知识晚于原基准，
不能冒充时间外验证。来源是孟德尔病断言，不能直接外推到复杂心血管疾病、
患者级效果或因果机制。GenCC/ClinGen 同源及共享文献不能作为独立验证。

若增量充足，下一步才另立实验：冻结当前纳入规则和候选，用相同 RWR、关系预算、
IC 与预定参数运行受控五折，报告完整绝对指标及配对区间。
若无明显增量，先处理无 HPO、未解决标识或候选覆盖问题，不继续无依据地更换算法。

## 本次执行状态与单源复现

2026-10-20：GenCC 官方 HTTP 429 要求暂停至 2026-10-21 08:00（北京时间），
冷却记录留在 interim，fetch 在该时点前不会再次请求。没有把不完整下载发布到 raw。
已用单独配置 `configs/clingen_validity_audit.yaml` 发布完整 ClinGen＋HGNC 快照，
完成正式运行 `clingen_only_20261020_final`；合并审计仍未完成。
此单源回退明确记录 `source_scope: [clingen]`，没有假造空 GenCC 输入。

```powershell
.\.venv\python.exe -B scripts/run_gene_validity_audit.py --config configs/clingen_validity_audit.yaml --stage audit --run-id clingen_reproduction
.\.venv\python.exe -B scripts/verify_gene_validity_audit.py --config configs/clingen_validity_audit.yaml --run-id clingen_reproduction
```

正式目录拒绝覆盖。绝对计数、核验与限制见
[阶段结果](gene_validity_audit_results.md)。
