# MGI 实验表型扩充：实施与复核

## 本轮范围

在固定的 65,692 个候选基因上补充小鼠实验表型，解决旧 IMPC 正向导出覆盖不足。
仅做来源接入、清洗、二值关系合并和全候选覆盖验收，不计算新排名、不调整语义阈值，
不替换默认系统。既有 `mouse_native`、IMPC 清洗规则及父实验代码保持不变。

## 数据与输入格式

使用官方 `MGI_GenePheno.rpt`，不使用包含疾病标签的
`MGI_Geno_DiseaseDO.rpt`，也不导入 MGI 的疾病模型匹配。
来源地址、获取参数见 `configs/mgi_evidence.yaml`；官方报告索引作为
`reports_index.html` 一同冻结，其中第 9 项描述了报告模式。

报告为无表头、制表符分隔的八列：

| 列 | 字段 |
|---|---|
| 1–4 | Allelic Composition、Allele Symbol(s)、Allele ID(s)、Genetic Background |
| 5–6 | Mammalian Phenotype ID、PubMed ID（多值以 `\|` 分隔） |
| 7–8 | MGI Marker Accession ID（多值以 `\|` 分隔）、MGI Genotype Accession ID |

官方索引将其限定为 gene 类型 marker、排除 conditional mutations。
这是滚动报告，不是固定历史发行版。冻结的是本次完整获取的字节；
HTTP Last-Modified 不能冒充正式数据库版本。

## 下载与完整性

首次整文件传输中断，失败片段、HTTP 日志和失败 JSON 原样保留，
未当作完整输入。新下载采用 HTTPS、512 KiB 分段、4 个工作线程和有限重试；
每段必须返回精确的 206、Content-Range、长度及相同强 ETag，
请求携带 If-Match，合并后再核对 HEAD 的版本和总长度。
不关闭 TLS 校验，不改用 HTTP，不安装依赖。

完整文件与 receipt 仅独占创建；已有 raw 不覆盖。
SHA-256 为本地字节指纹，不是发布方提供的签名或校验值。
运行产物不依赖下载分段缓存，复核不发起网络请求。

## 固定清洗规则

- 逐行保留八列原文和物理行号；坏列数写入格式审计，且阻止通过验收。
- 只接受唯一 mouse marker；多基因基因型整行隔离，不拆分归因。
- 需要合法 allele ID、genotype ID、非空基因型背景/组成/符号及数字 PubMed 引用。
- 沿用冻结的一对一同源表映射至人类 NCBI Gene ID；不按疾病答案补同源。
- MP 必须是冻结本体活跃词，或有唯一替换；排除根节点及正常/无异常表型子树。
  只排除根自身，不把所有异常后代一起删掉。
- MP–基因关系按二值去重，论文数、断言数和等位基因数不累加权重。
- MGI 是整理后的实验表型断言，不伪造 p 值、性别或效应方向。
- 每个拒绝行保留首个原因和全部失败检查，不静默丢弃未映射记录。

## 运行、迁移与文件

```powershell
.\.venv\python.exe -B scripts/prepare_mgi_evidence.py --stage download
.\.venv\python.exe -B scripts/prepare_mgi_evidence.py --stage prepare --run-id mgi_evidence_20261023
.\.venv\python.exe -B scripts/prepare_mgi_evidence.py --stage verify --run-id mgi_evidence_20261023
```

同一 run 不允许覆盖；重做需新 ID。配置只含仓库相对路径。
服务器使用 Python 3.11 和原有依赖，复制源码、配置、raw、父级契约/产物及本轮产物，
可用 `python scripts/prepare_mgi_evidence.py --data-root /srv/phenotype-network-v0 --stage verify`
复核；无需修改冻结契约。Linux 重新下载时需要系统已有 curl。

处理表在 `data/processed/mgi_evidence/<run>/`：

- `mgi_assertions.parquet`：保留断言及文献、基因型、同源行号。
- `mgi_mp_gene_edges.parquet`：MGI 二值关系和完整来源行索引。
- `assertion_audit.parquet`、`source_format_audit.parquet`：语义及格式拒绝记录。
- `baseline_mp_gene_edges.parquet`：原 IMPC 表原样副本。
- `union_mp_gene_edges.parquet`：合并关系、两源独立行号、来源列表。
- `candidate_coverage.parquet`：所有候选的原有/新增/合并 MP 数，包含零证据候选。

`outputs/mgi_evidence/<run>/` 保存先于清洗冻结的 policy/input/code 契约、
数量汇总和文件清单。verify 除哈希校验外，从原始报告重建所有表和汇总，
可以发现“篡改输出后重算清单哈希”的不一致。
父级数据同时按字节验证完整性，但不解析疾病–基因答案或外部验证数据。

## 边界与下一步

新增覆盖不等于更准确，更不是独立验证或因果证明。MGI 与 HiPhive 可能共享知识来源；
同一对关系来自两个源也不能算两次独立发现。文献与研究热点偏倚仍存在，
缺乏 PubMed 的记录在本轮保守隔离，不意味着其生物学结论错误。
未核实 MGI 具体再分发许可，不据此声明可无条件转发原始数据。

下一步应先冻结对照方案：同候选、同 folds、同一套语义门槛，仅切换
IMPC 与 IMPC+MGI；报告绝对 MRR/Hit/Recall、零分覆盖和计算成本。
现有 451 个疾病五折反复用于开发，仍不能称为新独立测试。
