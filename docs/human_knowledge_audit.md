# 人类知识增量审计与疾病级表型谱实验

## 本轮问题与预先固定的设计

1. 与现有 `v2026-06-23` 完全同版本的 HPO `genes_to_phenotype.txt`
   是否提供现有疾病–表型 × 疾病–基因组合之外的可用知识？
2. 保持来源、候选、严格 embargo 和训练 IC 不变，保留疾病级表型谱，
   是否比混合基因表型谱或冻结 RWR 更好？

本轮先完成上述两项；不批量引入 GenCC、ClinGen 或新版本 Orphadata，
不修改默认图、旧排名、候选集、家族隔离或外部验证。
现有 HPOA 已含 OMIM/Orphanet 注释；数据库名字不同不等于独立证据。
新增同版本 HPO 文件是派生知识审计，不能预设它会扩充证据。

## 方法

下载只允许官方指定 release 的一个约 21 MB 资产，校验官方 SHA256，
同时验证已有 HPOA/疾病–基因文件属于同一 release。
下载在 interim 暂存，完成校验后保存到全新 `v2026-06-23-verified` 快照，
拒绝覆盖。网络中断的旧原始文件保留不动；可用 `fetch --partial-file PATH`
只读续传种子。源表每行保留原始 ID、
文件行号、频率、来源疾病；映射失败、否定/零频率、不合法行及重复分别审计。
本文件的 `-` 频率明确视作缺失、权重默认 0.5，保留原始符号和处理方法。
`consider` 不作可靠 MONDO 替代。文件没有的 PMID/日期不能编造。

派生文件缺少 qualifier，因此每条关系必须回查同版本 HPOA 原始疾病身份：
只有明确正表型、无 `NOT`/零频率/冲突/未解析字段时才可作为正证据。
MONDO 合并后的另一条正注释不能掩盖该原始来源的否定。
没有可核对的父注释只列作待审计记录，不计作新增知识。

按 `(MONDO, NCBI Gene, HPO)` 检查三元组是否已能从现有保留来源生成，
再检查每折允许疾病、固定候选和正训练 IC；分别报告真正新增的来源关系、
新增 HPO–gene 边及新增相关查询覆盖。不可把测试阳性作为补数据选择条件。

疾病谱仅使用原扩充实验中实际使用的来源（心血管训练疾病来自基准，
非基准疾病来自全疾病来源），避免悄悄更换注释。
每个允许疾病保留正频率 HPO 集，以严格训练 IC 计算 Resnik 对称 BMA；
基因分数取其关联允许疾病的最大 BMA，零支持基因得零。
固定一种聚合，不按当前测试成绩选择参数。
与同五折、16,606 候选的冻结扩充 RWR 和基因聚合谱 BMA 比较；
并列按数值基因 ID 升序，报告零分、并列与覆盖。

## 评价边界

所有新预测保存并校验后才读取测试标签；基准训练关系只读训练切片。
报告绝对 MRR、Hit@10/20、Recall@20/500、首阳性排名中位数、
逐折指标和固定 seed=42 的家族配对 bootstrap 区间。
已反复查看的 451 疾病只能支持探索性结论；不是新独立确认实验。
不因测试表现自动切换默认算法。

知识辅助检索仍使用单独 HiPhive 报告，其知识可用性和候选版本不同，
不得与严格发现数字直接相减，也不能把保留查询自身答案当作严格增强。
本轮不会补回 embargo 来源；独立新增证据不足也是有效的负结果。

## 复现与服务器迁移

Python 3.11，现有 CPU 依赖即可，不安装新包。
配置路径相对项目根目录，可用 `PHENOTYPE_NETWORK_*_DIR` 迁移。

```powershell
$env:PYTHONPATH = "src"
.\.venv\python.exe -B scripts/run_human_knowledge_audit.py fetch
.\.venv\python.exe -B scripts/run_human_knowledge_audit.py run --run-id human_v2_parent_gate
.\.venv\python.exe -B scripts/verify_human_knowledge_audit.py --run-id human_v2_parent_gate
.\.venv\python.exe -B -m pytest -q
```

Linux 将解释器换成 `python`，使用 `export PYTHONPATH=src`。
运行目录禁止覆盖；中断时使用新编号，不把未完成结果当作完成。
服务器须一并迁移冻结扩充实验的数据、候选、五折及原排名；仅迁移代码不够。
核验器独立重算全候选排序规则、指标、配对家族 bootstrap 和预先确定样本的
BMA，检查源行去向、父断言、允许疾病及每个正分基因的来源疾病归属。

本轮已完成的真实五折结果与独立核验见
[完整结果报告](human_knowledge_audit_results.md)。
当前验收在 Windows 完成；Linux 命令尚未实跑。
运行合同包含解析后的配置路径，迁移后应使用新编号重跑并核验，不修改旧合同。
