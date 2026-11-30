# 扩充数据接入机制系统

## 本轮范围

对应下一步方案的前两阶段：审核冠状动脉粥样硬化病例输入，并将已验收的
全疾病人类背景、修复后的完整 Reactome 接入独立机制网络版本。
不修改历史实验、默认配置、HiPhive 算法或既有排序；不引入深度学习。

入口为 `scripts/run_mechanism_background.py`，配置为
`configs/mechanism_background.yaml`。适配器放在
`src/phenotype_network_v0/data/mechanism_background.py`，没有改动
历史契约已冻结的 `cardio_mechanism_system` 源文件。

## 输入与隔离规则

- 保持 `MONDO:0021661`、fold 0、原查询 ID 和唯一的 `HP:0001677`。
  这是本体定义的疾病级研究查询，不是患者画像，也不是完整临床表型谱。
- 14 条候选 HPO 均保留在审核表中；1 条进入查询、13 条继续隔离。
  风险因素、并发症、治疗结局和待审影像表型不会自动转为疾病必备表型。
  此次检查的是本地冻结记录及其决定，没有新增全文文献复核。
- 继承 fold 0 的严格疾病家族隔离，再用冻结 MONDO 重建目标病例自身的
  家族排除集。若该排除改变 IC 训练人群，则停止，要求先重建 IC；
  不能继续使用受污染的旧 IC。
- 固定原 HiPhive 存储的 16,606 个候选及排序，不将扩大后的候选池直接替换进来。
  规范化后的候选外来源保留权重分母，但排除图边并写入审计。
- 人类数据来自 `scope_20261022_final` 的合格正表型来源，以及
  `channels_20261023` 已规范化的基因与 STRING。
  HPO–基因边是同疾病知识投影，不等于新增实验验证的直接生物学关系。
- Reactome 沿用已验收 release 97 和父级 5–500 基因筛选，不按本次结果调参。
  ClinGen、Orphadata、G2P 的其他审计结果没有自动合并；跨来源冲突协调仍待完成。
- MGI + IMPC 保留 MP 标识、源记录数量和来源标记，单独输出语义支持表；
  不冒充人类 HPO–基因边，不进入主排序或机制传播，也不算独立验证。
- 不读取疾病–基因答案表、GWAS 记录、待审 GWAS 映射或独立验证表。

HiPhive 是外部知识辅助排序，其数据库可能已有疾病知识；自建网络的家族隔离
不代表 HiPhive 也满足严格未知疾病发现协议。两者的评估边界不可混淆。

## 三组固定对照

| 实验臂 | 人类疾病背景 | Reactome |
| --- | --- | --- |
| `cohort_legacy` | 严格隔离后的原队列训练疾病 | 原截断快照，统一重新清洗 |
| `expanded_legacy` | 全部合格且未被排除的疾病 | 同上 |
| `expanded_complete` | 同上一组 | 修复后的同版本完整快照 |

三组使用相同查询、候选、IC、STRING、关系预算、传播与模块参数、
随机种子 42。运行原有完整机制流程：模块、有效扰动稳定性、节点/边贡献、
有界路径搜索、注释和度匹配对照。HiPhive 每个候选的得分、是否映射及名次
必须与历史主排序完全相同，不用机制分数重排。

模块和路径是自建网络的独立分析，不能声称揭示了 HiPhive 的内部决策。
Reactome 富集属于重复使用网络知识的描述性注释，不是独立验证。
唯一 HPO 无法有效进行 HPO dropout，稳定性只汇总有效扰动。

## 运行、验收及迁移

Windows：

```powershell
.\.venv\python.exe -B scripts/run_mechanism_background.py --stage all --run-id new_case_run
.\.venv\python.exe -B scripts/run_mechanism_background.py --stage verify --run-id mechanism_case_20261024
.\.venv\python.exe -B -m pytest -q
```

服务器在相同 Python 3.11 环境及仓库根目录：

```bash
python scripts/run_mechanism_background.py --data-root /srv/phenotype-network-v0 --stage all --run-id server_case_run
```

需迁移仓库代码、配置、原 fold 0、冻结原始 MONDO、相关 processed 数据、
父级输出契约、原病例包及原 HiPhive 存储。不能只复制新脚本或只复制原始数据。
新契约使用相对路径；从原病例记录提取 MONDO 身份时不依赖其历史 Windows 盘符。
首次运行前会检查来源在父级契约中记录的哈希及代码，拒绝用新哈希掩盖来源变化。

产物分别写入 `data/processed/mechanism_background/<run>`、
`data/graphs/mechanism_background/<run>`、`outputs/mechanism_background/<run>`。
同一 run 不可覆盖。`prepare/run/verify` 可以分开执行；失败的运行保留现场，
修正后需使用新 run ID。此命令不会安装依赖、下载数据或启动 HiPhive 服务。

`verify` 不只校验文件哈希：会重算来源筛选、病例排除、所有投影、
全部稀疏关系矩阵、转换矩阵、HiPhive 主排序、RWR 和机制分数、
模块及全部稳定性运行。结果见 `verification.json`。

## 当前不能下的结论

此病例没有已批准的独立验证，也没有精确目标疾病的可用答案集合；
因此不输出其 MRR、Recall 或“准确率提高”。路径覆盖增加只说明扩充网络
能提供更多可追溯知识支持，不证明正确机制或因果关系。
下一步仍是审核病例输入及独立证据，而不是根据本轮结果挑选最佳参数。

2026-10-24 正式运行 `mechanism_case_20261024` 已完成三组运行及独立复算，
核验 213 项产物；完整测试 `708 passed`。
全部绝对结果、原始候选池的历史身份限制和模块稳定性见
[实际结果](mechanism_background_results.md)。
