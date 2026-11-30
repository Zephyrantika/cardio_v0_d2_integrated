# MGI 扩充前后：来源切换排名实验

## 实验边界

运行 `mgi_ranking_20261024`。本轮只比较新增小鼠证据的作用，
不改变默认系统，不新增模型训练、GPU 依赖或调参。
父排名为 `channels_20261023`，证据父级为 `mgi_evidence_20261023`。

五折、451 个疾病、65,692 个候选、查询表型、严格训练 HPO IC、
UPHENO、本体匹配门槛和融合公式均保持不变。两个敏感性范围为
16,403 个规范旧候选、20,575 个蛋白编码候选；
它们是全局分数的子集重排，不另建小图。

## 五组固定对照

| 实验臂 | 人类通道 | 小鼠通道 |
|---|---|---|
| `human_complete` | 完整 Reactome 的冻结 RWR | 无 |
| `mouse_impc` | 无 | 原 IMPC |
| `mouse_union` | 无 | IMPC + MGI 二值关系并集 |
| `dual_impc` | 同上冻结 RWR | 原 IMPC |
| `dual_union` | 同上冻结 RWR | IMPC + MGI 并集 |

人类得分从已验证父运行逐项继承，**本轮没有重新运行 RWR**。
重新计算原小鼠及原融合分数，要求与父级逐浮点数完全一致。
新增关系只改变 MP–基因证据，不新增候选、不重复加权来源重叠。

每个查询 HPO 对每个基因取其所有 MP 的最大 Resnik 分数，
再按原 `frequency × strict_training_HPO_IC` 归一化权重求和；
零权重总和沿用原均匀回退。稀疏缓存只优化速度，不改变计算次序。
两通道各自 L1 归一化后取活跃通道等权均值，无伪计数。
原始小鼠分数随并集不会下降，但归一化和竞争关系可能使排名下降。

每折从原允许训练疾病–HPO 重新估计中性祖先 IC，
固定至少 2 个训练疾病、最大流行率 0.5；要求与原 IC 完全一致。
扩展全部新增 MP 的匹配，原 MP 子集的匹配必须原样复现。
未知标识、无合格语义匹配的词条分别保留审计；不悄悄丢弃零分候选。

## 隔离与验收

准备阶段冻结代码、政策、相对路径和输入哈希；拒绝覆盖父级或已有运行。
预测、语义重建与分数核验不读取疾病–基因答案或外部验证。
只有全部预测核验通过才打开冻结开发标签；未知/候选外阳性保留在分母，
多个来源的同一疾病–规范基因关系只算一次，不将未标记基因当确定阴性。

报告包括各范围/各折的 MRR、AP、Hit/Recall@1/10/20/100/500、
首阳性排名中位数、同分上下界、阳性非零证据数和逐阳性排名。
固定 seed=42、2,000 次疾病家族聚类配对 bootstrap；
这些是探索性区间，不用于选择融合权重或宣传独立验证。

451 个疾病已反复用于开发。MGI 文献及动物模型可能与人类疾病知识重叠，
无疾病标签列不等于知识完全独立；本轮不是临床验证、盲测或因果证明。
不会根据结果自动替换默认模型。

## 本地与服务器

```powershell
.\.venv\python.exe scripts/run_mgi_ranking.py --stage prepare
.\.venv\python.exe scripts/run_mgi_ranking.py --stage run
.\.venv\python.exe scripts/run_mgi_ranking.py --stage report
.\.venv\python.exe scripts/run_mgi_ranking.py --stage verify
.\.venv\python.exe -m pytest -q
```

Linux 使用 `python` 替换解释器前缀。新运行可指定 `--run-id <新名称>`；
数据在其他位置时指定 `--data-root /srv/phenotype-network-v0`。
需迁移契约列出的完整父级数据/图/输出及相同源码和依赖，不能只复制配置。
所有数据契约路径相对数据根保存，没有写死盘符或用户目录。

`run` 对已完成折先全量重建核验才恢复；不完整折保留，不自动覆盖，
应选新运行 ID。`report` 会重建全部语义匹配和鼠/融合分数；
`verify` 还会重建指标及报告，拒绝仅重新计算哈希掩盖的数值修改。

新产物分别位于 `data/processed/mgi_ranking/<run>/` 和
`outputs/mgi_ranking/<run>/`。实际数值见 `mgi_ranking_results.md`。
