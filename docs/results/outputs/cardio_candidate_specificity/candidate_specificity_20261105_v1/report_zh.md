# 候选表型比较与功能筛选结果

这轮把原先只有细胞功能支持的候选，进一步与匹配的其他表型作比较，并接上原图边的来源。原算法及历史结果保留；新增的是候选筛选环节。

比较了四个查询各199组对照，共796次传播；对原99条模块记录中141个实测的唯一表型与基因组合统一校正。不是只挑HMGCR和TARS2检验。

## 两个重点候选

| 候选 | 原图排名 | 199组对照中支持不低于它的数量 | 经验p | 全家族q | 内部功能支持 | 两项同时满足 |
|---|---:|---:|---:|---:|---|---|
| HMGCR | 227 | 3 | 0.02 | 0.02564 | 有 | 是 |
| TARS2 | 214 | 3 | 0.02 | 0.02564 | 有 | 是 |

经验p越小，表示很少有匹配的其他表型给同一基因同样强的相对支持；q还考虑了同时检查多个候选。这个比较反映模型的输入针对性，不能证明基因在人体内引起该表型。

完整家族中，有138个组合通过候选比较，2个组合有内部功能支持，两项同时满足的有2个。

候选此前已由同一知识图选出，细胞实验和队列也已被查看，所以本轮是开发性筛查。新q值不能当独立验证，也不能替代以前失败的模块总体检验；完整机制通过数仍为0。

## 路径究竟由什么关系支持

| 查询 | 路径边 | 原始含义 | 疾病来源数 | 最大疾病贡献占比 |
|---|---|---|---:|---:|
| lipid | HP:0003141 → HP:0031886 | Elevated circulating LDL-C concentration → Abnormal LDL cholesterol concentration | 不适用 | 不适用 |
| lipid | HP:0031886 → 255738 | Abnormal LDL cholesterol concentration →  | 1 | 100.0% |
| lipid | 255738 → 3156 |  →  | 不适用 | 不适用 |
| urate | HP:0002149 → 54938 | Hyperuricemia →  | 1 | 100.0% |
| urate | 54938 → 80222 |  →  | 不适用 | 不适用 |

疾病来源数表示知识图投影关联涉及多少疾病，不是独立研究数。PPI邻接和本体上下位关系也不是对目标基因的直接功能实验。逐疾病贡献、原记录键和源边类型均保存。

## 相比旧输出改善了什么

| 项目 | 原输出 | 本轮输出 |
|---|---|---|
| 候选针对性 | 主要保留模块总体检验 | 增加每个实测候选相对于匹配表型的比较 |
| 功能证据计数 | 同一次实验可能在两个版本展示 | 合并为唯一基因与程序事实，同时保留所有模块键 |
| 路径来源 | 有实际图路径和关系类型 | 进一步列出路径中的疾病来源及贡献占比 |
| 验收 | 功能支持和机制验收分列 | 自动输出候选状态，缺失或未通过的证据不能升级 |

## 下一步的优先级

依据表型比较与功能事实共同缩小跟进范围，再寻找组织、干预和评价指标相符的独立研究。未通过的候选保留在记录里，不能靠更换阈值把它变成阳性。针对临床四档分类，本轮没有重训，35.87%及36.69%的历史开发分数保持原结论。

单表型的绝对研究幅度通道已经在20261027实现；同一表型幅度放大只会同比放大线性势能，无法据此宣称排序改善。缺少私有临床及IVUS时，重点仍是公开证据质量和表型针对性。私有入口docs/cardio_cohort_gateway.md继续保留。

## 文件与复算

[完整方案](D:/projects/phenotype-network-v0/docs/cardio_candidate_specificity_plan_20261105.md)

[两个重点候选](D:/projects/phenotype-network-v0/outputs/cardio_candidate_specificity/candidate_specificity_20261105_v1/fixed_focus_evidence.csv) · [全部实测候选](D:/projects/phenotype-network-v0/outputs/cardio_candidate_specificity/candidate_specificity_20261105_v1/measured_candidate_evidence.csv) · [路径来源](D:/projects/phenotype-network-v0/outputs/cardio_candidate_specificity/candidate_specificity_20261105_v1/focus_path_source_cards.csv)

命令：`.venv/python.exe -X utf8 scripts/run_cardio_candidate_specificity.py`。中断后同命令接续，封存后只读核验；`--verify-only`要求已有完整封存。
