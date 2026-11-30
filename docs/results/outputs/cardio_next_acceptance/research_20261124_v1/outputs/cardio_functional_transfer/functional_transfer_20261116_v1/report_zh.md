# 功能证据跨研究迁移：方案与实际效果

运行：`functional_transfer_20261116_v1`。预设排序门槛：未通过，保留原C0默认。

## 本轮改变

没有继续增加表达权重。使用其他论文的实际功能命中构建正向先验，PPI稀疏传播后与原C0按完整目录百分位各0.5融合。三篇二元研究整篇留出，所有条件一起隔离；没有把同论文SER/SS拆成训练和测试。

原C0和上轮固定表达方法同时保留；增加直接查表、查表融合、纯功能传播和打乱来源对照。原图、默认机制模块与旧结果不改动。

## 公开数据增量

PubMed/Crossref取得51条检索记录，限定审核3个候选，新增合格完整功能研究0。训练资料来自已有合格筛选，不能将其重用宣称新数据或独立验证。
U2论文全筛选附件仍被已记录的仓储人机验证阻断，没有重试；2022会议摘要缺完整总体，2024摘要为Lp(a)终点，不混作LDL摄取。预印本/正式论文和多数据库记录按来源族去重。检索非穷尽；所有原始回执、重复与资格记录保留。

## 逐折隔离

| 留出研究 | 训练论文 | 训练记录 | 正向先验基因 |
| --- | --- | ---: | ---: |
| Emmer2021 | Goedeke2021, Hamilton2023 | 36230 | 1478 |
| Goedeke2021 | Emmer2021, Hamilton2023 | 55904 | 241 |
| Hamilton2023 | Emmer2021, Goedeke2021 | 57582 | 1425 |
| continuous_auxiliary | Emmer2021, Goedeke2021, Hamilton2023 | 74858 | 1561 |

## LDL-rich绝对结果

完整总体为19,314个实测基因、75个作者功能命中。AP是该筛选的排序指标，不是疾病MRR或临床准确率。

### 完整实测总体

评价分母19,314，作者命中75。与完整总体分开解释。

| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 阳性排名中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0_original | 0.01338477 | 2 | 2 | 3 | 9 | 0.1200 | 6.0 | 9695.0 |
| C0_expression_fixed | 0.01484815 | 2 | 2 | 3 | 9 | 0.1200 | 5.0 | 8930.0 |
| functional_lookup | 0.00400162 | 0 | 0 | 1 | 3 | 0.0400 | 50.0 | 7462.0 |
| functional_PPI | 0.00539872 | 0 | 0 | 1 | 2 | 0.0267 | 90.0 | 7082.0 |
| C0_lookup_fusion | 0.01864680 | 1 | 1 | 2 | 2 | 0.0267 | 1.0 | 10055.0 |
| C0_functional_fusion | 0.00832768 | 1 | 1 | 1 | 5 | 0.0667 | 5.0 | 7433.0 |
| C0_shuffled_functional_control | 0.00757839 | 0 | 1 | 2 | 6 | 0.0800 | 17.0 | 8879.0 |

### 排除训练已命中基因

评价分母17,976，作者命中68。与完整总体分开解释。

| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 阳性排名中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0_original | 0.01014566 | 1 | 1 | 2 | 8 | 0.1176 | 5.0 | 8872.5 |
| C0_expression_fixed | 0.01125912 | 1 | 1 | 2 | 8 | 0.1176 | 4.0 | 8135.0 |
| functional_lookup | 0.00378282 | 0 | 0 | 0 | 0 | 0.0000 | 628.0 | 6499.5 |
| functional_PPI | 0.00539004 | 0 | 0 | 0 | 4 | 0.0588 | 415.0 | 6397.5 |
| C0_lookup_fusion | 0.01014566 | 1 | 1 | 2 | 8 | 0.1176 | 5.0 | 8872.5 |
| C0_functional_fusion | 0.00772571 | 0 | 1 | 2 | 4 | 0.0588 | 11.0 | 7194.5 |
| C0_shuffled_functional_control | 0.00628249 | 0 | 1 | 1 | 6 | 0.0882 | 16.0 | 8151.0 |

### 训练论文完全未测基因

评价分母1,883，作者命中2。与完整总体分开解释。

| 方法 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 阳性排名中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0_original | 0.00238777 | 0 | 0 | 0 | 0 | 0.0000 | 570.0 | 616.0 |
| C0_expression_fixed | 0.00240004 | 0 | 0 | 0 | 0 | 0.0000 | 568.0 | 613.0 |
| functional_lookup | 0.00106213 | 0 | 0 | 0 | 1 | 0.5000 | 193.0 | 431.5 |
| functional_PPI | 0.00979305 | 0 | 0 | 1 | 2 | 1.0000 | 66.0 | 258.5 |
| C0_lookup_fusion | 0.00238777 | 0 | 0 | 0 | 0 | 0.0000 | 570.0 | 616.0 |
| C0_functional_fusion | 0.00344246 | 0 | 0 | 0 | 1 | 0.5000 | 313.0 | 427.5 |
| C0_shuffled_functional_control | 0.00244602 | 0 | 0 | 0 | 0 | 0.0000 | 591.0 | 608.0 |

该范围阳性不足10个，只能作覆盖诊断，不能据此声称稳健泛化。

## 跨研究一致性

主融合任一方向AP差按论文汇总，完整结果包括不利条件；定向筛选库与全基因组库不池化AP。

| 输入 | 范围 | 研究 | 条件数 | AP差中位数 | 最小差 | 最大差 | 改善条件 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| lipid | all_measured | Emmer2021 | 2 | -0.00099690 | -0.00505709 | 0.00306328 | 1 |
| lipid | all_measured | Goedeke2021 | 1 | 0.00121170 | 0.00121170 | 0.00121170 | 1 |
| lipid | all_measured | Hamilton2023 | 8 | 0.06066688 | 0.01350770 | 0.13956861 | 8 |
| lipid | no_borrowed_positive | Emmer2021 | 2 | -0.00034599 | -0.00241995 | 0.00172796 | 1 |
| lipid | no_borrowed_positive | Goedeke2021 | 1 | 0.00023486 | 0.00023486 | 0.00023486 | 1 |
| lipid | no_borrowed_positive | Hamilton2023 | 8 | 0.00192133 | -0.00500714 | 0.01020538 | 6 |
| lipid_inflammation | all_measured | Emmer2021 | 2 | -0.00092083 | -0.00302387 | 0.00118222 | 1 |
| lipid_inflammation | all_measured | Goedeke2021 | 1 | 0.00202263 | 0.00202263 | 0.00202263 | 1 |
| lipid_inflammation | all_measured | Hamilton2023 | 8 | 0.06616382 | 0.02754980 | 0.15409817 | 8 |
| lipid_inflammation | no_borrowed_positive | Emmer2021 | 2 | -0.00036748 | -0.00146729 | 0.00073233 | 1 |
| lipid_inflammation | no_borrowed_positive | Goedeke2021 | 1 | 0.00065407 | 0.00065407 | 0.00065407 | 1 |
| lipid_inflammation | no_borrowed_positive | Hamilton2023 | 8 | 0.00654070 | -0.00078682 | 0.01445394 | 7 |

## 不确定性与决策

主条件融合相对C0 AP差的500次成对基因bootstrap区间：[-0.03165503, 0.00403673]。它不处理基因依赖，不是独立患者或独立论文置信区间。

| 预设规则 | 通过 |
| --- | --- |
| primary_relative_AP_gain_at_least_10pct | 否 |
| primary_top500_not_lower | 否 |
| no_borrowed_positive_AP_above_C0 | 否 |
| no_borrowed_positive_AP_above_lookup_fusion | 否 |
| primary_bootstrap_difference_lower_positive | 否 |
| three_study_median_AP_differences_positive | 否 |
| primary_AP_above_fixed_shuffled_source_control | 是 |

分层随机先验诊断：`{"draws": 0, "performed": false, "reason": "no_positive_primary_AP_signal"}`。该检验不用于调权重或挽救失败门槛。

## 对draft的意义与下一步

本轮检验的是功能知识能否帮助表型系统寻找候选节点。直接查表的改善不等于推理；无借用阳性范围用于区分二者。原C0仍提供持续表型约束，融合仅为可选排序适配器，不代表模块形成已被改善。
历史筛选已暴露，且原背景知识的完整论文来源隔离尚未建立；本轮只保证新增功能先验的整篇论文隔离，不声称全系统来源独立或新盲测。Lucero/Kraehling保留连续终点评价，未创造阳性阈值。
这轮未满足全部门槛，不升级默认，也不在当前结果上反复调权重。优先取得新完整同终点筛选、核对跨研究方向和特定细胞/培养条件；高分但只来自借用阳性的基因保留证据卡身份。

## 验收和迁移

全套测试：1343 passed, 1 warning in 54.87s。66组原C0二元指标精确复现，完整预测先于评价写盘封存。没有GPU、私有患者数据或新训练框架依赖。
命令：`python scripts/run_cardio_functional_transfer.py`；只读核验：`python scripts/run_cardio_functional_transfer.py --stage verify`。封存后入口只读。复制completion_manifest.json全部相对路径输入/输出即可迁移。

全部指标见functional_metrics.csv，按论文见study_summary.csv，连续终点见continuous_metrics.csv，范围分母见scope_coverage.csv，决策见decision.json。
