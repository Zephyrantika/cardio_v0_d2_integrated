# LDL摄取：任务相关证据与传播的对照结果

运行：task_evidence_20261118_v1。本轮为已暴露数据的开发诊断，默认不变；不是新增独立验证。

## 具体实现

四组固定原图、关系预算与求解器。A/C为alpha*Q*b的一次基因入流，B/D为相同Q上的持续边界求解；A/C仍使用同一网络归一化，不称纯查表。D0边界全为原HPO；D1为0.5原HPO＋0.5均分六个Reactome任务通路。没有把功能标签放入预测。
任务通路来自已在图中的Reactome v97，属于重新利用背景知识，新增独立研究0。没有训练模型或调整权重。两个查询、13条件、三个既定二元方向和连续读数完整保留。

| 任务过程 | ID | 原图成员 |
| --- | --- | ---: |
| Regulation of cholesterol biosynthesis by SREBP (SREBF) | R-HSA-1655829 | 55 |
| Lysosome Vesicle Biogenesis | R-HSA-432720 | 35 |
| Clathrin-mediated endocytosis | R-HSA-8856828 | 146 |
| LDL clearance | R-HSA-8964038 | 19 |
| NR1H2 & NR1H3 regulate gene expression to limit cholesterol uptake | R-HSA-9031525 | 5 |
| Endosomal Sorting Complex Required For Transport (ESCRT) | R-HSA-917729 | 32 |

## 完整修复总体：LDL_rich/any

| 方法 | 受测 | 阳性 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原表型一次入流 | 19353 | 75 | 0.01088314 | 2 | 2 | 2 | 2 | 0.02667 | 5.0 | 7194.0 |
| B 原C0 | 19353 | 75 | 0.01337812 | 2 | 2 | 3 | 9 | 0.12000 | 6.0 | 9712.0 |
| C 任务知识一次入流 | 19353 | 75 | 0.00710537 | 0 | 1 | 3 | 5 | 0.06667 | 12.0 | 7065.0 |
| D 任务知识持续传播 | 19353 | 75 | 0.01068129 | 0 | 1 | 3 | 7 | 0.09333 | 12.0 | 5524.0 |

## 完整修复总体：goedeke2021/decrease

| 方法 | 受测 | 阳性 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中 | 阳性排名中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原表型一次入流 | 19322 | 314 | 0.01672994 | 1 | 1 | 2 | 4 | 0.01274 | 6.0 | 8753.0 |
| B 原C0 | 19322 | 314 | 0.01928292 | 1 | 1 | 2 | 13 | 0.04140 | 7.0 | 8902.0 |
| C 任务知识一次入流 | 19322 | 314 | 0.01683373 | 0 | 1 | 2 | 11 | 0.03503 | 11.0 | 8738.5 |
| D 任务知识持续传播 | 19322 | 314 | 0.01802767 | 0 | 1 | 2 | 8 | 0.02548 | 12.0 | 9604.5 |

## 哪一部分起作用

| 终点 | AP对比 | 差值 | 95%描述区间 |
| --- | --- | ---: | --- |
| LDL_rich/any | C_D1_direct__minus__A_D0_direct | -0.00377777 | [-0.02386671, +0.00186729] |
| LDL_rich/any | D_D1_propagated__minus__B_D0_C0 | -0.00269684 | [-0.01871357, +0.00389243] |
| LDL_rich/any | B_D0_C0__minus__A_D0_direct | +0.00249499 | [-0.00311040, +0.00865198] |
| LDL_rich/any | D_D1_propagated__minus__C_D1_direct | +0.00357592 | [+0.00058345, +0.00730447] |
| LDL_rich/any | interaction | +0.00108094 | [-0.00453876, +0.00693388] |
| goedeke2021/decrease | C_D1_direct__minus__A_D0_direct | +0.00010380 | [-0.00192021, +0.00181230] |
| goedeke2021/decrease | D_D1_propagated__minus__B_D0_C0 | -0.00125525 | [-0.00410452, +0.00138080] |
| goedeke2021/decrease | B_D0_C0__minus__A_D0_direct | +0.00255298 | [+0.00036716, +0.00579691] |
| goedeke2021/decrease | D_D1_propagated__minus__C_D1_direct | +0.00119393 | [-0.00062595, +0.00348737] |
| goedeke2021/decrease | interaction | -0.00135905 | [-0.00355284, +0.00038427] |

500次成对基因bootstrap没有消除基因相关性，不是独立研究置信区间；相互作用不是数据/算法的因果占比。

## 199组匹配随机任务对照

排除目标通路及祖先/后代；近似匹配成员数、成员PPI连接度、HuH7表达和表达缺失比例。实际距离、匹配池和每次种子均交付；通路生物学不完全可交换。四项AP检验统一BH。

| 终点 | 方法 | 实际AP | 随机AP中位数 | AP p | AP q | 实际Top500 | 随机Top500中位数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LDL_rich | C_D1_direct | 0.00710537 | 0.00736599 | 0.5900 | 0.6250 | 5 | 4.0 |
| LDL_rich | D_D1_propagated | 0.01068129 | 0.01008942 | 0.3850 | 0.6250 | 7 | 6.0 |
| goedeke2021 | C_D1_direct | 0.01683373 | 0.01661021 | 0.2250 | 0.6250 | 11 | 9.0 |
| goedeke2021 | D_D1_propagated | 0.01802767 | 0.01836412 | 0.6250 | 0.6250 | 8 | 9.0 |

## 证据覆盖和逐阳性诊断

| 终点 | 分组 | 基因 | 直接任务支持 | 直接HPO支持 |
| --- | --- | ---: | ---: | ---: |
| LDL_rich | author_detected | 75 | 4 | 2 |
| LDL_rich | measured_not_detected | 19278 | 254 | 26 |
| goedeke2021 | author_detected | 314 | 8 | 1 |
| goedeke2021 | measured_not_detected | 19008 | 248 | 27 |

LDL_rich逐阳性失分类别：{'no_direct_selected_task_membership': 68, 'D_top500': 7}。类别是描述性定位，不分配因果贡献。

goedeke2021逐阳性失分类别：{'no_direct_selected_task_membership': 303, 'D_top500': 8, 'direct_top500_lost_after_propagation': 3}。类别是描述性定位，不分配因果贡献。

排除其他研究已知阳性范围单列于完整指标和paired_contrasts，不能与完整总体直接比较AP。实测未检出只代表该实验未检出；无注释和未测不当确认阴性。TopK并列期望命中与实际数值GeneID破同分结果一并保存。

## 来源与结论边界

逐关联保留原基因ID、原始行号、证据码、通路URL、角色和缺失条件。归档映射缺逐关联PMID，因此D1与背景的完整论文独立性未知；没有读取评价标签生成预测，不等于排除了数据库间知识重叠。未借此声称严格无泄漏的新发现。所有来源不明记录仍在审计表，未伪造独立来源过滤。
当前任务证据不是HuH7特异干预证据；高血清LDL、摄取方向、受体丰度与CAD保持分层。未知来源和条件不因指标变化自动消失。

## 决策、测试和迁移

通过全部排序门槛的候选：[]。默认改变=False；本轮模块重验=False。
排序门槛要求两终点AP都超过C0、Top500均不下降、Emmer差值描述区间下界>0且两终点匹配AP q<=0.05。未通过不再调权重或挑通路。通过只允许进入另行冻结的模块稳定性/表型特异性复验和来源核查，不继承历史模块结论。
全套测试：1427 passed, 1 warning in 71.94s (0:01:11)。原C0两查询逐节点及66组功能指标精确复现。
完整文件：functional_metrics.csv、continuous_metrics.csv、paired_contrasts.csv、null_summary.csv、factorial_diagnosis.csv、positive_gene_diagnosis.csv、evidence_coverage.csv。Parquet包含完整预测、199组随机预测、证据来源行和匹配池。
执行python scripts/run_cardio_task_evidence.py；--stage verify只读核验。封存后同命令只读；迁移需复制completion_manifest中登记的相对路径文件。CPU/Python3.11，无新安装和下载。
