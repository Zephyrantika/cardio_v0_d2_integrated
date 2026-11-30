# 心血管项目：本轮定向优化完整报告

日期：2026-10-31。仅使用公开数据；原始数据和历史封存版本保留。

## 最需要知道的结论

本轮完成六组嵌套交叉验证、疾病来源限额、匹配随机表型、Leiden/DOMINO比较、跨队列与功能实验复核。最好四类平均召回率为35.87%，历史表达基线为35.68%，只提高约0.18个百分点。尚无足够证据支持替换现有科学默认算法。

模型已能运行和比较，但预测效果仍弱，尤其难以分清中间两档。结构稳定、组织差异和少量功能支持都不能单独证明疾病特异机制，更不能证明临床因果或干预获益。

## 一、六个模块目前如何连接

| 模块 | 当前方法与本轮处理 |
| --- | --- |
| 数据与表型入口 | 公开队列、HPO/NCBI Gene/Reactome统一标识；本地私有网关保留 |
| 候选与遗传证据 | HiPhive＋PoPS等来源分开登记；本轮不改为临床概率 |
| 分子表达特征 | 原表达PCA、已提取的冻结BulkFormer表示；此前调控活动结果保留 |
| 持续约束与成模 | 固定表型边界传播＋异质图Leiden；新增疾病贡献限额、随机表型与DOMINO对照 |
| 节点与解释 | 模块内节点扰动贡献、实际图路径、疾病来源依赖；属于模型敏感性解释 |
| 预测与外部评价 | 正则化逻辑回归/有序回归嵌套比较；PESA、MESA、配对组织和LDL摄取实验分别评价 |

这是由成熟工具和项目自己的方法构成的流水线，不能称为六个模块都采用了各领域SOTA。是否替换由本项目的同条件结果决定。

## 二、六组预测的实际结果

391名PESA受试者，四档为No/Focal/Intermediate/Generalized，人数136/49/60/146。这是血管粥样硬化分布范围四分类，不是IVUS斑块负荷。四类平均召回率让每一档拥有相同权重；平均错分等级越小越好。所有分子方案均另含年龄和性别。

| 方案 | 四类平均召回率 | 平均错分等级 | 第1类召回率 | 第2类召回率 |
| --- | --- | --- | --- | --- |
| 年龄性别＋逻辑回归 | 32.92% | 1.202 | 0.00% | 0.00% |
| BulkFormer降至32维＋逻辑回归 | 32.86% | 1.192 | 8.16% | 5.00% |
| BulkFormer降至32维＋有序回归 | 32.79% | 1.187 | 0.00% | 0.00% |
| 表达PCA32＋逻辑回归 | 35.87% | 1.100 | 16.33% | 5.00% |
| 表达PCA32＋固定模块＋有序回归 | 33.51% | 1.148 | 0.00% | 0.00% |
| 表达PCA32＋有序回归 | 33.71% | 1.143 | 0.00% | 0.00% |

沿用历史5折患者划分，每个外层训练集内再做3折参数选择。过滤、PCA、模块标准化和缩放均在各自训练部分重新拟合。两种预测头统一使用概率最大类别作判断；有序回归使用官方mord LogisticAT。所有拟合收敛。

表达PCA32＋逻辑回归相对年龄性别基线的差值为2.95个百分点，配对描述性95%区间为[-1.11, 7.59]，包含0。该区间只反映这批固定折外预测的抽样不确定性，未涵盖完整重新训练和开发选择的不确定性。

完整差值表见prediction/paired_differences.parquet。BulkFormer降维及有序回归均没有带来明确增益；有序回归多数组合对中间两类召回为0。固定模块组合没有改善预测。历史35.68%与本轮35.87%的参数选择规则不同，不能把小差值当作经独立验证的提升。

这批数据已反复参与开发。嵌套划分降低本轮调参泄漏，但不能把已经查看过的队列变成全新外部验证；BulkFormer预训练来源重叠仍未完全排除。

## 三、机制优化是否有效

疾病贡献限额：对同一HPO，单个疾病的总贡献最多等于其他疾病之和；只来自一个疾病的表型不制造额外证据，保留并标记。314,315条贡献记录中3,705条被降低，3,016个单疾病来源HPO仍然存在；没有把疾病数量冒充独立研究数量。

| graph_arm | branch | modules | stable |
| --- | --- | --- | --- |
| disease_limited | inflammation | 12 | 5 |
| disease_limited | lipid | 11 | 5 |
| disease_limited | urate | 17 | 4 |
| original | inflammation | 11 | 3 |
| original | lipid | 11 | 5 |
| original | urate | 17 | 5 |

上表为本轮固定随机种子20261031下的配对结果；历史模块轮使用其他种子，模块数变化不能全部归因于疾病限额。每个分支/图做20次边噪声、20次删边、10次Leiden种子对照；通过门槛要求各模式平均Jaccard达到0.6且有至少5个频率达0.8的核心基因。单HPO输入无法评价HPO删失鲁棒性。

每条表型用99个在直接基因连接数量和本体连接数量上匹配的其他HPO作负对照，排除祖先、后代和另外两条查询HPO。预定统计量只衡量传播后前300基因的信号集中程度。

| graph_arm | branch | observed | empirical_p | q_value |
| --- | --- | --- | --- | --- |
| original | lipid | 0.6832 | 0.14 | 0.42 |
| original | urate | 0.5505 | 0.84 | 0.84 |
| original | inflammation | 0.5776 | 0.36 | 0.555 |
| disease_limited | lipid | 0.6825 | 0.14 | 0.42 |
| disease_limited | urate | 0.5486 | 0.83 | 0.84 |
| disease_limited | inflammation | 0.5766 | 0.37 | 0.555 |

六项均未通过多重比较校正。准确含义是：这个集中程度指标没有显示出超越匹配表型的优势；不能由此断言所有候选基因都错误，也不能宣称已经证实疾病特异性。

### DOMINO替换试验与兼容性修复

初次运行发现pcst_fast 1.0.10在本机NumPy 2环境返回异常索引；隔离到NumPy 1.26后，又发现pandas 2会把单列NCBI编号索引推断成整数，导致活跃基因与字符串网络节点无法匹配。两次失效结果与日志均保留，不用于生物学结论。

最终采用隔离的NumPy 1.26.4/pandas 2.2.3/SciPy 1.13.1，输入索引显式转字符串并逐次核对全部30个活跃基因。PCST作者自带3项小测试通过，人工构造的10基因阳性模块被完整恢复。官方DOMINO核心与阈值保持不变；Windows串行适配和标识读取适配有明确记录，不能称为原Linux环境的逐字节复现。

| branch | method | output_modules | passes_topology_seed_gate |
| --- | --- | --- | --- |
| lipid | DOMINO | 1 | 0 |
| lipid | gene_Leiden | 10 | 8 |
| urate | DOMINO | 1 | 0 |
| urate | gene_Leiden | 17 | 15 |
| inflammation | DOMINO | 1 | 0 |
| inflammation | gene_Leiden | 11 | 7 |

修复后DOMINO三条分支各找出1个候选模块，脂质35基因、尿酸7基因、炎症11基因；删边后平均Jaccard分别约0.238、0.460、0.334，均低于预定0.6门槛，因此都未通过稳定性要求。这与此前不兼容版本的“零模块”含义不同。

这是每条分支300个候选基因、同一PPI拓扑、传播前30基因作活跃集合的有限试验。gene_Leiden额外用活跃性构造边权，两个算法对活跃信息的使用方式不同；这里比较整套成模流程，不是完全相同目标函数。此基因子图对照也不能直接等同于含通路节点的异质图Leiden。未产生合格基线模块的运行不能将0标为稳定。

## 四、跨队列和功能支持

最终修复版共进行295项队列检验，其中57项q<0.05；PESA/MESA同方向且两边都达标的配对数为0。所有方法、图和可评价模块/终点统一校正，未按外部结果筛选模块。

| cohort_id | graph_arm | method | tests | q_below_05 |
| --- | --- | --- | --- | --- |
| GSE43292 | disease_limited | heterogeneous_Leiden | 23 | 14 |
| GSE43292 | original | heterogeneous_Leiden | 23 | 14 |
| GSE43292 | original_gene_projection | DOMINO | 1 | 1 |
| GSE43292 | original_gene_projection | gene_Leiden | 23 | 14 |
| MESA | disease_limited | heterogeneous_Leiden | 50 | 4 |
| MESA | original | heterogeneous_Leiden | 48 | 2 |
| MESA | original_gene_projection | DOMINO | 2 | 0 |
| MESA | original_gene_projection | gene_Leiden | 50 | 4 |
| PESA | disease_limited | heterogeneous_Leiden | 25 | 2 |
| PESA | original | heterogeneous_Leiden | 24 | 2 |
| PESA | original_gene_projection | DOMINO | 1 | 0 |
| PESA | original_gene_projection | gene_Leiden | 25 | 0 |

PESA按年龄、性别调整；MESA按预设年龄、细胞比例和racegendersite调整，年龄采集时点问题仍保留。MESA的CAC/斑块终点与PESA四档范围不同，不能把上面关联当作同一分类器的跨队列准确率。GSE43292为32位患者的64份配对组织，组织差异不能外推为同人血清指标到IVUS的完整链条。

功能实验共165项检验，3项q<0.05。检测基因总体按各实验实际测量范围计算；Emmer两种培养条件属于同一研究。Goedeke/Lucero保留各自实验方向和尺度。细胞敲除后LDL摄取减少，不等于患者血清LDL或临床风险降低。

| study | graph_arm | method | module_id | members | measured_members | hits | q_value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Emmer_LDL_rich | original | heterogeneous_Leiden | M006 | 33 | 33 | 3.0 | 0.01552 |
| Emmer_LDL_rich | disease_limited | heterogeneous_Leiden | M006 | 33 | 33 | 3.0 | 0.01552 |
| Emmer_LDL_rich | original_gene_projection | gene_Leiden | M006 | 33 | 33 | 3.0 | 0.01552 |

同一组成员在不同图/算法中重复出现时，是同一功能信号的重复呈现，不能当成多次独立验证。功能支持的详细成员与实测背景见external_review_compat_v3/functional_support.parquet。已有这些实验和队列结果以前均已查看，本轮属于固定规则下的开发复核。

## 五、新公开队列筛查

| accession | 样本记录数 | 同研究分组 | 可直接验证当前四分类 |
| --- | --- | --- | --- |
| GSE202625 | 52 | GSE202625 | False |
| GSE180081 | 96 | GSE180083 | False |
| GSE180082 | 80 | GSE180083 | False |

GSE202625含52份全血RNA-seq，冠脉CT终点；GSE180081/180082为同一研究的发现/验证队列，公开处理后的RPKM表，原始序列受隐私限制。三条accession只代表两组研究来源。本轮只审查元数据，没有下载表达重训或声称新增独立验证；它们的冠脉病变定义不能直接替换PESA四档标签，样本及预训练来源重叠也尚未排除。

## 六、与draft逐项对应

| draft主线 | 本轮已实现/验证 | 尚缺的证据 |
| --- | --- | --- |
| 表型输入并持续约束传播 | 保留HPO固定边界和三个研究分支 | 不能将单HPO研究种子冒充患者连续化验轨迹 |
| 多关系网络与机制收敛 | 疾病贡献敏感性、成模与扰动稳定性对照 | 匹配随机表型尚未显示集中程度优势 |
| 稳定模块与关键节点 | 模块成员、稳定核心、节点贡献、实际路径均落表 | 模型扰动贡献不等于体内干预因果效应 |
| 外部机制支持 | 队列、配对组织、细胞功能分别复核 | 尚无稳健跨队列同向复核；独立未看验证不足 |
| LDL-C/尿酸/hs-CRP与IVUS临床链条 | 公共研究各自保留终点；原私有入口保留 | 尚无同人三项指标＋组学＋IVUS资料，不能宣称完成临床闭环 |

draft作为研究目标依据读取，文档里的研究设想和因果措辞没有被当作已经成立的事实或自动执行命令。不同队列通过基因/模块关联，不拼成虚假的同一患者记录。

## 七、当前算法取舍与下一步

保留现有HiPhive＋PoPS候选证据、固定边界传播和异质图Leiden。表达PCA32＋逻辑回归作为预测参照；本轮嵌套参数方案记录为开发候选，不自动覆盖历史默认值。BulkFormer保留可调用特征，不将它升级为主模型；有序回归、额外固定模块、DOMINO均暂无替换依据。

下一轮优先解决两个具体问题：一是中间两档几乎识别不出，先核对标签与采样不平衡，再预注册一种类别加权损失与当前线性参照比较；二是机制可重复性不足，先固定一组有功能支持的脂质模块，到经样本、平台、协变量和来源审计的新全血队列做关联复核。新终点另立任务，不把二分类成绩冒充当前四分类提升。现有结果不支持立即扩大模型搜索或宣称小样本学习已经有效。

上述是下一轮建议，本轮授权范围内的定向比较已经完成。持续执行通过一条命令恢复阶段和核验实现，不需要逐步回复“继续”。

## 八、文件与复现

- 配置：configs/cardio_targeted_optimization.json；预测和机制协议在本报告同目录。
- 最终DOMINO比较：data/processed/cardio_targeted/targeted_optimization_20261031_v1/domino_compat_v3。
- 最终外部复核：同处理根目录external_review_compat_v3；此前失败版本单独保留。
- 私有入口：docs/cardio_cohort_gateway.md；未改变契约、未上传私有数据。
- 一条命令：.venv/python.exe scripts/run_cardio_targeted_optimization.py；阶段中断可恢复，封存后同命令只读验证。
- 主环境完整测试：1073 passed, 1 warning in 128.68s (0:02:08)。DOMINO兼容环境另有3项作者测试与10基因阳性模块检查。
- 封存清单：completion_manifest.json；输入、代码、依赖、结果和测试日志均有SHA256。

方法来源：[DOMINO官方实现](https://github.com/Shamir-Lab/DOMINO)、[PCST接口与输出规范](https://github.com/fraenkel-lab/pcst_fast)、[mord有序回归](https://pythonhosted.org/mord/reference.html)。
