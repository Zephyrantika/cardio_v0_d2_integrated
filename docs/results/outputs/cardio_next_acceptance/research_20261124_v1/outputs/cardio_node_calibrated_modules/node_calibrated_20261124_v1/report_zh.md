# 逐节点背景抑制：真实实验结果

运行：node_calibrated_20261124_v1。原C0默认保持；本试验无功能标签拟合。

128组匹配HPO校准、逐节点95%稳态分位数×0.1，每轮x=max(0.7Kx−tau,0)，每轮重新固定输入HPO边界；K为原C0核。N1模块从正状态分量直接读出，不做Top-k截断或后验切块。

## 资格与限制

按Phenotypic abnormality直接子类划分完整语义族；多重族、未解析族及整个实际代谢族逐条排除并审计。校准、诊断开发、最终null的术语与粗语义族互不交叉。因为角色来自不同语义域，即使度、深度、支持量、IC匹配通过，也只能作探索性检验，不能视为完美可交换或独立生物确认。匹配不合格时不得升级模块。

development的16组画像只作数值诊断，没有据此选择参数；每画像999正式null都重新传播和成模，以最大模块统计校正选择，再跨8项画像×方法BH；全部候选模块另行BH。

| 画像 | 方法 | 活跃基因 | 模块 | 残差 |
| --- | --- | ---: | ---: | ---: |
| lipid | C0 | 16564 | 10 | 5.49e-11 |
| lipid | N1_node_calibrated | 6102 | 1 | 5.46e-11 |
| urate | C0 | 16564 | 17 | 6.69e-11 |
| urate | N1_node_calibrated | 5971 | 1 | 6.63e-11 |
| inflammation | C0 | 16564 | 11 | 6.31e-11 |
| inflammation | N1_node_calibrated | 6448 | 0 | 5.82e-11 |
| lipid_inflammation | C0 | 16564 | 12 | 6.22e-11 |
| lipid_inflammation | N1_node_calibrated | 7641 | 0 | 6.17e-11 |

## 完整实测总体主终点

| 终点 | 方法 | 基因 | 阳性 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LDL_rich/any | C0 | 19353 | 75 | 0.01337812 | 2 | 2 | 3 | 9 | 0.120000 |
| LDL_rich/any | N1_node_calibrated | 19353 | 75 | 0.01263869 | 2 | 2 | 3 | 9 | 0.120000 |
| goedeke2021/decrease | C0 | 19322 | 314 | 0.01928292 | 1 | 1 | 2 | 13 | 0.041401 |
| goedeke2021/decrease | N1_node_calibrated | 19322 | 314 | 0.01846547 | 1 | 1 | 2 | 13 | 0.041401 |

完整两输入/13条件/方向及去除跨研究已知命中敏感性见functional_metrics.csv，连续终点见continuous_metrics.csv；AP与区间是已暴露研究中的描述结果，不是新的独立泛化验证。

## 模块验收

| 画像 | 方法 | 候选 | 结构稳定 | 双门槛 | q |
| --- | --- | ---: | ---: | ---: | ---: |
| lipid | C0 | 10 | 2 | 0 | 0.784000 |
| lipid | N1_node_calibrated | 1 | 0 | 0 | 0.216000 |
| urate | C0 | 17 | 4 | 0 | 1.000000 |
| urate | N1_node_calibrated | 1 | 0 | 0 | 0.216000 |
| inflammation | C0 | 11 | 4 | 0 | 0.784000 |
| inflammation | N1_node_calibrated | 0 | 0 | 0 | 1.000000 |
| lipid_inflammation | C0 | 12 | 4 | 0 | 0.784000 |
| lipid_inflammation | N1_node_calibrated | 0 | 0 | 0 | 1.000000 |

边权噪声和15%删边各20轮，完整重建算子、传播、成模；逐节点阈值不重拟合。平均Jaccard≥0.6、两模式核心保留频率≥0.8、核心至少5基因，并且模块/画像q≤0.05及匹配合格才计双门槛。单HPO删减无剩余输入记不可评价；联合删减是输入依赖检查。

无双门槛模块则按预定条件停止，不扫描阈值。真实边路径、有限数值轨迹和不重分配质量的删点只说明模型支持，不是因果生物机制。未新增患者、IVUS或未暴露研究；本试验不能宣称完成draft。

## 复现

python scripts/run_cardio_node_calibrated_modules.py --stage verify；Python3.11/CPU，复制相对路径清单并重建环境。已封存目录只读；新试验必须使用新run_id。
