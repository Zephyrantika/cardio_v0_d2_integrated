# 模块图与传播边权一致性：结果

运行：affinity_modules_20261124_v1。默认C0保持。

两臂使用同一C0全节点分数和20轮轨迹；唯一改变是Leiden的基础边权：原始分子A，或C0实际对称亲和W。Top300基因/Top80通路、节点信号项、seed、resolution和5–150基因范围均相同。W不是非对称Q。

每画像复用冻结的999个正式null与角色资格，但重新传播及两臂完整成模，以最大模块统计校正选择，再跨8项画像×方法及全部候选模块分别BH。匹配失败保留，跨语义族随机池只能探索性解释。

| 画像 | 方法 | 候选 | 稳定 | 双门槛 | p | 画像q | 匹配合格 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| lipid | C0_raw_A | 10 | 2 | 0 | 0.490000 | 0.932571 | False |
| lipid | A1_C0_affinity | 14 | 2 | 0 | 0.531000 | 0.932571 | False |
| urate | C0_raw_A | 17 | 4 | 0 | 0.816000 | 0.932571 | True |
| urate | A1_C0_affinity | 18 | 5 | 0 | 0.975000 | 0.975000 | True |
| inflammation | C0_raw_A | 11 | 4 | 0 | 0.441000 | 0.932571 | False |
| inflammation | A1_C0_affinity | 16 | 6 | 0 | 0.592000 | 0.932571 | False |
| lipid_inflammation | C0_raw_A | 12 | 4 | 0 | 0.467000 | 0.932571 | False |
| lipid_inflammation | A1_C0_affinity | 15 | 6 | 0 | 0.781000 | 0.932571 | False |

边噪声与15%删边各20轮完整重建C0算子、W、传播和两臂模块。稳定门槛为各模式平均Jaccard≥0.6、核心频率≥0.8、核心≥5基因；另须画像/模块q≤0.05和全部角色匹配合格。尺寸排除见module_size_audit；逐模块q、大小与核心见module_registry。

全节点分数与轨迹精确复现旧C0，故基因排序和功能指标不变，不把模块差异称作AP提升。固定C0：Emmer 19,353基因/75阳性，AP=0.013378122958662968，Top500=9/75；Goedeke降低摄取19,322基因/314阳性，AP=0.01928291915216536，Top500=13/314。完整5研究13条件的C0行及哈希见unchanged_functional_result_references.json。

真实边路径、轨迹与不重分配质量的删点仅解释模型支持；本试验仍为传播后模块读出，不是传播内机制学习，不新增独立功能、临床或因果验证。无双门槛模块则停止本支线，不扫描参数。

复现：python scripts/run_cardio_affinity_modules.py --stage verify。Python3.11/CPU，路径清单相对仓库根；已封存目录只读。
