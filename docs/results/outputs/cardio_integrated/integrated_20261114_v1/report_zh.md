# 心血管整合版实际结果

旧C0核心＋新版输入、解释与验收。反馈单列实验组件，原TV版保留。

四情景分数、轨迹和模块逐项精确复现：4/4；完整背景功能指标精确复现：8/8。
主检验20项统一校正，q≤0.05为0项。新增独立验证0，临床验证0。

## 模块与反馈

| 方法 | 候选记录 | 结构稳定 | 表型通过 | 双门槛且外层固定 |
|---|---:|---:|---:|---:|
| C0_clamped_Leiden | 52 | 17 | 0 | 0 |
| I1_module_feedback | 53 | 18 | 0 | 0 |

| 输入 | 方法 | 反馈更新数 | 外层状态 | 数值残差 |
|---|---|---:|---|---:|
| lipid | C0_clamped_Leiden | 0 | feedback_disabled | 5.49e-11 |
| lipid | I1_module_feedback | 3 | update_limit | 5.46e-11 |
| urate | C0_clamped_Leiden | 0 | feedback_disabled | 6.69e-11 |
| urate | I1_module_feedback | 2 | partition_fixed_point | 6.67e-11 |
| inflammation | C0_clamped_Leiden | 0 | feedback_disabled | 6.31e-11 |
| inflammation | I1_module_feedback | 3 | update_limit | 6.28e-11 |
| lipid_inflammation | C0_clamped_Leiden | 0 | feedback_disabled | 6.22e-11 |
| lipid_inflammation | I1_module_feedback | 2 | partition_fixed_point | 6.2e-11 |

## 完整实测背景的绝对结果

AP不是患者准确率；功能未命中不等于疾病真阴性。

| 输入 | 实验 | 方法 | 实测 | 命中 | AP | Top10 | Top20 | Top100 | Top500 | Recall500 | 首命中排名 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lipid | LDL_rich | C0_clamped_Leiden | 19314 | 75 | 0.01338477 | 2 | 2 | 3 | 9 | 0.120000 | 6 |
| lipid | LDL_rich | I1_module_feedback | 19314 | 75 | 0.01351477 | 2 | 2 | 3 | 9 | 0.120000 | 6 |
| lipid_inflammation | LDL_rich | C0_clamped_Leiden | 19314 | 75 | 0.00987199 | 1 | 2 | 2 | 8 | 0.106667 | 10 |
| lipid_inflammation | LDL_rich | I1_module_feedback | 19314 | 75 | 0.00988707 | 1 | 2 | 2 | 8 | 0.106667 | 10 |
| lipid | LDL_depleted | C0_clamped_Leiden | 19314 | 46 | 0.00640369 | 1 | 1 | 1 | 3 | 0.065217 | 7 |
| lipid | LDL_depleted | I1_module_feedback | 19314 | 46 | 0.00644518 | 1 | 1 | 1 | 3 | 0.065217 | 7 |
| lipid_inflammation | LDL_depleted | C0_clamped_Leiden | 19314 | 46 | 0.00504496 | 0 | 1 | 1 | 2 | 0.043478 | 11 |
| lipid_inflammation | LDL_depleted | I1_module_feedback | 19314 | 46 | 0.00504100 | 0 | 1 | 1 | 2 | 0.043478 | 11 |
| lipid | neutral_lipid_basal | C0_clamped_Leiden | 18578 | 21 | 0.00309869 | 0 | 0 | 0 | 2 | 0.095238 | 337 |
| lipid | neutral_lipid_basal | I1_module_feedback | 18578 | 21 | 0.00308983 | 0 | 0 | 0 | 2 | 0.095238 | 336 |
| lipid_inflammation | neutral_lipid_basal | C0_clamped_Leiden | 18578 | 21 | 0.00185345 | 0 | 0 | 0 | 0 | 0.000000 | 802 |
| lipid_inflammation | neutral_lipid_basal | I1_module_feedback | 18578 | 21 | 0.00183727 | 0 | 0 | 0 | 0 | 0.000000 | 827 |
| lipid | endothelial_transcriptome_response | C0_clamped_Leiden | 2156 | 300 | 0.12850575 | 2 | 2 | 14 | 59 | 0.196667 | 2 |
| lipid | endothelial_transcriptome_response | I1_module_feedback | 2156 | 300 | 0.12865156 | 2 | 2 | 12 | 59 | 0.196667 | 2 |
| lipid_inflammation | endothelial_transcriptome_response | C0_clamped_Leiden | 2156 | 300 | 0.12625988 | 2 | 3 | 10 | 53 | 0.176667 | 3 |
| lipid_inflammation | endothelial_transcriptome_response | I1_module_feedback | 2156 | 300 | 0.12605689 | 2 | 4 | 10 | 52 | 0.173333 | 3 |

## 表型检验及来源

| 输入 | 方法 | p | 全家族q |
|---|---|---:|---:|
| lipid | J1_joint_sparse | 1.0000 | 1.0000 |
| lipid | J2_no_pathway | 1.0000 | 1.0000 |
| urate | J1_joint_sparse | 1.0000 | 1.0000 |
| urate | J2_no_pathway | 1.0000 | 1.0000 |
| inflammation | J1_joint_sparse | 1.0000 | 1.0000 |
| inflammation | J2_no_pathway | 1.0000 | 1.0000 |
| lipid_inflammation | J1_joint_sparse | 1.0000 | 1.0000 |
| lipid_inflammation | J2_no_pathway | 1.0000 | 1.0000 |
| lipid | J3_joint_fused | 0.8450 | 1.0000 |
| urate | J3_joint_fused | 0.5900 | 1.0000 |
| inflammation | J3_joint_fused | 0.6000 | 1.0000 |
| lipid_inflammation | J3_joint_fused | 0.6050 | 1.0000 |
| lipid | C0_clamped_Leiden | 0.4300 | 1.0000 |
| lipid | I1_module_feedback | 0.4200 | 1.0000 |
| urate | C0_clamped_Leiden | 0.9000 | 1.0000 |
| urate | I1_module_feedback | 0.8300 | 1.0000 |
| inflammation | C0_clamped_Leiden | 0.3350 | 1.0000 |
| inflammation | I1_module_feedback | 0.3250 | 1.0000 |
| lipid_inflammation | C0_clamped_Leiden | 0.4650 | 1.0000 |
| lipid_inflammation | I1_module_feedback | 0.4800 | 1.0000 |

## 科研与工程边界

固定成员队列/组织比较269项；完整效应、样本数及缺失见cohort_associations.parquet。
PESA仅开发折拟合缩放，MESA时序未核实，组织为斑块与邻近早期病变；全部属于已暴露开发复核。
模块反馈来自原始边的有限重加权，内层数值收敛不保证外层模块固定。未固定状态完整保留。
HiPhive保留旧系统知识辅助入口，本轮未重算四情景官方结果；未使用旧查询缓存冒充当前结果。
新模块检验与旧16项共同组成20项家族，原封存结果不改写；不把同名C0重复计数。
单HPO删除不可评价；联合输入删除是问题变化诊断。路径是实际图支持，删点不是敲除，数值轨迹不是生物时间。
本轮整合收益是功能完整、输入可审计和结果可追溯；算法是否改善以绝对结果与配对差异表判断，默认C0保持。

## 使用

运行python scripts/run_cardio_integrated.py；封存后同命令只读核验。
新查询：python scripts/query_cardio_integrated.py --input examples/cardio_integrated_query.json --output outputs/cardio_integrated_query/example。
方案：docs/cardio_integrated_plan_20261114.md；使用及迁移：CARDIO_INTEGRATED_GUIDE.md。
