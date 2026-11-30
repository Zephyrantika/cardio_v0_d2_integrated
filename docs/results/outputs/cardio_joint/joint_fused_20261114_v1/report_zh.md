# 表型约束与模块共同求解版本实际结果

本轮完成独立算法实现与固定公开数据比较。是否提升以以下实际结果判断，未自动替换旧默认算法。

## 核心科研结果

主检验16项，q≤0.05为0项；结构稳定模块17条；同时通过表型与结构门槛0条。
新增独立验证0，临床验证0。既有功能及队列材料均为已暴露开发复核。

| 查询 | 方法 | 活跃基因 | 候选模块 | 最大固定点残差 |
|---|---|---:|---:|---:|
| lipid | C0_clamped_Leiden | 16564 | 11 | 5.49e-11 |
| lipid | J1_joint_sparse | 4343 | 0 | 5.46e-11 |
| lipid | J0_no_sparse | 16564 | 0 | 5.49e-11 |
| lipid | J2_no_pathway | 4048 | 0 | 5.45e-11 |
| lipid | N0_neutral | 4980 | 0 | 1.33e-12 |
| urate | C0_clamped_Leiden | 16564 | 17 | 6.69e-11 |
| urate | J1_joint_sparse | 5393 | 0 | 6.63e-11 |
| urate | J0_no_sparse | 16564 | 0 | 6.69e-11 |
| urate | J2_no_pathway | 5104 | 0 | 6.58e-11 |
| urate | N0_neutral | 5217 | 0 | 3.2e-12 |
| inflammation | C0_clamped_Leiden | 16564 | 12 | 6.31e-11 |
| inflammation | J1_joint_sparse | 4663 | 0 | 5.78e-11 |
| inflammation | J0_no_sparse | 16564 | 0 | 6.31e-11 |
| inflammation | J2_no_pathway | 4459 | 0 | 6.06e-11 |
| inflammation | N0_neutral | 3903 | 0 | 7.7e-14 |
| lipid_inflammation | C0_clamped_Leiden | 16564 | 12 | 6.22e-11 |
| lipid_inflammation | J1_joint_sparse | 4880 | 0 | 6.17e-11 |
| lipid_inflammation | J0_no_sparse | 16564 | 0 | 6.22e-11 |
| lipid_inflammation | J2_no_pathway | 4729 | 0 | 6.15e-11 |
| lipid_inflammation | N0_neutral | 4088 | 0 | 1.86e-13 |
| lipid | J3_joint_fused | 3880 | 26 | 8.73e-09 |
| urate | J3_joint_fused | 5653 | 39 | 7.3e-09 |
| inflammation | J3_joint_fused | 4496 | 32 | 1e-08 |
| lipid_inflammation | J3_joint_fused | 4922 | 42 | 9.87e-09 |

## 表型针对性完整结果

| 查询 | 方法 | 模块数 | p | q |
|---|---|---:|---:|---:|
| lipid | C0_clamped_Leiden | 11 | 0.4300 | 1.0000 |
| lipid | J1_joint_sparse | 0 | 1.0000 | 1.0000 |
| lipid | J2_no_pathway | 0 | 1.0000 | 1.0000 |
| urate | C0_clamped_Leiden | 17 | 0.9000 | 1.0000 |
| urate | J1_joint_sparse | 0 | 1.0000 | 1.0000 |
| urate | J2_no_pathway | 0 | 1.0000 | 1.0000 |
| inflammation | C0_clamped_Leiden | 12 | 0.3350 | 1.0000 |
| inflammation | J1_joint_sparse | 0 | 1.0000 | 1.0000 |
| inflammation | J2_no_pathway | 0 | 1.0000 | 1.0000 |
| lipid_inflammation | C0_clamped_Leiden | 12 | 0.4650 | 1.0000 |
| lipid_inflammation | J1_joint_sparse | 0 | 1.0000 | 1.0000 |
| lipid_inflammation | J2_no_pathway | 0 | 1.0000 | 1.0000 |
| lipid | J3_joint_fused | 26 | 0.8450 | 1.0000 |
| urate | J3_joint_fused | 39 | 0.5900 | 1.0000 |
| inflammation | J3_joint_fused | 32 | 0.6000 | 1.0000 |
| lipid_inflammation | J3_joint_fused | 42 | 0.6050 | 1.0000 |

## 全实测背景功能排序

AP为平均精确率，不是患者准确率；未命中不代表疾病真阴性。Top-k以NCBI编号确定并列次序。

| 输入 | 实验 | 方法 | 实测数 | 命中数 | AP | Top10 | Top20 | Top100 | Top500 | 首命中排名 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lipid | LDL_rich | C0_clamped_Leiden | 19314 | 75 | 0.01338477 | 2 | 2 | 3 | 9 | 6 |
| lipid | LDL_rich | J1_joint_sparse | 19314 | 75 | 0.01307810 | 2 | 2 | 3 | 9 | 6 |
| lipid | LDL_rich | J0_no_sparse | 19314 | 75 | 0.01338477 | 2 | 2 | 3 | 9 | 6 |
| lipid | LDL_rich | J2_no_pathway | 19314 | 75 | 0.01344185 | 2 | 2 | 3 | 9 | 5 |
| lipid | LDL_rich | N0_neutral | 19314 | 75 | 0.00579193 | 0 | 1 | 2 | 4 | 16 |
| lipid | LDL_rich | J3_joint_fused | 19314 | 75 | 0.01307151 | 2 | 2 | 3 | 9 | 6 |
| lipid_inflammation | LDL_rich | C0_clamped_Leiden | 19314 | 75 | 0.00987199 | 1 | 2 | 2 | 8 | 10 |
| lipid_inflammation | LDL_rich | J1_joint_sparse | 19314 | 75 | 0.00939267 | 1 | 2 | 2 | 8 | 10 |
| lipid_inflammation | LDL_rich | J0_no_sparse | 19314 | 75 | 0.00987199 | 1 | 2 | 2 | 8 | 10 |
| lipid_inflammation | LDL_rich | J2_no_pathway | 19314 | 75 | 0.00945785 | 1 | 2 | 2 | 8 | 8 |
| lipid_inflammation | LDL_rich | N0_neutral | 19314 | 75 | 0.00575011 | 0 | 1 | 2 | 4 | 16 |
| lipid_inflammation | LDL_rich | J3_joint_fused | 19314 | 75 | 0.00932100 | 1 | 2 | 2 | 8 | 10 |
| lipid | LDL_depleted | C0_clamped_Leiden | 19314 | 46 | 0.00640369 | 1 | 1 | 1 | 3 | 7 |
| lipid | LDL_depleted | J1_joint_sparse | 19314 | 46 | 0.00609808 | 1 | 1 | 1 | 3 | 7 |
| lipid | LDL_depleted | J0_no_sparse | 19314 | 46 | 0.00640369 | 1 | 1 | 1 | 3 | 7 |
| lipid | LDL_depleted | J2_no_pathway | 19314 | 46 | 0.00737012 | 1 | 1 | 1 | 3 | 5 |
| lipid | LDL_depleted | N0_neutral | 19314 | 46 | 0.00240150 | 0 | 0 | 0 | 0 | 1503 |
| lipid | LDL_depleted | J3_joint_fused | 19314 | 46 | 0.00611074 | 1 | 1 | 1 | 3 | 7 |
| lipid_inflammation | LDL_depleted | C0_clamped_Leiden | 19314 | 46 | 0.00504496 | 0 | 1 | 1 | 2 | 11 |
| lipid_inflammation | LDL_depleted | J1_joint_sparse | 19314 | 46 | 0.00472835 | 0 | 1 | 1 | 2 | 11 |
| lipid_inflammation | LDL_depleted | J0_no_sparse | 19314 | 46 | 0.00504496 | 0 | 1 | 1 | 2 | 11 |
| lipid_inflammation | LDL_depleted | J2_no_pathway | 19314 | 46 | 0.00547489 | 1 | 1 | 1 | 2 | 8 |
| lipid_inflammation | LDL_depleted | N0_neutral | 19314 | 46 | 0.00233092 | 0 | 0 | 0 | 0 | 1557 |
| lipid_inflammation | LDL_depleted | J3_joint_fused | 19314 | 46 | 0.00470806 | 0 | 1 | 1 | 2 | 11 |
| lipid | neutral_lipid_basal | C0_clamped_Leiden | 18578 | 21 | 0.00309869 | 0 | 0 | 0 | 2 | 337 |
| lipid | neutral_lipid_basal | J1_joint_sparse | 18578 | 21 | 0.00285727 | 0 | 0 | 0 | 2 | 338 |
| lipid | neutral_lipid_basal | J0_no_sparse | 18578 | 21 | 0.00309869 | 0 | 0 | 0 | 2 | 337 |
| lipid | neutral_lipid_basal | J2_no_pathway | 18578 | 21 | 0.00280706 | 0 | 0 | 0 | 2 | 320 |
| lipid | neutral_lipid_basal | N0_neutral | 18578 | 21 | 0.00166360 | 0 | 0 | 0 | 1 | 300 |
| lipid | neutral_lipid_basal | J3_joint_fused | 18578 | 21 | 0.00290174 | 0 | 0 | 0 | 2 | 347 |
| lipid_inflammation | neutral_lipid_basal | C0_clamped_Leiden | 18578 | 21 | 0.00185345 | 0 | 0 | 0 | 0 | 802 |
| lipid_inflammation | neutral_lipid_basal | J1_joint_sparse | 18578 | 21 | 0.00162455 | 0 | 0 | 0 | 0 | 805 |
| lipid_inflammation | neutral_lipid_basal | J0_no_sparse | 18578 | 21 | 0.00185345 | 0 | 0 | 0 | 0 | 802 |
| lipid_inflammation | neutral_lipid_basal | J2_no_pathway | 18578 | 21 | 0.00172160 | 0 | 0 | 0 | 0 | 739 |
| lipid_inflammation | neutral_lipid_basal | N0_neutral | 18578 | 21 | 0.00154567 | 0 | 0 | 0 | 1 | 289 |
| lipid_inflammation | neutral_lipid_basal | J3_joint_fused | 18578 | 21 | 0.00152924 | 0 | 0 | 0 | 0 | 857 |
| lipid | endothelial_transcriptome_response | C0_clamped_Leiden | 2156 | 300 | 0.12850575 | 2 | 2 | 14 | 59 | 2 |
| lipid | endothelial_transcriptome_response | J1_joint_sparse | 2156 | 300 | 0.13575666 | 2 | 2 | 13 | 59 | 2 |
| lipid | endothelial_transcriptome_response | J0_no_sparse | 2156 | 300 | 0.12850575 | 2 | 2 | 14 | 59 | 2 |
| lipid | endothelial_transcriptome_response | J2_no_pathway | 2156 | 300 | 0.13738787 | 2 | 2 | 14 | 63 | 2 |
| lipid | endothelial_transcriptome_response | N0_neutral | 2156 | 300 | 0.14146545 | 3 | 3 | 13 | 72 | 1 |
| lipid | endothelial_transcriptome_response | J3_joint_fused | 2156 | 300 | 0.13614216 | 2 | 2 | 13 | 54 | 2 |
| lipid_inflammation | endothelial_transcriptome_response | C0_clamped_Leiden | 2156 | 300 | 0.12625988 | 2 | 3 | 10 | 53 | 3 |
| lipid_inflammation | endothelial_transcriptome_response | J1_joint_sparse | 2156 | 300 | 0.13392870 | 2 | 3 | 10 | 55 | 3 |
| lipid_inflammation | endothelial_transcriptome_response | J0_no_sparse | 2156 | 300 | 0.12625988 | 2 | 3 | 10 | 53 | 3 |
| lipid_inflammation | endothelial_transcriptome_response | J2_no_pathway | 2156 | 300 | 0.13482193 | 2 | 4 | 11 | 55 | 3 |
| lipid_inflammation | endothelial_transcriptome_response | N0_neutral | 2156 | 300 | 0.14148503 | 3 | 3 | 13 | 72 | 1 |
| lipid_inflammation | endothelial_transcriptome_response | J3_joint_fused | 2156 | 300 | 0.13375797 | 2 | 3 | 9 | 56 | 3 |

## 队列、贡献和解释

固定模块队列/组织关联共726项；数值、样本数、缺失及调整见cohort_associations.parquet。
PESA按原开发折拟合缩放；MESA时序未核实；GSE43292为斑块与邻近早期病变配对，不冒充健康冠脉。
节点贡献使用固定20次数值迭代及删点后其余模块成员变化；路径均核验真实图边，不能当作生物调控方向或因果证明。

## draft对应与仍需的证据

已实现结构化表型审计、每轮持续约束、稀疏活跃区域共同求解、连通模块读出、匹配表型检验、扰动稳定性、贡献和路径及外部复核。
蛋白仍以基因代理；没有同人化验/组学/IVUS数据，未完成临床校准。未通过门槛的模块完整保留。
后续以本轮门槛和独立证据决定方法是否升级；不围绕暴露结果反复挑阈值。

## 运行与迁移

Python3.11，复用现有NumPy/SciPy/Pandas等CPU依赖。运行python scripts/run_cardio_joint_cycle.py；完成后同命令只读核验。
配置与清单使用仓库相对路径，支持--root迁移。完整方案见docs/cardio_joint_mechanism_plan_20261114.md。

## 图总变差共同求解补充

J3产生139个候选模块；结构稳定0个；同时通过结构和表型门槛0个。

原稀疏支持形成大连通块，故在读取本轮功能结果前另立TV模型协议。16项主检验合并BH，未单独挑选新增方法的有利结果。
TV平台来自共同优化的原始/对偶变量；并非生物学调控单元的自动证明。阈值敏感性、全部小/大平台和双KKT残差完整保存。

完整方案：docs/cardio_joint_mechanism_plan_20261114.md；补充：docs/cardio_joint_fused_extension_20261114.md。
最终入口：python scripts/run_cardio_joint_fused_cycle.py；首次会接续必要的原稀疏对照周期，完成后同命令只读核验。
