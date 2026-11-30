# 当前数据链补充：实际执行结果

运行：`data_chain_20261114_v2`。

本轮补齐当前候选的跨来源证据连接并取得新的公开遗传数据。固定遗传支持扩图的脂质AP为0.00634951，原图为0.01338477，本轮没有提高功能排序，保留原默认。数据链覆盖与算法效果分别验收。

原默认、历史结果及原始文件保持不变；新版本的数据、图、全部候选和实验对照独立保存。

## 当前候选的证据覆盖

| 查询 | 模块基因 | 肝细胞直接RNA靶基因 | 匹配性状遗传支持 | HiPhive有分 |
| --- | ---: | ---: | ---: | ---: |
| inflammation | 275 | 6 | 23 | 265 |
| lipid | 296 | 8 | 26 | 285 |
| lipid_inflammation | 268 | 8 | 46 | 258 |
| urate | 277 | 5 | 20 | 270 |

新增QTL与程序—功能连接的实际覆盖：

| 查询 | 模块基因 | 肝脏QTL有测试 | 肝脏eGene q≤0.05 | 肝细胞主程序 | 匹配平行功能 |
| --- | ---: | ---: | ---: | ---: | ---: |
| inflammation | 275 | 228 | 20 | 1 | 1 |
| lipid | 296 | 255 | 25 | 4 | 4 |
| lipid_inflammation | 268 | 227 | 20 | 3 | 3 |
| urate | 277 | 224 | 37 | 0 | 0 |

覆盖分母来自当前C0模块。旧104基因卡只作历史参考；新增字段连接不等于新实验或新的生物学覆盖。

## 实际新增和接通

- 精确性状遗传事实共1740条，全部保留质量标记；固定规则新增脂质HPO—基因对63对，已有7对未重复增强。
- 肝细胞完整保留35个直接靶基因，其中22个有可评价主程序，22个有同研究、细胞、干预和条件标签匹配的平行功能连接。
- 平行表达与摄取实验并非同一样本，不证明分子程序中介了摄取；其他条件不匹配项、作者排除项、无主程序项均保留。
- 已接入四份同HPO human-only HiPhive冻结结果作为知识对照；不使用权重，不并入机制分数，不代表新盲测。

| 查询 | 内皮直接靶基因覆盖 | 内皮程序响应靶基因覆盖 |
| --- | ---: | ---: |
| inflammation | 34 | 34 |
| lipid | 38 | 39 |
| lipid_inflammation | 37 | 37 |
| urate | 33 | 34 |

内皮RNA程序响应用于血管支线，不冒充肝细胞LDL验证。尿酸、CRP仍需匹配的功能终点。

脂质的4个主程序及匹配平行功能靶基因为MYLIP、LDLR、ATP6V1G2、HNF1A。当前RNA靶基因总覆盖仍为8个；整理连接没有创造新的实验样本。所有当前候选及缺口见current_chain_cards.csv和current_chain_gaps.csv。

## 原数据与新数据：固定原算法的完整对照

脂质输入，LDL-rich，完整实测背景。AP是功能命中排序指标。

| 方法 | 实测基因 | 命中总数 | AP | Top10 | Top20 | Top100 | Top500 | Recall@500 | 首命中 | 有分基因 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0_genetic_extension | 19314 | 75 | 0.00634951 | 0 | 0 | 2 | 6 | 0.080000 | 64.0 | 19314 |
| C0_original_data | 19314 | 75 | 0.01338477 | 2 | 2 | 3 | 9 | 0.120000 | 6.0 | 19314 |
| HiPhive_frozen_human_only | 19314 | 75 | 0.00703573 | 1 | 1 | 2 | 3 | 0.040000 | 5.0 | 17846 |

HiPhive未评分项在全背景表中保留为0分并单列覆盖；另提供common_scored_measured的共同有分对照。完整13条件、双查询、三方向和两范围见functional_metrics.csv；连续终点单列，不制造二元hit。

| 查询 | 实验 | 新图减原图AP | 描述性95%区间 |
| --- | --- | ---: | --- |
| lipid | LDL_rich | -0.00703526 | [-0.03407482, +0.00046452] |
| lipid | LDL_depleted | -0.00256035 | [-0.02597228, +0.00106541] |
| lipid_inflammation | LDL_rich | -0.00394181 | [-0.02108971, +0.00032665] |
| lipid_inflammation | LDL_depleted | -0.00140512 | [-0.01662049, +0.00107185] |

区间来自500次成对基因bootstrap，未建模相关基因簇，不是独立患者置信区间。功能研究已在开发中暴露，不把本轮结果改称独立泛化。

## 新公开资源及剩余缺口

| 来源 | 获取状态 | 字节数 |
| --- | --- | ---: |
| glgc_index | acquired | 11053.0 |
| glgc_ancestry | acquired | 28830.0 |
| glgc_credible | unavailable | — |
| eqtl_access | acquired | 17802.0 |
| eqtl_metadata | unavailable | — |
| eqtl_sumstats | acquired | 9144.0 |
| eqtl_susie | acquired | 9138.0 |
| eqtl_columns | unavailable | — |
| eqtl_metadata_api | unavailable | — |
| glgc_ancestry_data_0 | acquired | 1056.0 |
| glgc_ancestry_data_1 | over_size_cap | 2288565715.0 |
| eqtl_metadata_mirror | acquired | 75969.0 |
| eqtl_GTEx_directory | acquired | 973.0 |
| glgc_credible_retry | acquired | 2261.0 |
| glgc_EUR_index | unavailable | — |
| LDLR_GRCh37 | acquired | 438.0 |
| LDLR_GRCh38 | acquired | 441.0 |
| glgc_LDL_credible_sets | acquired | 150489.0 |
| glgc_credible_readme | acquired | 1204.0 |
| eqtl_liver_nominal_directory | acquired | 1939.0 |
| eqtl_liver_susie_directory | acquired | 1280.0 |
| glgc_EUR_index_retry | acquired | 1955411.0 |
| liver_eQTL_permuted | acquired | 734049.0 |
| liver_eQTL_index | acquired | 2112225.0 |
| liver_eQTL_credible_sets | acquired | 1280028.0 |

获取回执保留URL、哈希、失败类型及大小限制。GTEx中位TPM、目录、可信集合或L2G均不等于完整共定位。是否具备区域GWAS/QTL及校准输入见colocalization_readiness.json。

本轮实际取得GLGC LDL的416个位点、5368条95%可信集合记录；GTEx肝脏208样本的20540条基因测试、67571条可信集合记录。基因测试中16411条可映射NCBI Gene ID；其余记录完整保留在identifier_audit。可信集合仅覆盖被作者筛选的集合，不当作全区域背景。

| 区域来源 | 状态 | 区域记录数 | 基因组版本 |
| --- | --- | ---: | --- |
| GLGC_LDL_EUR | complete_indexed_window | 10250.0 | GRCh37 |
| GTEx_liver | range_chunk_unavailable | nan | nan |
| GTEx_liver_LDLR_region_0 | complete_indexed_window_recovered | 121995 | GRCh38 |

区域下载使用TBI/BGZF索引及HTTP Range，保留完整窗口及窗口外/格式审计；恢复时使用校验过Content-Range的小分段，未下载2.29GB完整GWAS或2.7GB完整QTL文件。

坐标与等位基因处理状态：missing_chain_or_complete_regional_input。已对齐常见SNP数：0。本轮UCSC主站及两个镜像因超时或证书主机名不匹配未取得坐标链；原始区域表保留各自基因组版本，未合并跨版本变异，也未绕过证书验证。

本轮不计算PP4：GWAS为欧洲祖源荟萃，GTEx肝脏样本的相应祖源资格尚未核实，效应尺度及多信号模型仍待审核。肝脏eGene、位点重叠和同向效应均不能替代共定位，更不能证明基因干预因果。最新状态以colocalization_final_readiness.json为准，先前失败回执不覆盖。

新增公开队列字段筛查：

| 队列 | 已检查样本元数据 | 实际可见字段 | 完整三化验/RNA/IVUS链 |
| --- | ---: | --- | --- |
| GSE20680 | 195 | disease state | 否 |
| GSE12288 | 222 | age, cadi, cohort, ethnicity, patient group, sex, tissue | 否 |

这是两个候选的实际公开样本字段检查，另保存GEO检索回执；不是穷尽检索。GSE12288的CADI按原有冠脉病变指标登记，不能改称IVUS。

PESA有RNA和病变范围分级，甲基化矩阵仍未取得；MESA时间仍需核实；NHANES有三指标但无配对RNA/IVUS。已有各队列的人员键仅在本队列连接，本轮没有新增同人三指标＋RNA＋IVUS队列。

## 模型和机制结论

原C0四情景分数精确复现。新图复用原算法，边证据类型仍标为遗传关联优先级；原有模块显著性和稳定性不能继承给新图。本轮不自动升级默认，不声明新因果机制或临床验证。

运行：`python scripts/run_cardio_data_chain.py`。完成后同命令只读核验；`--stage verify`单独核验。路径相对仓库，CPU/Python3.11，不增加模型依赖。
新增表位于data/processed/cardio_data_chain/，新图在data/graphs/cardio_data_chain/；资源、表结构、转换计数、来源角色及缺口均随版本保存。
