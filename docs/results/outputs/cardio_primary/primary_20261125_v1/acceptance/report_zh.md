# HiPhive主排序实际验收结果



四个当前画像均独立调用官方完整模式；未复用human-only或其他HPO缓存。

C0各65,692基因连续分数及候选模块精确保持。功能标签在四查询冻结后才读取，未拟合或选择参数。



## 当前脂质画像功能评价



study_id,method,measured_genes,assay_hits,AP,top10_hits,top20_hits,top100_hits,top500_hits,recall_at_500
Emmer2021,HiPhive_all_primary,19353,75,0.009810899131370017,1,1,2,5,0.06666666666666667
Emmer2021,C0_mechanism_reference,19353,75,0.013378122958662968,2,2,3,9,0.12
Goedeke2021,HiPhive_all_primary,19322,314,0.01729393246824849,1,1,2,8,0.025477707006369428
Goedeke2021,C0_mechanism_reference,19322,314,0.01928291915216536,1,1,2,13,0.041401273885350316


## 451疾病历史独立重放



method,queries,candidates,positive_pairs,MRR,Hit10,Hit20,Recall500,median_first,protocol
rwr,451,16992,567,0.05542004104887523,0.09312638580931264,0.15077605321507762,0.5200125078173858,339.0,historical_knowledge_recovery_replayed_not_new_live_451
hiphive_source_all,451,16992,567,0.756742427922175,0.8425720620842572,0.8691796008869179,0.9364261754505657,1.0,historical_knowledge_recovery_replayed_not_new_live_451


451为已有知识恢复口径的缓存独立复核，本轮没有重新调用451次官方服务，没有新增盲测。

官方库与参考疾病知识重叠未排除，不能把高疾病MRR解释为严格未知基因预测。



## 结果范围



主排序已切到HiPhive，C0仍负责独立机制研究。功能筛选、机制显著性和人体效果不由疾病恢复成绩代替。

AP按原分数合并同分组；TopK遵循发布排名的已映射优先和数值ID同分规则，另保留共同已映射范围。

完整13条件、两画像、三方向、两范围的二元结果及连续终点单列保存；不挑选最好的研究作为总成绩。
