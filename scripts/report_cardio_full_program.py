"""Deliver complete and plain-language decisions for the full-program cycle."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import pandas as pd
from cardio_mechanism_system.modular_pilot import save_json,digest_file
from report_cardio_repair_programs import md


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_full_program.json').read_text(encoding='utf8'))
    p,o=ROOT/c['processed'],ROOT/c['output'];read=lambda n:pd.read_parquet(p/(n+'.parquet'))
    modules=read('all_modules');coverage=read('representation_coverage');metrics=read('functional_metrics')
    delta=read('functional_paired_differences');hpo=read('HPO_tests');cohort=read('cohort_associations')
    learn=json.loads((o/'aggregate_learning_results.json').read_text(encoding='utf8'))
    task=json.loads((o/'aggregate_task_pre_fit.json').read_text(encoding='utf8'))
    source=json.loads((o/'perturbation_source_audit.json').read_text(encoding='utf8'))
    old=pd.read_parquet(ROOT/c['parent_processed']/'functional_metrics.parquet')
    full=metrics.loc[metrics.domain.eq('all_common_measured')]
    perf=full.pivot(index=['query','assay'],columns='method',values='AP').reset_index()
    historical=old.loc[old.domain.eq('all_common_measured_genes')&old.method.eq('M1_program_connected'),['query','assay','AP']].rename(columns={'AP':'previous_top100_program_AP'})
    perf=perf.merge(historical,on=['query','assay'],how='left',validate='one_to_one')
    comparison=delta.loc[delta.domain.eq('all_common_measured'),['query','assay','AP_difference','difference_ci_low','difference_ci_high']]
    perf=perf.merge(comparison,on=['query','assay'],validate='one_to_one')
    perf.to_csv(o/'algorithm_comparison.csv',index=False,encoding='utf-8-sig');perf.to_parquet(p/'algorithm_comparison.parquet',index=False)
    lipid=perf.loc[~perf.assay.eq('endothelial_transcriptome_response')]
    top=full.pivot(index=['query','assay'],columns='method',values='top100_assay_hits')
    structural=modules.groupby(['query','method']).agg(candidate_modules=('module_id','size'),structurally_stable=('passes_graph_and_seed_gate','sum'),
        phenotype_pass=('passes_phenotype_gate','sum'),both_pass=('passes_computational_gates','sum')).reset_index()
    csum=cohort.groupby(['cohort_id','endpoint_id','analysis_role'],dropna=False).agg(tests=('q_value','size'),q_below_005=('q_value',lambda s:int(s.le(.05).sum()))).reset_index()
    audit={'release_id':c['release_id'],'full_supported_genes':14247,'original_top100_supported_genes':1547,'total_graph_genes':65692,
        'lipid_AP_increases':int(lipid.AP_difference.gt(0).sum()),'lipid_comparisons':len(lipid),
        'lipid_positive_descriptive_CI':int(lipid.difference_ci_low.gt(0).sum()),
        'all_top100_comparisons_increases':int(top.N1_full_program_addition.gt(top.N0_original).sum()),
        'HPO_tests':len(hpo),'HPO_q_pass':int(hpo.q_value.le(.05).sum()),'validated_mechanisms':0,
        'N0_stable_entries':int((modules.method.eq('N0_original')&modules.passes_graph_and_seed_gate).sum()),
        'N1_stable_entries':int((modules.method.eq('N1_full_program_addition')&modules.passes_graph_and_seed_gate).sum()),
        'cohort_associations_tested':len(cohort),'cohort_q_pass':int(cohort.q_value.le(.05).sum()),
        'aggregate_learning_targets':task['included_targets'],'ridge_relative_MSE_reduction':learn['relative_MSE_reduction'],
        'ridge_beats_mean_CI':learn['beats_mean_with_negative_difference_interval'],
        'cell_identity_join_performed':False,'private_data_used':False,'default_replaced':False,'clinical_accuracy_claim':False,
        'single_phenotype_amplitude_cancellation_resolved':False}
    # Counts are checked from actual artifacts rather than trusted as report constants.
    w=read('full_gene_weights');ranks=read('gene_rankings')
    if w.gene_id.nunique()!=audit['full_supported_genes'] or ranks.gene_id.nunique()!=audit['total_graph_genes']:raise ValueError('Report count mismatch')
    save_json(o/'scientific_audit.json',audit)
    tests=json.loads((o/'full_test_receipt.json').read_text(encoding='utf8'))
    out=o.as_posix();proc=p.as_posix()
    atable=perf.rename(columns={'query':'输入','assay':'功能实验','N0_original':'原算法AP','N1_full_program_addition':'完整权重AP',
        'previous_top100_program_AP':'上轮截断程序AP','AP_difference':'AP差','difference_ci_low':'差值区间下限','difference_ci_high':'差值区间上限'})
    body=['# 完整程序支持与公开扰动：执行报告','',
        '**本轮已执行并完成有限周期。修复了程序截断造成的覆盖损失，但尚未得到足以替换默认算法的效果；目标级扰动学习也未超过简单均值基线。**','',
        '## 1. 完整方案与执行状态','',
        f'[六阶段完整方案]({(ROOT/c["plan"]).as_posix()})；[目标级学习补充方案]({(ROOT/"docs/cardio_full_program_aggregate_plan_20261102.md").as_posix()})。', '',
        '| 阶段 | 实际完成内容 | 状态 |','| --- | --- | --- |',
        '| S0 冻结 | 上轮封存、draft、程序权重、原图与输入配置核验 | 完成 |',
        '| S1 表示修复 | 使用20程序全部正权重，原分数保留；固定0.25支持强度；无支持者精确回退 | 完成 |',
        '| S2 模块重算 | 两算法使用同一Leiden与真实分子边；按当前表型排序选成员 | 完成 |',
        '| S3 对照和解释 | 1592次匹配HPO选择重算、20边扰动＋20子采样＋10种子、三类家族删边、节点卡与真实路径 | 完成 |',
        '| S4 功能和队列 | 全共同实测域及完整程序域；Huh7、内皮扰动；PESA/MESA/GSE43292固定模块复核 | 完成 |',
        '| S5 公开学习 | 官方完整MAST及作者代码取得；2113目标×60效应，5折目标留出训练Ridge | 完成，未获益 |',
        '| S5 逐细胞及State | 数字行号缺可靠条形码对应；不强拼；State没有兼容输入 | 已审计，条件不满足 |',
        f'| S6 交付 | 全项目{tests["tests_passed"]}项测试通过；可续跑入口、报告、清单及完成后只读核验 | 完成 |','',
        '## 2. 六个模块当前如何工作','',
        '| 模块 | 当前算法或方法 | 本轮处理 |','| --- | --- | --- |',
        '| 表型入口 | 连续指标参考编码＋HPO；保留单位、采样时间、受试者接口 | 不把CRP遗传数据当已校准hsCRP；单一表型幅度抵消仍未解决 |',
        '| 候选知识 | 当前输入调用官方HiPhive；PoPS及性状L2G分来源展示 | HiPhive支持候选排序，不承担真实图机制传播 |',
        '| 细胞表示 | 已训练的官方cNMF，巨噬及内皮共20程序 | 使用完整正gene score，不再以每程序前100截断候选 |',
        '| 传播与模块 | 表型持续约束的clamped diffusion＋Leiden | 新增完整程序支持研究对照；默认保留原算法 |',
        '| 节点解释 | 原图电流路径、删点敏感性、HiPhive及遗传证据分列 | 不将网络删点当生物敲除或因果证明 |',
        '| 效果评价与学习 | 实测总体AP/TopK、队列关联、均值对照与Ridge目标留出 | 不合格方法不升级；没有实际运行大型预训练模型 |','',
        '## 3. 修复了什么','',
        '上轮不是原始数据完全没有这些实验基因，而是每程序只保留前100造成丢失。完整程序支持从1547增至14247个基因，占65692个候选的21.69%；其余51445个基因仍保留原始分数，不会因缺表达程序而归零。', '',
        md(coverage), '',
        '例如LDL-rich命中覆盖从2/75恢复到68/75；LDL-depleted从0/46恢复到43/46。这说明表示层已修复，不能据此宣称预测准确率提高。', '',
        '## 4. 算法性能对比','',md(atable),'',
        'AP衡量命中基因在整个排名中的靠前程度，越大越好；不是患者准确率。上轮截断程序列只作为相同总体的历史参考；完整域和程序域的总体不同，不能跨域直接比较AP。', '',
        f'6项脂质比较均有小幅AP上升，其中{audit["lipid_positive_descriptive_CI"]}项的逐项描述性bootstrap区间高于0；这些区间未作多终点或基因相关性校正，所有结果此前已暴露。Top100命中数全部未增加，内皮实测响应AP反而略降。不能称获得稳定、普适或独立验证的提升。', '',
        f'[全部性能与区间CSV]({out}/algorithm_comparison.csv)；[全部域的逐项指标]({proc}/functional_metrics.parquet)；[排除审计]({proc}/functional_domain_audit.parquet)。', '',
        '## 5. 机制模块仍不合格','',md(structural),'',md(hpo),'',
        '新方法有13条结构稳定的查询模块记录，原方法9条；稳定不等于表型针对性。8个主检验BH q均为0.8，两个方法都没有通过表型门槛，更没有已验证机制。不能用稳定模块数量增加替代效果提升。', '',
        f'保存了{len(read("node_cards"))}条节点卡、{len(read("actual_paths"))}条真实原图路径、{len(read("node_deletion_sensitivity"))}条删点记录。HiPhive是当前查询的独立支持列；路径解释原始传播，不解释额外程序通道内部。家族删边后固定程序仍可能给这些基因支持，因此是网络敏感性，不是完整生物反事实。', '',
        '## 6. 真正训练了什么，效果如何','',
        f'官方MAST完整表为{task["source_targets"]}目标×60程序，共{task["source_effect_rows"]}条效应；有13条非有限效应。标准NCBI映射后纳入{task["included_targets"]}目标，每目标20个冻结斑块程序特征，预测60个作者程序log2FC。91目标未映射/歧义，150无正程序特征，3个目标效应不完整。未按p值或FDR筛选训练标签。', '',
        '使用5折目标基因留出，每折422–423目标；同基因的全部材料只属于同折。缩放只在训练折拟合，Ridge alpha固定10，不搜索。作者全研究细胞参与输出程序学习；这是探索性目标泛化测试，并非完全独立验证。','',
        md(pd.DataFrame(learn['models'])[['method','targets','programs','MSE','pooled_R2']]),'',
        f'Ridge误差比均值高{-100*learn["relative_MSE_reduction"]:.3f}%；MSE差为{learn["MSE_difference_ridge_minus_mean"]:.8f}，目标级500次bootstrap 95%区间为[{learn["difference_95CI"][0]:.8f}, {learn["difference_95CI"][1]:.8f}]。本轮假设“20个粗粒度斑块程序足以预测另一培养环境中基因敲低的60维响应”没有获得支持。不能由此否定所有学习算法，也不值得在同一暴露结果上继续堆模型。', '',
        f'逐细胞usage有{source["usage_cells"]}行，guide规则选出{source["guide_singlets"]}行，且usage只有数字索引。未按行序拼接，未计算伪造的同lane响应，未把技术lane当生物重复。完整MAST分支使用作者已估计的效应，不能冒充原方案的逐细胞实验。', '',
        f'[学习结果]({out}/aggregate_learning_results.json)；[目标排除审计]({proc}/learning/target_mapping_audit.parquet)；[目标折分]({proc}/learning/target_folds.parquet)；[逐条留出预测]({proc}/learning/out_of_fold_predictions.parquet)。', '',
        '## 7. 队列支持能说明什么','',md(csum),'',
        f'共{len(cohort)}项既有队列/组织关联检验，{int(cohort.q_value.le(.05).sum())}项q≤0.05。它们是不同来源的既有表达关联，不能把“模块与斑块相关”替换为“输入能找准机制”。PESA缩放仅用构建折；MESA时间关系未验证；GSE43292是配对组织比较。均不能补救HPO门槛失败。', '',
        '## 8. 数据现在如何串起来','',
        'HPO/连续表型→原图持续约束→NCBI基因→20个完整细胞程序支持→查询模块→节点及真实图路径；同一个NCBI基因再关联性状位点证据、Huh7功能实验和公开内皮MAST响应。队列内部保留自己的样本/配对键，各研究之间只按基因联系，不制造共同患者。', '',
        f'[数据用途与主键清单]({out}/data_role_ledger.json)；[程序基因事实表]({proc}/organized/gene_program_fact.parquet)；[全部扰动效应事实表]({proc}/organized/perturbation_program_effect_fact.parquet)；[模块基因事实表]({proc}/organized/module_gene_fact.parquet)。', '',
        '## 9. 与draft逐项对应','',
        '| draft要求 | 当前达到什么 | 未达到什么 |','| --- | --- | --- |',
        '| 尿酸、LDL-C、hsCRP等表型信号 | 现有入口与四组HPO查询、时间单位接口保留 | 没有同人完整化验及IVUS结局；CRP不冒充hsCRP |',
        '| 表型作为传播内生约束 | 每轮持续固定HPO边界，完整重算对照 | 归一化线性单表型幅度仍抵消，不能报告严重度预测 |',
        '| 免疫代谢细胞背景 | 巨噬/内皮完整程序进入查询候选选择 | 细胞环境迁移与方向性规律未学成 |',
        '| 机制模块和关键节点 | 结构稳定性、针对性、真实路径和敏感性均落表 | 无通过针对性检验的机制；不能宣称调控或因果证据 |',
        '| 临床关联与验证 | 公开队列表达关联和未来私有接口保留 | 未形成临床预测性能、IVUS或前瞻验证 |','',
        '## 10. 本轮决策与后续优先级','',
        '保留原默认传播算法；完整权重作为可选择研究对照保留，Ridge不进入主线。当前最主要瓶颈已经可以具体定位：程序特征粗且跨细胞环境，不能决定某基因敲低方向；表型主检验显示输入仍难产生特异机制；逐细胞身份链不完整，不能复核真实响应；单表型幅度与临床终点仍未解决。', '',
        '下一独立开发周期应先取得GSE210681可靠条形码对应或资源足够时读取完整RDS，建成同细胞环境的特征—对照—扰动闭环，并先检验响应跨批次能否复现；再固定另一个研究作为外部检验。只有这些条件成立，才有依据比较专门的扰动模型或预训练表示。此轮不在负结果上反复挑参数，也不需要用户反复输入“继续”来完成已列必做阶段。', '',
        '## 11. 运行、测试与完整性','',
        '在项目根目录运行：`.venv/python.exe scripts/run_cardio_full_program_release.py`。阶段有回执可续跑；封存完成后同一命令只读核验。显式核验：`.venv/python.exe scripts/run_cardio_full_program_release.py --stage verify`。', '',
        f'全项目测试{tests["tests_passed"]}项通过；仅有原有pytest缓存权限警告。单输出Ridge预测形状的技术错误已修正，原版本和原冻结协议保留，v2记录了修复且核验原排名/模块不变。历史封存及原始文件均保留。', '',
        '[私有数据接口](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)。本轮使用公开数据，没有上传私有患者资料、自动部署或设置持续后台任务。', '',
        '官方来源：[GEO数据目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210681/suppl/)；[官方样本处理说明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6435414)；[作者代码Zenodo](https://doi.org/10.5281/zenodo.10357454)；[原研究](https://doi.org/10.1038/s41586-024-07022-x)。','']
    (o/'report_zh.md').write_text('\n'.join(body),encoding='utf8')
    (o/'algorithm_comparison.md').write_text('# 同一实测总体算法比较\n\n'+md(atable)+'\n\nAP不是患者准确率；区间是逐项基因bootstrap，未校正多个终点及基因依赖。\n',encoding='utf8')
    easy=['# 本轮做了什么，结果怎么样','',
        '**整轮已完成。数据表示有实质修复，但效果只小幅变化，还不足以说算法升级成功。**','',
        '1. 找到一个之前说得不够准确的问题：不少实验基因其实在训练数据里，是我们只取每个程序前100基因时丢掉了。现在改成完整权重，有程序支持的基因由1547增到14247个；缺支持者继续用原始分数。','',
        '2. 做了同条件比较。6项血脂实验的整体排名AP都略有提升，但前100名命中数没增加；内皮实验也没有改善。因此保留原算法为默认，新方法作为研究对照。','',
        '3. 机制检验没有过关。新方法有更多结构稳定的候选，但换成别的匹配表型也容易出现类似信号，8组针对性检验均未通过。现在只能说发现候选，不能说发现了已验证机制。','',
        f'4. 这次确实训练了学习模型。下载完整公开扰动数据，用2113个目标基因做5折留出，预测60种细胞程序变化。Ridge的误差比简单均值高约{-100*learn["relative_MSE_reduction"]:.2f}%，说明当前20个程序特征没有学出可泛化的扰动规律；没有因此盲目换大模型。','',
        '5. 数据串联方式已落成表。各研究通过统一基因编号联系；不同研究的人不会被拼成同一个病人。逐细胞表缺身份对应，所以没有按行号乱拼。私有数据入口保留。','',
        '目前最该解决的是“输入特征—同环境对照—真实扰动响应”这条线是否可靠，以及表型是否能产生特异模块；不宜再把所有困难笼统归为缺数据。没有临床或IVUS数据，仍不能汇报患者预测准确率。','',
        f'[完整结果与表格]({out}/report_zh.md) · [原方案]({(ROOT/c["plan"]).as_posix()}) · [算法CSV]({out}/algorithm_comparison.csv)','',
        f'软件核验：全项目{tests["tests_passed"]}项测试通过；已设可续跑与封存后只读核验入口。','']
    (o/'summary_easy_zh.md').write_text('\n'.join(easy),encoding='utf8')
    files=[o/n for n in ['scientific_audit.json','report_zh.md','summary_easy_zh.md','algorithm_comparison.md','algorithm_comparison.csv']]+[p/'algorithm_comparison.parquet']
    save_json(o/'report_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in files}})


if __name__=='__main__':main()
