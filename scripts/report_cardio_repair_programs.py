"""Write source-grounded Chinese decisions for the completed finite cycle."""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from cardio_mechanism_system.modular_pilot import digest_file,save_json


def md(frame: pd.DataFrame) -> str:
    def value(v):
        if v is None or (isinstance(v,float) and not np.isfinite(v)):return '不可评价'
        if isinstance(v,float):return f'{v:.5g}'
        return str(v).replace('|',' / ').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(value(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_repair_program.json').read_text(encoding='utf8'))
    p,o=ROOT/c['processed'],ROOT/c['output']
    load=lambda n:pd.read_parquet(p/(n+'.parquet'))
    modules=load('all_modules');functional=load('functional_metrics');differences=load('functional_paired_differences')
    hpo=load('HPO_tests');cohorts=load('cohort_associations');perturb=load('perturbation_target_support')
    source=load('root_cause_summary');source['query']=source['query'].replace({'lipid':'血脂','urate':'尿酸','inflammation':'炎症','lipid_inflammation':'血脂＋炎症'})
    weights=load('organized/program_gene_fact');aliases=load('member_aliases')
    selector=modules.groupby(['query','method']).agg(候选条目=('module_id','size'),结构稳定=('passes_graph_and_seed_gate','sum'),
        表型检验通过=('passes_phenotype_gate','sum'),双重通过=('passes_computational_gates','sum')).reset_index()
    full=functional.loc[functional.domain.eq('all_common_measured_genes')]
    perf=full.pivot(index=['query','assay'],columns='method',values='AP').reset_index()
    old=pd.read_parquet(ROOT/c['trait_data']/'functional_metrics.parquet')
    old=old.pivot(index=['query','assay'],columns='arm',values='AP').reset_index()
    perf=perf.merge(old[['query','assay','B_trait','C_trait_cell']],on=['query','assay'],validate='one_to_one')
    for col in ['M0_Leiden','B_trait','C_trait_cell','M1_program_connected','program_mean_reference']:
        perf[col]=perf[col].map(lambda v:f'{100*v:.3f}%')
    perf=perf.rename(columns={'query':'输入','assay':'功能实验','M0_Leiden':'原图传播基线','B_trait':'上轮遗传混边','C_trait_cell':'上轮检出率加权',
        'M1_program_connected':'本轮cNMF程序支持','program_mean_reference':'本轮程序均值参照'})
    results=[];projection=[]
    for ct in c['programs']['cell_types']:
        f=load('programs/'+ct.replace(' ','_')+'/projection_summary')
        k=load('programs/'+ct.replace(' ','_')+'/K_selection')
        for role,g in f.groupby('reference_role'):
            first=g.iloc[0]
            projection.append({'细胞':ct,'角色':role,'细胞数':int(first.n_cells),'研究数':int(first.n_studies),
                '所选K':int(k.loc[k.selected,'K'].item()),'程序重建误差':first.fixed_program_relative_reconstruction_error,
                '固定均值误差':first.fixed_train_mean_relative_error})
    projection=pd.DataFrame(projection)
    summary=cohorts.groupby(['cohort_id','endpoint_id','analysis_role']).agg(检验数=('q_value','size'),BH_q小于005=('q_value',lambda s:int(s.le(.05).sum()))).reset_index()
    newgen=load('genetic/quality_fallback_status')
    geneticcounts=load('organized/genetic_transformation_counts')
    joined=load('organized/join_coverage')
    all_diff=differences.loc[differences.domain.eq('all_common_measured_genes')&differences.arm.eq('M1_program_connected')]
    positive_ci=int(all_diff.difference_ci_low.gt(0).sum())
    n_unique_m1=modules.loc[modules.method.eq('M1_program_connected'),'module_signature'].nunique()
    stable_m1=modules.loc[modules.method.eq('M1_program_connected')&modules.passes_graph_and_seed_gate,'module_signature'].nunique()
    n_comp=int(modules.passes_computational_gates.sum())
    qcs=load('program_source_dependence');qclib=load('program_donor_library_qc')
    perturb_evaluable=int(perturb.p_value.notna().sum())
    audit={'release_id':c['release_id'],'official_cNMF_executed':True,'fitted_programs':weights.program_id.nunique(),
        'program_gene_rows':len(weights),'unique_program_genes':weights.gene_id.nunique(),
        'M1_unique_components':n_unique_m1,'M1_unique_structurally_stable_components':stable_m1,
        'M1_stable_query_entries':int((modules.method.eq('M1_program_connected')&modules.passes_graph_and_seed_gate).sum()),
        'M0_stable_query_entries':int((modules.method.eq('M0_Leiden')&modules.passes_graph_and_seed_gate).sum()),
        'HPO_profile_hypotheses':len(hpo),'HPO_profile_q_pass':int(hpo.q_value.le(.05).sum()),
        'computational_gate_pass_entries':n_comp,'validated_mechanisms':0,
        'main_functional_comparisons':len(all_diff),'main_M1_positive_paired_CI':positive_ci,
        'main_M1_AP_increases':int(all_diff.AP_difference.gt(0).sum()),'main_M1_AP_decreases':int(all_diff.AP_difference.lt(0).sum()),
        'degenerate_functional_domain_query_comparisons':int(differences.loc[differences.arm.eq('M1_program_connected'),'AP_difference'].isna().sum()),
        'unique_cohort_member_sets':aliases.canonical_key.nunique(),'cohort_tests':len(cohorts),'cohort_q_pass':int(cohorts.q_value.le(.05).sum()),
        'perturbation_coverage_eligible_sets':perturb_evaluable,'perturbation_q_pass':int(perturb.q_value.le(.05).sum()),
        'baseline_potential_max_error':float(load('baseline_reproduction').baseline_potential_max_error.max()),
        'conditional_training_status':'skipped_complete_response_matrix_missing','State_or_ridge_run':False,
        'private_data_used':False,'clinical_accuracy_or_causal_validation_claim':False,'default_replaced':False}
    save_json(o/'scientific_audit.json',audit)
    out=o.as_posix();proc=p.as_posix()
    report=[
        '# 心血管项目：细胞程序与遗传来源修复执行报告','',
        '2026-11-02；本轮：repair_program_20261102_v1。公开数据有限实验周期。', '',
        '**结论：数据链已经更完整，官方cNMF已真正学习程序并完成比较，但尚未获得整体功能排序提升，也没有通过表型针对性检验的机制模块。保留原默认算法。**','',
        '## 一、完整方案执行到哪里','',
        '| 阶段 | 实际执行 | 结果 |','| --- | --- | --- |',
        '| P0 根因定位 | 12组逐基因、社区规模、分子连接审计 | 遗传混边导致高分候选与可用分子图脱节；没有超大社区被过滤 |',
        '| P1 数据主线 | 性状、研究、位点基因证据、程序基因、模块基因、实验基因及用途表 | 通过NCBI Gene ID连接；不同队列不拼患者 |',
        '| P2 遗传来源 | 逐性状API检索、完整分页、来源质量补采、Ensembl映射审计 | LDL/CRP/尿酸均有来源记录；可靠LD/完整后验仍缺 |',
        '| P3 程序学习 | 官方cNMF1.7.0；两类细胞，各K10/20×30次；构建集选K，留出固定投影 | 两类均选K10，共20程序 |',
        '| P4 单组件替代 | 同一原图持续边界传播；M0 Leiden、M1程序PPI连通部分；另列程序均值参照 | 候选已冻结；没有用遗传分数改写HPO边 |',
        '| P5 评价 | 每组199匹配HPO完整选择对照；20边扰动＋20子采样＋10种子；三类家族实际删除；功能与队列复核 | 8个主HPO检验均未通过；整体AP无可靠收益 |',
        '| P6 扰动预测/大模型 | 检查作者全部15张补充表与说明 | 条件不合格，自动跳过；未伪造缺失标签训练 |',
        '| P7 交付 | 当前HiPhive节点卡、真实路径、删点、结果表、回执、全项目测试、封存入口 | 由发布回执记录最终测试与完整性核验 |','',
        f'[完整固定方案]({(ROOT/c["plan"]).as_posix()})；[科学摘要]({out}/scientific_audit.json)。','',
        '## 二、当前六个模块的实际算法','',
        '| 模块 | 采用什么 | 本轮决策 |','| --- | --- | --- |',
        '| 表型入口 | HPO语义与现有连续表型编码；保留真实数值/单位/时间 | 继续；单一表型幅度不能靠归一化传播解释严重度 |',
        '| 已知及遗传候选 | 当前查询HiPhive；PoPS/CAD及性状L2G分来源展示 | HiPhive做表型候选支持；遗传评分不冒充独立验证或因果概率 |',
        '| 细胞背景 | 官方cNMF学习基因共变程序，固定权重投影；原scDRS结果仍保留 | 新增可审计程序参考，不能因名字成熟就称本项目SOTA |',
        '| 机制传播和模块 | clamped diffusion固定表型边界＋原Leiden；新增cNMF程序内真实PPI连通候选 | 默认保持原算法；新组件作为研究对照 |',
        '| 节点解释 | 势能、当前HiPhive、CAD遗传证据分列；真实边路径及删除敏感性 | 输出支持与反证，不作调控/因果结论 |',
        '| 外部复核 | 实测基因AP/Top100/500、固定模块均值、协变量调整关联、配对组织检验 | 都是已经接触的开发数据；无患者准确率或IVUS验证 |','',
        '## 三、为什么上一轮候选变得碎片化','',
        md(source[['query','arm','retained_genes','no_molecular_edge','undersize_community_genes','oversize_community_genes']]),'',
        '例如血脂前300基因，原方案296个保留，遗传混边方案只有8个保留，85个在全图中没有任何PPI/通路分子边。不是把模块规模上限调大就能解决。映射和每一条被排除记录保存在root_cause_gene_audit.parquet。上一轮嗅觉受体集合仍不能视为发现；染色体共处不等于独立LD块。','',
        '## 四、cNMF究竟有没有学到规律','',
        md(projection),'',
        '这里误差为固定HVG标准化表达的平方重建误差/原数据平方和，越小越好。固定均值由构建集得到。构建与留出都使用同一套程序和构建尺度；留出不重新学习基因权重。两个K的选择只依构建集稳定性和重建误差，未按功能命中或队列结果挑选。','',
        '结果说明模型学到了一些共同表达变化，内皮留出改善较明显，巨噬细胞留出改善很小。重建好看不等于找疾病基因更准。参考图谱先前已由作者整合，供者标签不保证一一对应不同人，因此不能把本次留出叫全新患者验证。', '',
        '500次迭代上限出现收敛警告；上限没有按结果调高。程序库、HVG、尺度、全谱、每细胞/供者使用量及库大小/来源依赖均已保存。独立数值核查将比较本地构建集投影与官方最终usage。','',
        f'20套程序共{len(weights)}条基因权重、{weights.gene_id.nunique()}个不同基因。M1产生{n_unique_m1}个不同连通集合，{stable_m1}个在本次图扰动下结构稳定。程序成员是冻结的，因此四个输入下M1成员集合相同，只改变势能和排序；这是细胞背景约束，尚未实现draft更强的“表型改变模块形成”要求。','',
        '## 五、性能对比：同一实测总体，全部结果','',
        '**下表是AP×100，不是患者准确率；AP衡量实验命中基因排得是否靠前。** 各方法在同一个实测基因总体上比较；未标记疾病基因没有被当成疾病阴性。','',
        md(perf),'',
        '原图基线是原图传播得到的基因分数，Leiden用于模块提取，不会改变该排序。M1基因分数用冻结程序权重投影原势能；它和“程序约束后的连通模块”是两项输出。均值参照采用相同程序成员、等权投影。','',
        f'M1在6项总体比较中{audit["main_M1_AP_increases"]}项点估计上升、{audit["main_M1_AP_decreases"]}项下降，{positive_ci}项成对描述区间整体高于0。LDL两种条件的表现下降，所以不能替代原默认排序。', '',
        '更小的共同程序总体约1,500个实测基因。该总体LDL-rich只有2个命中，基础脂质3个命中，LDL-depleted没有命中。少数程序子集区间为正高度依赖极少命中；不能盖过总体负结果。无命中的两个输入比较明确不可评价，未把AP=0当作有效性能。程序总体与全总体的AP不能直接互比。','',
        md(differences.loc[differences.arm.eq('M1_program_connected'),['query','assay','domain','AP_difference','difference_ci_low','difference_ci_high','valid_draws']]),'',
        '区间是500次同基因成对重采样；没有验证的位点块，只能作为描述性区间。基因相关、2至3个命中和已暴露终点限制了推断。Top100/500全部命中数与逐基因对齐分数保存在functional_metrics/functional_aligned_scores.parquet。','',
        '## 六、结构稳定与表型针对性不是一回事','',md(selector),'',md(hpo),'',
        '每个匹配HPO输入都重跑本次M0/M1完整选择，用最大模块统计量控制每次搜索，并对8个主假设做BH。模块级最大统计量p值另按全部候选调整。没有继承旧算法的通过状态。', '',
        '虽然M1每种输入21/22结构稳定，但没有任何模块同时通过表型和结构门槛。程序固定且连接结构稳定较容易，并不证明与血脂/炎症有特定关系。嗅觉受体、RPL/RPS和MT-三种家族已经实际删除全图相关边并复算；这是敏感性检查，不能冒充合法的位点/家族随机检验。LD资料不足，该随机检验仍不可评价。','',
        '## 七、公开队列和扰动给了什么支持','',md(summary),'',
        f'共{len(cohorts)}项固定集合关联、{int(cohorts.q_value.le(.05).sum())}项BH q≤0.05；成员相同先去重。它们包括原Leiden模块、新连通集合和完整冻结程序。PESA均值/方差只由fold≠0计算；MESA及配对组织是各自队列内描述性评分。PESA调整年龄/性别；MESA调整已有年龄、血细胞比例和racegendersite；GSE43292使用32个真实配对。','',
        'PESA斑块程度、MESA冠脉钙化/斑块与配对组织差异不是相同结局；MESA结局时间未完全核实。即使某个集合与斑块有关，也不代表它对输入表型有针对性，不能用这些显著关联补过失败的HPO门槛。', '',
        f'在作者实测扰动总体中，{perturb_evaluable}个集合达到覆盖门槛，{int(perturb.q_value.le(.05).sum())}个通过扰动效应富集的BH门槛。内皮培养实验不能替代巨噬细胞验证；作者60套程序的交集仅作描述，不提供新的独立证据。','',
        '## 八、新遗传资料与可连接的数据链','',md(newgen[['trait','study_id','source_trait','loci_count','status']]),'',
        '尿酸GCST90319904另有297个位点；LDL最大样本量记录GCST90565129只有1个位点，CRP最大样本量记录GCST90020178没有位点；API获取完整不等于生物学覆盖充分。因此额外按“无缺汇总统计标记→样本量最大→ID”选择一次质量备选。选源依据和原性状名称保留；LDL minimum/inv-norm与原始direct LDL测量不完全相同，不能互换效应单位。','',
        md(geneticcounts),'',md(joined),'',
        '位点数与L2G有预测的位点数不同：部分位点没有基因预测。映射失败行全部保留；完整下载、可映射、质量合格、独立验证是四件不同的事。PICS/无样本内LD等原始QC仍保留，不把所有记录叫高质量精细定位。CAD旧资料另存，不改名为LDL/CRP/尿酸证据。','',
        f'[数据组织说明]({out}/data_organization_zh.md)；[组织后的表目录]({proc}/organized)。','',
        '## 九、大模型/小样本学习为什么本轮没接着训练','',
        '作者附件已经检查全部工作表。Table12是显著扰动—程序对；Table10是选出的差异表达记录；Table11是60程序×测序批次关联；Table14是程序前300基因。它们没有构成完整的“扰动基因×程序×重复”的响应矩阵。缺失组合不能填0当阴性，批次相关也不能假装扰动标签。','',
        '因此本轮没有训练ridge、元学习或State，也没有声称调用过大型模型API。cNMF本身已经是从数据学习规律的方法；是否使用大语言模型与能否学习是两个问题。下一次训练应先取得可分组的完整扰动计数及guide/重复标签。','',
        '## 十、与draft逐项对照和接下来的重点','',
        '| draft要求 | 现在做到什么 | 尚未解决 |','| --- | --- | --- |',
        '| 尿酸/LDL/hsCRP结构化表型 | 三类HPO入口与来源明确的遗传证据，保留连续数值入口 | CRP非已校准hsCRP；没有同人组学/IVUS；单表型幅度缩放不改变现有相对排序 |',
        '| 表型全程约束、多层传播 | 固定HPO边界贯穿迭代，原势能复算误差0 | 线性框架不能证明免疫代谢协同；没有时间演化观测 |',
        '| 拓扑＋功能一致的模块收敛 | 新增真实细胞共变程序、实际PPI连通部分、稳定性与完整针对性检验 | 针对性均未通过；固定程序不是由表型学出的模块成员变化 |',
        '| 关键节点、真实路径和可追溯解释 | 当前HiPhive、原势能、CAD证据分列，真实边路径和删点复算 | 删除图节点不是生物学干预；尚无可靠因果机制 |',
        '| 临床严重度与外部验证 | PESA/MESA/配对组织复核，私有接入契约保留 | 无真实IVUS同人结局，不报告患者预测准确率 |','',
        '**优先顺序：先收窄到LDL—巨噬细胞—明确功能读出的一条线；取得同一体系的完整扰动响应；再检验表型是否改变候选模块及节点的可测响应。** 新增遗传位点资料用于来源清楚的候选支持，不能再次直接混写HPO；新算法必须胜过当前基线和简单均值参照。','',
        '当前最关键的问题已经具体化：程序覆盖的1,495个LDL实验基因仅含75个LDL-rich命中的2个，而LDL-depleted的46个命中全部在程序覆盖之外。这提示所学共变程序与现有功能评价靶点错位；也可能有组织/培养条件差异，不能笼统归为“数据量太小”。继续叠加更大模型不能凭空补回这些未覆盖的真实响应。','',
        '## 十一、软件复现、回执与来源','',
        '全项目测试与只读核验以full_test_receipt.json、completion_manifest.json为准；技术修正记在technical_execution_notes.json。原始数据和上一轮封存不覆盖。科学默认值不自动替换；本轮完成后相同入口只做核验。','',
        '运行：`.venv/python.exe scripts/run_cardio_repair_release.py`。显式只读：追加`--stage verify`。','',
        '- [cNMF官方实现](https://github.com/dylkot/cNMF)：表达程序学习及固定谱投影。',
        '- [Open Targets L2G官方说明](https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g)：位点到基因评分，具体QC以下载记录为准。',
        '- [内皮扰动原始研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC10921916/)：附件及显著性/标签结构的来源。',
        '- [斑块图谱作者代码](https://github.com/heiniglab/reproducibility-plaque-atlas)：公开图谱及研究/供者限制。',
        '- [私有接入契约](D:/projects/phenotype-network-v0/docs/cardio_cohort_gateway.md)：保留真实受试者/访视/单位/时间入口。','']
    report_path=o/'report_zh.md';report_path.write_text('\n'.join(report),encoding='utf8')
    easy=[
        '# 本轮做了什么、有没有变好','',
        '**已经完成一轮完整尝试，但还不能说项目精度提高了。最有价值的进展是把数据接清楚，并找到了效果不好的具体原因。**','',
        '1. 把数据按“性状→研究→位点→基因→细胞程序→模块→功能实验”整理起来。不同人的数据按基因/程序联系，没有拼成同一个患者。',
        '2. 真正运行了官方cNMF，让模型从斑块巨噬细胞和内皮细胞中学习“哪些基因一起变化”，得到20套程序。',
        '3. 加入程序后，与原算法、上轮遗传加权和简单均值做了同总体比较，还做了随机表型、稳定性、真实路径和公开队列检查。','',
        '下面是只用血脂输入的AP；数值代表实验命中排得好不好，不是患者准确率。','',
        md(perf.loc[perf['输入'].eq('lipid'),['功能实验','原图传播基线','上轮遗传混边','本轮cNMF程序支持','本轮程序均值参照']]),'',
        '**实际判断：新程序适合保留为细胞背景参考，暂时不替换原排序。** 22个连通集合中21个结构稳定，但8组表型针对性检验都没通过。与斑块有关的程序不一定专门对应我们的血脂/尿酸/炎症输入。','',
        '最直观的数据问题：新程序覆盖的LDL实验基因里，75个LDL-rich命中只有2个，46个LDL-depleted命中一个都没覆盖。缺少这部分响应，换更大模型也很难直接补救。','',
        '下一步应先建立一条更窄、更完整的LDL—巨噬细胞—实际扰动响应链，再检验表型是否能改变模块、节点及可测的实验响应。私有数据入口已经保留；目前没有IVUS患者数据，也没有临床准确率结论。','',
        f'[完整报告]({out}/report_zh.md) · [全部方案]({(ROOT/c["plan"]).as_posix()}) · [完整性能表]({proc}/functional_metrics.parquet)','']
    easy_path=o/'summary_easy_zh.md';easy_path.write_text('\n'.join(easy),encoding='utf8')
    organization=[
        '# 现在的数据怎样串起来','',
        '主线：性状 → 研究 → 位点 → 基因 → 细胞程序 → 机制模块 → 功能实验。它是一条证据链，不是一张伪造的同人临床宽表。','',
        '| 表 | 每一行代表什么 | 用什么连接 |','| --- | --- | --- |',
        '| trait_dimension / query_trait_links | 性状及本次HPO输入 | trait_id、HPO ID |',
        '| study_dimension | 一项原始GWAS | study id、PMID/source_family_id |',
        '| genetic/exact_trait_loci_v2、quality_fallback_loci | 一个原始位点，含无L2G的位点 | study、locus id |',
        '| trait_locus_gene_fact | 一条研究—位点—基因的L2G预测 | study、locus、NCBI Gene ID；保留Ensembl和原符号 |',
        '| gene_dimension | 一个规范基因 | NCBI Gene ID |',
        '| program_gene_fact | 一个冻结cNMF程序中的一个基因 | program id、gene id |',
        '| module_gene_fact | 一个查询/算法/模块中的一个基因 | module key、program id、gene id；signature去重 |',
        '| experiment_gene_fact | 一个基因在一项功能实验中的实测结果 | experiment id、gene id |',
        '| fixed_membership/member_aliases | 队列评分的固定且去重的成员 | canonical key、gene id |',
        '| 各队列表及固定评分 | 该队列自己的一位受试者/样本 | cohort＋本地subject/sample id |','',
        '从基因连接时保留研究和位点层，不把同一个位点上的十个基因算十次独立遗传证据。程序和模块允许重叠，汇总时按signature去重。原始分数语义各不相同，不能平均后叫一个因果概率。', '',
        md(joined),'',
        '所有未映射、重复、缺测、覆盖不足记录都在对应audit表中。缺失是缺失，不补为阴性。旧CAD/PoPS资料保持辅助身份；作者内皮程序、cNMF斑块程序、肝细胞脂质实验和血液队列保留各自组织标签。', '',
        f'组织后的核心目录：[{proc}/organized]({proc}/organized)。文件详情见data_role_registry.parquet与各阶段回执。','']
    org_path=o/'data_organization_zh.md';org_path.write_text('\n'.join(organization),encoding='utf8')
    comparison_path=o/'algorithm_comparison.md';comparison_path.write_text('# 所有总体AP对照\n\n'+md(perf)+'\n\nAP为实验基因排序指标，所有终点已暴露，不是临床准确率。\n',encoding='utf8')
    outputs=[report_path,easy_path,org_path,comparison_path,o/'scientific_audit.json']
    save_json(o/'report_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in outputs}})


if __name__=='__main__':main()
