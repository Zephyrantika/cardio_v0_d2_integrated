"""Plain-language and complete report for named-cell response experiments."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import pandas as pd
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from report_cardio_repair_programs import md
C=json.loads((ROOT/'configs/cardio_cell_identity.json').read_text(encoding='utf8'))
P,O=ROOT/C['processed'],ROOT/C['output']


def main() -> None:
    load=lambda n:pd.read_parquet(P/(n+'.parquet'))
    matrix=json.loads((O/'count_matrix_audit.json').read_text(encoding='utf8'))
    audit=json.loads((O/'named_response_audit.json').read_text(encoding='utf8'))
    status=json.loads((O/'learning_eligibility.json').read_text(encoding='utf8'))
    tests=json.loads((O/'full_test_receipt.json').read_text(encoding='utf8'))
    cells=load('cell_identity_audit');lanes=load('lane_target_responses');elig=load('lane_response_eligibility')
    replicate=load('response_repeatability')
    minimums=[]
    for group in ['11AMDox','2PMDox1','2PMDox2']:
        strict=pd.read_parquet(P/'strict20_eligibility'/(group+'.parquet'))
        g=lanes.loc[lanes.collection.eq(group)]
        minimums.append({'采集组':group,'原严格20细胞门槛合格目标':strict.loc[strict.included,'target'].nunique(),
            '探索5细胞门槛合格目标':g.gene_id.nunique(),'目标lane记录':len(g),
            '目标合格lane数中位数':float(g.groupby('gene_id').lane.nunique().median()) if len(g) else None,
            '目标总细胞数中位数':float(g.groupby('gene_id').n_cells.sum().median()) if len(g) else None})
    minimums=pd.DataFrame(minimums)
    repeat=replicate.groupby(['collection','scope'],dropna=False).agg(程序数=('program_id','size'),
        共同目标数=('targets','max'),程序相关中位数=('spearman','median'),正相关程序数=('spearman',lambda x:int(x.gt(0).sum())),
        符号一致率中位数=('sign_agreement','median')).reset_index()
    if status['status']=='executed':
        metrics=load('learning_metrics');delta=load('learning_paired_differences');domain=load('learning_target_domain_audit')
        performance=metrics.merge(delta.drop(columns=['targets']),on=['collection','method'],how='left',validate='one_to_one')
        performance.to_csv(O/'algorithm_comparison.csv',index=False,encoding='utf-8-sig')
        columns=['collection','method','targets','MSE','pooled_R2','relative_MSE_reduction','difference_97_5_CI_low','difference_97_5_CI_high']
        perftext=md(performance[columns])
        primary=delta.loc[delta.primary_test]
        passes=int(primary.passes_two_model_descriptive_interval.sum())
        learningtext=(f'实际纳入{status["targets"]}目标，20个固定程序读出，5折按基因分组；每折同一目标的全部guide/细胞/lane都在同一组。'
            '两个Ridge的alpha固定10；训练缩放和均值只用训练目标。主任务为11AMDox；后两采集组只读取留出目标结局，不用它们拟合。'
            f'主任务2项模型比较有{passes}项97.5%目标bootstrap描述性区间低于0，见全部结果，不能只挑最好的一行。')
        pieces=[]
        for row in primary.itertuples():pieces.append(f'{row.method}的MSE相对均值{"降低" if row.relative_MSE_reduction>0 else "增加"}{abs(row.relative_MSE_reduction)*100:.2f}%')
        plainlearning='；'.join(pieces)+'。'
    else:
        metrics=pd.DataFrame();delta=pd.DataFrame();domain=load('learning_target_domain_audit');passes=0
        perftext='未满足固定目标数门槛，没有强行训练。';learningtext=perftext;plainlearning=perftext
    supported=sum(v>=.8 for v in audit['program_weight_coverage'].values())
    info={'release_id':C['release_id'],'real_source_cells':len(cells),'real_source_genes':matrix['shape_genes_cells'][0],
        'source_nonzero_counts':matrix['nonzero'],'identity_confirmed_cells':int(cells.included_identity.sum()),
        'eligible_cells':int(cells.included.sum()),'identity_exclusions':cells.exclusion_reason.value_counts().to_dict(),
        'strict20_eligible_targets':int(minimums['原严格20细胞门槛合格目标'].sum()),
        'exploratory_lane_response_rows':len(lanes),'exploratory_unique_targets':lanes.gene_id.nunique(),
        'learning_status':status,'primary_two_model_interval_passes':passes,'default_algorithm_replaced':False,
        'target_self_expression_removed':True,'numeric_usage_rows_positionally_joined':False,
        'private_data_used':False,'HPO_specificity_failure_resolved':False,'single_phenotype_amplitude_resolved':False,
        'clinical_accuracy_or_causal_validation':False,'tests_passed':tests['tests_passed']}
    save_json(O/'scientific_audit.json',info)
    out=O.as_posix();proc=P.as_posix()
    report=['# 真实细胞身份与同环境扰动：完整执行报告','',
        '**本轮读取了官方带名称的完整计数矩阵，打通了细胞—guide—目标—lane—对照关系，并完成同环境特征和固定算法比较。严格质量门槛仍无可用目标，学习属于低细胞数探索实验；默认算法保留。**','',
        f'[完整执行方案]({(ROOT/C["plan"]).as_posix()})；运行标识{C["release_id"]}，日期2026-11-03。','',
        '## 1. 这次解决了什么','',
        f'官方文件为双层gzip的稠密R长向量，实际{matrix["shape_genes_cells"][0]}基因×{matrix["shape_genes_cells"][1]}细胞，展开约62.8GB。分块读取转成{matrix["nonzero"]}个非零计数，不把全矩阵装入内存。基因和细胞Dimnames来自同一RDS，不继承上一轮数字usage行的未知身份。', '',
        f'总{len(cells)}个真实名称细胞，{int(cells.included_identity.sum())}个通过CBC、目标一致和作者guide单细胞规则；{int(cells.included.sum())}个进入有可映射目标/显式对照的分析。全部排除原因保存在逐细胞表，未把冲突改成正确标签。', '',
        md(cells.exclusion_reason.value_counts().rename_axis('排除/纳入原因').reset_index(name='细胞数')),'',
        '## 2. 数据量和数据质量是两件事','',md(minimums),'',
        '原要求“每目标每lane至少20细胞且至少3lane”在所有采集组均无目标可用。本轮仅看guide计数、尚未计算表达响应时，才修订探索门槛为5细胞/lane、至少3lane、合计至少20细胞/目标/采集组；原20门槛保留审计。不能把这项修订包装成满足原质量条件。', '',
        '这说明虽然总细胞超过20万，分散到两千余目标、20个lane和不同采集处理组后，每个目标的同背景重复仍稀疏。标签身份已修复，采样误差仍需用复现结果判断。','',
        '## 3. 响应是怎样算的','',
        '原始计数按全基因总量转每万计数再log1p；映射不到标准基因的转录本仍进入总量分母。用独立斑块构建集的20套固定正权重计算加权表达程序分数，缺失权重不偷偷重归一化。它不是官方cNMF usage，也不是作者MAST的log2FC。', '',
        '这种读出仍是相对表达，可能受到测序深度、dropout与总RNA变化影响；每目标lane的目标/对照平均UMI另存用于审计，不能据此声称绝对表达或方向因果规律。', '',
        f'20程序中有{supported}个在本计数矩阵中保留至少80%的权重；各程序完整覆盖见named_response_audit.json。每目标lane响应为目标细胞平均分数减同lane明确safe-targeting/negative-control平均分数。每个目标的自身基因贡献从两侧都扣除；不能用自身被敲低这一事实获得平凡预测。跨lane按lane等权聚合，每目标一行。','',
        '## 4. 响应能否重复','',md(repeat),'',
        '各采集组按奇偶lane比较有至少4个合格lane的目标，相关与符号均逐程序保留。技术lane不是独立生物重复；不同采集/处理组的差异不能强称复现失败或成功。看全结果，不能仅凭均值误差下降声称学到稳定规律。','',
        f'[逐程序复现]({proc}/response_repeatability.parquet)；[逐目标配对]({proc}/response_repeatability_pairs.parquet)。','',
        '## 5. 固定算法比较','',learningtext,'',perftext,'',
        'MSE越小越好，R²相对各程序总体均值计算。相对降幅基于同一行对应的训练均值基线，不与上一轮60个MAST程序的误差跨任务比较。97.5%区间针对本轮两个主模型作Bonferroni描述性调整；跨采集组只是次要开发检查。基因相关、共享对照及同研究表示仍限制其独立性。','',
        '对照环境特征只用显式对照细胞的基因协变：每lane最多150细胞，合计最多3000，选细胞只看ID hash；中心化Gram特征分解得到每基因20维。没有用扰动响应、FDR或测试基因效应拟合表示。使用了各采集组对照，属于对照适配，不是完全未见新环境。', '',
        f'[算法比较CSV]({out}/algorithm_comparison.csv)；[目标折分]({proc}/target_folds.parquet)；[逐条留出预测]({proc}/out_of_fold_predictions.parquet)。','',
        '## 6. 跟上一轮有什么不同','',
        '| 项目 | 上一轮 | 本轮 |','| --- | --- | --- |',
        '| 细胞身份 | usage仅数字行号，禁止顺序拼接 | 从完整RDS取真实细胞名，CBC核对guide |',
        '| 输出标签 | 作者60程序MAST估计log2FC | 独立斑块20程序的目标−同lane对照表达分数，去自身表达贡献 |',
        '| 输入表示 | 20个斑块程序 | 同一固定斑块输入，另比较对照细胞协变20维特征 |',
        '| 重复性 | 缺逐细胞对应，无法复核 | 真正计算奇偶lane与采集组差异 |',
        '| 效果解释 | 2113目标Ridge比均值误差高0.85% | 见本轮任务表，因输出任务不同不能直接宣称超过上一轮 |','',
        '## 7. 对draft意味着什么','',
        '本轮补的是“细胞环境—模块程序—实际扰动复核”这一段。表型持续约束的传播、HiPhive支持、原图真实路径和尿酸/LDL/炎症接口继续使用；没有用表达预测取代整个机制主线。', '',
        '上一轮8组表型针对性检验均未通过，单表型归一化幅度抵消也仍未解决；本轮结果不能自动让这些模块变成已验证机制。没有同人私有化验或IVUS，无法给临床患者准确率或因果结论。私有数据入口继续保留。', '',
        '## 8. 决策与后续','',
        plainlearning,'',
        '即使出现开发误差收益，也需同时查看响应复现和跨处理结果，暂不替换默认算法。若响应复现弱，最优先是目标细胞数、guide/处理批次重复与测量可靠性；若响应足够复现而模型仍失败，再考虑更丰富的调控/功能特征及专门扰动模型。不要直接在同一暴露数据上不断调模型。', '',
        '针对draft主线的下一项独立工作应保留固定匹配HPO验收，研究更有针对性的表型约束或关系证据；当前新分支首先提供真实扰动验证的基础，不能代替主检验。', '',
        '## 9. 复现与核验','',
        f'全项目pytest：{tests["tests_passed"]}项通过。原始数据、旧封存和协议保留；新周期有阶段回执和散列。运行`.venv/python.exe scripts/run_cardio_cell_identity_release.py`可续跑；完成封存后仅只读核验，显式核验加`--stage verify`。','',
        f'[私有入口]({(ROOT/C["private_gateway"]).as_posix()})；[源数据与程序审计]({out}/named_response_audit.json)；[逐细胞身份审计]({proc}/cell_identity_audit.parquet)。','',
        '官方来源：[GEO完整处理目录](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210681/suppl/)；[样本处理说明](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6435414)。','']
    (O/'report_zh.md').write_text('\n'.join(report),encoding='utf8')
    simple=['# 本轮结果：易懂说明','',
        '这次把公开数据里“哪个细胞被敲低了哪个基因”真正对应起来了。上一轮没有可靠细胞身份，现在从官方完整计数文件读出了真实细胞名称，核对目标、guide和实验lane，接上了同批次对照。','',
        '发现一个更具体的数据问题：总细胞很多，但分到每个基因、每个实验lane后很少。原先要求每lane20个细胞时，没有目标能达到至少3个lane。因此另做每lane最低5个细胞的探索实验，不能把它当高质量验证。','',
        '计算扰动变化时，扣除了被敲低基因自己的表达，防止模型只是学到“敲低自己后自己变少”。然后比较原斑块特征与同一环境对照细胞学到的特征，查看是否比简单均值预测更好。','',
        plainlearning,'',
        '同时检查不同lane的响应能否重复；所有结果和失败均保留。这个实验补齐了真实扰动验证的基础，但没有解决表型针对性门槛失败，也没有临床或IVUS验证，所以默认主算法保持。','',
        f'[完整结果和性能表]({out}/report_zh.md) · [完整方案]({(ROOT/C["plan"]).as_posix()})','',
        f'本轮全项目{tests["tests_passed"]}项测试通过，运行入口支持中断续跑和封存后核验。','']
    (O/'summary_easy_zh.md').write_text('\n'.join(simple),encoding='utf8')
    paths=[O/'report_zh.md',O/'summary_easy_zh.md',O/'scientific_audit.json']
    if (O/'algorithm_comparison.csv').exists():paths.append(O/'algorithm_comparison.csv')
    save_json(O/'report_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in paths}})


if __name__=='__main__':main()
