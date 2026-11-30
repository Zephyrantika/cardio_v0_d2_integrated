"""Reconstruct public LDL assays and evaluate study-level directional evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=os.pathsep.join(str(ROOT/p) for p in ['.venv/Library/bin','.venv/Scripts','.venv'])+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))

import numpy as np
import pandas as pd
from cardio_mechanism_system.endpoint_concordance import endpoint_directions,build_endpoint_links,summarize_endpoint_support
from cardio_mechanism_system.functional_transfer import parse_lucero_pdf,pubchem_primary_frames
from cardio_mechanism_system.io import file_hash,write_json,configure_logger,runtime_versions
from cardio_mechanism_system.source_repair import remap_assay
from cardio_mechanism_system.translation_validation import map_functional_table
from phenotype_network_v0.evaluation.cardio_optimization import read_xlsx_sheet,sheet_table
from run_cardio_candidate_specificity import verify_record

LOGGER=configure_logger()
RUN='endpoint_concordance_20261106_v1'
OUT=ROOT/'outputs/cardio_endpoint_concordance'/RUN
PROC=ROOT/'data/processed/cardio_endpoint_concordance'/RUN
PARENT=ROOT/'outputs/cardio_connection_audit/connection_audit_20261105_v2'
RAW_E=ROOT/'data/raw/cardio_functional_validation/functional_20261027_v1'
RAW_R=ROOT/'data/raw/cardio_holdout_round2/holdout_round2_20261027_v1'
RAW_T=ROOT/'data/raw/cardio_public_translation/public_translation_20261027_v1'
OLD_E=ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/assays'
OLD_R=ROOT/'data/processed/cardio_holdout_round2/holdout_round2_20261027_v1/assays'
OLD_T=ROOT/'data/processed/cardio_public_translation/public_translation_20261027_v1/assays'
CATALOG=ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet'


def registry() -> pd.DataFrame:
    """Fixed studies and all thirteen original conditions, never outcome-picked."""
    rows=[]
    def add(assay:str,study:str,pmid:str,doi:str,cell:str,perturbation:str,condition:str,role:str,kind:str,scale:str) -> None:
        rows.append(dict(assay_id=assay,study_id=study,pmid=pmid,doi=doi,cell_context=cell,
            perturbation=perturbation,condition=condition,study_role=role,binary_kind=kind,effect_scale=scale,
            endpoint='LDL_uptake',previously_exposed=True,independence_established=False))
    for a in ['LDL_rich','LDL_depleted']:
        add(a,'Emmer2021','33513160','10.1371/journal.pgen.1009285','HuH7','CRISPR_KO',a,'core_hepatic','directional_fdr','MAGeCK_reported_LFC')
    add('goedeke2021','Goedeke2021','34750386','10.1038/s41467-021-26787-7','HuH7','RNAi',
        'AID1671195_primary','core_hepatic','author_hit_signed','mean_three_robust_z')
    add('lucero2022','Lucero2022','34902367','10.1016/j.jlr.2021.100160','HepG2','CRISPR_KO',
        'primary','core_hepatic','none','negative_published_top3_guide_average_LFC')
    for lib in ['17K','7k_hTF']:
        for condition in ['SER','SS']:
            for bins in ['b37_t37','b12_t12']:
                add('hamilton_'+'_'.join([lib,condition,bins]),'Hamilton2023','37228746','10.1016/j.xgen.2023.100304',
                    'HepG2','CRISPR_KO','_'.join([lib,condition,bins]),'auxiliary_targeted_library',
                    'author_hit_signed','MAGeCK_LFC_minFDR_signed_proxy')
    add('kraehling_endothelial_primary','Kraehling2016','27869117','10.1038/ncomms13516','endothelial','RNAi',
        'GW_siRNA_primary','auxiliary_cell_context','none','mean_three_robust_z')
    return pd.DataFrame(rows)


def save(name:str,frame:pd.DataFrame,*,csv_output:bool=False) -> list[Path]:
    path=PROC/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(path,index=False);files=[path]
    if csv_output:
        path=OUT/(name+'.csv');frame.to_csv(path,index=False,encoding='utf-8-sig');files.append(path)
    return files


def done(stage:str) -> bool:
    path=OUT/(stage+'_complete.json')
    if not path.exists():return False
    verify_record(path);return True


def checkpoint(stage:str,files:list[Path]) -> None:
    write_json(OUT/(stage+'_complete.json'),{'status':'complete','outputs':{str(p.resolve()):file_hash(p) for p in files}})
    LOGGER.info('endpoint_concordance stage=%s outputs=%s',stage,len(files))


def freeze() -> None:
    OUT.mkdir(parents=True,exist_ok=True);PROC.mkdir(parents=True,exist_ok=True)
    verify_record(PARENT/'completion_manifest.json')
    paths=[Path(__file__),ROOT/'docs/cardio_endpoint_concordance_plan_20261106.md',
        ROOT/'src/cardio_mechanism_system/endpoint_concordance.py',ROOT/'tests/cardio_system/test_endpoint_concordance.py',
        ROOT/'AGENTS.md',ROOT/'docs/cardio_cohort_gateway.md',CATALOG,
        Path('C:/Users/ChenMingJun/Desktop/心血管项目万全/心血管横向draft.docx'),
        PARENT/'completion_manifest.json',PARENT/'candidate_connection_cards.csv',
        ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/source_ledger.parquet',
        ROOT/'data/processed/cardio_connection_audit/connection_audit_20261105_v2/curated_genetic_facts.parquet',
        ROOT/'data/graphs/evidence_channels/channels_20261023/fold_0/human_complete/node_map.parquet',
        ROOT/'configs/cardio_simplified.yaml',ROOT/'scripts/run_cardio_candidate_specificity.py']
    paths += [ROOT/'data/graphs/evidence_channels/channels_20261023/fold_0/human_complete'/('A_'+n+'.npz') for n in
        ['hpo_hpo','hpo_gene','gene_hpo','gene_gene','gene_pathway','pathway_gene','pathway_pathway']]
    paths += [ROOT/'src/cardio_mechanism_system'/(n+'.py') for n in
        ['functional_transfer','translation_validation','functional_validation','source_repair','new_source_evaluation','io']]
    paths += [ROOT/'src/phenotype_network_v0/evaluation/cardio_optimization.py']
    paths += [RAW_E/('ldl_primary_table_S'+str(i)+'.xlsx') for i in [1,2]]
    paths += sorted(RAW_R.glob('pubchem_1671195_page_*.csv'))+[RAW_R/'pubchem_all_sids.json',RAW_R/'lucero_tables.pdf']
    paths += [RAW_T/'hamilton_table_S2.xlsx',RAW_T/'kraehling_primary.xlsx']
    paths += [RAW_R/n for n in ['goedeke2021_fulltext.xml','lucero2022_fulltext.xml']]+[RAW_T/'hamilton2023_fulltext.xml']
    specs=registry()
    for row in specs.itertuples(index=False):
        old=OLD_E if row.study_id=='Emmer2021' else OLD_R if row.study_role=='core_hepatic' else OLD_T
        paths += [old/(row.assay_id+'_measured.parquet')]
    for p in list(paths):
        receipt=Path(str(p)+'.receipt.json')
        if receipt.exists():
            r=json.loads(receipt.read_text(encoding='utf-8'))
            if file_hash(p)!=r['sha256']:raise ValueError('Raw receipt mismatch: '+str(p))
            paths.append(receipt)
    hashes={str(p.resolve()):file_hash(p) for p in paths}
    path=OUT/'protocol.json'
    if path.exists():
        if verify_record(path)['inputs']!=hashes:raise ValueError('Frozen inputs changed')
    else:
        write_json(path,{'inputs':hashes,'created_utc':datetime.now(timezone.utc).isoformat(),
            'existing_gene_outcomes_exposed':True,'new_independent_data_claim':False,
            'no_functional_evidence_in_graph':True,'runtime':runtime_versions(),
            'fixed_assays':specs.to_dict('records'),'new_joint_statistics_or_tuning':False})


def reconstruct() -> None:
    if done('reconstruct'):return
    catalog=pd.read_parquet(CATALOG);allfacts=[];audits=[];counts=[];checks=[];files=[]
    specs=registry().set_index('assay_id')

    def finish(assay:str,full:pd.DataFrame,selected:pd.DataFrame,old:Path,effect:str,*,source_row:str,source_symbol:str,
               fdr_dec:str|None=None,fdr_inc:str|None=None,hit:str|None=None,threshold:float=.05) -> None:
        previous=pd.read_parquet(old/(assay+'_measured.parquet'))
        a=selected.set_index('gene_id').sort_index();b=previous.set_index('gene_id').sort_index()
        if a.index.tolist()!=b.index.tolist():raise ValueError('Measured gene universe differs: '+assay)
        columns=[effect]+[v for v in [fdr_dec,fdr_inc,hit] if v is not None]
        for column in columns:
            if column not in b:raise ValueError('Prior numeric field unavailable: '+assay+'/'+column)
            if not np.allclose(pd.to_numeric(a[column]),pd.to_numeric(b[column]),rtol=1e-10,atol=1e-12):
                raise ValueError('Original endpoint values differ: '+assay+'/'+column)
        spec=specs.loc[assay]
        directions=endpoint_directions(pd.to_numeric(selected[effect]).to_numpy(float),binary_kind=spec.binary_kind,
            decrease_fdr=pd.to_numeric(selected[fdr_dec]).to_numpy(float) if fdr_dec else None,
            increase_fdr=pd.to_numeric(selected[fdr_inc]).to_numpy(float) if fdr_inc else None,
            hit=selected[hit].to_numpy() if hit else None,threshold=threshold)
        directions['gene_id']=selected.gene_id.to_numpy();directions['assay_id']=assay
        directions['source_row']=selected[source_row].to_numpy()
        directions['source_symbol']=selected[source_symbol].to_numpy()
        directions['source_page']=selected.source_page.to_numpy() if 'source_page' in selected else pd.NA
        directions['decrease_fdr']=pd.to_numeric(selected[fdr_dec]).to_numpy() if fdr_dec else np.nan
        directions['increase_fdr']=pd.to_numeric(selected[fdr_inc]).to_numpy() if fdr_inc else np.nan
        directions['author_hit']=pd.array(selected[hit].to_numpy(),dtype='boolean') if hit else pd.array(
            directions.detected_decrease|directions.detected_increase,dtype='boolean')
        directions['same_database_facts_not_independent_experiments']=True
        allfacts.append(directions)
        excluded=full.loc[~full.eligible_assay].copy();excluded['assay_id']=assay;audits.append(excluded)
        counts.append({'assay_id':assay,'input_rows':len(full),'output_eligible_genes':len(selected),
            'excluded_rows':len(excluded),'unresolved_identifiers':int(excluded.gene_id.isna().sum()),
            'row_accounting_passed':len(full)==len(selected)+len(excluded)})
        checks.append({'assay_id':assay,'historical_measured_universe_reproduced':True,
            'historical_endpoint_values_reproduced':True,'gene_count':len(selected),'checked_columns':columns})
        files.extend(save('reconstructed/'+assay,selected))
        LOGGER.info('endpoint_concordance reconstructed assay=%s genes=%s',assay,len(selected))

    for number,assay,sheet in [(1,'LDL_rich','LP-rich_gene'),(2,'LDL_depleted','LP-depl_gene')]:
        source=sheet_table(read_xlsx_sheet(RAW_E/('ldl_primary_table_S'+str(number)+'.xlsx'),sheet),{'id','neg|fdr','pos|fdr'})
        neg,pos=[pd.to_numeric(source[c],errors='coerce') for c in ['neg|fdr','pos|fdr']]
        source['numeric_valid']=np.isfinite(neg)&np.isfinite(pos)&neg.between(0,1)&pos.between(0,1)
        source['assay_hit']=pd.array(neg.lt(.05)|pos.lt(.05),dtype='boolean')
        source['numeric_exclusion']=np.where(source.numeric_valid,'','invalid_or_missing_assay_numeric')
        source.loc[~source.numeric_valid,'assay_hit']=pd.NA
        full,selected,_=remap_assay(source,catalog,'id')
        finish(assay,full,selected,OLD_E,'neg|lfc',source_row='source_excel_row',source_symbol='id',fdr_dec='neg|fdr',fdr_inc='pos|fdr')
    pages=[pd.read_csv(RAW_R/('pubchem_1671195_page_'+str(i).zfill(2)+'.csv'),dtype=str,keep_default_na=False) for i in range(5)]
    primary,controls,_=pubchem_primary_frames(pages)
    sids=json.loads((RAW_R/'pubchem_all_sids.json').read_text(encoding='utf-8'))['InformationList']['Information'][0]['SID']
    observed=pd.concat([primary,controls]).PUBCHEM_SID.astype(int)
    if len(observed)!=len(sids) or set(observed)!=set(sids):raise ValueError('Incomplete raw PubChem IDs')
    full,selected,_=map_functional_table(primary,catalog,symbol='Gene Symbol',ncbi_id='PUBCHEM_NCBI_GENE_ID')
    controls=controls.assign(gene_id=None,eligible_assay=False,exclusion_reason='Probe_control_or_unclassified')
    full=pd.concat([full,controls],ignore_index=True)
    finish('goedeke2021',full,selected,OLD_R,'effect',source_row='source_row',source_symbol='Gene Symbol',hit='author_hit')
    source,pdf_qc=parse_lucero_pdf(RAW_R/'lucero_tables.pdf')
    full,selected,_=map_functional_table(source,catalog,symbol='published_symbol')
    finish('lucero2022',full,selected,OLD_R,'effect',source_row='source_rank',source_symbol='published_symbol')
    path=OUT/'pdf_reextraction_qc.json';write_json(path,pdf_qc);files.append(path)
    source=sheet_table(read_xlsx_sheet(RAW_T/'hamilton_table_S2.xlsx','data'),{'id','type','17K library'})
    for assay in specs.loc[specs.study_id.eq('Hamilton2023')].index:
        prefix=assay.removeprefix('hamilton_')
        frame=source[['source_excel_row','id']].copy()
        frame['effect']=pd.to_numeric(source[prefix+'_lfc'],errors='coerce')
        frame['author_min_fdr']=pd.to_numeric(source[prefix+'_min_FDR'],errors='coerce')
        frame['numeric_valid']=np.isfinite(frame.effect)&np.isfinite(frame.author_min_fdr)&frame.author_min_fdr.between(0,1)
        frame['author_hit']=pd.array(np.where(frame.numeric_valid,frame.author_min_fdr.lt(.1),None),dtype='boolean')
        full,selected,_=map_functional_table(frame,catalog,symbol='id')
        finish(assay,full,selected,OLD_T,'effect',source_row='source_excel_row',source_symbol='id',hit='author_hit')
    frame=sheet_table(read_xlsx_sheet(RAW_T/'kraehling_primary.xlsx','GW siRNA screen'),{'Gene Symbol','Entrez Gene ID','RZ Spot Intensity 1'})
    values=frame[['RZ Spot Intensity '+str(i) for i in [1,2,3]]].apply(pd.to_numeric,errors='coerce')
    frame['effect']=values.mean(axis=1,skipna=False);frame['numeric_valid']=np.isfinite(values).all(axis=1)
    full,selected,_=map_functional_table(frame,catalog,symbol='Gene Symbol',ncbi_id='Entrez Gene ID')
    finish('kraehling_endothelial_primary',full,selected,OLD_T,'effect',source_row='source_excel_row',source_symbol='Gene Symbol')
    facts=pd.concat(allfacts,ignore_index=True);audit=pd.concat(audits,ignore_index=True)
    files+=save('endpoint_facts',facts)+save('source_exclusions',audit)+save('transformation_counts',pd.DataFrame(counts),csv_output=True)
    files+=save('reproduction_checks',pd.DataFrame(checks),csv_output=True)+save('assay_registry',specs.reset_index(),csv_output=True)
    checkpoint('reconstruct',files)


def integrate() -> None:
    if done('integrate'):return
    candidates=pd.read_csv(PARENT/'candidate_connection_cards.csv',dtype={'gene_id':str})
    facts=pd.read_parquet(PROC/'endpoint_facts.parquet');specs=registry()
    links=build_endpoint_links(candidates,facts,specs)
    summary,studies=summarize_endpoint_support(links)
    result=candidates.merge(summary.drop(columns=['validated_mechanism','independent_validation','global_module_gate_overridden']),
        on=['query','gene_id'],validate='one_to_one')
    result['genetic_internal_and_multistudy_LDL_support']=result.genetic_function_review_priority & result.multi_study_directional_detection
    result['complete_mechanism_evidence']=False
    fixed=pd.DataFrame([{'query':'lipid','gene_id':'3156','display_role':'focus'},
        {'query':'lipid','gene_id':'255738','display_role':'path_gene'},
        {'query':'lipid','gene_id':'3949','display_role':'known_control'},
        {'query':'urate','gene_id':'80222','display_role':'previous_exploratory_candidate'}])
    focus=fixed.merge(result,on=['query','gene_id'],validate='one_to_one')
    focus_effects=fixed.merge(links,on=['query','gene_id'],validate='one_to_many')
    symbols=result[['gene_id','symbol']].drop_duplicates()
    if symbols.gene_id.duplicated().any():raise ValueError('Ambiguous focus symbols')
    focus_effects=focus_effects.merge(symbols,on='gene_id',validate='many_to_one')
    ledger=pd.read_parquet(ROOT/'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/source_ledger.parquet')
    graph_pmids={p for xs in ledger.explicit_phenotype_pmids for p in xs}
    genetic=pd.read_parquet(ROOT/'data/processed/cardio_connection_audit/connection_audit_20261105_v2/curated_genetic_facts.parquet')
    source_audit=specs[['study_id','pmid','doi']].drop_duplicates()
    source_audit['explicit_graph_phenotype_PMID_overlap']=source_audit.pmid.isin(graph_pmids)
    source_audit['used_L2G_PMID_overlap']=source_audit.pmid.isin(set(genetic.pmid.astype(str)))
    source_audit['gene_association_study_metadata_complete']=False
    source_audit['HiPhive_and_L2G_training_overlap_excluded']=False
    source_audit['independent_validation']=False
    files=save('candidate_endpoint_links',links,csv_output=True)+save('candidate_study_support',studies,csv_output=True)
    files+=save('candidate_endpoint_cards',result,csv_output=True)+save('focus_endpoint_cards',focus,csv_output=True)
    files+=save('focus_condition_results',focus_effects,csv_output=True)+save('study_independence_audit',source_audit,csv_output=True)
    qc={'candidate_input_rows':len(candidates),'candidate_output_rows':len(result),'removed_candidates':0,
        'candidate_condition_links':len(links),'study_count':specs.study_id.nunique(),'condition_count':len(specs),
        'measured_gene_condition_facts':len(facts),'source_exclusion_rows':len(pd.read_parquet(PROC/'source_exclusions.parquet')),
        'multi_study_directional_query_gene_pairs':int(result.multi_study_directional_detection.sum()),
        'genetic_internal_and_multistudy_LDL_pairs':int(result.genetic_internal_and_multistudy_LDL_support.sum()),
        'validated_mechanisms':0,'new_independent_studies':0,'new_functional_data_added_to_graph':0,
        'clinical_accuracy_improved':False,'prior_candidate_gate_overridden':False}
    path=OUT/'integration_qc.json';write_json(path,qc);checkpoint('integrate',files+[path])


def report() -> None:
    if done('report'):return
    result=pd.read_parquet(PROC/'candidate_endpoint_cards.parquet')
    focus=pd.read_parquet(PROC/'focus_condition_results.parquet')
    qc=json.loads((OUT/'integration_qc.json').read_text(encoding='utf-8'))
    h=focus.loc[focus.gene_id.eq('3156')]
    lines=['# LDL功能一致性：本轮实际结果','',
        '本轮把已有的原始LDL摄取实验重新提取，核对完整测量背景，并把研究、条件、细胞和方向接入141个候选的证据卡。没有新增临床数据，也没有把旧材料说成新盲测。','',
        '## HMGCR现在的证据','',
        '| 研究与条件 | 原始读数 | 作者规则下的结论 |','|---|---|---|']
    for row in h.itertuples(index=False):
        if not row.measurement_available:continue
        if row.assay_id.startswith('LDL_'):
            value=f'负向FDR={row.decrease_fdr:.6g}；正向FDR={row.increase_fdr:.6g}'
        else:value=f'{row.effect:.4g}（{row.effect_scale}）'
        status={'increase':'检出增加摄取','decrease':'检出减少摄取','both_directions':'双方向检出',
            'measured_not_detected':'已测，未达到原命中规则','continuous_only_no_hit_definition':'仅连续读数，无合格二元命中阈值'}[row.detection_status]
        lines.append(f'| {row.study_id} / {row.condition} | {value} | {status} |')
    hcard=result.loc[result['query'].eq('lipid')&result.gene_id.eq('3156')].iloc[0]
    lines+=['',
        f'HMGCR在{hcard.core_studies_measured}项肝细胞主研究有测量，但只有{hcard.core_increase_detected_studies+hcard.core_decrease_detected_studies}项主研究按原定义检出；尚未达到至少两项主研究同方向检出的描述性要求。Emmer的两个条件算一项研究，Hamilton八个条件也只算一项辅助研究。','',
        'HMGCR的匹配LDL遗传L2G约0.8242和内部细胞程序响应继续保留。这两类证据不能补算成另一项LDL摄取实验；THP1程序响应和肝细胞摄取也不是同一细胞环境下完整机制的复现。','',
        '## 对照与完整候选结果','',
        '| 对象 | 主研究增加摄取检出数 | 主研究减少摄取检出数 | 多主研究同向检出 |','|---|---:|---:|---|']
    for gene in ['3156','255738','3949']:
        row=result.loc[result['query'].eq('lipid')&result.gene_id.eq(gene)].iloc[0]
        lines.append(f'| {row.symbol} | {row.core_increase_detected_studies} | {row.core_decrease_detected_studies} | {"有" if row.multi_study_directional_detection else "无"} |')
    lines+=['',
        f'共重建{qc["condition_count"]}个条件、{qc["study_count"]}项研究，得到{qc["measured_gene_condition_facts"]:,}条可用基因与条件事实；141候选全部生成{qc["candidate_condition_links"]:,}条链接。'
        f'同向多主研究检出的表型与基因组合有{qc["multi_study_directional_query_gene_pairs"]}个；同时具备前轮匹配遗传、内部功能和本轮多研究LDL检出支持的有{qc["genetic_internal_and_multistudy_LDL_pairs"]}个。'
        '这些是开发证据覆盖计数，不是准确率或独立验证数。','',
        '## 这轮实际改善','',
        '- 原XLSX、PubChem五页CSV及PDF首表重新提取，13个条件的可用基因总体和关键原读数逐项复现。PDF首表连续1–19,114行；HMGCR页的四个guide和报告均值已核对。',
        '- 研究级汇总先合并同论文条件，防止把培养条件、FACS分箱和生物重复当作独立研究。',
        '- 未测、排除、未达到命中规则、无二元定义及性状不匹配分别登记。Lucero连续分数没有被强行转成阳性/阴性。不同量纲不平均。',
        '- 尿酸和炎症查询不能借用LDL实验；联合查询仅匹配脂质一部分，不计协同。原针对性和模块门槛保留。','',
        '## 下一步应该聚焦什么','',
        '当前HMGCR可以作为已知血脂候选的复核对象，但还不能写成跨实验同终点验证成功。优先检查RNAi与完全敲除、培养条件以及细胞存活/靶向有效性等差别；原数据没有直接提供这些差异的因果解释，不能凭经验确定原因。LDLR对照的实际检出可帮助区分筛选整体失效与目标特异差异。','',
        '下一轮若训练或替换算法，应使用明确同终点、按研究隔离的开发/评价方案，并保留两种方向及未测状态。当前证据不支持为了HMGCR一项RNAi结果调整权重。肝细胞摄取与THP1功能模块之间仍缺同环境、同终点的连接。','',
        '项目继续符合draft的表型持续约束、细胞/模块、关键节点及真实路径、外部功能复核主线。私有数据入口docs/cardio_cohort_gateway.md已保留并核验；同人LDL-C/尿酸/hsCRP、组学与IVUS仍未临床验证。','',
        '## 文件与复算','',
        f'[重点候选证据卡]({(OUT/"focus_endpoint_cards.csv").as_posix()}) · [逐条件原读数]({(OUT/"focus_condition_results.csv").as_posix()}) · [全部141候选]({(OUT/"candidate_endpoint_cards.csv").as_posix()}) · [研究来源审计]({(OUT/"study_independence_audit.csv").as_posix()})','',
        '执行`.venv/python.exe -X utf8 scripts/run_cardio_endpoint_concordance.py`，中断后接续，完成后重复命令只读核验。测试回执和封存分别为pytest_receipt.json与completion_manifest.json。','',
        '方法解释：[Emmer2021](https://doi.org/10.1371/journal.pgen.1009285)、[Goedeke2021](https://doi.org/10.1038/s41467-021-26787-7)、[Lucero2022](https://doi.org/10.1016/j.jlr.2021.100160)、[Hamilton2023](https://doi.org/10.1016/j.xgen.2023.100304)、[Kraehling2016](https://doi.org/10.1038/ncomms13516)。实际读数来自上述论文已下载的完整原表。基因关联来源及HiPhive/L2G训练知识仍未完全排除重叠，未发现相同PMID不能证明独立。','']
    path=OUT/'summary_zh.md';path.write_text('\n'.join(lines),encoding='utf-8');checkpoint('report',[path])


def finish() -> None:
    receipt=OUT/'pytest_receipt.json'
    if receipt.exists():verify_record(receipt)
    else:
        path=OUT/'pytest_full.log'
        with path.open('w',encoding='utf-8') as stream:
            tested=subprocess.run([str(ROOT/'.venv/python.exe'),'-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT,
                stdout=stream,stderr=subprocess.STDOUT,timeout=1800)
        found=re.search(r'(\d+) passed',path.read_text(encoding='utf-8'))
        if tested.returncode or not found:raise RuntimeError('Full tests failed: '+str(path))
        write_json(receipt,{'tests_passed':int(found.group(1)),'exit_code':0,'command':'.venv/python.exe -m pytest -q -p no:cacheprovider',
            'outputs':{str(path.resolve()):file_hash(path)}})
    protocol=verify_record(OUT/'protocol.json')
    for stage in ['reconstruct','integrate','report']:
        if not done(stage):raise ValueError('Incomplete stage: '+stage)
    verify_record(PARENT/'completion_manifest.json')
    entry=ROOT/'CARDIO_ENDPOINT_CONCORDANCE_ENTRY.md'
    entry.write_text('# LDL功能终点一致性复核\n\n2026年11月6日，已完成。\n\n'
        f'[通俗结果]({(OUT/"summary_zh.md").as_posix()}) · [重点候选卡]({(OUT/"focus_endpoint_cards.csv").as_posix()})\n\n'
        '五研究十三条件完整重提取，141候选按研究、条件、性状和方向对齐。HMGCR遗传和内部功能证据仍在，'
        'LDL摄取只有一项主研究检出，不能写成跨研究验证成功；当前完整机制仍未通过。\n\n'
        '执行`.venv/python.exe -X utf8 scripts/run_cardio_endpoint_concordance.py`，封存后只读核验。\n',encoding='utf-8')
    current=ROOT/'CARDIO_CURRENT_ENTRY.md';text=current.read_text(encoding='utf-8')
    update=('2026-11-06 [LDL功能终点一致性复核完成](D:/projects/phenotype-network-v0/CARDIO_ENDPOINT_CONCORDANCE_ENTRY.md)：'
        '5研究13条件重提取和141候选完整衔接；HMGCR同终点支持的实际范围及缺口见最新报告。\n\n')
    if update not in text:current.write_text(text.replace('\n\n','\n\n'+update,1),encoding='utf-8')
    outputs={str(p.resolve()):file_hash(p) for folder in [OUT,PROC] for p in folder.rglob('*') if p.is_file() and p.name!='completion_manifest.json'}
    outputs[str(entry.resolve())]=file_hash(entry)
    seal=OUT/'completion_manifest.json';write_json(seal,{'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
        'inputs':protocol['inputs'],'outputs':outputs,'validated_mechanisms':0,'independent_validation':False,
        'new_blind_study':False,'automatic_default_replacement':False,'clinical_validation':False})
    verify_record(seal);LOGGER.info('endpoint_concordance complete outputs=%s',len(outputs))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--analysis-only',action='store_true');parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args();seal=OUT/'completion_manifest.json'
    if seal.exists():
        r=verify_record(seal);LOGGER.info('endpoint_concordance verified_read_only outputs=%s',len(r['outputs']));return
    if args.verify_only:raise ValueError('Endpoint concordance not complete')
    freeze();reconstruct();integrate();report()
    if not args.analysis_only:finish()


if __name__=='__main__':main()
