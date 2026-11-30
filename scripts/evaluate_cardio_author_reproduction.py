"""Audit actual MAST output, repeatability and links to frozen mechanism modules."""
from __future__ import annotations
import json
import logging
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from cardio_mechanism_system.modular_pilot import save_json,digest_file


def bh(values: pd.Series) -> pd.Series:
    a=values.to_numpy(dtype=float);out=np.full(len(a),np.nan);valid=np.flatnonzero(np.isfinite(a))
    if len(valid):
        order=valid[np.argsort(a[valid],kind='stable')]
        q=np.minimum.accumulate((a[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1]
        out[order]=np.minimum(q,1)
    return pd.Series(out,index=values.index)


def correlation(a: np.ndarray,b: np.ndarray) -> float:
    finite=np.isfinite(a)&np.isfinite(b)
    if finite.sum()<3 or np.std(a[finite])<1e-12 or np.std(b[finite])<1e-12:return np.nan
    return float(spearmanr(a[finite],b[finite]).statistic)


def main() -> None:
    c=json.loads((ROOT/'configs/cardio_author_reproduction.json').read_text(encoding='utf8'))
    p,o,parent,named,raw=[ROOT/c[k] for k in ['processed','output','parent_processed','named_processed','prior_raw']]
    targets=pd.read_csv(p/'mast_targets.tsv',sep='\t').target
    chunks=sorted((o/'mast_chunks').glob('*.tsv'))
    if len(chunks)!=len(targets):raise ValueError(f'MAST incomplete: {len(chunks)}/{len(targets)}')
    results=pd.concat([pd.read_csv(f,sep='\t') for f in chunks],ignore_index=True)
    if results.duplicated(['target','split','program_id']).any():raise ValueError('Duplicate MAST output')
    for split,g in results.groupby('split'):
        results.loc[g.index,'experiment_FDR']=bh(g.p_value)
    results['within_target_FDR']=results.groupby(['split','target']).p_value.transform(bh)
    results.to_parquet(p/'MAST_all_results.parquet',index=False)
    allfit=results.loc[results.split.eq('all')].copy()
    annotations=pd.read_parquet(p/'program_annotations.parquet')
    allfit=allfit.merge(annotations[['program_id','CuratedLabel','ProgramCategoryLabel','author_batch_program']],on='program_id',validate='many_to_one')
    if len(allfit)!=60*len(targets):raise ValueError('Missing primary target/program rows')
    source=pd.read_csv(raw/'GSE210681_Table.S2.X.AllMASTStatisticalTestResults_cache.txt.gz',sep='\t')
    source=source.rename(columns={'PerturbationOriginalName':'target','ProgramID':'program_id','log2FC':'author_log2FC','ExperimentWideFDR':'author_experiment_FDR'})
    comparison=allfit.merge(source[['target','program_id','author_log2FC','author_experiment_FDR']],on=['target','program_id'],how='outer',indicator=True)
    comparison.to_parquet(p/'published_effect_comparison.parquet',index=False)
    source_match=comparison.loc[comparison._merge.eq('both')]
    pertarget=[]
    for target,g in source_match.groupby('target'):
        valid=np.isfinite(g.log2FC)&np.isfinite(g.author_log2FC)
        pertarget.append({'target':target,'finite_programs':int(valid.sum()),'effect_spearman':correlation(g.log2FC.to_numpy(),g.author_log2FC.to_numpy()),
                          'effect_RMSE':float(np.sqrt(np.mean((g.loc[valid,'log2FC']-g.loc[valid,'author_log2FC'])**2))) if valid.any() else np.nan})
    pt=pd.DataFrame(pertarget);pt.to_parquet(p/'published_target_reproducibility.parquet',index=False)
    repeat=results.pivot(index=['target','program_id'],columns='split',values='log2FC').reset_index()
    repeated=[]
    for target,g in repeat.groupby('target'):
        a,b=g.odd.to_numpy(),g.even.to_numpy();valid=np.isfinite(a)&np.isfinite(b)
        repeated.append({'target':target,'finite_programs':int(valid.sum()),'odd_even_spearman':correlation(a,b),
                         'direction_agreement':float(np.mean(np.sign(a[valid])==np.sign(b[valid]))) if valid.any() else np.nan})
    rt=pd.DataFrame(repeated);rt.to_parquet(p/'target_repeatability.parquet',index=False)
    pr=[]
    for program,g in repeat.groupby('program_id'):
        pr.append({'program_id':program,'odd_even_spearman':correlation(g.odd.to_numpy(),g.even.to_numpy()),'targets':int((np.isfinite(g.odd)&np.isfinite(g.even)).sum())})
    pd.DataFrame(pr).to_parquet(p/'program_repeatability.parquet',index=False)
    repeat.to_parquet(p/'repeatability_pairs.parquet',index=False)
    null=pd.read_csv(o/'control_null.tsv',sep='\t');null['FDR']=bh(null.p_value);null.to_parquet(p/'control_null.parquet',index=False)
    cells=pd.read_parquet(named/'cell_identity_audit.parquet')
    mapping=cells[['source_target','gene_id']].dropna().drop_duplicates()
    mapping['target']=mapping.source_target.str.replace('CSNK2B-and-CSNK2B','CSNK2B',regex=False).str.replace('-TSS2','',regex=False)
    mapping=mapping.loc[~mapping.target.str.contains('-and-|_multiTarget|Enhancer',regex=True)]
    mapping=mapping.groupby('target').gene_id.agg(lambda s:sorted(set(s)))
    map_df=mapping.reset_index();map_df['unique_mapping']=map_df.gene_id.map(len).eq(1)
    map_df['gene_id']=map_df.gene_id.map(lambda x:x[0] if len(x)==1 else None)
    map_df.to_parquet(p/'downstream_target_mapping_audit.parquet',index=False)
    mapped=allfit.merge(map_df.loc[map_df.unique_mapping,['target','gene_id']],on='target',how='inner',validate='many_to_one')
    modules=pd.read_parquet(parent/'all_modules.parquet')
    mg=modules[['module_key','query','method','gene_ids','passes_phenotype_gate']].explode('gene_ids').rename(columns={'gene_ids':'gene_id'})
    links=mg.merge(mapped,on='gene_id',how='inner')
    links['external_functional_support']=links.experiment_FDR.lt(c['fdr'])&links.status.eq('ok')&~links.author_batch_program
    links['evidence_role']='same_study_public_functional_support_not_independent_validation_or_graph_training'
    links['validated_mechanism']=False
    links.to_parquet(p/'module_program_perturbation_links.parquet',index=False)
    summaries=[]
    for _,m in modules.iterrows():
        g=links.loc[links.module_key.eq(m.module_key)];hits=g.loc[g.external_functional_support]
        summaries.append({'module_key':m.module_key,'query':m.query,'method':m.method,'total_module_genes':len(m.gene_ids),
            'measured_unique_genes':g.gene_id.nunique(),'genes_with_experiment_FDR_support':hits.gene_id.nunique(),
            'author_programs_with_support':hits.program_id.nunique(),'passes_phenotype_gate':bool(m.passes_phenotype_gate),'validated_mechanism':False})
    ms=pd.DataFrame(summaries);ms.to_parquet(p/'module_functional_coverage.parquet',index=False)
    cards=pd.read_parquet(parent/'node_cards.parquet')
    cards.merge(mapped,on='gene_id',how='inner').to_parquet(p/'node_card_perturbation_links.parquet',index=False)
    paths=pd.read_parquet(parent/'actual_paths.parquet')
    paths.merge(mapped,on='gene_id',how='inner').to_parquet(p/'actual_path_perturbation_links.parquet',index=False)
    pc=allfit.loc[allfit.target.eq(c['positive_control']['target'])&allfit.program_id.eq(c['positive_control']['program_id'])]
    sourcepc=source.loc[source.target.eq(c['positive_control']['target'])&source.program_id.eq(c['positive_control']['program_id'])]
    positive={k:None for k in ['log2FC','p_value','experiment_FDR','within_target_FDR']}
    if len(pc)==1:
        positive.update({k:float(pc.iloc[0][k]) if np.isfinite(pc.iloc[0][k]) else None for k in positive})
    positive.update({'direction_reproduced':positive['log2FC'] is not None and positive['log2FC']<0,
                     'author_log2FC':float(sourcepc.iloc[0].author_log2FC) if len(sourcepc) else None,'previously_exposed':True})
    def median(s: pd.Series):return float(s.median()) if np.isfinite(s.to_numpy()).any() else None
    audit={'targets_attempted':len(targets),'primary_rows':len(allfit),'primary_finite_rows':int(allfit.status.eq('ok').sum()),
        'primary_status':allfit.status.value_counts().to_dict(),'significant_target_program_pairs_experiment_FDR':int(allfit.experiment_FDR.lt(c['fdr']).sum()),
        'targets_with_experiment_FDR_support':int(allfit.loc[allfit.experiment_FDR.lt(c['fdr']),'target'].nunique()),
        'biological_target_program_pairs_FDR':int((allfit.experiment_FDR.lt(c['fdr'])&~allfit.author_batch_program).sum()),
        'author_batch_programs_excluded_from_module_support':int(annotations.author_batch_program.sum()),
        'published_matched_target_program_pairs':len(source_match),'published_target_median_spearman':median(pt.effect_spearman),
        'odd_even_target_median_spearman':median(rt.odd_even_spearman),'odd_even_target_median_direction_agreement':median(rt.direction_agreement),
        'control_null_significant_programs_FDR':int(null.FDR.lt(c['fdr']).sum()),'control_null_nonfinite':int((~null.status.eq('ok')).sum()),
        'positive_control_MAP2K5_K60_15':positive,'modules':len(ms),'modules_with_measured_gene':int(ms.measured_unique_genes.gt(0).sum()),
        'modules_with_functional_support':int(ms.genes_with_experiment_FDR_support.gt(0).sum()),
        'all_modules_still_fail_phenotype_gate':bool((~ms.passes_phenotype_gate).all()),'validated_mechanisms':0,
        'default_replaced':False,'MAST_is_actual_R_package':True,'patient_or_causal_validation':False}
    save_json(o/'scientific_audit.json',audit)
    rows=[('作者60程序：目标效应一致性',audit['published_target_median_spearman'],'同研究开发复现，与预测精度不同'),
          ('作者60程序：奇偶lane一致性',audit['odd_even_target_median_spearman'],'每目标60程序Spearman中位数'),
          ('作者60程序：奇偶lane方向一致率',audit['odd_even_target_median_direction_agreement'],'内部拆分，不能当独立患者验证'),
          ('对照空比较：FDR<0.05程序数',audit['control_null_significant_programs_FDR'],'共60程序，单次空比较'),
          ('仍通过完整机制验收的模块数',0,'此前表型针对性门槛未通过')]
    pd.DataFrame(rows,columns=['comparison','value','interpretation']).to_csv(o/'method_comparison.csv',index=False,encoding='utf-8-sig')
    files=list(p.glob('*.parquet'))+[o/'scientific_audit.json',o/'method_comparison.csv']
    save_json(o/'evaluation_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in files}})
    logging.info('Author reproduction evaluation: %s',audit)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s');main()
