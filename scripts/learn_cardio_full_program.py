"""Run an explicitly separate aggregated-effect target-holdout experiment."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.full_program import target_folds,grouped_ridge
from cardio_mechanism_system.modular_pilot import digest_file,save_json
from run_cardio_trait_cells_mechanism import check_receipt

C=json.loads((ROOT/'configs/cardio_full_program.json').read_text(encoding='utf8'))
A=json.loads((ROOT/'configs/cardio_full_program_aggregate_learning.json').read_text(encoding='utf8'))
P,O,R=ROOT/C['processed'],ROOT/C['output'],ROOT/C['raw']
LOGGER=logging.getLogger(__name__)


def save(name: str,frame: pd.DataFrame) -> Path:
    path=P/'learning'/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(path,index=False);return path


def maps(catalog: pd.DataFrame) -> tuple[dict,dict]:
    primary={};aliases={}
    for r in catalog.itertuples():
        primary.setdefault(str(r.gene_symbol),set()).add(str(r.gene_id))
        for a in str(r.Synonyms).split('|'):
            if a and a!='-':aliases.setdefault(a,set()).add(str(r.gene_id))
    return primary,aliases


def map_one(label: str,primary: dict,aliases: dict) -> tuple[str | None,str]:
    options=primary.get(label,set())
    if len(options)==1:return next(iter(options)),'unique_current_symbol'
    if len(options)>1:return None,'ambiguous_current_symbol'
    options=aliases.get(label,set())
    if len(options)==1:return next(iter(options)),'unique_NCBI_alias'
    return None,'ambiguous_alias' if options else 'unmapped'


def source_audit() -> tuple[list[Path],dict]:
    usage=R/'GSE210681_2kG.library.usages.k_60.dt_0_2.consensus.txt.gz'
    guide=R/'GSE210681_Dialout_guides_per_CBC.txt.gz'
    ix=pd.read_csv(usage,sep='\t',usecols=[0]).iloc[:,0]
    g=pd.read_csv(guide,sep='\t',usecols=['gene_symbol','X10x_cbc','max_umi_ct','X2nd_place_umi_ct'])
    g['source_row']=np.arange(len(g))+2
    g['lane']=g.X10x_cbc.str.extract(r'-(\d+)$',expand=False).astype('Int64')
    g['explicit_control']=g.gene_symbol.isin(['safe-targeting','negative-control'])
    g['guide_singlet']=g.max_umi_ct.ge(4)&g.X2nd_place_umi_ct.le(g.max_umi_ct*.25)
    g['cell_identity_join_available']=False
    counts=g.groupby(['lane','guide_singlet','explicit_control'],dropna=False).size().rename('cells').reset_index()
    info={'usage_cells':len(ix),'usage_index_is_sequential_number':bool(np.array_equal(ix.to_numpy(),np.arange(len(ix)))),
        'guide_rows':len(g),'guide_singlets':int(g.guide_singlet.sum()),'guide_CBC_unique':not bool(g.X10x_cbc.duplicated().any()),
        'cell_lane_branch':'not_evaluable_missing_reliable_cell_identifier_join','positional_join_performed':False,
        'same_lane_response_computed':False,'lane_replicability_evaluated':False,
        'reason':'Numeric usage rows cannot identify their guide CBC; counts differ; no author barcode mapping in bounded processed files',
        'raw_RDS_bytes':1400000000,'raw_RDS_exceeds_fixed_asset_budget':True,
        'author_code_uses':'full_cell_barcode_not_numeric_row_position',
        'State_status':'not_run_no_compatible_cell_gene_counts_and_identity_for_this_branch'}
    files=[save('guide_cell_audit',g),save('guide_lane_counts',counts)]
    z=zipfile.ZipFile(R/A['author_code_archive'])
    for base in ['MAST_DE_Topics.R','MAST_DE_Topics_gatherGroups.R','MAST_model_formulas.txt']:
        name=next(n for n in z.namelist() if n.endswith('/'+base));path=P/'learning/author_code'/base
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name));files.append(path)
    path=O/'perturbation_source_audit.json';save_json(path,info);files.append(path)
    return files,info


def fit_effects() -> list[Path]:
    x=pd.read_csv(R/A['response_file'],sep='\t')
    if x.duplicated(['ProgramID','Perturbation']).any() or set(x.ProgramID)!={f'K60_{i}' for i in range(1,61)}:
        raise ValueError('Unexpected effect table program-target identifiers')
    labels=sorted(x.Perturbation.unique())
    cat=pd.read_parquet(ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    primary,aliases=maps(cat)
    audit=pd.DataFrame([{'source_target':s,'gene_id':map_one(s,primary,aliases)[0],
        'mapping_status':map_one(s,primary,aliases)[1]} for s in labels])
    wide=x.pivot(index='Perturbation',columns='ProgramID',values='log2FC')
    finite=pd.Series(np.isfinite(wide.to_numpy()).all(axis=1),index=wide.index)
    audit['finite_complete_60_effects']=audit.source_target.map(finite)
    audit['duplicate_canonical_target']=audit.gene_id.notna()&audit.gene_id.duplicated(keep=False)
    w=pd.read_parquet(P/'full_gene_weights.parquet')
    features=w.pivot(index='gene_id',columns='program_id',values='raw_program_score').fillna(0)
    audit['has_frozen_feature']=audit.gene_id.isin(features.index)
    audit['included']=audit.gene_id.notna()&~audit.duplicate_canonical_target&audit.finite_complete_60_effects&audit.has_frozen_feature
    audit['reason']=np.select([audit.gene_id.isna(),audit.duplicate_canonical_target,~audit.finite_complete_60_effects,~audit.has_frozen_feature],
        ['unmapped_or_ambiguous','duplicate_canonical_target','incomplete_or_nonfinite_program_effect','no_positive_frozen_feature'],default='included')
    paths=[save('target_mapping_audit',audit)]
    accepted=audit.loc[audit.included].sort_values('gene_id',key=lambda s:s.astype(int))
    if len(accepted)<A['minimum_targets']:raise ValueError('Insufficient targets for aggregate branch')
    response=wide.loc[accepted.source_target].copy();response.index=accepted.gene_id.to_numpy();response.index.name='gene_id'
    features=features.loc[response.index].copy();features.index.name='gene_id'
    folds=target_folds(response.index.tolist(),folds=A['folds'],seed=A['seed'])
    if folds.groupby('fold').size().min()<A['minimum_targets_per_fold']:raise ValueError('Insufficient targets per fold')
    paths +=[save('target_features',features.reset_index()),save('target_responses',response.reset_index()),save('target_folds',folds)]
    save_json(O/'aggregate_task_pre_fit.json',{'source_effect_rows':len(x),'source_targets':len(audit),'source_programs':wide.shape[1],
        'source_nonfinite_effect_rows':int((~np.isfinite(x.log2FC)).sum()),'included_targets':len(accepted),'predictors':features.shape[1],
        'mapping_status_counts':audit.mapping_status.value_counts().to_dict(),'exclusion_reason_counts':audit.reason.value_counts().to_dict(),
        'fold_sizes':{str(k):int(v) for k,v in folds.groupby('fold').size().items()},
        'input_files':{str(p.resolve()):digest_file(p) for p in paths},'p_values_used_to_select_labels':False})
    predictions,fold_audit=grouped_ridge(features,response,folds,alpha=A['ridge_alpha'])
    paths +=[save('out_of_fold_predictions',predictions),save('fold_audit',fold_audit)]
    Y=response.to_numpy(float);denom=float(np.square(Y-Y.mean(axis=0)).sum());summary=[];programs=[];errors={}
    for method in A['models']:
        pred=predictions.loc[predictions.method.eq(method)].pivot(index='gene_id',columns='program_id',values='predicted').loc[response.index,response.columns].to_numpy()
        square=np.square(pred-Y);errors[method]=square.mean(axis=1)
        summary.append({'method':method,'targets':len(Y),'programs':Y.shape[1],'MSE':float(square.mean()),
            'pooled_R2':float(1-square.sum()/denom),'R2_denominator':'sum_within_program_total_squared_deviation',
            'independent_unit':'canonical_target_gene','new_independent_validation':False})
        for j,program in enumerate(response.columns):
            var=float(np.square(Y[:,j]-Y[:,j].mean()).sum())
            programs.append({'method':method,'program_id':program,'targets':len(Y),'MSE':float(square[:,j].mean()),
                'R2':float(1-square[:,j].sum()/var) if var>0 else None})
    delta=errors['ridge']-errors['training_target_mean'];rng=np.random.default_rng(A['seed'])
    boot=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(A['bootstrap_target_draws'])])
    relative=1-errors['ridge'].mean()/errors['training_target_mean'].mean()
    result={'branch':A['branch'],'status':'executed','models':summary,'MSE_difference_ridge_minus_mean':float(delta.mean()),
        'difference_95CI':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_draws':len(boot),
        'relative_MSE_reduction':float(relative),'beats_mean_with_negative_difference_interval':bool(np.quantile(boot,.975)<0),
        'scale_fitted_on_training_only':True,'target_group_overlap':0,'representation_trained_on_all_output_study_cells':True,
        'author_effects_not_our_lane_means':True,'development_exploratory_only':True,'new_blind_validation':False,
        'clinical_prediction_accuracy':None,'default_algorithm_replaced':False}
    path=O/'aggregate_learning_results.json';save_json(path,result);paths.append(path)
    paths +=[save('learning_metrics',pd.DataFrame(summary)),save('learning_program_metrics',pd.DataFrame(programs)),
        save('paired_target_errors',pd.DataFrame({'gene_id':response.index,'baseline_MSE':errors['training_target_mean'],'ridge_MSE':errors['ridge'],'difference':delta}))]
    LOGGER.info('aggregate target learning targets=%d relative_MSE_reduction=%.6f CI=%s',len(Y),relative,result['difference_95CI'])
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O/'conditional_learning_complete.json'):return
    inputs=[Path(__file__),ROOT/'configs/cardio_full_program_aggregate_learning.json',ROOT/A['plan_extension'],
        ROOT/'src/cardio_mechanism_system/full_program.py',P/'full_gene_weights.parquet',
        ROOT/'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet']
    inputs += [R/name for name in C['public_perturbation']['files'] if (R/name).exists()]
    inputs += [R/A['response_file'],R/A['author_code_archive']]
    for p in inputs:
        if not p.is_file():raise ValueError('Missing aggregate experiment input: '+str(p))
    record={'inputs':{str(p.resolve()):digest_file(p) for p in inputs},'settings':A,
        'source_structure_and_finiteness_inspected_before_freeze':True,'study_previously_exposed':True}
    protocol=O/'aggregate_learning_protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Aggregate learning inputs changed')
    if not protocol.exists():save_json(protocol,record)
    files,source=source_audit();files+=fit_effects()
    files += [O/'aggregate_task_pre_fit.json']
    save_json(O/'conditional_learning_complete.json',{'status':'complete','outputs':{str(p.resolve()):digest_file(p) for p in files},
        'cell_lane_branch':source['cell_lane_branch'],'aggregate_branch':'executed','State':'not_run_input_incompatible'})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
