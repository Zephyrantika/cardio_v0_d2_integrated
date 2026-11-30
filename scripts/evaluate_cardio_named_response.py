"""Fixed target-holdout and response reproducibility tests in named cells."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=str(ROOT/'.venv/Library/bin')+os.pathsep+os.environ.get('PATH','')
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.full_program import target_folds
from cardio_mechanism_system.modular_pilot import save_json,digest_file
from run_cardio_trait_cells_mechanism import check_receipt
C=json.loads((ROOT/'configs/cardio_cell_identity.json').read_text(encoding='utf8'))
P,O=ROOT/C['processed'],ROOT/C['output']
LOGGER=logging.getLogger(__name__)


def save(name: str,frame: pd.DataFrame) -> Path:
    path=P/(name+'.parquet');path.parent.mkdir(parents=True,exist_ok=True);frame.to_parquet(path,index=False);return path


def repeatability(lanes: pd.DataFrame,programs: list[str]) -> list[Path]:
    records=[];aligned=[]
    def compare(a,b,collection,scope):
        common=sorted(set(a.index)&set(b.index),key=int)
        aa=a.loc[common,programs].to_numpy(float);bb=b.loc[common,programs].to_numpy(float)
        for j,program in enumerate(programs):
            av=aa[:,j];bv=bb[:,j];r=spearmanr(av,bv) if len(common)>=3 and np.ptp(av)>0 and np.ptp(bv)>0 else None
            records.append({'collection':collection,'scope':scope,'program_id':program,'targets':len(common),
                'spearman':float(r.statistic) if r is not None else None,'MSE':float(np.mean((av-bv)**2)) if len(common) else None,
                'sign_agreement':float(np.mean(np.sign(av)==np.sign(bv))) if len(common) else None,'new_biological_replication':False})
        for i,gene in enumerate(common):
            for j,program in enumerate(programs):aligned.append({'collection':collection,'scope':scope,'gene_id':gene,'program_id':program,'response_A':aa[i,j],'response_B':bb[i,j]})
    for collection,group in lanes.groupby('collection'):
        enough=group.groupby('gene_id').lane.nunique().ge(C['minimum_lanes_for_within_collection_replication'])
        group=group.loc[group.gene_id.isin(enough.index[enough])]
        a=group.loc[group.lane.mod(2).eq(1)].groupby('gene_id')[programs].mean()
        b=group.loc[group.lane.mod(2).eq(0)].groupby('gene_id')[programs].mean()
        compare(a,b,collection,'within_collection_odd_even_technical_lanes')
    by={collection:g.groupby('gene_id')[programs].mean() for collection,g in lanes.groupby('collection')}
    for group in ['2PMDox1','2PMDox2']:
        compare(by['11AMDox'],by[group],'11AMDox_vs_'+group,'different_collection_or_processing_not_biological_replicates')
    return [save('response_repeatability',pd.DataFrame(records)),save('response_repeatability_pairs',pd.DataFrame(aligned))]


def learning(lanes: pd.DataFrame,programs: list[str]) -> list[Path]:
    plaque=pd.read_parquet(P/'plaque_target_features.parquet').set_index('gene_id')
    controls=pd.read_parquet(P/'control_target_features.parquet').set_index('gene_id')
    responses={key:g.groupby('gene_id')[programs].mean() for key,g in lanes.groupby('collection')}
    targets=responses['11AMDox'].index
    audit=pd.DataFrame({'gene_id':sorted(targets,key=int)})
    audit['has_plaque_features']=audit.gene_id.isin(plaque.index)&audit.gene_id.map(plaque.abs().sum(axis=1)).fillna(0).gt(0)
    audit['has_control_features']=audit.gene_id.isin(controls.index)&audit.gene_id.map(controls.abs().sum(axis=1)).fillna(0).gt(0)
    audit['included']=audit.has_plaque_features&audit.has_control_features
    audit['reason']=np.where(audit.included,'included',np.where(~audit.has_plaque_features,'no_positive_plaque_feature','no_control_context_feature'))
    targets=audit.loc[audit.included,'gene_id'].tolist();files=[save('learning_target_domain_audit',audit)]
    if len(targets)<C['minimum_targets']:
        path=O/'learning_eligibility.json';save_json(path,{'status':'not_evaluable_insufficient_comparable_targets','targets':len(targets),'minimum_targets':C['minimum_targets']});return files+[path]
    folds=target_folds(targets,folds=C['folds'],seed=C['seed'])
    if folds.groupby('fold').size().min()<C['minimum_targets_per_fold']:raise ValueError('Too few held-out targets per fold')
    files +=[save('target_folds',folds)]
    y=responses['11AMDox'].loc[targets]
    features={'plaque_ridge':plaque.loc[targets].to_numpy(float),'control_context_ridge':controls.loc[targets].to_numpy(float)}
    for key,v in features.items():
        if not np.isfinite(v).all():raise ValueError('Nonfinite target features')
    assignment=pd.Series(targets).map(folds.set_index('gene_id').fold).to_numpy();predictions=[];audits=[]
    for fold in sorted(set(assignment)):
        test=assignment==fold;train=~test;train_y=y.to_numpy()[train];testgenes=np.array(targets)[test]
        fitted={'training_target_mean':None}
        for method,x in features.items():
            scaler=StandardScaler().fit(x[train]);model=Ridge(alpha=C['ridge_alpha']).fit(scaler.transform(x[train]),train_y)
            fitted[method]=(scaler,model)
        for collection,response in responses.items():
            common=[g for g in testgenes if g in response.index]
            if not common:continue
            positions=[targets.index(g) for g in common]
            for method,fit in fitted.items():
                output=np.tile(train_y.mean(axis=0),(len(common),1)) if fit is None else fit[1].predict(fit[0].transform(features[method][positions]))
                observed=response.loc[common,programs].to_numpy()
                for i,gene in enumerate(common):
                    for j,program in enumerate(programs):predictions.append({'gene_id':gene,'fold':int(fold),'collection':collection,'method':method,'program_id':program,'observed':float(observed[i,j]),'predicted':float(output[i,j])})
        audits.append({'fold':int(fold),'training_targets':int(train.sum()),'heldout_targets':int(test.sum()),'target_overlap':0,
            'training_response_collection':'11AMDox','late_collection_outcomes_used_to_fit':False,'scaler_fit_training_targets_only':True})
    pred=pd.DataFrame(predictions);files +=[save('out_of_fold_predictions',pred),save('fold_audit',pd.DataFrame(audits))]
    summary=[];perprogram=[];differences=[]
    for collection,group in pred.groupby('collection'):
        baseline=group.loc[group.method.eq('training_target_mean')]
        true=baseline.pivot(index='gene_id',columns='program_id',values='observed')[programs]
        denominator=float(np.square(true.to_numpy()-true.mean().to_numpy()).sum())
        errors={}
        for method,g in group.groupby('method'):
            predicted=g.pivot(index='gene_id',columns='program_id',values='predicted').loc[true.index,programs].to_numpy()
            square=np.square(predicted-true.to_numpy());errors[method]=square.mean(axis=1)
            summary.append({'collection':collection,'method':method,'targets':len(true),'programs':len(programs),'MSE':float(square.mean()),
                'pooled_R2':float(1-square.sum()/denominator) if denominator>0 else None,'control_adapted_same_study':True,'new_independent_validation':False})
            for j,program in enumerate(programs):
                den=float(np.square(true.iloc[:,j]-true.iloc[:,j].mean()).sum())
                perprogram.append({'collection':collection,'method':method,'program_id':program,'targets':len(true),'MSE':float(square[:,j].mean()),
                    'R2':float(1-square[:,j].sum()/den) if den>0 else None})
        for method in ['plaque_ridge','control_context_ridge']:
            delta=errors[method]-errors['training_target_mean'];rng=np.random.default_rng(C['seed'])
            boot=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(C['bootstrap_target_draws'])])
            interval=np.quantile(boot,[.0125,.9875])
            differences.append({'collection':collection,'method':method,'baseline':'training_target_mean','targets':len(true),
                'MSE_difference':float(delta.mean()),'relative_MSE_reduction':float(1-errors[method].mean()/errors['training_target_mean'].mean()),
                'difference_97_5_CI_low':float(interval[0]),'difference_97_5_CI_high':float(interval[1]),
                'passes_two_model_descriptive_interval':bool(interval[1]<0),'bootstrap_draws':len(boot),
                'primary_test':collection=='11AMDox','interval_scope':'target_bootstrap_two_models_Bonferroni_primary_only_not_gene_cluster_or_external_validation'})
    files +=[save('learning_metrics',pd.DataFrame(summary)),save('learning_program_metrics',pd.DataFrame(perprogram)),save('learning_paired_differences',pd.DataFrame(differences))]
    status=O/'learning_eligibility.json';save_json(status,{'status':'executed','targets':len(targets),'primary_collection':'11AMDox','quality_gate':'exploratory5_not_strict20'});files.append(status)
    LOGGER.info('learning executed fixed methods=%s targets=%d',C['models'],len(targets))
    return files


def main() -> None:
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O/'evaluation_complete.json'):return
    inputs=[Path(__file__),ROOT/'configs/cardio_cell_identity.json',ROOT/C['plan'],ROOT/'src/cardio_mechanism_system/full_program.py',
        P/'lane_target_responses.parquet',P/'control_target_features.parquet',P/'plaque_target_features.parquet']
    record={'inputs':{str(f.resolve()):digest_file(f) for f in inputs},'config':C,'hyperparameter_search':False,'study_previously_exposed':True}
    protocol=O/'evaluation_protocol.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8'))!=record:raise ValueError('Frozen evaluation changed')
    if not protocol.exists():save_json(protocol,record)
    lanes=pd.read_parquet(P/'lane_target_responses.parquet');programs=sorted(c for c in lanes if ':K10:P' in c and not c.startswith('unremoved_'))
    if len(programs)!=20:raise ValueError('Expected20 frozen independent program readouts')
    files=repeatability(lanes,programs)+learning(lanes,programs)
    save_json(O/'evaluation_complete.json',{'status':'complete','outputs':{str(f.resolve()):digest_file(f) for f in files},'default_replaced':False})


if __name__=='__main__':
    with threadpool_limits(limits=2):main()
