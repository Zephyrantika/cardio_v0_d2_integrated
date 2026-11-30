"""Execute six frozen pipelines with inner preprocessing refitted from raw features."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
CONFIG = ROOT / 'configs/cardio_targeted_optimization.json'
C = json.loads(CONFIG.read_text(encoding='utf8'))
sys.path.insert(0, str(ROOT / C['external'] / 'runtime'))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import align_feature_table, digest_file, save_json, prediction_metrics, paired_bootstrap_difference
from cardio_mechanism_system.targeted_prediction import PredictionInputs, training_features, fit_probabilities, select_parameter


def run() -> None:
    """Register before evaluation and resume only from hashed completed folds."""
    out, proc, parent = [ROOT / C[k] for k in ['output', 'processed', 'parent_pilot']]
    out.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    logger = configure_logger()
    files = [CONFIG, Path(__file__), ROOT/'src/cardio_mechanism_system/targeted_prediction.py',
             ROOT/C['parent_bulkformer_seal'], ROOT/C['private_gateway'], Path(C['draft']),
             parent/'pesa_log_cpm.parquet', parent/'folds.parquet',
             ROOT/C['parent_bulkformer']/'bulkformer_features.parquet',
             ROOT/C['parent_cohort']/'cohort/pesa_covariates.parquet',
             ROOT/C['parent_cohort']/'analysis/frozen_module_membership.parquet']
    files += list((ROOT/C['external']/'runtime/mord').glob('*.py'))
    inputs = {str(p.resolve()): digest_file(p) for p in files}
    protocol = out/'prediction_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
            raise ValueError('Registered prediction implementation or inputs changed')
    else:
        parent_seal = json.loads((ROOT/C['parent_bulkformer_seal']).read_text(encoding='utf8'))
        for role in ['inputs', 'outputs']:
            for name, expected in parent_seal[role].items():
                if digest_file(Path(name)) != expected:
                    raise ValueError('Historical sealed file changed: '+name)
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'config': C, 'scope': 'already_exposed_development_nested_CV',
            'pretraining_overlap_unresolved': True, 'scientific_defaults_replaced': False})
    complete = out/'prediction_complete.json'
    if complete.exists():
        for p, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(p)) != sha: raise ValueError('Completed prediction output changed')
        return
    folds = pd.read_parquet(parent/'folds.parquet')
    ids = folds.sample_id.tolist()
    expr = align_feature_table(pd.read_parquet(parent/'pesa_log_cpm.parquet'), ids).set_index('sample_id')
    emb = align_feature_table(pd.read_parquet(ROOT/C['parent_bulkformer']/'bulkformer_features.parquet'), ids).drop(columns='sample_id').to_numpy(float)
    cov = align_feature_table(pd.read_parquet(ROOT/C['parent_cohort']/'cohort/pesa_covariates.parquet'), ids)
    membership = pd.read_parquet(ROOT/C['parent_cohort']/'analysis/frozen_module_membership.parquet')
    membership = membership.loc[membership.passes_graph_and_seed_gate].copy()
    membership['module_key'] = membership.branch+':'+membership.module_id
    data = PredictionInputs(expr, emb, np.column_stack([cov.age.to_numpy(float), cov.sex.eq('Male').astype(float)]), membership)
    y = folds.label.to_numpy(int)
    pc = C['prediction']
    fold_outputs = []
    for outer in sorted(folds.fold.unique()):
        folder = proc/'prediction'/f'fold{outer}'
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder/'receipt.json'
        if receipt.exists():
            for name, sha in json.loads(receipt.read_text(encoding='utf8')).items():
                if digest_file(Path(name)) != sha: raise ValueError('Prediction fold cache changed')
            fold_outputs.extend(folder.glob('*.parquet'))
            continue
        started = time.monotonic()
        train, test = np.flatnonzero(folds.fold.ne(outer)), np.flatnonzero(folds.fold.eq(outer))
        splitter = StratifiedGroupKFold(n_splits=pc['inner_folds'], shuffle=True, random_state=C['seed']+int(outer))
        inner = list(splitter.split(np.zeros((len(train),1)), y[train], folds.subject_id.iloc[train]))
        inner_prob = {(a['name'],float(p)): np.full((len(train),4),np.nan) for a in pc['arms']
                      for p in pc['logistic_C' if a['head']=='L2' else 'ordinal_alpha']}
        audit, fit_audit = [], []
        for number, (itr, ite) in enumerate(inner):
            features, record = training_features(data,train[itr],train[ite],components=pc['pca_components'],seed=C['seed'])
            record.update(outer_fold=int(outer),inner_fold=number)
            audit.append(record)
            for a in pc['arms']:
                for parameter in pc['logistic_C' if a['head']=='L2' else 'ordinal_alpha']:
                    probability, fa = fit_probabilities(*[features[a['features']][0], y[train[itr]], features[a['features']][1]],
                        head=a['head'],parameter=parameter,seed=C['seed'])
                    inner_prob[(a['name'],parameter)][ite] = probability
                    fit_audit.append({'outer_fold':int(outer),'inner_fold':number,'arm':a['name'],'parameter':parameter,**fa})
        outer_features, record = training_features(data,train,test,components=pc['pca_components'],seed=C['seed'])
        record.update(outer_fold=int(outer),inner_fold=-1)
        audit.append(record)
        rows, metrics, selections = [], [], []
        for a in pc['arms']:
            params = pc['logistic_C' if a['head']=='L2' else 'ordinal_alpha']
            scores = [prediction_metrics(y[train],inner_prob[(a['name'],p)])['balanced_accuracy'] for p in params]
            chosen = params[select_parameter(scores)]
            selections.extend({'outer_fold':int(outer),'arm':a['name'],'parameter':p,'inner_balanced_accuracy':score,'selected':p==chosen} for p,score in zip(params,scores))
            probability, fa = fit_probabilities(outer_features[a['features']][0],y[train],outer_features[a['features']][1],head=a['head'],parameter=chosen,seed=C['seed'])
            fit_audit.append({'outer_fold':int(outer),'inner_fold':-1,'arm':a['name'],'parameter':chosen,**fa})
            metrics.append({'fold':int(outer),'arm':a['name'],'parameter':chosen,**prediction_metrics(y[test],probability)})
            for j, ix in enumerate(test):
                rows.append({'sample_id':ids[ix],'label':int(y[ix]),'fold':int(outer),'arm':a['name'],**{f'p{k}':float(probability[j,k]) for k in range(4)}})
        for name, records in [('oof',rows),('metrics',metrics),('selection',selections)]:
            pd.DataFrame(records).to_parquet(folder/(name+'.parquet'),index=False)
        save_json(folder/'preprocessing_audit.json',audit)
        save_json(folder/'fit_audit.json',fit_audit)
        save_json(receipt,{str(p.resolve()):digest_file(p) for p in folder.glob('*') if p!=receipt})
        fold_outputs.extend(folder.glob('*.parquet'))
        logger.info(json.dumps({'event':'nested_fold_complete','fold':int(outer),'seconds':time.monotonic()-started,'scores':metrics}))
    pred=pd.concat([pd.read_parquet(proc/'prediction'/f'fold{f}'/'oof.parquet') for f in sorted(folds.fold.unique())],ignore_index=True)
    pred.to_parquet(proc/'prediction/oof_predictions.parquet',index=False)
    table,probs=[],{}
    for name,group in pred.groupby('arm',sort=True):
        aligned=align_feature_table(group,ids)
        p=aligned[['p0','p1','p2','p3']].to_numpy()
        probs[name]=p
        table.append({'arm':name,'n':len(aligned),**prediction_metrics(y,p),**{f'recall_class{k}':float((p.argmax(1)[y==k]==k).mean()) for k in range(4)}})
    pd.DataFrame(table).to_parquet(proc/'prediction/overall_metrics.parquet',index=False)
    differences=[]
    for name,p in probs.items():
        for ref in ['age_sex_L2','expression32_L2']:
            if name==ref: continue
            d=paired_bootstrap_difference(y,p,probs[ref],seed=C['seed'])
            differences.append({'arm':name,'reference':ref,'difference':d['balanced_accuracy_difference'],'ci_low':d['ci_95'][0],'ci_high':d['ci_95'][1],'scope':d['scope']})
    pd.DataFrame(differences).to_parquet(proc/'prediction/paired_differences.parquet',index=False)
    files=list((proc/'prediction').rglob('*'))
    save_json(complete,{'status':'complete','scope':pc['scope'],'metrics':table,'outputs':{str(p.resolve()):digest_file(p) for p in files if p.is_file()}})
    logger.info('six_nested_prediction_arms_complete')


if __name__=='__main__':
    with threadpool_limits(limits=4): run()
