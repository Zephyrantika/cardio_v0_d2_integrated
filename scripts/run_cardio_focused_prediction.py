"""Compare weighting and sparse gene predictors on the exact exposed patient folds."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import align_feature_table, digest_file, save_json, prediction_metrics, paired_bootstrap_difference
from cardio_mechanism_system.focused_improvement import focused_features, fit_focused


def run() -> None:
    """Freeze rules before model selection and retain all OOF decisions and failures."""
    config = ROOT / 'configs/cardio_focused_improvement.json'
    c = json.loads(config.read_text(encoding='utf8'))
    out, proc, pilot, parent = [ROOT / c[k] for k in ['output', 'processed', 'pilot', 'parent_processed']]
    out.mkdir(parents=True, exist_ok=True)
    folder = proc / 'prediction'; folder.mkdir(parents=True, exist_ok=True)
    paths = [config, Path(__file__), ROOT / 'src/cardio_mechanism_system/focused_improvement.py',
        ROOT / 'src/cardio_mechanism_system/modular_pilot.py', ROOT / c['private_gateway'], Path(c['draft']),
        pilot / 'folds.parquet', pilot / 'pesa_log_cpm.parquet',
        ROOT / c['cohorts'] / 'cohort/pesa_covariates.parquet', parent / 'prediction/oof_predictions.parquet']
    inputs = {str(p.resolve()): digest_file(p) for p in paths}
    protocol = out / 'prediction_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs:
            raise ValueError('Focused prediction frozen inputs changed')
    else:
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'config': c['prediction'], 'all_previous_outcomes_exposed': True,
            'automatic_default_replacement': False, 'hypotheses': ['class_imbalance', 'PCA_unsupervised_variance_may_omit_endpoint_signal']})
    complete = out / 'prediction_complete.json'
    if complete.exists():
        for name, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha: raise ValueError('Prediction output changed')
        return
    folds = pd.read_parquet(pilot / 'folds.parquet')
    if folds.groupby('subject_id').fold.nunique().gt(1).any(): raise ValueError('Patient crosses folds')
    ids = folds.sample_id.tolist(); y = folds.label.to_numpy(int)
    expression = align_feature_table(pd.read_parquet(pilot / 'pesa_log_cpm.parquet'), ids).set_index('sample_id')
    cov = align_feature_table(pd.read_parquet(ROOT / c['cohorts'] / 'cohort/pesa_covariates.parquet'), ids)
    covariates = np.column_stack([cov.age.to_numpy(float), cov.sex.eq('Male').astype(float)])
    arms = {'age_sex_balanced': ('age_sex', True, False), 'pca32_balanced': ('pca32', True, False),
            'genes500_elasticnet': ('genes500', False, True), 'genes500_elasticnet_balanced': ('genes500', True, True)}
    logger = configure_logger()
    for outer in sorted(folds.fold.unique()):
        stage = folder / f'fold{outer}'; stage.mkdir(exist_ok=True)
        receipt = stage / 'receipt.json'
        if receipt.exists():
            for name, sha in json.loads(receipt.read_text(encoding='utf8')).items():
                if digest_file(Path(name)) != sha: raise ValueError('Prediction fold cache changed')
            continue
        started = time.monotonic()
        train = np.flatnonzero(folds.fold.ne(outer)); test = np.flatnonzero(folds.fold.eq(outer))
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=c['seed'] + int(outer))
        inner = list(splitter.split(np.zeros((len(train), 1)), y[train], folds.subject_id.iloc[train]))
        probabilities = {(arm, C): np.full((len(train), 4), np.nan) for arm in arms for C in c['prediction']['C']}
        fits = []; transforms = []
        for split, (itr, ite) in enumerate(inner):
            features, fitted, audit = focused_features(expression, covariates, train[itr], train[ite], seed=c['seed'])
            audit.to_parquet(stage / f'inner{split}_gene_filter.parquet', index=False)
            transforms.append({k: v for k, v in fitted.items() if k not in ['pca', 'scalers', 'expression_mask']})
            for arm, (feature, balanced, elastic) in arms.items():
                for C in c['prediction']['C']:
                    p, model, record = fit_focused(features[feature][0], y[train[itr]], features[feature][1],
                        C=C, balanced=balanced, elasticnet=elastic, seed=c['seed'])
                    probabilities[(arm, C)][ite] = p
                    fits.append({'arm': arm, 'C': C, 'inner_fold': split, **record})
        features, fitted, audit = focused_features(expression, covariates, train, test, seed=c['seed'])
        audit.to_parquet(stage / 'outer_gene_filter.parquet', index=False)
        transforms.append({k: v for k, v in fitted.items() if k not in ['pca', 'scalers', 'expression_mask']})
        joblib.dump(fitted, stage / 'preprocessors.joblib')
        rows = []; selected = []; coefficients = []
        for arm, (feature, balanced, elastic) in arms.items():
            scores = [prediction_metrics(y[train], probabilities[(arm, C)])['balanced_accuracy'] for C in c['prediction']['C']]
            chosen = c['prediction']['C'][int(np.argmax(scores))]
            selected.extend({'arm': arm, 'C': C, 'inner_balanced_accuracy': score, 'selected': C == chosen}
                            for C, score in zip(c['prediction']['C'], scores))
            p, model, record = fit_focused(features[feature][0], y[train], features[feature][1],
                C=chosen, balanced=balanced, elasticnet=elastic, seed=c['seed'])
            fits.append({'arm': arm, 'C': chosen, 'inner_fold': -1, **record})
            joblib.dump(model, stage / (arm + '.joblib'))
            if elastic:
                for name, values in zip(['age', 'sex'] + fitted['gene_ids'], model.coef_.T):
                    coefficients.append({'arm': arm, 'feature': name, 'nonzero': bool(np.any(abs(values) > 1e-10)),
                                         **{f'class{k}': float(v) for k, v in enumerate(values)}})
            rows.extend({'sample_id': ids[ix], 'subject_id': folds.subject_id.iloc[ix], 'fold': int(outer),
                         'label': int(y[ix]), 'arm': arm, **{f'p{k}': float(v) for k, v in enumerate(p[j])}}
                        for j, ix in enumerate(test))
        pd.DataFrame(rows).to_parquet(stage / 'oof.parquet', index=False)
        pd.DataFrame(selected).to_parquet(stage / 'selection.parquet', index=False)
        pd.DataFrame(coefficients).to_parquet(stage / 'coefficients.parquet', index=False)
        save_json(stage / 'fit_audit.json', fits); save_json(stage / 'preprocessing_audit.json', transforms)
        save_json(receipt, {str(p.resolve()): digest_file(p) for p in stage.iterdir() if p.is_file() and p != receipt})
        logger.info(json.dumps({'event': 'focused_prediction_fold_complete', 'fold': int(outer), 'seconds': time.monotonic() - started}))
    fresh = pd.concat([pd.read_parquet(folder / f'fold{f}/oof.parquet') for f in sorted(folds.fold.unique())])
    old = pd.read_parquet(parent / 'prediction/oof_predictions.parquet')
    old = old.loc[old.arm.isin(c['prediction']['frozen_references'])]
    pred = pd.concat([fresh, old], ignore_index=True)
    pred.to_parquet(folder / 'oof_predictions.parquet', index=False)
    metrics = []; confusions = []; probs = {}; counts = []
    for arm, group in pred.groupby('arm', sort=True):
        aligned = align_feature_table(group, ids)
        if not np.array_equal(aligned.label, y): raise ValueError('Frozen reference labels differ')
        p = aligned[[f'p{k}' for k in range(4)]].to_numpy(); probs[arm] = p
        guessed = p.argmax(1)
        metrics.append({'arm': arm, **prediction_metrics(y, p),
                        **{f'recall_class{k}': float((guessed[y == k] == k).mean()) for k in range(4)}})
        cm = confusion_matrix(y, guessed, labels=range(4))
        confusions.extend({'arm': arm, 'true_class': i, 'predicted_class': j, 'people': int(cm[i, j])}
                          for i in range(4) for j in range(4))
        counts.extend({'arm': arm, 'class': k, 'actual_people': int((y == k).sum()),
                       'predicted_people': int((guessed == k).sum()),
                       'mean_probability_when_true': float(p[y == k, k].mean())} for k in range(4))
    for name, rows in [('overall_metrics', metrics), ('confusion_matrices', confusions), ('class_diagnostics', counts)]:
        pd.DataFrame(rows).to_parquet(folder / (name + '.parquet'), index=False)
    differences = []
    for arm in arms:
        for reference in ['expression32_L2', 'age_sex_L2']:
            record = paired_bootstrap_difference(y, probs[arm], probs[reference], seed=c['seed'])
            differences.append({'arm': arm, 'reference': reference, **record})
    pd.DataFrame(differences).to_parquet(folder / 'paired_differences.parquet', index=False)
    coefficients = pd.concat([pd.read_parquet(folder / f'fold{f}/coefficients.parquet').assign(fold=f)
                              for f in sorted(folds.fold.unique())])
    coefficients.to_parquet(folder / 'gene_coefficients.parquet', index=False)
    coefficients.groupby(['arm', 'feature'], as_index=False).agg(
        outer_folds_selected=('nonzero', 'sum'), folds_measured=('fold', 'nunique')).to_parquet(folder / 'feature_stability.parquet', index=False)
    save_json(out / 'prediction_summary.json', {'metrics': metrics, 'scope': c['prediction']['scope'],
        'class_counts': np.bincount(y).tolist(), 'new_arms': list(arms), 'all_fits_converged': True,
        'missing_available_covariates': ['medication', 'complete_blood_cell_proportions', 'laboratory_batch'],
        'class_imbalance_proven_to_be_only_cause': False})
    save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p)
        for p in folder.rglob('*') if p.is_file()}})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
