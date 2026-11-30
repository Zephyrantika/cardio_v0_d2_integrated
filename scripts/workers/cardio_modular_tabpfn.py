"""Evaluate a locally available official TabPFN-v2 checkpoint without cloud uploads."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

# Keep this local research adapter offline after raw checkpoint acquisition.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DO_NOT_TRACK'] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, prediction_metrics, save_json


def main() -> None:
    """Only run completed official model bytes; record download failure otherwise."""
    c = json.loads((ROOT / 'configs/cardio_modular_pilot.json').read_text(encoding='utf-8'))
    logger = configure_logger()
    raw, proc, out = [ROOT / c[k] for k in ['raw', 'processed', 'output']]
    checkpoint = raw / 'tabpfn-v2-classifier.ckpt'
    if not checkpoint.is_file():
        save_json(out / 'tabpfn_status.json', {'status': 'blocked_official_checkpoint_download',
            'latest_version_attempted': False, 'latest_version_reason': '3.5_requires_license_access_not_configured',
            'fallback_version': '2', 'fallback_source': 'official_package_public_GCS_URL',
            'predictions_computed': False, 'uploaded_samples': 0})
        return
    receipt = json.loads(checkpoint.with_name(checkpoint.name + '.receipt.json').read_text(encoding='utf-8'))
    if digest_file(checkpoint) != receipt['sha256']:
        raise ValueError('Checkpoint receipt mismatch')
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    torch.set_num_threads(4)
    folds = pd.read_parquet(proc / 'folds.parquet')
    available = sorted((proc / 'fold_arrays').glob('*.npz'))
    feature_folds: dict[str, set[int]] = {}
    for path in available:
        feature, foldstr = path.stem.rsplit('_fold', 1)
        feature_folds.setdefault(feature, set()).add(int(foldstr))
    expected = set(range(c['folds']))
    if not feature_folds or any(value != expected for value in feature_folds.values()):
        raise ValueError('All feature arms must finish all registered folds before TabPFN evaluation')
    rows, metrics, excluded = [], [], []
    with threadpool_limits(limits=4):
        for path in available:
            features, foldstr = path.stem.rsplit('_fold', 1)
            fold = int(foldstr)
            data = np.load(path)
            # The actual available v2 model supports at most 500 features. Keep that
            # input contract and record the unavailable arm without selecting TFs on labels.
            if data['train'].shape[1] > 500:
                excluded.append({'features': features, 'fold': fold, 'n_features': data['train'].shape[1],
                    'status': 'outside_official_v2_feature_limit_500', 'predictions_computed': False})
                continue
            start = time.monotonic()
            model = TabPFNClassifier.create_default_for_version(ModelVersion.V2, model_path=str(checkpoint),
                        n_estimators=c['tabpfn_estimators'], device='cpu', random_state=c['seed'], n_preprocessing_jobs=1)
            model.fit(data['train'], data['y_train'])
            probability = model.predict_proba(data['test'])
            probability = probability.astype(float)
            probability /= probability.sum(axis=1, keepdims=True)
            if not np.array_equal(model.classes_, np.arange(4)):
                raise ValueError('TabPFN output class mapping changed')
            ix = data['test_index']
            metrics.append({'features': features, 'fold': fold, 'head': 'TabPFN_v2_official',
                            'seconds': time.monotonic()-start, **prediction_metrics(folds.iloc[ix].label.to_numpy(), probability)})
            for j, sample_index in enumerate(ix):
                row = folds.iloc[sample_index]
                rows.append({'sample_id': row.sample_id, 'label': int(row.label), 'fold': fold, 'features': features,
                    'head': 'TabPFN_v2_official', **{f'p{k}': float(probability[j, k]) for k in range(4)}})
            logger.info(json.dumps({'event': 'tabpfn_fold_complete', 'features': features, 'fold': fold,
                                   'seconds': time.monotonic()-start}))
    pd.DataFrame(rows).to_parquet(proc / 'evaluation/tabpfn_oof_predictions.parquet', index=False)
    pd.DataFrame(metrics).to_parquet(proc / 'evaluation/tabpfn_fold_metrics.parquet', index=False)
    save_json(out / 'tabpfn_status.json', {'status': 'evaluated_official_v2', 'checkpoint_sha256': receipt['sha256'],
        'heads': 'TabPFN_v2_official', 'fold_arms': len(metrics), 'predictions_computed': True,
        'latest_3_5_used': False, 'uploaded_samples': 0, 'unsupported_arms': excluded,
        'unsupported_feature_handling': 'no_override_no_posthoc_label_selection;other_heads_keep_full_activity_features'})


if __name__ == '__main__':
    main()
