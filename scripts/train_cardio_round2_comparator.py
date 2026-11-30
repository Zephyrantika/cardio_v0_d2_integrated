"""Fit a single legacy-screen linear comparator before new outcome evaluation."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
import pandas as pd
from cardio_mechanism_system.functional_transfer import rank_feature_matrix,train_linear_comparator
from cardio_mechanism_system.io import file_hash,write_json,configure_logger
ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    out=ROOT/'outputs/cardio_holdout_round2/holdout_round2_20261027_v1';data=ROOT/'data/processed/cardio_holdout_round2/holdout_round2_20261027_v1';data.mkdir(parents=True,exist_ok=True)
    c=json.loads((ROOT/'configs/cardio_round2_linear_comparator.json').read_text(encoding='utf-8'))
    p=json.loads((out/'linear_comparator_protocol.json').read_text(encoding='utf-8'))
    for item in p['inputs']:
        if file_hash(ROOT/item['path'])!=item['sha256']:raise ValueError('Frozen comparator input changed')
    freeze=out/'linear_prediction_freeze.json'
    if freeze.exists():
        old=json.loads(freeze.read_text(encoding='utf-8'))
        for item in old['files']:
            if file_hash(ROOT/item['path'])!=item['sha256']:raise ValueError('Frozen learned prediction changed')
        return
    addendum=out/'linear_feature_tie_addendum.json'
    if not addendum.exists():write_json(addendum,{'utc':datetime.now(timezone.utc).isoformat(),'before_model_fitting_and_full_test_analysis':True,
        'overrides_config_feature_transform':'average_frozen_ordinal_ranks_within_exact_score_ties_then_one_minus_rank_minus_one_over_N_minus_one',
        'reason':'many_equal_zero_base_scores;prevent_NCBI_numeric_ID_tiebreaks_becoming_artificial_predictors',
        'no_hyperparameter_or_feature_subset_search':True})
    base=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    rankings={k:pd.read_parquet(ROOT/v) for k,v in base['rankings'].items()}
    features=rank_feature_matrix(rankings,c['features']);training=pd.read_parquet(ROOT/c['training_assay'])
    ranking,coefficients,qc=train_linear_comparator(training,features,c)
    ranking.to_parquet(data/'legacy_linear_fusion_ranking.parquet',index=False);features.to_parquet(data/'legacy_linear_fusion_features.parquet',index=False)
    coefficients.to_parquet(data/'legacy_linear_fusion_coefficients.parquet',index=False)
    write_json(out/'linear_training_receipt.json',qc)
    files=[data/'legacy_linear_fusion_ranking.parquet',data/'legacy_linear_fusion_features.parquet',data/'legacy_linear_fusion_coefficients.parquet',out/'linear_training_receipt.json',addendum]
    write_json(freeze,{'utc':datetime.now(timezone.utc).isoformat(),'new_outcomes_evaluated':False,'default_promoted':False,
        'files':[{'path':f.relative_to(ROOT).as_posix(),'sha256':file_hash(f)} for f in files]})
    configure_logger().info('stage=legacy_linear_comparator status=frozen training_n=%s positives=%s',qc['training_rows'],qc['training_positive_genes'])

if __name__=='__main__':main()
