"""Evaluate frozen context modules and the registered fixed lipid module."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.mechanism_cohorts import fixed_module_scores, expression_variable_genes, partial_spearman, paired_tissue_test, benjamini_hochberg


def association(scores: pd.DataFrame, samples: pd.DataFrame, numeric: list[str], categorical: list[str],
                endpoint: str, cohort: str) -> list[dict]:
    """Use predeclared covariates; keep missing observations in an explicit count."""
    rows = []
    for key, group in scores.groupby('module_key', sort=True):
        joined = group.merge(samples, on='sample_id', validate='one_to_one', suffixes=('', '_meta'))
        used = joined[['score', 'value'] + numeric + categorical].notna().all(axis=1)
        d = joined.loc[used]
        design = pd.concat([d[numeric].rank(method='average'),
            pd.get_dummies(d[categorical].astype(str), drop_first=True, dtype=float)], axis=1)
        estimate = partial_spearman(d.score.to_numpy(float), d.value.to_numpy(float), design.to_numpy(float))
        rows.append({'cohort_id': cohort, 'module_key': key, 'endpoint_id': endpoint,
            'n_input': len(joined), 'n_missing': int((~used).sum()), 'covariates': numeric + categorical, **estimate})
    return rows


def run() -> None:
    """Freeze all membership before reading new outcome associations."""
    config = ROOT / 'configs/cardio_focused_improvement.json'
    c = json.loads(config.read_text(encoding='utf8'))
    out, proc, store = [ROOT / c[k] for k in ['output', 'processed', 'cohorts']]
    folder = proc / 'external_review'; folder.mkdir(parents=True, exist_ok=True)
    public = ROOT / 'data/processed/cardio_public_cohorts/cohort_review_20261030_v1'
    paths = [config, Path(__file__), ROOT / 'src/cardio_mechanism_system/mechanism_cohorts.py',
        proc / 'mechanism/membership.parquet', proc / 'mechanism/all_modules.parquet',
        proc / 'new_cohort/expression_by_gene.parquet', proc / 'new_cohort/samples.parquet',
        ROOT / c['pilot'] / 'folds.parquet', public / 'mesa_expression_by_gene.parquet',
        store / 'cohort/pesa_expression_by_gene.parquet', store / 'cohort/tissue_expression_by_gene.parquet',
        store / 'cohort/tissue_samples.parquet']
    paths += [store / f'cohort/{stem}_{kind}.parquet' for stem in ['pesa', 'mesa'] for kind in ['covariates', 'outcomes']]
    fingerprints = {str(p.resolve()): digest_file(p) for p in paths}
    protocol = out / 'external_protocol.json'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != fingerprints: raise ValueError('External frozen input changed')
    else:
        save_json(protocol, {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': fingerprints,
            'primary_new_cohort_module_key': 'knowledge_reference|lipid:M006',
            'primary_selection_reason': 'prior_exposed_Emmer_LDL_functional_support_not_new_CAD_outcome',
            'primary_test': 'two_sided_partial_Spearman_adjust_age_sex_sequencing_batch',
            'new_cohort_sensitivity': 'age_sex_only', 'coverage_minimum_genes': 5, 'coverage_minimum_fraction': .5,
            'new_cohort_gene_background': 'measured_variable_new_cohort_genes',
            'existing_cohort_background': 'PESA_train_MESA_shared_variable_genes',
            'existing_association_BH_family': 'all_methods_modules_existing_cohorts_endpoints',
            'new_exploratory_BH_family': 'all_eligible_modules_both_covariate_sets_new_cohort',
            'PESA_heldout_scoring': 'zscore_fit_on_training_people_only',
            'new_labels_not_used_to_train_or_select_modules': True,
            'new_cohort_person_independence_proven': False})
    complete = out / 'external_complete.json'
    if complete.exists():
        for name, sha in json.loads(complete.read_text(encoding='utf8'))['outputs'].items():
            if digest_file(Path(name)) != sha: raise ValueError('External output changed')
        return
    members = pd.read_parquet(proc / 'mechanism/membership.parquet')
    registry = pd.read_parquet(proc / 'mechanism/all_modules.parquet')
    expression = {'PESA': pd.read_parquet(store / 'cohort/pesa_expression_by_gene.parquet'),
        'MESA': pd.read_parquet(public / 'mesa_expression_by_gene.parquet'),
        'tissue': pd.read_parquet(store / 'cohort/tissue_expression_by_gene.parquet'),
        'GSE202625': pd.read_parquet(proc / 'new_cohort/expression_by_gene.parquet')}
    folds = pd.read_parquet(ROOT / c['pilot'] / 'folds.parquet')
    train_ids = folds.loc[folds.fold.ne(0), 'sample_id'].tolist()
    test_ids = folds.loc[folds.fold.eq(0), 'sample_id'].tolist()
    train_frame = expression['PESA'][['gene_id'] + train_ids]
    shared = expression_variable_genes(train_frame) & expression_variable_genes(expression['MESA'])
    existing = []; new_rows = []; coverage = []
    for cohort, expr in expression.items():
        allowed = expression_variable_genes(expr) if cohort == 'GSE202625' else shared
        scores, audit = fixed_module_scores(expr, members, cohort_id=cohort, allowed_genes=allowed,
            minimum_genes=5, minimum_fraction=.5)
        if cohort == 'PESA':
            # Replace descriptive full-cohort normalization with parameters
            # fitted only to the graph training people for this heldout test.
            indexed = expr.set_index('gene_id'); parts = []
            for key, group in scores.groupby('module_key', sort=True):
                used_genes = audit.loc[audit.module_key.eq(key) & audit.used_for_score, 'gene_id'].astype(str).tolist()
                train = indexed.loc[used_genes, train_ids].to_numpy(float)
                values = indexed.loc[used_genes, test_ids].to_numpy(float)
                value = ((values - train.mean(axis=1, keepdims=True)) / train.std(axis=1, keepdims=True)).mean(0)
                template = group.set_index('sample_id').loc[test_ids].reset_index()
                template['score'] = value; parts.append(template)
            scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(folder / (cohort + '_module_scores.parquet'), index=False)
        coverage.append(audit)
        if cohort in ['PESA', 'MESA']:
            stem = cohort.lower()
            cov = pd.read_parquet(store / f'cohort/{stem}_covariates.parquet')
            outcomes = pd.read_parquet(store / f'cohort/{stem}_outcomes.parquet')
            numeric = ['age'] if cohort == 'PESA' else ['age_numeric', 'bcell_numeric', 'tcell_numeric', 'nkcell_numeric', 'neutro_numeric']
            categorical = ['sex'] if cohort == 'PESA' else ['racegendersite']
            for endpoint, labels in outcomes.groupby('endpoint_id', sort=True):
                samples = cov.merge(labels[['sample_id', 'value']], on='sample_id', validate='one_to_one')
                existing.extend(association(scores, samples, numeric, categorical, endpoint, cohort))
        elif cohort == 'tissue':
            samples = pd.read_parquet(store / 'cohort/tissue_samples.parquet')
            for key, group in scores.groupby('module_key', sort=True):
                estimate, pairs = paired_tissue_test(group, samples)
                existing.append({'cohort_id': 'GSE43292', 'module_key': key,
                    'endpoint_id': 'plaque_minus_adjacent_early_lesion', 'n_input': len(pairs), 'n_missing': 0,
                    'covariates': ['same_person_pair'], **estimate})
        else:
            samples = pd.read_parquet(proc / 'new_cohort/samples.parquet').rename(columns={'label': 'value'})
            for categorical, analysis in [(['sex', 'sequencing_batch'], 'age_sex_batch_primary'), (['sex'], 'age_sex_sensitivity')]:
                rows = association(scores, samples, ['age'], categorical, 'CCTA_severe_CAD_vs_no_detectable_CAD', cohort)
                new_rows.extend({**r, 'analysis': analysis,
                    'registered_primary': r['module_key'] == 'knowledge_reference|lipid:M006' and analysis == 'age_sex_batch_primary'} for r in rows)
    metadata = members[['branch', 'module_id', 'graph_arm', 'original_branch', 'passes_graph_and_seed_gate']].drop_duplicates().copy()
    metadata['module_key'] = metadata.branch + ':' + metadata.module_id
    metadata = metadata.drop(columns='branch')
    for name, rows in [('existing_associations', existing), ('new_cohort_associations', new_rows)]:
        frame = pd.DataFrame(rows)
        frame['q_value'] = benjamini_hochberg(frame.p_value)
        frame = frame.merge(metadata, on='module_key', validate='many_to_one')
        frame.to_parquet(folder / (name + '.parquet'), index=False)
        if name.startswith('new'): new = frame
        else: old = frame
    pd.concat(coverage, ignore_index=True).to_parquet(folder / 'coverage_audit.parquet', index=False)
    primary = new.loc[new.registered_primary]
    if len(primary) > 1: raise ValueError('Primary module hypothesis duplicated')
    if len(primary):
        primary_record = json.loads(primary.to_json(orient='records'))[0]
        primary_record['p_value_interpretation'] = 'single_registered_two_sided_module_test_new_cohort_association_not_clinical_validation'
    else:
        primary_record = {'status': 'not_evaluable_prespecified_coverage', 'module_key': 'knowledge_reference|lipid:M006'}
    save_json(out / 'primary_new_cohort_result.json', primary_record)
    cross = old.loc[old.cohort_id.eq('PESA')].merge(old.loc[old.cohort_id.eq('MESA')], on='module_key', suffixes=('_pesa', '_mesa'))
    cross['same_direction_both_q_pass'] = cross.effect_pesa.mul(cross.effect_mesa).gt(0) & cross.q_value_pesa.lt(.05) & cross.q_value_mesa.lt(.05)
    cross.to_parquet(folder / 'cross_cohort_comparisons.parquet', index=False)
    save_json(out / 'external_summary.json', {'existing_tests': len(old), 'existing_q_pass': int(old.q_value.lt(.05).sum()),
        'PESA_MESA_same_direction_both_q_pass': int(cross.same_direction_both_q_pass.sum()),
        'new_tests_including_sensitivity': len(new), 'new_q_pass': int(new.q_value.lt(.05).sum()),
        'primary': primary_record, 'new_cohort_used_in_training': False,
        'PESA_evaluation_people': len(test_ids), 'PESA_outcomes_previously_exposed': True,
        'new_cohort_endpoint_differs_from_PESA': True})
    save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p)
        for p in folder.rglob('*') if p.is_file()}})
    configure_logger().info('focused_module_external_review_complete')


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
