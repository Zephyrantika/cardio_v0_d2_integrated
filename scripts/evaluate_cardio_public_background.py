"""S4: fixed public-module associations and endpoint-specific functional checks."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from cardio_mechanism_system.io import configure_logger
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.mechanism_cohorts import (
    fixed_module_scores, expression_variable_genes, partial_spearman,
    paired_tissue_test, benjamini_hochberg,
)


def association(scores: pd.DataFrame, samples: pd.DataFrame, numeric: list[str], categorical: list[str],
                endpoint: str, cohort: str) -> list[dict]:
    """Use predeclared adjustments; missing and untestable values stay explicit."""
    rows = []
    for key, group in scores.groupby('module_key', sort=True):
        joined = group.merge(samples, on='sample_id', validate='one_to_one', suffixes=('', '_meta'))
        complete = joined[['score', 'value'] + numeric + categorical].notna().all(axis=1)
        d = joined.loc[complete]
        design = pd.concat([d[numeric].rank(method='average'),
            pd.get_dummies(d[categorical].astype(str), drop_first=True, dtype=float)], axis=1)
        estimate = partial_spearman(d.score.to_numpy(float), d.value.to_numpy(float), design.to_numpy(float))
        if estimate['n'] < 20:
            estimate.update(effect=None, p_value=None, status='not_evaluable_prespecified_minimum_people')
        rows.append({'cohort_id': cohort, 'module_key': key, 'endpoint_id': endpoint,
            'n_input': len(joined), 'n_missing': int((~complete).sum()), 'covariates': numeric + categorical,
            'previously_exposed_development_review': cohort in ['PESA', 'MESA', 'GSE202625'], **estimate})
    return rows


def run() -> None:
    """Deduplicate identical members before computing associations or BH families."""
    config = ROOT / 'configs/cardio_public_background.json'
    c = json.loads(config.read_text(encoding='utf8'))
    parent = json.loads((ROOT / c['parent_config']).read_text(encoding='utf8'))
    proc, out = ROOT / c['processed'], ROOT / c['output']
    folder = proc / 'external_labels_v2'; folder.mkdir(parents=True, exist_ok=True)
    complete = out / 'S4_labelrepair_complete.json'
    if complete.exists():
        value = json.loads(complete.read_text(encoding='utf8'))
        for p, sha in value['outputs'].items():
            if digest_file(Path(p)) != sha: raise ValueError('S4 completed output changed')
        return
    store = ROOT / parent['cohorts']; focused = ROOT / parent['processed']
    public = ROOT / 'data/processed/cardio_public_cohorts/cohort_review_20261030_v1'
    source_assays = ROOT / 'data/processed/cardio_source_repair/source_repair_cycle_20261027_v1/assays'
    registry = pd.read_parquet(proc / 'all_modules.parquet')
    full_members = pd.read_parquet(proc / 'accepted_membership.parquet')
    eligible = registry.loc[registry.passes_graph_and_seed_gate].sort_values('module_key')
    dedup = eligible.drop_duplicates('module_signature')
    keys = set(dedup.module_key)
    membership = full_members.loc[full_members.module_key.isin(keys)].copy()
    aliases = eligible[['module_key', 'module_signature', 'query', 'method', 'passes_phenotype_gate']].merge(
        dedup[['module_signature', 'module_key']].rename(columns={'module_key': 'canonical_module_key'}),
        on='module_signature', validate='many_to_one')
    paths = [config, Path(__file__), ROOT / 'src/cardio_mechanism_system/mechanism_cohorts.py',
        proc / 'all_modules.parquet', proc / 'accepted_membership.parquet',
        ROOT / parent['pilot'] / 'folds.parquet', store / 'cohort/pesa_expression_by_gene.parquet',
        public / 'mesa_expression_by_gene.parquet', store / 'cohort/tissue_expression_by_gene.parquet',
        store / 'cohort/tissue_samples.parquet', focused / 'new_cohort/expression_by_gene.parquet',
        focused / 'new_cohort/samples.parquet']
    paths += [store / f'cohort/{s}_{k}.parquet' for s in ['pesa', 'mesa'] for k in ['covariates', 'outcomes']]
    paths += [source_assays / (e + '_measured.parquet') for e in c['external']['functional_endpoints']]
    paths += [proc / f'mechanism/{q["name"]}/gene_ranking.parquet' for q in c['queries']]
    new_cohorts = []
    for acc in c['external']['candidate_accessions']:
        version = acc + '_labels_v2' if acc == 'GSE180082' else acc
        e, s = proc / f'new_cohorts/{version}/expression_by_gene.parquet', proc / f'new_cohorts/{version}/samples.parquet'
        if e.exists() and s.exists():
            paths += [e, s]; new_cohorts.append(acc)
    inputs = {str(p.resolve()): digest_file(p) for p in paths}
    protocol = out / 'external_labelrepair_protocol.json'
    record = {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
        'covariates': {'PESA': ['age', 'sex'], 'MESA': ['age_numeric', 'bcell_numeric', 'tcell_numeric',
            'nkcell_numeric', 'neutro_numeric', 'racegendersite'], 'GSE202625': ['age', 'sex', 'sequencing_batch'],
            'GSE180081': ['age', 'sex'], 'GSE180082': ['age', 'sex']},
        'membership_frozen_before_outcome_read': True, 'unique_gene_set_scoring_once': True,
        'cohort_BH_families': 'all_unique_sets_cohorts_endpoints_separate_by_computational_qualification',
        'functional_BH_family': 'all_lipid_containing_queries_methods_three_assays_modules_and_TopK_tests',
        'module_score_direction': 'unsigned_mean_gene_z_fixed_before_outcomes',
        'new_cohorts_available_before_evaluation': new_cohorts,
        'new_cohort_missing_age_policy': 'primary_not_evaluable_and_separately_labelled_sex_only_sensitivity',
        'assay_hits_are_functional_endpoints_not_disease_truth': True,
        'partial_spearman_intervals': 'Fisher_rank_residual_approximation',
        'genetic_evidence': 'PoPS_previously_used_not_independent_validation'}
    record['supersedes'] = 'external_protocol.json_due_to_confirmed_CAD_label_parse_error'
    if protocol.exists():
        if json.loads(protocol.read_text(encoding='utf8'))['inputs'] != inputs: raise ValueError('External inputs changed')
    else: save_json(protocol, record)
    aliases.to_parquet(folder / 'module_aliases.parquet', index=False)
    if not len(membership):
        pd.DataFrame(columns=['module_key', 'cohort_id', 'p_value', 'q_value']).to_parquet(folder / 'associations.parquet', index=False)
        save_json(out / 'external_summary.json', {'structural_modules': 0, 'status': 'no_eligible_modules'})
    else:
        expression = {'PESA': pd.read_parquet(store / 'cohort/pesa_expression_by_gene.parquet'),
            'MESA': pd.read_parquet(public / 'mesa_expression_by_gene.parquet'),
            'GSE43292': pd.read_parquet(store / 'cohort/tissue_expression_by_gene.parquet'),
            'GSE202625': pd.read_parquet(focused / 'new_cohort/expression_by_gene.parquet')}
        for acc in new_cohorts:
            version = acc + '_labels_v2' if acc == 'GSE180082' else acc
            expression[acc] = pd.read_parquet(proc / f'new_cohorts/{version}/expression_by_gene.parquet')
        folds = pd.read_parquet(ROOT / parent['pilot'] / 'folds.parquet')
        train_ids, test_ids = [folds.loc[folds.fold.ne(0) if train else folds.fold.eq(0), 'sample_id'].tolist() for train in [True, False]]
        shared = expression_variable_genes(expression['PESA'][['gene_id'] + train_ids]) & expression_variable_genes(expression['MESA'])
        rows = []; coverage = []
        for cohort, expr in expression.items():
            allowed = shared if cohort in ['PESA', 'MESA', 'GSE43292'] else expression_variable_genes(expr)
            scores, audit = fixed_module_scores(expr, membership, cohort_id=cohort, allowed_genes=allowed,
                minimum_genes=c['external']['minimum_module_genes'], minimum_fraction=c['external']['minimum_module_fraction'])
            coverage.append(audit)
            if cohort == 'PESA' and len(scores):
                indexed = expr.set_index('gene_id'); parts = []
                for key, group in scores.groupby('module_key', sort=True):
                    genes = audit.loc[audit.module_key.eq(key) & audit.used_for_score, 'gene_id'].astype(str).tolist()
                    train = indexed.loc[genes, train_ids].to_numpy(float); test = indexed.loc[genes, test_ids].to_numpy(float)
                    values = ((test - train.mean(axis=1, keepdims=True)) / train.std(axis=1, keepdims=True)).mean(axis=0)
                    template = group.set_index('sample_id').loc[test_ids].reset_index(); template['score'] = values
                    parts.append(template)
                scores = pd.concat(parts, ignore_index=True)
            scores.to_parquet(folder / (cohort + '_module_scores.parquet'), index=False)
            if cohort in ['PESA', 'MESA']:
                stem = cohort.lower(); cov = pd.read_parquet(store / f'cohort/{stem}_covariates.parquet')
                outcomes = pd.read_parquet(store / f'cohort/{stem}_outcomes.parquet')
                numeric = ['age'] if cohort == 'PESA' else ['age_numeric', 'bcell_numeric', 'tcell_numeric', 'nkcell_numeric', 'neutro_numeric']
                categorical = ['sex'] if cohort == 'PESA' else ['racegendersite']
                for endpoint, labels in outcomes.groupby('endpoint_id', sort=True):
                    samples = cov.merge(labels[['sample_id', 'value']], on='sample_id', validate='one_to_one')
                    rows.extend(association(scores, samples, numeric, categorical, endpoint, cohort))
            elif cohort == 'GSE43292':
                samples = pd.read_parquet(store / 'cohort/tissue_samples.parquet')
                for key, group in scores.groupby('module_key', sort=True):
                    estimate, pairs = paired_tissue_test(group, samples)
                    rows.append({'cohort_id': cohort, 'module_key': key, 'endpoint_id': 'plaque_minus_adjacent_early_lesion',
                        'n_input': len(pairs), 'n_missing': 0, 'covariates': ['same_person_pair'],
                        'previously_exposed_development_review': True, **estimate})
            else:
                version = cohort + '_labels_v2' if cohort == 'GSE180082' else cohort
                sample_path = focused / 'new_cohort/samples.parquet' if cohort == 'GSE202625' else proc / f'new_cohorts/{version}/samples.parquet'
                samples = pd.read_parquet(sample_path).rename(columns={'label': 'value'})
                if cohort in new_cohorts and (samples.value.isna().any() or samples.value.nunique() != 2):
                    raise ValueError('New cohort must retain both actual endpoint groups')
                categorical = ['sex', 'sequencing_batch'] if cohort == 'GSE202625' else ['sex']
                endpoint = 'CCTA_severe_CAD_vs_no_detectable_CAD' if cohort == 'GSE202625' else 'CAD_MIDplus_gt20_vs_LOW_le20'
                rows.extend(association(scores, samples, ['age'], categorical, endpoint, cohort))
                if cohort in new_cohorts and samples.age.isna().all():
                    sensitivity = association(scores, samples, [], ['sex'], endpoint, cohort)
                    rows.extend({**r, 'analysis': 'sex_only_sensitivity_age_not_public',
                        'fully_adjusted_primary': False, 'residual_age_confounding_unresolved': True} for r in sensitivity)
        frame = pd.DataFrame(rows)
        # Identical signatures may appear in several queries. Primary status requires
        # a qualifying profile in the frozen alias table, not a favorable association.
        qualified = aliases.groupby('canonical_module_key').passes_phenotype_gate.any()
        frame['computationally_qualified'] = frame.module_key.map(qualified).fillna(False)
        frame['family'] = np.where(frame.computationally_qualified, 'computationally_qualified', 'structural_only_exploratory')
        frame['q_value'] = frame.groupby('family', group_keys=False).p_value.transform(benjamini_hochberg)
        frame.to_parquet(folder / 'associations.parquet', index=False)
        pd.concat(coverage, ignore_index=True).to_parquet(folder / 'coverage_audit.parquet', index=False)
        cross = frame.loc[frame.cohort_id.eq('PESA')].merge(frame.loc[frame.cohort_id.eq('MESA')], on='module_key', suffixes=('_pesa', '_mesa'))
        cross['same_direction_both_q_pass'] = cross.effect_pesa.mul(cross.effect_mesa).gt(0) & cross.q_value_pesa.le(.05) & cross.q_value_mesa.le(.05)
        cross.to_parquet(folder / 'cross_cohort_review.parquet', index=False)
        save_json(out / 'external_summary.json', {'structural_module_keys': len(eligible), 'unique_structural_gene_sets': len(dedup),
            'cohort_tests': len(frame), 'cohort_q_pass': int(frame.q_value.le(.05).sum()),
            'computationally_qualified_tests': int(frame.computationally_qualified.sum()),
            'computationally_qualified_q_pass': int((frame.computationally_qualified & frame.q_value.le(.05)).sum()),
            'PESA_MESA_same_direction_both_q_pass_descriptive_different_endpoints': int(cross.same_direction_both_q_pass.sum()),
            'new_cohorts_evaluated': new_cohorts, 'clinical_or_causal_validation_claimed': False})
    functional(c, proc, folder, registry, source_assays)
    save_json(complete, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in folder.rglob('*') if p.is_file()}})
    configure_logger().info('public_background_S4_complete')


def functional(c: dict, proc: Path, folder: Path, registry: pd.DataFrame, source_assays: Path) -> None:
    """Rank only in the actual assay universe; never invent disease negatives."""
    rows = []; ap = []; coverage = []
    for endpoint in c['external']['functional_endpoints']:
        measured = pd.read_parquet(source_assays / (endpoint + '_measured.parquet'))
        if measured.gene_id.isna().any() or measured.gene_id.duplicated().any(): raise ValueError('Invalid assay universe')
        measured.gene_id = measured.gene_id.astype(str)
        universe, hits = set(measured.gene_id), set(measured.loc[measured.assay_hit, 'gene_id'])
        for query in ['lipid', 'lipid_inflammation']:
            rank = pd.read_parquet(proc / f'mechanism/{query}/gene_ranking.parquet')
            common = rank.loc[rank.gene_id.isin(universe) & rank.background_usable].copy()
            for method, metric in [('raw', 'raw_potential'), ('background', 'relative_support')]:
                positive = rank.loc[rank[metric].gt(0)].sort_values([metric, 'node_index'], ascending=[False, True])
                same = common.sort_values([metric, 'node_index'], ascending=[False, True])
                labels = same.gene_id.isin(hits).to_numpy(int)
                ap.append({'query': query, 'method': method, 'endpoint': endpoint,
                    'average_precision_common_measured_and_calibratable_universe': float(average_precision_score(labels, same[metric])) if labels.any() else None,
                    'common_universe': len(same), 'common_hits': int(labels.sum()), 'assay_measured_genes': len(universe),
                    'assay_nonhits_are_not_confirmed_disease_negatives': True})
                for scope, count, top in [('global_top100', 100, positive.head(100))] + [
                    ('common_measured_top' + str(k), k, same.head(k)) for k in c['external']['functional_ranking_k']]:
                    tested = set(top.gene_id) & universe; overlap = tested & hits
                    p = float(hypergeom.sf(len(overlap) - 1, len(universe), len(hits), len(tested))) if tested else None
                    rows.append({'query': query, 'method': method, 'module_key': '', 'endpoint': endpoint,
                        'test_kind': scope, 'requested_k': count, 'ranked_count': len(top), 'measured_selected': len(tested),
                        'hit_count': len(overlap), 'assay_universe': len(universe), 'assay_hits': len(hits),
                        'p_value': p, 'hit_gene_ids': sorted(overlap, key=int), 'source_previously_exposed': True})
                mods = registry.loc[registry['query'].eq(query) & registry.method.eq(method) & registry.passes_graph_and_seed_gate]
                for m in mods.itertuples():
                    genes = set(map(str, m.gene_ids)); tested = genes & universe; overlap = tested & hits
                    evaluable = len(tested) >= 5 and len(tested) / len(genes) >= .5
                    rows.append({'query': query, 'method': method, 'module_key': m.module_key, 'endpoint': endpoint,
                        'test_kind': 'stable_module', 'requested_k': None, 'ranked_count': len(genes),
                        'measured_selected': len(tested), 'hit_count': len(overlap), 'assay_universe': len(universe),
                        'assay_hits': len(hits), 'p_value': float(hypergeom.sf(len(overlap) - 1, len(universe), len(hits), len(tested))) if evaluable else None,
                        'hit_gene_ids': sorted(overlap, key=int), 'source_previously_exposed': True})
                    coverage.extend({'module_key': m.module_key, 'endpoint': endpoint, 'gene_id': g,
                        'measured': g in universe, 'assay_hit': (g in hits) if g in universe else None,
                        'unmeasured_not_negative': True} for g in sorted(genes, key=int))
    frame = pd.DataFrame(rows); frame['q_value'] = benjamini_hochberg(frame.p_value)
    frame.to_parquet(folder / 'functional_tests.parquet', index=False)
    pd.DataFrame(ap).to_parquet(folder / 'functional_ranking_metrics.parquet', index=False)
    pd.DataFrame(coverage).to_parquet(folder / 'functional_module_member_evidence.parquet', index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
