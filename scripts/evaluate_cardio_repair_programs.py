"""Evaluate frozen program selectors on already exposed public experiments."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(ROOT / '.venv/Library/bin') + os.pathsep + os.environ.get('PATH', '')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from cardio_mechanism_system.modular_pilot import digest_file, save_json
from cardio_mechanism_system.trait_cells import paired_ap_bootstrap
from cardio_mechanism_system.program_repair import member_signature, score_fixed_members
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg, paired_tissue_test
from evaluate_cardio_public_background import association
from run_cardio_trait_cells_mechanism import check_receipt

C = json.loads((ROOT / 'configs/cardio_repair_program.json').read_text(encoding='utf8'))
P, O = ROOT / C['processed'], ROOT / C['output']
LOGGER = logging.getLogger(__name__)
METHODS = ['M0_Leiden', 'M1_program_connected', 'program_mean_reference']


def save(name: str, frame: pd.DataFrame) -> Path:
    path = P / (name + '.parquet'); path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False); return path


def functional() -> list[Path]:
    ranks = pd.read_parquet(P / 'gene_rankings.parquet'); metrics, differences, audits, aligned = [], [], [], []
    gene_universe = set.intersection(*(set(g.gene_id) for _, g in ranks.groupby('query')))
    supported = set(ranks.loc[ranks.program_supported, 'gene_id'])
    for assay in C['evaluation']['assays']:
        source = pd.read_parquet(ROOT / C['functional_data'] / (assay + '_measured.parquet'))
        if source.loc[source.eligible_assay & source.gene_id.notna(), 'gene_id'].duplicated().any(): raise ValueError('Repeated measured-assay gene')
        for domain, allowed in [('all_common_measured_genes', gene_universe),
                                ('common_measured_program_supported_genes', gene_universe & supported)]:
            include = source.eligible_assay & source.gene_id.notna() & source.gene_id.isin(allowed)
            audit = source[['source_excel_row', 'gene_id', 'eligible_assay']].copy()
            audit['assay'] = assay; audit['domain'] = domain; audit['included'] = include
            audit['reason'] = np.where(include, 'included', np.where(~source.eligible_assay, 'source_contract_excluded', 'outside_frozen_comparison_domain'))
            audits.append(audit)
            target = source.loc[include, ['gene_id', 'assay_hit']].sort_values('gene_id', key=lambda s: s.astype(int)).reset_index(drop=True)
            y = target.assay_hit.to_numpy(int)
            evaluable = 0 < y.sum() < len(y)
            for query in C['evaluation']['queries']:
                lookup = ranks.loc[ranks['query'].eq(query)].set_index('gene_id')
                scores = {method: target.gene_id.map(lookup[method]).to_numpy(float) for method in METHODS}
                for method, values in scores.items():
                    if not np.isfinite(values).all(): raise ValueError('Missing common measured score')
                    row = {'assay': assay, 'domain': domain, 'query': query, 'method': method,
                        'measured_genes': len(y), 'assay_hits': int(y.sum()), 'hit_prevalence': float(y.mean()),
                        'AP': float(average_precision_score(y, values)) if evaluable else None,
                        'status': 'evaluable' if evaluable else 'not_evaluable_no_assay_hit_in_fixed_domain'}
                    for k in [100, 500]:
                        ix = np.lexsort((target.gene_id.to_numpy(int), -values))[:k]
                        row[f'top{k}_actual_k'] = len(ix)
                        row[f'top{k}_assay_hits'] = int(y[ix].sum())
                        row[f'top{k}_recall'] = float(y[ix].sum() / y.sum()) if y.sum() else None
                    metrics.append(row)
                    frame = target.copy(); frame['score'] = values
                    frame['assay'] = assay; frame['domain'] = domain; frame['query'] = query; frame['method'] = method; aligned.append(frame)
                if evaluable:
                    diff = paired_ap_bootstrap(y, scores, seed=C['seed'], draws=C['evaluation']['bootstrap_draws'], baseline='M0_Leiden')
                    diff['status'] = 'evaluable'
                else:
                    diff = pd.DataFrame([{'arm': m, 'baseline': 'M0_Leiden', 'AP': None, 'baseline_AP': None,
                        'AP_difference': None, 'difference_ci_low': None, 'difference_ci_high': None,
                        'bootstrap_draws': C['evaluation']['bootstrap_draws'], 'valid_draws': 0,
                        'interval_scope': 'not_evaluable_no_assay_hit_in_fixed_domain',
                        'status': 'not_evaluable_no_assay_hit_in_fixed_domain'} for m in METHODS[1:]])
                diff['query'] = query; diff['assay'] = assay; diff['domain'] = domain; differences.append(diff)
        LOGGER.info('functional comparison %s complete', assay)
    return [save('functional_metrics', pd.DataFrame(metrics)), save('functional_paired_differences', pd.concat(differences, ignore_index=True)),
        save('functional_domain_audit', pd.concat(audits, ignore_index=True)), save('functional_aligned_scores', pd.concat(aligned, ignore_index=True))]


def membership() -> tuple[pd.DataFrame, pd.DataFrame]:
    modules = pd.read_parquet(P / 'base_modules.parquet')
    rows = [{'alias_key': r.module_key, 'module_signature': r.module_signature, 'method': r.method,
             'query': r.query, 'gene_ids': list(r.gene_ids)} for r in modules.itertuples()]
    for ct in C['programs']['cell_types']:
        weights = pd.read_parquet(P / 'programs' / ct.replace(' ', '_') / 'gene_weights.parquet')
        for key, group in weights.groupby('program_id'):
            rows.append({'alias_key': 'program|' + key, 'module_signature': member_signature(group.gene_id.tolist()),
                'method': 'frozen_program_mean', 'query': 'cell_reference', 'gene_ids': group.gene_id.tolist()})
    alias = pd.DataFrame(rows).sort_values('alias_key')
    unique = alias.drop_duplicates('module_signature')
    alias = alias.merge(unique[['module_signature','alias_key']].rename(columns={'alias_key':'canonical_key'}), on='module_signature', validate='many_to_one')
    members = pd.DataFrame([{'module_key': r.alias_key, 'gene_id': g} for r in unique.itertuples() for g in r.gene_ids])
    return members, alias


def cohort_review(members: pd.DataFrame) -> list[Path]:
    store = ROOT / C['cohort_data'] / 'cohort'; public = ROOT / C['public_cohort_data']
    folds = pd.read_parquet(ROOT / C['pilot_data'] / 'folds.parquet')
    train_samples = folds.loc[folds.fold.ne(0), 'sample_id'].tolist()
    all_scores, coverage, estimates, pair_tables = [], [], [], []
    for cohort, expression_file, prefix in [('PESA', store / 'pesa_expression_by_gene.parquet', 'pesa'),
        ('MESA', public / 'mesa_expression_by_gene.parquet', 'mesa'),
        ('GSE43292', store / 'tissue_expression_by_gene.parquet', 'tissue')]:
        x = pd.read_parquet(expression_file); x['gene_id'] = x.gene_id.astype(str)
        scores, audit = score_fixed_members(x, members, train_samples=train_samples if cohort == 'PESA' else None)
        scores['cohort_id'] = cohort; audit['cohort_id'] = cohort
        audit['scaling'] = 'PESA_development_folds_only' if cohort == 'PESA' else 'within_cohort_descriptive_no_prediction'
        all_scores.append(scores); coverage.append(audit)
        if cohort == 'GSE43292':
            samples = pd.read_parquet(store / 'tissue_samples.parquet')
            for key, group in scores.groupby('module_key'):
                result, pairs = paired_tissue_test(group, samples)
                pairs['module_key'] = key; pair_tables.append(pairs)
                estimates.append({'cohort_id': cohort, 'module_key': key, 'endpoint_id': 'plaque_vs_adjacent_early_lesion',
                    'analysis_role': 'paired_tissue_support_previously_exposed', **result})
        else:
            cov = pd.read_parquet(store / (prefix + '_covariates.parquet'))
            outcomes = pd.read_parquet(store / (prefix + '_outcomes.parquet'))
            for endpoint, values in outcomes.groupby('endpoint_id'):
                # Only prespecified actual outcomes; no expression covariate is relabelled as outcome.
                samples = cov.merge(values[['sample_id', 'value']], on='sample_id', validate='one_to_one')
                if cohort == 'PESA':
                    samples = samples.merge(folds[['sample_id','fold']], on='sample_id', validate='one_to_one')
                    for role, subset in [('development_folds', samples.loc[samples.fold.ne(0)]), ('previously_exposed_test_fold0', samples.loc[samples.fold.eq(0)])]:
                        rows = association(scores, subset, ['age'], ['sex'], endpoint, cohort)
                        estimates.extend({**r, 'analysis_role': role} for r in rows)
                else:
                    rows = association(scores, samples, ['age_numeric','bcell_numeric','tcell_numeric','nkcell_numeric','neutro_numeric'], ['racegendersite'], endpoint, cohort)
                    estimates.extend({**r, 'analysis_role': 'descriptive_timing_not_verified'} for r in rows)
        LOGGER.info('fixed members %s: %d evaluable unique gene sets', cohort, scores.module_key.nunique())
    tests = pd.DataFrame(estimates)
    tests['q_value'] = benjamini_hochberg(tests.p_value)
    tests['new_independent_validation'] = False
    return [save('cohort_associations', tests), save('cohort_coverage_audit', pd.concat(coverage, ignore_index=True)),
        save('cohort_fixed_scores', pd.concat(all_scores, ignore_index=True)),
        save('cohort_tissue_pairs', pd.concat(pair_tables, ignore_index=True) if pair_tables else pd.DataFrame())]


def perturbation_review(members: pd.DataFrame) -> list[Path]:
    source = pd.read_parquet(ROOT / C['perturbation_data'] / 'endothelial_perturbation_universe.parquet')
    eligible = source.gene_id.notna() & ~source.gene_id.duplicated(keep=False) & source.transcriptome_effect_FDR.notna()
    audit = source[['source_excel_row','gene_id','mapping_status','transcriptome_effect_FDR']].copy()
    audit['included'] = eligible
    audit['reason'] = np.where(eligible, 'included_real_measured_perturbation', 'unmapped_duplicate_or_no_response')
    target = source.loc[eligible].set_index('gene_id')
    genes = set(target.index); hits = set(target.index[target.transcriptome_effect_FDR.le(.05)])
    rows = []
    for key, group in members.groupby('module_key'):
        observed = set(group.gene_id) & genes; n = len(observed); count = len(observed & hits)
        enough = n >= 5 and n / len(group) >= .5
        rows.append({'module_key': key, 'measured_targets': n, 'module_genes': len(group), 'measured_fraction': n / len(group),
            'transcriptome_response_hits': count, 'target_universe': len(genes), 'universe_response_hits': len(hits),
            'p_value': float(hypergeom.sf(count - 1, len(genes), len(hits), n)) if enough else None,
            'status': 'tested_target_response_enrichment' if enough else 'not_evaluable_coverage',
            'direction_not_tested': True, 'same_celltype_as_plaque_macrophage': False,
            'assay_role': 'KD_transcriptome_effect_not_CAD_truth_not_program_specific_response', 'new_independent_validation': False})
    result = pd.DataFrame(rows); result['q_value'] = benjamini_hochberg(result.p_value)
    author = pd.read_parquet(P / 'author/program_gene_mapping_audit.parquet')
    author = author.loc[author.included].copy()
    overlaps = []
    for key, group in members.groupby('module_key'):
        a = set(group.gene_id)
        for program, group2 in author.groupby('ProgramID'):
            b = set(group2.gene_id)
            overlaps.append({'module_key': key, 'author_program': program, 'overlap_genes': sorted(a & b, key=int),
                'overlap_count': len(a & b), 'jaccard': len(a & b) / len(a | b), 'module_fraction': len(a & b) / len(a),
                'role': 'descriptive_overlap_not_independent_enrichment_or_directional_validation'})
    return [save('perturbation_coverage_audit', audit), save('perturbation_target_support', result),
            save('author_program_overlap', pd.DataFrame(overlaps))]


def program_qc() -> list[Path]:
    rows, donor_checks, weights = [], [], []
    for ct in C['programs']['cell_types']:
        folder = P / 'programs' / ct.replace(' ', '_')
        cells = pd.read_parquet(folder / 'projected_cell_usage.parquet')
        w = pd.read_parquet(folder / 'gene_weights.parquet'); weights.append(w)
        for (role, study, program), group in cells.groupby(['reference_role','study','program_id'], observed=True):
            rows.append({'cell_type': ct, 'reference_role': role, 'study': study, 'program_id': program,
                'cells': len(group), 'donor_labels': group.donor_id.nunique(), 'mean_usage': group.usage.mean(),
                'median_usage': group.usage.median(), 'nonzero_usage_fraction': group.usage.gt(0).mean()})
        donor = cells.groupby(['reference_role','study','donor_id','program_id'], observed=True).agg(
            usage=('usage','mean'), library=('library_size_all_atlas_genes','mean')).reset_index()
        for (role, program), group in donor.groupby(['reference_role','program_id'], observed=True):
            corr = spearmanr(group.usage, group.library)
            donor_checks.append({'cell_type': ct, 'reference_role': role, 'program_id': program,
                'donor_labels': len(group), 'studies': group.study.nunique(),
                'donor_mean_library_spearman': float(corr.statistic) if np.isfinite(corr.statistic) else None,
                'source_person_uniqueness_verified': False})
    catalog = pd.read_parquet(ROOT / 'data/processed/candidate_scope/candidate_scope_20261023/candidates.parquet')
    w = pd.concat(weights, ignore_index=True).merge(catalog[['gene_id','gene_symbol','chromosome']], on='gene_id', how='left', validate='many_to_one')
    w['family'] = np.select([w.gene_symbol.str.match(r'^OR\d',na=False), w.gene_symbol.str.match(r'^RP[LS]\d',na=False),
        w.gene_symbol.str.startswith('MT-',na=False)], ['olfactory','ribosomal','mitochondrial'], default='other')
    return [save('program_study_usage_qc', pd.DataFrame(rows)), save('program_donor_library_qc', pd.DataFrame(donor_checks)),
            save('program_gene_biology_audit', w)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if check_receipt(O / 'evaluation_complete.json'): return
    if not check_receipt(O / 'candidates_complete.json') or not check_receipt(O / 'source_audit_complete.json'):
        raise ValueError('Freeze program candidates and source audit first')
    members, aliases = membership()
    paths = [save('fixed_membership', members), save('member_aliases', aliases)]
    inputs = [Path(__file__), ROOT / 'src/cardio_mechanism_system/program_repair.py',
        P / 'gene_rankings.parquet', P / 'base_modules.parquet', *paths]
    inputs += [ROOT / C['functional_data'] / (a + '_measured.parquet') for a in C['evaluation']['assays']]
    inputs += list((ROOT / C['cohort_data'] / 'cohort').glob('*.parquet'))
    inputs += [ROOT / C['public_cohort_data'] / 'mesa_expression_by_gene.parquet', ROOT / C['pilot_data'] / 'folds.parquet',
        ROOT / C['perturbation_data'] / 'endothelial_perturbation_universe.parquet', P / 'author/program_gene_mapping_audit.parquet']
    record = {'inputs': {str(p.resolve()): digest_file(p) for p in inputs}, 'settings': C['evaluation'],
        'all_outcomes_previously_exposed': True, 'candidate_membership_fixed_before_current_outcome_read': True,
        'cohort_family': 'all_unique_gene_sets_all_cohorts_endpoints_and_roles_BH_together',
        'perturbation_family': 'all_unique_sets_with_coverage_BH_together',
        'PESA_scaling': 'fit_folds_not0_only_heldout_fold0_no_refit',
        'MESA_GSE43292_scaling': 'within_cohort_descriptive_not_prediction',
        'LDL_functional_endpoint_not_macrophage_experiment': True,
        'program_overlap': 'descriptive_only_no_independent_validation_claim'}
    protocol = O / 'evaluation_protocol_v2.json'
    if protocol.exists() and json.loads(protocol.read_text(encoding='utf8')) != record: raise ValueError('Evaluation inputs changed')
    if not protocol.exists(): save_json(protocol, record)
    stages = [('functional', functional), ('cohort', lambda: cohort_review(members)),
        ('perturbation', lambda: perturbation_review(members)), ('program_QC', program_qc)]
    for stage, function in stages:
        receipt = O / (stage + '_evaluation_complete.json')
        if check_receipt(receipt): stage_files = [Path(p) for p in json.loads(receipt.read_text(encoding='utf8'))['outputs']]
        else:
            stage_files = function()
            save_json(receipt, {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in stage_files}})
        paths += stage_files
    save_json(O / 'evaluation_complete.json', {'status': 'complete', 'outputs': {str(p.resolve()): digest_file(p) for p in paths},
        'new_blind_test_claim': False, 'clinical_accuracy_or_causality_claim': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): main()
