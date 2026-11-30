"""Acquire and evaluate a coherent PESA/MESA/tissue public-data release."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy import stats
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.mechanism_cohorts import (
    align_pesa_expression, benjamini_hochberg, expression_variable_genes, fixed_module_scores,
    geo_header, link_pesa_modalities, load_cohort_task, map_ensembl_genes,
    paired_tissue_test, partial_spearman, pesa_person_code, validate_subject_splits,
)
from cardio_mechanism_system.public_cohorts import map_geo_probes, parse_geo_metadata, read_geo_expression

ROOT = Path(__file__).resolve().parents[1]


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small table without optional packages."""
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return f'{value:.4g}' if np.isfinite(value) else '—'
        return str(value).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(map(str, frame.columns)) + ' |',
        '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
        ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None)])


class MechanismCohorts:
    """Keep old releases intact and write a separately frozen research release."""

    def __init__(self, config: Path) -> None:
        self.config = config.resolve()
        self.c = yaml.safe_load(self.config.read_text(encoding='utf-8'))
        self.raw, self.data, self.out = [ROOT / self.c[k] for k in ['raw', 'processed', 'output']]
        self.parent = ROOT / self.c['parent_processed']
        self.public = ROOT / self.c['public_cohorts']
        self.logger = configure_logger()
        self.table_counts: list[dict[str, Any]] = []

    def save(self, name: str, frame: pd.DataFrame) -> None:
        """Write a processed table with dimensions in a structured event."""
        path = self.data / (name + '.parquet')
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        record = {'table': name, 'rows': len(frame), 'columns': len(frame.columns)}
        self.table_counts.append(record)
        self.logger.info(json.dumps(record))

    def verify_parent(self) -> None:
        """Verify the immutable parent and all its recorded files."""
        seal = json.loads((ROOT / self.c['parent_seal']).read_text(encoding='utf-8'))
        for section in ['inputs', 'outputs']:
            for name, info in seal[section].items():
                path = ROOT / name
                if not path.is_file() or path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
                    raise ValueError('Parent release changed: ' + name)
        self.logger.info('parent_release_verified')

    def protocol(self) -> None:
        """Record the analysis contract before obtaining any new outcomes."""
        self.out.mkdir(parents=True, exist_ok=True)
        body = {'release_id': self.c['release_id'], 'settings': self.c,
            'config_sha256': file_hash(self.config), 'fixed_module_sha256': file_hash(
                self.parent / 'module_gene_membership.parquet'),
            'analysis_scope': 'fixed_modules_observational_association_not_prediction',
            'module_scores_do_not_use_endpoint_labels': True,
            'prior_MESA_exposure': 'metadata_and_expression_already_inspected_no_untouched_final_test_claim',
            'PESA_burden_order_is_a_rank_not_an_equally_spaced_clinical_severity_scale': True}
        path = self.out / 'protocol.json'
        if path.exists():
            old = json.loads(path.read_text(encoding='utf-8'))
            if old['contract'] != body:
                raise ValueError('Analysis contract changed; use a new release')
        else:
            write_json(path, {'recorded_utc': datetime.now(timezone.utc).isoformat(), 'contract': body})

    def acquire(self) -> None:
        """Fetch only explicitly listed public assets, never overwrite raw data."""
        self.raw.mkdir(parents=True, exist_ok=True)
        interim = ROOT / 'data/interim/cardio_mechanism_cohorts' / self.c['release_id']
        interim.mkdir(parents=True, exist_ok=True)
        for source in self.c['sources']:
            target = self.raw / source['file']
            receipt = target.with_name(target.name + '.receipt.json')
            if target.exists():
                if not receipt.exists() or json.loads(receipt.read_text(encoding='utf-8'))['sha256'] != file_hash(target):
                    raise ValueError('Existing raw asset has no valid receipt: ' + target.name)
                continue
            partial = interim / (target.name + '.partial')
            if partial.exists():
                raise ValueError('Inspect partial acquisition before retry: ' + str(partial))
            self.logger.info('download_start ' + target.name)
            total = 0
            with urlopen(source['url'], timeout=45) as response, partial.open('xb') as stream:
                expected = response.headers.get('Content-Length')
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    total += len(chunk)
                    if total > source['max_bytes']:
                        raise ValueError('Unexpected public asset size')
            if expected and total != int(expected):
                raise ValueError('Truncated public asset')
            with gzip.open(partial, 'rb') as stream:
                while stream.read(4 * 1024 * 1024):
                    pass
            partial.rename(target)
            write_json(receipt, {**source, 'bytes': total, 'sha256': file_hash(target),
                'acquired_utc': datetime.now(timezone.utc).isoformat(), 'gzip_CRC_verified': True,
                'protocol_sha256_before_acquisition': file_hash(self.out / 'protocol.json')})
            self.logger.info('download_verified ' + target.name)

    def inputs(self) -> list[Path]:
        """List exactly the files needed to reproduce this release."""
        result = [self.config, Path(__file__), ROOT / 'src/cardio_mechanism_system/mechanism_cohorts.py',
            ROOT / 'src/cardio_mechanism_system/public_cohorts.py', ROOT / 'src/cardio_mechanism_system/io.py',
            ROOT / 'tests/cardio_system/test_mechanism_cohorts.py', ROOT / 'AGENTS.md', ROOT / 'pyproject.toml',
            ROOT / self.c['draft'], ROOT / self.c['private_gateway'], ROOT / self.c['parent_seal'],
            self.parent / 'candidate_dimension.parquet', self.parent / 'module_gene_membership.parquet',
            self.parent / 'module_registry.parquet', self.out / 'protocol.json']
        result += list(self.raw.glob('*'))
        result += [self.public / name for name in ['mesa_expression_by_gene.parquet',
            'mesa_covariates_not_outcomes.parquet', 'mesa_atherosclerosis_outcomes.parquet',
            'nhanes_inputs_and_covariates.parquet', 'nhanes_paired_mortality_registry.parquet']]
        return sorted(set(p.resolve() for p in result))

    def freeze(self) -> dict[str, Any]:
        """Fail if the data or contract differ from an earlier build attempt."""
        records = {p.as_posix() if not p.is_relative_to(ROOT) else p.relative_to(ROOT).as_posix():
                   {'bytes': p.stat().st_size, 'sha256': file_hash(p)} for p in self.inputs()}
        path = self.out / 'input_freeze.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != records:
            raise ValueError('Frozen inputs changed; use a new release')
        write_json(path, records)
        return records

    def prepare_pesa(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Materialize public people, paired modality links, endpoints and RNA."""
        metadata = {}
        for accession in ['GSE221615', 'GSE220622']:
            wide, audit = parse_geo_metadata(geo_header(self.raw / (accession + '_series_matrix.txt.gz')), accession)
            metadata[accession] = wide
            self.save('audit/' + accession + '_sample_fields', audit)
            self.save('cohort/' + accession + '_public_samples', wide)
        links = link_pesa_modalities(metadata['GSE221615'], metadata['GSE220622'])
        self.save('cohort/pesa_modality_links', links)
        samples = links[['subject_id', 'rna_sample_id', 'person_code']].rename(columns={'rna_sample_id': 'sample_id'})
        samples['cohort_id'] = 'PESA'
        samples['specimen'] = 'whole_blood_RNA'
        self.save('cohort/pesa_samples', samples)
        cov = samples[['sample_id']].copy()
        cov['age'] = pd.to_numeric(links.rna_age, errors='raise')
        cov['sex'] = links.rna_gender
        self.save('cohort/pesa_covariates', cov)
        order = {label: rank for rank, label in enumerate(self.c['analysis']['PESA_order'])}
        original = links['rna_pesa score']
        if not original.isin(order).all():
            raise ValueError('Unknown PESA burden category')
        outcomes = pd.DataFrame({'sample_id': samples.sample_id, 'endpoint_id': 'ordered_pesa_burden',
            'value_original': original, 'value': original.map(order).astype(float),
            'observed': True, 'definition': 'No<Focal<Intermediate<Generalized_extent_not_IVUS',
            'not_IVUS': True, 'prospective_prediction_claimed': False})
        self.save('cohort/pesa_outcomes', outcomes)
        normalized = pd.read_csv(self.raw / 'GSE221615_normalizedCounts.tsv.gz', sep='\t',
                                 dtype={'ens_gene': 'string', 'ext_gene': 'string'})
        aligned = align_pesa_expression(normalized, links)
        mapping = map_ensembl_genes(aligned[['ens_gene', 'ext_gene']], candidates)
        self.save('audit/pesa_ensembl_gene_mapping', mapping)
        accepted = mapping.loc[mapping.gene_id.notna(), ['published_ensembl_id', 'gene_id']]
        joined = accepted.merge(aligned.rename(columns={'ens_gene': 'published_ensembl_id'}),
                                 on='published_ensembl_id', validate='one_to_one')
        expression = joined[['gene_id'] + samples.sample_id.tolist()].groupby('gene_id', sort=True).median().reset_index()
        aggregation = joined.groupby('gene_id').agg(published_ensembl_ids=('published_ensembl_id', list)).reset_index()
        aggregation['rule'] = 'median_all_uniquely_mapped_Ensembl_rows_no_outcome_selection'
        self.save('cohort/pesa_expression_by_gene', expression)
        self.save('audit/pesa_gene_aggregation', aggregation)
        count_ids = pd.read_csv(self.raw / 'GSE221615_rsemCounts.tsv.gz', sep='\t',
                                usecols=['ens_gene', 'ext_gene'], dtype=str)
        count_ids['in_author_normalized_matrix'] = count_ids.ens_gene.isin(aligned.ens_gene)
        count_ids['filter_rule'] = 'inherited_author_CPM_gt1_in_approximately80percent_then_TMM_no_new_outcome_filter'
        self.save('audit/pesa_author_expression_filter', count_ids)
        self.save('audit/pesa_expression_row_counts', pd.DataFrame([{
            'input_rsem_gene_rows': len(count_ids), 'author_normalized_rows': len(aligned),
            'excluded_by_author_filter': int((~count_ids.in_author_normalized_matrix).sum()),
            'accepted_Ensembl_rows': len(joined), 'canonical_output_genes': len(expression),
            'unresolved_or_ambiguous_mapping_rows': int(mapping.gene_id.isna().sum()),
            'mapping_collapsed_rows': len(joined) - len(expression),
            'raw_rows_deleted': 0, 'new_log_transform_applied': False}]))
        return expression

    def prepare_tissue(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Keep same-person tissue contrasts and all probe mapping exclusions."""
        path = self.raw / 'GSE43292_series_matrix.txt.gz'
        samples, fields = parse_geo_metadata(geo_header(path), 'GSE43292')
        samples['subject_id'] = 'GSE43292:' + samples.patient
        samples['cohort_id'] = 'GSE43292'
        samples['tissue_role'] = samples.tissue.map({'Atheroma plaque': 'plaque',
            'Macroscopically intact tissue': 'adjacent_early_lesion'})
        if samples.tissue_role.isna().any() or samples.duplicated(['subject_id', 'tissue_role']).any():
            raise ValueError('Invalid published tissue pair')
        if not samples.groupby('subject_id').tissue_role.nunique().eq(2).all():
            raise ValueError('Incomplete tissue pair')
        self.save('cohort/tissue_samples', samples)
        self.save('audit/tissue_sample_fields', fields)
        self.save('cohort/tissue_outcomes', samples[['sample_id', 'subject_id', 'tissue_role']])
        matrix = read_geo_expression(path, samples.sample_id.tolist())
        with gzip.open(self.raw / 'GPL6244.annot.gz', 'rt', encoding='utf-8') as stream:
            for line in stream:
                if line.startswith('!platform_table_begin'):
                    break
            else:
                raise ValueError('Missing platform table')
            annotation = pd.read_csv(stream, sep='\t', comment='!', dtype=str, low_memory=False)
        mapping = map_geo_probes(annotation, candidates)
        mapping['present_in_expression'] = mapping.probe_id.isin(matrix.probe_id)
        if not set(matrix.probe_id) <= set(mapping.probe_id):
            raise ValueError('Expression probes absent from published annotation')
        self.save('audit/tissue_probe_gene_mapping', mapping)
        selected = mapping.loc[mapping.eligible_gene_mapping & mapping.present_in_expression, ['probe_id', 'gene_id']]
        joined = selected.merge(matrix, on='probe_id', validate='one_to_one')
        expression = joined.drop(columns='probe_id').groupby('gene_id', sort=True).median().reset_index()
        self.save('cohort/tissue_expression_by_gene', expression)
        self.save('audit/tissue_gene_aggregation', joined.groupby('gene_id').agg(probe_ids=('probe_id', list)).reset_index())
        self.save('audit/tissue_expression_row_counts', pd.DataFrame([{
            'input_probe_rows': len(matrix), 'accepted_probe_rows': len(joined),
            'unresolved_or_ambiguous_probe_rows': len(matrix) - len(joined),
            'output_genes': len(expression), 'raw_rows_deleted': 0,
            'aggregation_rule': 'median_all_unique_current_Gene_ID_probes'}]))
        return expression

    def association_rows(self, cohort: str, scores: pd.DataFrame) -> list[dict[str, Any]]:
        """Evaluate every fixed, covered module without selecting on significance."""
        cov = pd.read_parquet(self.data / ('cohort/' + cohort.lower() + '_covariates.parquet'))
        outcomes = pd.read_parquet(self.data / ('cohort/' + cohort.lower() + '_outcomes.parquet'))
        rows = []
        numeric = ['age'] if cohort == 'PESA' else ['age_numeric', 'bcell_numeric', 'tcell_numeric', 'nkcell_numeric', 'neutro_numeric']
        categorical = ['sex'] if cohort == 'PESA' else ['racegendersite']
        for key, group in scores.groupby('module_key', sort=True):
            for endpoint, labels in outcomes.groupby('endpoint_id', sort=True):
                joined = group.merge(cov, on='sample_id', validate='one_to_one').merge(
                    labels[['sample_id', 'value']], on='sample_id', validate='one_to_one')
                needed = numeric + categorical + ['score', 'value']
                observed = joined[needed].notna().all(axis=1)
                d = joined.loc[observed].copy()
                ranked = d[numeric].rank(method='average')
                dummies = pd.get_dummies(d[categorical].astype(str), drop_first=True, dtype=float)
                c = pd.concat([ranked, dummies], axis=1).to_numpy(float)
                estimate = partial_spearman(d.score.to_numpy(float), d.value.to_numpy(float), c)
                if estimate['n'] < self.c['analysis']['minimum_association_people']:
                    estimate.update(effect=None, p_value=None, status='too_few_complete_people')
                unadjusted = partial_spearman(d.score.to_numpy(float), d.value.to_numpy(float), np.empty((len(d), 0)))
                row = group.iloc[0]
                rows.append({'cohort_id': cohort, 'module_key': key, 'branch': row.branch,
                    'module_id': row.module_id, 'endpoint_id': endpoint,
                    'passes_graph_and_seed_gate': bool(row.passes_graph_and_seed_gate),
                    'n_input': len(joined), 'n_excluded_missing_covariate_or_endpoint': int((~observed).sum()),
                    'covariates': numeric + categorical, **estimate,
                    'unadjusted_effect': unadjusted['effect'], 'unadjusted_p_value': unadjusted['p_value'],
                    'effect_definition': 'adjusted_residual_rank_correlation',
                    'prediction_or_causality_claimed': False})
        return rows

    def build(self) -> None:
        """Acquire once, materialize sources, and run the predeclared comparisons."""
        self.verify_parent()
        self.protocol()
        self.acquire()
        self.freeze()
        self.data.mkdir(parents=True, exist_ok=True)
        candidates = pd.read_parquet(self.parent / 'candidate_dimension.parquet')
        membership = pd.read_parquet(self.parent / 'module_gene_membership.parquet')
        self.save('analysis/frozen_module_membership', membership)
        pesa = self.prepare_pesa(candidates)
        tissue = self.prepare_tissue(candidates)
        mesa = pd.read_parquet(self.public / 'mesa_expression_by_gene.parquet')
        self.save('cohort/mesa_covariates', pd.read_parquet(self.public / 'mesa_covariates_not_outcomes.parquet'))
        self.save('cohort/mesa_outcomes', pd.read_parquet(self.public / 'mesa_atherosclerosis_outcomes.parquet'))
        common = expression_variable_genes(pesa) & expression_variable_genes(mesa)
        self.save('analysis/shared_expression_gene_background', pd.DataFrame({'gene_id': sorted(common)}))
        all_scores, all_coverage, rows = {}, [], []
        cfg = self.c['analysis']
        for cohort, expression in [('PESA', pesa), ('MESA', mesa), ('tissue', tissue)]:
            scores, coverage = fixed_module_scores(expression, membership, cohort_id=cohort,
                allowed_genes=common, minimum_genes=cfg['minimum_module_genes'],
                minimum_fraction=cfg['minimum_module_fraction'])
            all_scores[cohort] = scores
            all_coverage.append(coverage)
            self.save('analysis/' + cohort.lower() + '_module_scores', scores)
            if cohort != 'tissue':
                rows += self.association_rows(cohort, scores)
        coverage = pd.concat(all_coverage, ignore_index=True)
        self.save('analysis/module_gene_coverage_audit', coverage)
        tissue_samples = pd.read_parquet(self.data / 'cohort/tissue_samples.parquet')
        for key, group in all_scores['tissue'].groupby('module_key', sort=True):
            estimate, pairs = paired_tissue_test(group, tissue_samples)
            pairs['module_key'] = key
            self.save('analysis/tissue_pairs/' + key.replace(':', '_'), pairs)
            row = group.iloc[0]
            rows.append({'cohort_id': 'GSE43292', 'module_key': key, 'branch': row.branch,
                'module_id': row.module_id, 'endpoint_id': 'plaque_minus_adjacent_early_lesion',
                'passes_graph_and_seed_gate': bool(row.passes_graph_and_seed_gate),
                'n_input': tissue_samples.subject_id.nunique(), 'n_excluded_missing_covariate_or_endpoint': 0,
                'covariates': ['same_patient_pair'], **estimate,
                'unadjusted_effect': None, 'unadjusted_p_value': None,
                'effect_definition': 'median_paired_difference_in_within_cohort_module_z_score',
                'prediction_or_causality_claimed': False})
        results = pd.DataFrame(rows)
        results['fdr_family'] = np.where(results.passes_graph_and_seed_gate, 'preexisting_graph_gate_modules', 'other_modules_exploratory')
        results['q_value'] = np.nan
        for _, group in results.groupby('fdr_family'):
            results.loc[group.index, 'q_value'] = benjamini_hochberg(group.p_value)
        results['fdr_pass'] = results.q_value.lt(cfg['alpha'])
        self.save('analysis/module_association_results', results)
        comparisons = []
        for key in sorted(results.module_key.unique()):
            group = results.loc[results.module_key.eq(key)]
            p = group.loc[group.cohort_id.eq('PESA')]
            for endpoint in ['plaque', 'cac']:
                m = group.loc[group.cohort_id.eq('MESA') & group.endpoint_id.eq(endpoint)]
                if len(p) != 1 or len(m) != 1:
                    continue
                a, b = p.iloc[0], m.iloc[0]
                same = bool(pd.notna(a.effect) and pd.notna(b.effect) and a.effect * b.effect > 0)
                comparisons.append({'module_key': key, 'branch': a.branch,
                    'passes_graph_and_seed_gate': bool(a.passes_graph_and_seed_gate),
                    'MESA_endpoint': endpoint, 'PESA_effect': a.effect, 'PESA_q': a.q_value,
                    'MESA_effect': b.effect, 'MESA_q': b.q_value, 'same_direction': same,
                    'both_FDR_pass_and_same_direction': same and bool(a.fdr_pass) and bool(b.fdr_pass),
                    'not_independent_final_test_claim': True})
        comparison = pd.DataFrame(comparisons)
        self.save('analysis/cross_cohort_comparison', comparison)
        self.catalogue(pesa, mesa, tissue)
        for cohort in ['PESA', 'MESA']:
            task = load_cohort_task(self.data, cohort)
            self.logger.info(json.dumps({'reader': cohort, 'feature_rows': len(task.features), 'endpoint_rows': len(task.outcomes)}))
        qc = {'tables': self.table_counts, 'cohorts_not_joined_as_same_people': True,
              'raw_rows_deleted': 0, 'mapping_audits_preserved': True,
              'module_membership_unchanged': file_hash(self.parent / 'module_gene_membership.parquet'),
              'outcomes_excluded_from_features': True, 'runtime': runtime_versions()}
        write_json(self.out / 'processing_qc.json', qc)
        summary = {'release_id': self.c['release_id'], 'status': 'built_pending_full_tests',
            'PESA_people': pesa.shape[1] - 1, 'PESA_current_genes': len(pesa),
            'PESA_methylation_links': len(pd.read_parquet(self.data / 'cohort/pesa_modality_links.parquet')),
            'PESA_methylation_matrix_downloaded': False, 'MESA_people': mesa.shape[1] - 1,
            'GSE43292_people': tissue_samples.subject_id.nunique(), 'GSE43292_tissue_samples': len(tissue_samples),
            'shared_variable_genes': len(common), 'frozen_modules': membership[['branch', 'module_id']].drop_duplicates().shape[0],
            'module_tests': len(results), 'FDR_pass_by_cohort': {str(k): int(v) for k, v in results.groupby('cohort_id').fdr_pass.sum().items()},
            'same_direction_both_FDR_PESA_MESA_comparisons': int(comparison.both_FDR_pass_and_same_direction.sum()) if len(comparison) else 0,
            'three_biomarker_omics_IVUS_chain_complete': False, 'predictive_accuracy_gain_claimed': False,
            'causal_validation_claimed': False, 'graph_rebuilt': False, 'modules_refitted': False,
            'private_gateway_preserved': self.c['private_gateway']}
        summary = json.loads(json.dumps(summary, default=lambda x: int(x) if isinstance(x, np.integer) else x))
        write_json(self.out / 'summary.json', summary)
        self.report(summary, results, coverage, comparison)

    def catalogue(self, pesa: pd.DataFrame, mesa: pd.DataFrame, tissue: pd.DataFrame) -> None:
        """Make data roles, joins and actual modality availability machine-readable."""
        resources = []
        paths = [p for p in self.data.rglob('*.parquet') if not p.name.startswith('resource_catalog')]
        paths += [self.public / name for name in ['mesa_expression_by_gene.parquet',
            'nhanes_inputs_and_covariates.parquet', 'nhanes_paired_mortality_registry.parquet']]
        for p in sorted(paths):
            resources.append({'resource_id': p.relative_to(ROOT).as_posix(), 'path': p.relative_to(ROOT).as_posix(),
                              'sha256': file_hash(p), 'bytes': p.stat().st_size})
        self.save('catalog/resource_catalog', pd.DataFrame(resources))
        roles = pd.DataFrame([{'cohort_id': k, 'role': v, 'untouched_final_test': False,
            'same_person_link_across_cohorts': False} for k, v in self.c['roles'].items()])
        self.save('catalog/cohort_roles', roles)
        linkage = pd.read_parquet(self.data / 'cohort/pesa_modality_links.parquet')
        sample_rows = []
        for r in linkage.itertuples(index=False):
            for sample in [r.rna_sample_id, r.methylation_sample_id]:
                sample_rows.append({'cohort_id': 'PESA', 'subject_id': r.subject_id,
                    'sample_id': sample, 'split': 'observational_primary_no_prediction_split'})
        for s in mesa.columns[1:]:
            sample_rows.append({'cohort_id': 'MESA', 'subject_id': 'MESA:' + s,
                'sample_id': s, 'split': 'cross_cohort_replication_previously_exposed'})
        t = pd.read_parquet(self.data / 'cohort/tissue_samples.parquet')
        sample_rows += [{'cohort_id': 'GSE43292', 'subject_id': r.subject_id, 'sample_id': r.sample_id,
            'split': 'paired_tissue_support'} for r in t.itertuples(index=False)]
        assignments = pd.DataFrame(sample_rows)
        validate_subject_splits(assignments)
        self.save('benchmark/subject_assignments', assignments)
        mapping = pd.DataFrame([
            {'requirement': 'LDL-C_urate_hsCRP_inputs', 'source': 'NHANES', 'status': 'available_without_paired_omics'},
            {'requirement': 'phenotype_constrained_propagation', 'source': 'existing_frozen_graph', 'status': 'preserved_not_retrained'},
            {'requirement': 'stable_modules_and_key_nodes', 'source': 'frozen_38_modules_8_graph_gate_passes', 'status': 'membership_preserved_not_causal_truth'},
            {'requirement': 'module_external_support', 'source': 'PESA_MESA_GSE43292', 'status': 'observational_and_paired_tissue_tests'},
            {'requirement': 'same_person_three_biomarkers_omics_IVUS', 'source': 'private_gateway_or_future_approved_cohort', 'status': 'not_available'},
        ])
        self.save('catalog/draft_requirement_mapping', mapping)

    def report(self, s: dict[str, Any], results: pd.DataFrame, coverage: pd.DataFrame, comparison: pd.DataFrame) -> None:
        """Deliver a readable data migration report with all positive/negative tests."""
        coverage_summary = coverage.drop_duplicates(['cohort_id', 'module_key']).groupby('cohort_id').agg(
            modules=('module_key', 'size'), evaluable=('module_evaluable', 'sum'),
            median_coverage=('module_measured_fraction', 'median')).reset_index()
        evidence_summary = results.groupby(['cohort_id', 'passes_graph_and_seed_gate']).agg(
            tested=('p_value', 'count'), FDR_pass=('fdr_pass', 'sum'), median_n=('n', 'median')).reset_index()
        ranked = results.loc[results.passes_graph_and_seed_gate].sort_values(['q_value', 'cohort_id'])
        ranked = ranked[['cohort_id', 'module_key', 'endpoint_id', 'n', 'effect', 'p_value', 'q_value']]
        lines = ['# 心血管项目：公开主队列调整与实际验证', '', '日期：2026年10月31日。', '',
            '**已接入PESA，形成PESA主研究、MESA跨队列复核、NHANES三化验与结局、配对组织补充验证的数据结构。**', '',
            '本轮检验固定模块的观察性关联，未训练新的预测器；没有把相关性、组织差异或数据量增加写成精度提升。', '',
            '## 具体调整', '',
            f'- PESA：{s["PESA_people"]}人、{s["PESA_current_genes"]:,}个可唯一映射的当前NCBI基因；RNA和甲基化样本通过作者SUAZ编号逐人对应。甲基化只登记样本映射，未下载大型测量矩阵。',
            '- PESA公开样本字段为年龄、性别、动脉粥样硬化范围分级等；没有补写LDL-C、尿酸和hs-CRP数值。分级表示血管病变分布范围，不能称IVUS斑块负荷或未来事件。',
            f'- MESA：沿用已整理的{s["MESA_people"]}人单核细胞表达和plaque/CAC。年龄来自Exam1而表达描述为Exam5，病变测量时间未完整核实；因此只做观察性复核。',
            f'- GSE43292：{s["GSE43292_people"]}人、{s["GSE43292_tissue_samples"]}份组织，保持斑块与同人邻近早期病变组织配对；不称健康对照或冠脉组织。',
            '- NHANES：继续独立保存三项指标、协变量和死亡随访。原有4289人输入、4272人随访资格、127例全因死亡/33例心脏疾病死因记录来自上一版整理，本轮未重训临床预测。',
            '- METSIM和SAMARA降为补充资料；原始数据和历史结果仍可查。LDL摄取等功能筛选保留各自实验终点，不与人体结局混合。', '',
            '## 模块能否在新数据中测量', '',
            f'固定原有{s["frozen_modules"]}个模块，PESA与MESA共有{s["shared_variable_genes"]:,}个可测且有变化的基因。每个模块至少5个成员且覆盖至少50%才能计分；缺失基因不补零。', '',
            markdown_table(coverage_summary), '',
            '同一模块在PESA与MESA使用完全相同的基因成员，分别按本队列基因z分数取平均。成员不按本轮病变标签挑选；这属于描述性表达分数，不能直接解释为模块激活方向。', '',
            '## 实际比较结果', '', markdown_table(evidence_summary), '',
            'FDR对所有预先通过结构门槛的模块跨队列、跨终点统一校正；其余模块另列探索性家族。下表效应在PESA/MESA中为调整后的秩相关，在组织中为配对分数差，数值不可互比。', '',
            markdown_table(ranked), '',
            f'PESA与MESA同时通过FDR且方向相同的“模块—MESA终点”组合：{s["same_direction_both_FDR_PESA_MESA_comparisons"]}个。全部比较保存在analysis/cross_cohort_comparison.parquet，包括未通过和方向不一致的结果。', '',
            'PESA调整年龄和性别；MESA调整年龄、raceGenderSite组合和四类细胞富集分数。PESA公开资料缺用药、血脂、完整细胞比例等混杂因素，显著关联仍不能证明模块致病。全血与单核细胞表达存在组织差异。', '',
            '## 对draft的支持与仍缺少的部分', '',
            '“表型输入→持续约束传播→稳定模块→关键节点→解释与外部验证”的方法主线保留，脂质、尿酸、炎症三个分支均保留。新增数据主要检验模块与疾病表型是否有关；不会把病变标签回灌到知识网络或重选模块。', '',
            '仍未获得同一人同时具备三项化验、组学和IVUS的数据，因此完整临床链条与IVUS预测仍未验证。网络节点贡献不等于干预因果效应。PESA/MESA不是同一批人，各队列内部连接，跨队列只比较模块证据。', '',
            'MESA已在先前阶段查看，PESA在本轮结束后也属于已使用数据。今后用它们调参后需要另留独立队列，不能重新命名为从未见过的最终测试。', '',
            '## 运行与读取', '',
            '```powershell', 'Set-Location D:/projects/phenotype-network-v0',
            '.venv/python.exe scripts/run_cardio_mechanism_cohorts.py',
            '```', '',
            '同一命令构建后运行完整测试并封存；完成后再次运行只读核验。数据与标签通过读取器分开返回：', '',
            '```python', 'from pathlib import Path',
            'from cardio_mechanism_system.mechanism_cohorts import load_cohort_task',
            f'store = Path("{self.data.as_posix()}")',
            'task = load_cohort_task(store, "PESA")',
            'X, covariates, y = task.features, task.covariates, task.outcomes', '```', '',
            f'私有数据继续通过[既有入口]({(ROOT / self.c["private_gateway"]).as_posix()})接入，结局单独提供；同人多组织、访视或模态不得跨训练/测试分组。', '',
            '## 数据来源', '',
            '- [PESA RNA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221615)',
            '- [PESA甲基化样本](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE220622)',
            '- [MESA](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56045)',
            '- [配对组织](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE43292)', '',
            'protocol.json记录先固定的协议；input_freeze.json及每份原始文件回执记录哈希；processing_qc.json及audit/保存过滤、映射、缺失和排除情况；pytest_receipt.json与completion_manifest.json在全测试通过后生成。', '']
        report = self.out / '公开主队列调整与验证报告.md'
        report.write_text('\n'.join(lines), encoding='utf-8')
        entry = '# 当前公开数据方案入口\n\n' + f'[本轮完整报告]({report.as_posix()})\n\n' + \
            f'数据目录：`{self.data.as_posix()}`。\n\n' + \
            'PESA负责机制与病变关联；MESA负责跨队列复核；NHANES保留三项化验与结局；GSE43292提供配对组织支持。\n\n' + \
            '运行：`.venv/python.exe scripts/run_cardio_mechanism_cohorts.py`。原始数据与历史封存版本保留。\n\n' + \
            f'[私有数据入口]({(ROOT / self.c["private_gateway"]).as_posix()})。当前尚无三化验、组学和IVUS同人完整数据。\n'
        (ROOT / 'CARDIO_MECHANISM_DATA_ENTRY.md').write_text(entry, encoding='utf-8')
        (ROOT / 'CARDIO_DATA_HUB.md').write_text(entry + '\n历史参考：\n\n' +
            '[上一版平台重组](D:/projects/phenotype-network-v0/outputs/cardio_evidence_store/evidence_store_20261030_v1/数据平台对照与重组结果.md)\n\n' +
            '[上一版公开队列审计](D:/projects/phenotype-network-v0/outputs/cardio_public_cohorts/cohort_review_20261030_v1/大型公开队列筛选与实际接入.md)\n', encoding='utf-8')

    def finalize(self) -> None:
        """Run required full tests with installed Windows DLL search directories."""
        self.verify_parent()
        inputs = self.freeze()
        env = os.environ.copy()
        prefix = Path(sys.executable).parent
        env['PATH'] = os.pathsep.join([str(prefix / 'Library/bin'), str(prefix / 'Scripts'), str(prefix), env.get('PATH', '')])
        env['PYTHONIOENCODING'] = 'utf-8'
        command = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider']
        self.logger.info('full_project_tests_start')
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
        log = self.out / 'pytest_full.txt'
        log.write_text(result.stdout + result.stderr, encoding='utf-8')
        write_json(self.out / 'pytest_receipt.json', {'command': command, 'returncode': result.returncode,
            'log_sha256': file_hash(log), 'last_lines': result.stdout.strip().splitlines()[-5:]})
        if result.returncode:
            raise RuntimeError('Full test suite failed; see ' + str(log))
        summary_path = self.out / 'summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        summary['status'] = 'complete'
        summary['full_tests'] = result.stdout.strip().splitlines()[-1]
        write_json(summary_path, summary)
        outputs = list(self.data.rglob('*.parquet')) + [p for p in self.out.iterdir() if p.is_file() and p.name != 'completion_manifest.json']
        outputs += [ROOT / 'CARDIO_MECHANISM_DATA_ENTRY.md']
        write_json(self.out / 'completion_manifest.json', {'release_id': self.c['release_id'], 'status': 'complete',
            'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
            'outputs': {p.relative_to(ROOT).as_posix(): {'bytes': p.stat().st_size, 'sha256': file_hash(p)} for p in outputs}})
        self.verify()

    def verify(self) -> None:
        """Read-only verification of every input and output, plus test receipt."""
        seal = json.loads((self.out / 'completion_manifest.json').read_text(encoding='utf-8'))
        for section in ['inputs', 'outputs']:
            for name, info in seal[section].items():
                path = ROOT / name
                if not path.is_file() or path.stat().st_size != info['bytes'] or file_hash(path) != info['sha256']:
                    raise ValueError('Release asset changed: ' + name)
        if json.loads((self.out / 'pytest_receipt.json').read_text(encoding='utf-8'))['returncode'] != 0:
            raise ValueError('Full tests not passed')
        self.logger.info(json.dumps({'status': 'verified', 'inputs': len(seal['inputs']), 'outputs': len(seal['outputs'])}))


def main() -> None:
    """Finish this complete public cohort milestone without repeated prompts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/cardio_mechanism_cohorts.yaml')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    release = MechanismCohorts(args.config)
    if args.verify_only or (release.out / 'completion_manifest.json').exists():
        release.verify()
        return
    if not (release.out / 'summary.json').exists():
        release.build()
    if not args.build_only:
        release.finalize()


if __name__ == '__main__':
    main()
