"""Audited public cohort joins and fixed-module observational validation."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def geo_header(path: Path) -> str:
    """Read metadata only, leaving expression in its own table."""
    lines = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            lines.append(line)
            if line.startswith('!series_matrix_table_begin'):
                return ''.join(lines)
    raise ValueError('Missing GEO table marker')


def pesa_person_code(title: str) -> str:
    """Use the author's public participant code, never GEO row positions."""
    matches = re.findall(r'(?<![A-Za-z0-9])SUAZ_\d+(?!\d)', str(title))
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous public PESA participant code')
    return matches[0]


def link_pesa_modalities(rna: pd.DataFrame, methylation: pd.DataFrame) -> pd.DataFrame:
    """Check one-to-one people and matching public age, sex and burden fields."""
    parts = []
    for modality, frame in [('rna', rna), ('methylation', methylation)]:
        d = frame[['sample_id', 'title', 'age', 'gender', 'pesa score']].copy()
        d['person_code'] = d.title.map(pesa_person_code)
        if d.person_code.duplicated().any() or d.sample_id.duplicated().any():
            raise ValueError('Duplicate PESA person or modality sample')
        parts.append(d.drop(columns='title').rename(columns={
            c: modality + '_' + c for c in ['sample_id', 'age', 'gender', 'pesa score']}))
    joined = parts[0].merge(parts[1], on='person_code', how='outer', validate='one_to_one', indicator=True)
    if not joined._merge.eq('both').all():
        raise ValueError('Unpaired PESA modality sample; inspect original metadata')
    for col in ['age', 'gender', 'pesa score']:
        if not joined['rna_' + col].eq(joined['methylation_' + col]).all():
            raise ValueError('PESA modality characteristics conflict: ' + col)
    joined = joined.drop(columns='_merge')
    joined['cohort_id'] = 'PESA'
    joined['subject_id'] = 'PESA:' + joined.person_code
    joined['rna_matrix_available'] = True
    joined['methylation_matrix_available'] = False
    joined['linkage_scope'] = 'public_author_code_not_crosswalk_to_private_identifiers'
    return joined


def map_ensembl_genes(published: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Map through the frozen NCBI catalogue; symbols never rescue ambiguity."""
    if published.ens_gene.isna().any() or published.ens_gene.duplicated().any():
        raise ValueError('Missing or duplicate published Ensembl identifier')
    index: dict[str, set[str]] = {}
    for row in candidates[['gene_id', 'dbXrefs']].itertuples(index=False):
        for token in str(row.dbXrefs).split('|'):
            if token.startswith('Ensembl:ENSG'):
                index.setdefault(token.split(':', 1)[1].split('.')[0], set()).add(str(row.gene_id))
    records = []
    for row in published[['ens_gene', 'ext_gene']].itertuples(index=False):
        identifier = str(row.ens_gene).split('.')[0]
        matches = sorted(index.get(identifier, set())) if re.fullmatch(r'ENSG\d+', identifier) else []
        status = ('unique_frozen_NCBI_Ensembl_xref' if len(matches) == 1 else
                  'ambiguous_current_NCBI_xref' if matches else 'unresolved_current_NCBI_xref')
        records.append({'published_ensembl_id': str(row.ens_gene), 'published_symbol': row.ext_gene,
                        'canonical_ensembl_id': identifier, 'candidate_gene_ids': matches,
                        'gene_id': matches[0] if len(matches) == 1 else None,
                        'mapping_status': status, 'symbol_used_to_override_id': False})
    out = pd.DataFrame(records)
    out['gene_id'] = out.gene_id.astype('string')
    return out


def align_pesa_expression(frame: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Match actual matrix column labels to people; allow arbitrary column order."""
    if list(frame.columns[:2]) != ['ens_gene', 'ext_gene'] or frame.columns.duplicated().any():
        raise ValueError('Unexpected PESA expression schema')
    columns = list(frame.columns[2:])
    codes = [pesa_person_code(c) for c in columns]
    if len(set(codes)) != len(codes) or set(codes) != set(links.person_code):
        raise ValueError('Expression columns do not match registered PESA people')
    lookup = links.set_index('person_code').rna_sample_id.to_dict()
    ordered = links.rna_sample_id.tolist()
    out = frame.rename(columns=dict(zip(columns, [lookup[c] for c in codes])))
    values = out[ordered].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite PESA normalized expression')
    return out[['ens_gene', 'ext_gene'] + ordered]


def validate_subject_splits(assignments: pd.DataFrame) -> None:
    """A person's visits, tissues and modalities must stay in one split."""
    required = {'cohort_id', 'subject_id', 'sample_id', 'split'}
    if not required <= set(assignments) or assignments[list(required)].isna().any().any():
        raise ValueError('Missing cohort split identity')
    if assignments.duplicated(['cohort_id', 'sample_id']).any():
        raise ValueError('Duplicate assigned cohort sample')
    if assignments.groupby(['cohort_id', 'subject_id']).split.nunique().gt(1).any():
        raise ValueError('One person crosses split boundaries')


def expression_variable_genes(frame: pd.DataFrame) -> set[str]:
    """Exclude nonfinite or invariant rows with no reference to outcomes."""
    if frame.gene_id.isna().any() or frame.gene_id.duplicated().any():
        raise ValueError('Expression gene key invalid')
    values = frame.drop(columns='gene_id').to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1) & (values.std(axis=1) > 1e-12)
    return set(frame.loc[valid, 'gene_id'].astype(str))


def fixed_module_scores(
    expression: pd.DataFrame, membership: pd.DataFrame, *, cohort_id: str,
    allowed_genes: set[str], minimum_genes: int, minimum_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score frozen members on a shared gene set, auditing every exclusion.

    These are descriptive within-cohort z scores. No prediction split or
    prospective accuracy is inferred from this normalization.
    """
    if minimum_genes < 2 or not 0 < minimum_fraction <= 1:
        raise ValueError('Invalid fixed-module coverage thresholds')
    if membership.duplicated(['branch', 'module_id', 'gene_id']).any():
        raise ValueError('Duplicate module member')
    available = expression_variable_genes(expression) & allowed_genes
    samples = list(expression.columns[1:])
    indexed = expression.set_index('gene_id')
    score_parts, audit_parts = [], []
    for (branch, module), group in membership.groupby(['branch', 'module_id'], sort=True):
        genes = sorted(set(group.gene_id.astype(str)) & available)
        fraction = len(genes) / len(group)
        eligible = len(genes) >= minimum_genes and fraction >= minimum_fraction
        selected = group.copy()
        selected['module_key'] = branch + ':' + module
        selected['cohort_id'] = cohort_id
        selected['gene_measured_in_cohort'] = selected.gene_id.isin(set(expression.gene_id))
        selected['in_shared_variable_background'] = selected.gene_id.isin(allowed_genes)
        selected['used_for_score'] = selected.gene_id.isin(genes) & eligible
        selected['module_measured_genes'] = len(genes)
        selected['module_measured_fraction'] = fraction
        selected['module_evaluable'] = eligible
        selected['exclusion_reason'] = np.where(eligible, '', 'below_prespecified_coverage')
        audit_parts.append(selected)
        if not eligible:
            continue
        values = indexed.loc[genes, samples].to_numpy(dtype=float)
        z = (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)
        score_parts.append(pd.DataFrame({'sample_id': samples, 'cohort_id': cohort_id,
            'module_key': branch + ':' + module, 'branch': branch, 'module_id': module,
            'score': z.mean(axis=0), 'used_gene_count': len(genes),
            'passes_graph_and_seed_gate': bool(group.passes_graph_and_seed_gate.iloc[0])}))
    scores = pd.concat(score_parts, ignore_index=True) if score_parts else pd.DataFrame(columns=[
        'sample_id', 'cohort_id', 'module_key', 'branch', 'module_id', 'score',
        'used_gene_count', 'passes_graph_and_seed_gate'])
    return scores, pd.concat(audit_parts, ignore_index=True)


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> dict[str, Any]:
    """Correlate residual ranks with an explicit effective degrees-of-freedom."""
    x, y, c = np.asarray(x, float), np.asarray(y, float), np.asarray(covariates, float)
    if c.ndim != 2 or len(x) != len(y) or len(c) != len(x):
        raise ValueError('Association dimensions differ')
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(c).all(axis=1)
    x, y, c = x[valid], y[valid], c[valid]
    design = np.column_stack([np.ones(len(x)), c])
    rank = int(np.linalg.matrix_rank(design)) if len(x) else 0
    df = len(x) - rank - 1
    result: dict[str, Any] = {'n': len(x), 'design_rank': rank, 'df': df,
                              'effect': None, 'p_value': None, 'status': 'not_evaluable'}
    if df < 3:
        return result
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx -= design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ry -= design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    norm = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if norm < 1e-12:
        return result
    rho = float(np.clip(rx @ ry / norm, -1, 1))
    t = abs(rho) * np.sqrt(df / max(1e-15, 1 - rho * rho))
    return {**result, 'effect': rho, 'p_value': float(2 * stats.t.sf(t, df)),
            'status': 'tested_approximate_partial_spearman'}


def benjamini_hochberg(values: pd.Series) -> pd.Series:
    """Correct tested hypotheses while retaining missing/undefined tests."""
    out = pd.Series(np.nan, index=values.index, dtype=float)
    present = values.dropna().astype(float)
    if not present.between(0, 1).all():
        raise ValueError('Invalid p value')
    if present.empty:
        return out
    ordered = present.sort_values(kind='stable')
    adjusted = ordered.to_numpy() * len(ordered) / np.arange(1, len(ordered) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    out.loc[ordered.index] = adjusted
    return out


def paired_tissue_test(scores: pd.DataFrame, samples: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compare actual patient pairs without treating 64 tissues as 64 people."""
    joined = scores[['sample_id', 'score']].merge(
        samples[['sample_id', 'subject_id', 'tissue_role']], on='sample_id', validate='one_to_one')
    if len(joined) != len(scores) or joined.duplicated(['subject_id', 'tissue_role']).any():
        raise ValueError('Invalid paired tissue identity')
    wide = joined.pivot(index='subject_id', columns='tissue_role', values='score')
    if not {'plaque', 'adjacent_early_lesion'} <= set(wide):
        raise ValueError('Missing required tissue condition')
    if wide[['plaque', 'adjacent_early_lesion']].isna().any().any():
        raise ValueError('Unpaired tissue sample')
    wide['difference'] = wide.plaque - wide.adjacent_early_lesion
    difference = wide.difference.to_numpy(float)
    nonzero = difference[np.abs(difference) > 1e-12]
    p = float(stats.wilcoxon(difference, alternative='two-sided', method='auto').pvalue) if len(nonzero) else 1.0
    return {'n': len(wide), 'effect': float(np.median(difference)), 'p_value': p,
            'status': 'tested_paired_tissue_support', 'positive_pair_fraction': float((difference > 0).mean())}, wide.reset_index()


@dataclass(frozen=True)
class CohortTask:
    """Separate module features, adjustment covariates and endpoint labels."""
    features: pd.DataFrame
    covariates: pd.DataFrame
    outcomes: pd.DataFrame
    metadata: dict[str, Any]


def load_cohort_task(store: Path, cohort_id: str) -> CohortTask:
    """A strict reader preventing burden labels from entering module features."""
    if cohort_id not in {'PESA', 'MESA'}:
        raise ValueError('This reader only supports registered expression cohorts')
    stem = cohort_id.lower()
    features = pd.read_parquet(store / 'analysis' / (stem + '_module_scores.parquet'))
    expected = {'sample_id', 'cohort_id', 'module_key', 'branch', 'module_id', 'score',
                'used_gene_count', 'passes_graph_and_seed_gate'}
    if set(features) != expected:
        raise ValueError('Feature contract changed or contains an outcome')
    covariates = pd.read_parquet(store / 'cohort' / (stem + '_covariates.parquet'))
    outcomes = pd.read_parquet(store / 'cohort' / (stem + '_outcomes.parquet'))
    if covariates.sample_id.duplicated().any() or outcomes.duplicated(['sample_id', 'endpoint_id']).any():
        raise ValueError('Invalid cohort task keys')
    if not set(features.sample_id) <= set(covariates.sample_id) or not set(outcomes.sample_id) <= set(covariates.sample_id):
        raise ValueError('Cohort task contains an unregistered sample')
    return CohortTask(features, covariates, outcomes, {
        'cohort_id': cohort_id, 'observational_association_only': True,
        'same_person_three_biomarker_chain_complete': False,
        'predictive_accuracy_claimed': False, 'untouched_final_test': False})
