"""Candidate evidence filters without fitting to functional outcomes.

The matched-HPO comparison is exploratory because candidates and the graph
have already been inspected. It cannot override a failed module-level gate.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg


def normalized_gene_support(values: np.ndarray) -> np.ndarray:
    """Normalize over the entire fixed gene universe, never a selected subset."""
    x = np.asarray(values, dtype=float)
    if x.ndim not in (1, 2) or not x.shape[0] or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Expected finite nonnegative gene potentials')
    total = x.sum(axis=0)
    if np.any(total <= 0):
        raise ValueError('No positive gene support in a query or control')
    return x / total


def empirical_candidate_comparison(
    observed: np.ndarray, controls: np.ndarray, *, expected_controls: int,
    absolute_tolerance: float = 1e-15, relative_tolerance: float = 1e-10,
) -> pd.DataFrame:
    """Use inclusive plus-one upper tails and reject incomplete controls.

    All inputs must already use the same complete gene-universe denominator.
    Zero observed support cannot pass merely because controls are also zero.
    """
    x, null = np.asarray(observed, dtype=float), np.asarray(controls, dtype=float)
    if (x.ndim != 1 or null.ndim != 2 or null.shape != (len(x), expected_controls)
            or expected_controls < 1 or not len(x) or not np.isfinite(x).all()
            or not np.isfinite(null).all() or (x < 0).any() or (null < 0).any()
            or not np.isfinite([absolute_tolerance, relative_tolerance]).all()
            or absolute_tolerance < 0 or relative_tolerance < 0):
        raise ValueError('Invalid or incomplete candidate comparison')
    tolerance = absolute_tolerance + relative_tolerance * np.abs(x)
    exceeding = (null >= (x - tolerance)[:, None]).sum(axis=1)
    p = (1. + exceeding) / (1. + expected_controls)
    positive = x > 0
    p[~positive] = 1.
    return pd.DataFrame({
        'normalized_gene_support': x, 'matched_control_count': expected_controls,
        'controls_at_least_observed': exceeding, 'empirical_p': p,
        'control_mean_support': null.mean(axis=1),
        'control_median_support': np.median(null, axis=1),
        'control_95pct_support': np.quantile(null, .95, axis=1),
        'support_above_control_mean': x - null.mean(axis=1),
        'positive_network_support': positive,
        'tail_resolution': 1. / (expected_controls + 1),
    })


def deduplicate_functional_facts(links: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One query-gene-program fact retains all original module/version keys.

    Shared results must agree before deduplication. Missing split fits remain
    missing and cannot acquire internal support through an aggregation.
    """
    keys = ['query', 'gene_id', 'program_id']
    numeric = ['log2FC_all', 'log2FC_odd', 'log2FC_even', 'experiment_FDR',
               'within_target_FDR_odd', 'within_target_FDR_even']
    repeated = ['target', 'author_batch_program', 'external_functional_support',
                'internal_split_support', 'status'] + numeric
    required = keys + repeated + ['module_key', 'method']
    if not set(required) <= set(links) or links.empty or links[keys + ['module_key']].isna().any().any():
        raise ValueError('Missing functional identity or fields')
    frame = links.copy()
    frame['gene_id'] = frame.gene_id.astype(str)
    if not frame.gene_id.str.fullmatch(r'[1-9]\d*').all():
        raise ValueError('Expected canonical NCBI Gene IDs')
    for column in ['author_batch_program', 'external_functional_support', 'internal_split_support']:
        if frame[column].isna().any() or not frame[column].isin([True, False]).all():
            raise ValueError('Missing or malformed functional boolean: ' + column)
    # A label cannot identify multiple physical target genes inside this analysis.
    if frame.groupby('target').gene_id.nunique().gt(1).any():
        raise ValueError('Target maps to multiple genes')
    rows = []
    for identity, group in frame.groupby(keys, sort=True):
        if any(group[c].nunique(dropna=False) > 1 for c in repeated):
            raise ValueError('Inconsistent repeated functional fact: ' + str(identity))
        row = group.iloc[0]
        values = row[numeric].to_numpy(float)
        finite = bool(np.isfinite(values).all())
        same_direction = bool(finite and np.sign(values[0]) != 0
                              and np.sign(values[:3]).tolist() == [np.sign(values[0])] * 3)
        internal = bool(row.status == 'ok' and not row.author_batch_program
                        and row.external_functional_support and finite
                        and row.experiment_FDR < .05 and same_direction
                        and row.within_target_FDR_odd < .05 and row.within_target_FDR_even < .05)
        if internal != bool(row.internal_split_support):
            raise ValueError('Frozen internal support disagrees with actual split effects')
        rows.append({**dict(zip(keys, identity)), **{c: row[c] for c in repeated},
                     'module_keys': sorted(set(group.module_key)),
                     'algorithm_versions': sorted(set(group.method)),
                     'original_module_records': len(group),
                     'direction_consistent_recomputed': same_direction,
                     'independent_studies_added_by_duplicate': 0})
    result = pd.DataFrame(rows)
    return result, {'input_records': len(frame), 'output_unique_facts': len(result),
                    'deduplicated_records': len(frame) - len(result),
                    'removed_unresolved_records': 0, 'unresolved_identifiers': 0,
                    'unique_query_gene_pairs': len(result[['query', 'gene_id']].drop_duplicates()),
                    'unique_target_program_pairs': len(result[['gene_id', 'program_id']].drop_duplicates())}


def qualify_candidates(
    comparisons: pd.DataFrame, facts: pd.DataFrame, modules: pd.DataFrame, *, fdr: float = .05,
) -> pd.DataFrame:
    """Adjust all measured candidate pairs, then combine independent gate fields.

    'phenotype_and_internal_function_candidate' is a development review flag.
    A completed disease mechanism additionally needs the original module gate
    and independent evidence; neither is invented here.
    """
    keys = ['query', 'gene_id']
    if (not 0 < fdr < 1 or comparisons.duplicated(keys).any()
            or modules.module_key.duplicated().any()
            or 'passes_phenotype_gate' not in modules
            or modules.passes_phenotype_gate.isna().any()
            or not modules.passes_phenotype_gate.isin([True, False]).all()
            or facts.empty or facts.duplicated(keys + ['program_id']).any()):
        raise ValueError('Invalid candidate or module identities and gates')
    rows = []
    module_lookup = modules.set_index('module_key')
    for (query, gene), group in facts.groupby(keys, sort=True):
        module_keys = sorted({m for values in group.module_keys for m in values})
        if not set(module_keys) <= set(module_lookup.index):
            raise ValueError('Functional fact references an unknown module')
        subset = module_lookup.loc[module_keys]
        if not subset['query'].eq(query).all():
            raise ValueError('Candidate and module queries disagree')
        rows.append({'query': query, 'gene_id': gene, 'target': str(group.target.iloc[0]),
                     'measured_programs': len(group),
                     'significant_biological_programs': int(group.external_functional_support.sum()),
                     'internally_supported_programs': int(group.internal_split_support.sum()),
                     'internal_program_ids': sorted(group.loc[group.internal_split_support, 'program_id']),
                     'module_keys': module_keys,
                     'original_module_phenotype_gate': bool(subset.passes_phenotype_gate.any())})
    family = pd.DataFrame(rows)
    result = family.merge(comparisons, on=keys, how='left', validate='one_to_one', indicator=True)
    if not result['_merge'].eq('both').all():
        raise ValueError('Measured candidate lacks a complete matched comparison')
    result = result.drop(columns='_merge')
    if not np.isfinite(result.empirical_p).all() or not result.empirical_p.between(0, 1).all():
        raise ValueError('Invalid empirical probabilities')
    result['candidate_exploratory_q'] = benjamini_hochberg(result.empirical_p.astype(float))
    result['candidate_BH_family_size'] = len(result)
    result['candidate_comparative_support'] = (result.candidate_exploratory_q.lt(fdr)
                                               & result.positive_network_support)
    result['phenotype_and_internal_function_candidate'] = (
        result.candidate_comparative_support & result.internally_supported_programs.gt(0))
    result['independent_validation'] = False
    result['validated_mechanism'] = False
    result['candidate_selection_previously_exposed'] = True
    result['global_module_gate_overridden'] = False
    result['review_status'] = np.select([
        result.phenotype_and_internal_function_candidate,
        result.internally_supported_programs.gt(0),
        result.significant_biological_programs.gt(0),
    ], ['phenotype_comparison_and_internal_function_for_followup',
        'internal_function_only_phenotype_comparison_not_passed',
        'functional_response_without_internal_split_support'], default='measured_no_qualifying_support')
    return result
