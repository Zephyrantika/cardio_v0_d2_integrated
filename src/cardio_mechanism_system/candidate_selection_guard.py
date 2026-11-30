"""Conservative audit for candidates preselected on the same graph scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cardio_mechanism_system.candidate_specificity import empirical_candidate_comparison
from cardio_mechanism_system.mechanism_cohorts import benjamini_hochberg


def apply_selection_guard(
    candidates: pd.DataFrame, maxima: pd.DataFrame, *, expected_controls: int = 199,
    fdr: float = .05, absolute_tolerance: float = 1e-15, relative_tolerance: float = 1e-10,
) -> pd.DataFrame:
    """Compare every candidate with each null query's whole-universe maximum.

    This guards selection of a gene using the same original-network statistic.
    Approximate matching and previous outcome exposure still limit inference.
    """
    if (candidates.empty or candidates.duplicated(['query', 'gene_id']).any()
            or maxima.duplicated(['query', 'draw']).any() or not 0 < fdr < 1
            or not set(candidates['query']) <= set(maxima['query'])):
        raise ValueError('Invalid candidate identities or control draws')
    if (not maxima.all_candidate_genes_included.eq(True).all()
            or maxima.gene_count.nunique() != 1 or maxima.gene_count.iloc[0] < 1):
        raise ValueError('Max controls must cover a single complete candidate universe')
    pieces = []
    for query, group in candidates.groupby('query', sort=True):
        controls = maxima.loc[maxima['query'].eq(query)].sort_values('draw')
        if len(controls) != expected_controls or controls.draw.tolist() != list(range(expected_controls)):
            raise ValueError('Missing or inconsistent maximum-control draws')
        values = controls.maximum_normalized_gene_support.to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any() or (values > 1+1e-12).any():
            raise ValueError('Invalid normalized universe maximum')
        frame = empirical_candidate_comparison(group.normalized_gene_support.to_numpy(float),
            np.broadcast_to(values, (len(group), expected_controls)), expected_controls=expected_controls,
            absolute_tolerance=absolute_tolerance, relative_tolerance=relative_tolerance)
        result = group.copy()
        result['selection_max_empirical_p'] = frame.empirical_p.to_numpy()
        result['max_controls_at_least_observed'] = frame.controls_at_least_observed.to_numpy()
        pieces.append(result)
    result = pd.concat(pieces, ignore_index=True)
    result = result.rename(columns={
        'candidate_comparative_support': 'fixed_gene_exploratory_support_before_selection_guard',
        'phenotype_and_internal_function_candidate': 'exploratory_joint_flag_before_selection_guard',
        'review_status': 'review_status_before_selection_guard',
    })
    result['selection_max_q'] = benjamini_hochberg(result.selection_max_empirical_p)
    result['selection_guard_pass'] = result.selection_max_q.lt(fdr) & result.positive_network_support
    result['candidate_comparative_support'] = (
        result.fixed_gene_exploratory_support_before_selection_guard & result.selection_guard_pass)
    result['phenotype_and_internal_function_candidate'] = (
        result.candidate_comparative_support & result.internally_supported_programs.gt(0))
    result['review_status'] = np.select([
        result.phenotype_and_internal_function_candidate,
        result.internally_supported_programs.gt(0),
        result.significant_biological_programs.gt(0),
    ], ['followup_candidate_after_conservative_selection_audit',
        'internal_function_supported_selection_aware_phenotype_not_established',
        'functional_response_without_repeatable_and_specific_support'], default='measured_no_qualifying_support')
    # This cycle cannot supply new independent experimental or clinical evidence.
    result['validated_mechanism'] = False
    result['independent_validation'] = False
    result['global_module_gate_overridden'] = False
    result['selection_guard_scope'] = 'whole_gene_universe_maximum_approximate_HPO_controls'
    return result
