"""A selected high scorer cannot pass only because its fixed-gene null is low."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.candidate_selection_guard import apply_selection_guard


def _inputs():
    candidates = pd.DataFrame(dict(query=['lipid','lipid'], gene_id=['1','2'],
        normalized_gene_support=[.2,.4], positive_network_support=[True,True],
        candidate_comparative_support=[True,True], phenotype_and_internal_function_candidate=[True,True],
        review_status=['old','old'], internally_supported_programs=[1,1],
        significant_biological_programs=[1,1]))
    maxima = pd.DataFrame(dict(query=['lipid']*3, draw=[0,1,2],
        maximum_normalized_gene_support=[.3,.5,.8], gene_count=[100]*3,
        all_candidate_genes_included=[True]*3))
    return candidates, maxima


def test_maximum_null_removes_optimism_from_selected_fixed_gene_test():
    candidates, maxima = _inputs()
    result = apply_selection_guard(candidates, maxima, expected_controls=3)
    assert result.selection_max_empirical_p.tolist() == [1.,.75]
    assert result.fixed_gene_exploratory_support_before_selection_guard.all()
    assert not result.candidate_comparative_support.any()
    assert not result.phenotype_and_internal_function_candidate.any()
    assert not result.validated_mechanism.any()
    assert not result.global_module_gate_overridden.any()


def test_missing_duplicate_or_partial_control_universes_cannot_pass():
    candidates, maxima = _inputs()
    for bad in [maxima.iloc[:2], pd.concat([maxima, maxima.iloc[:1]]),
                maxima.assign(all_candidate_genes_included=[True,False,True]),
                maxima.assign(draw=[0,1,3])]:
        with pytest.raises(ValueError):
            apply_selection_guard(candidates, bad, expected_controls=3)


def test_control_and_candidate_order_does_not_change_identity_matched_results():
    candidates, maxima = _inputs()
    first = apply_selection_guard(candidates, maxima, expected_controls=3).set_index('gene_id')
    second = apply_selection_guard(candidates.iloc[::-1], maxima.iloc[::-1], expected_controls=3).set_index('gene_id')
    assert np.allclose(first.sort_index().selection_max_q, second.sort_index().selection_max_q)
