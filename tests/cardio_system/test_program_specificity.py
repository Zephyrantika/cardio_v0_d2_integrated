"""Small fixtures for control matching and descriptive technical references."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cardio_mechanism_system.program_specificity import (
    control_baseline, matched_gene_sets, member_sensitivity,
    program_overlaps, technical_family_reference, tied_rank_bins,
)


def test_control_baseline_uses_full_depth_and_ignores_target_expression():
    cells = pd.DataFrame({'target': ['non-targeting', 'non-targeting', 'X'],
                          'retained_feature_UMI_sum': [10, 20, 1000]})
    genes = pd.DataFrame({'gene_id': ['1', '2'], 'symbol': ['A', 'B']})
    catalog = pd.DataFrame({'gene_id': ['2', '1'], 'chromosome': ['MT', '1']})
    matrix = sparse.csr_matrix([[1, 0], [0, 2], [999, 0]])
    result = control_baseline(matrix, cells, genes, catalog)
    np.testing.assert_allclose(result.control_mean_CPM, [50000, 50000])
    np.testing.assert_allclose(result.control_detection_fraction, [.5, .5])
    assert result.mitochondrial_chromosome.tolist() == [False, True]
    assert result.expression_bin.nunique() == 1
    matrix[2, 0] = 0
    pd.testing.assert_frame_equal(result, control_baseline(matrix, cells, genes, catalog))


def test_tied_bins_preserve_ties_and_do_not_depend_on_row_order():
    values = np.array([0., 0., 0., 1., 2., 2., 3.])
    result = tied_rank_bins(values)
    assert result[0] == result[1] == result[2]
    assert result[4] == result[5]
    np.testing.assert_array_equal(tied_rank_bins(values[::-1])[::-1], result)
    with pytest.raises(ValueError):
        tied_rank_bins([np.nan])


def match_fixture():
    ids = [str(i) for i in range(8)]
    baseline = pd.DataFrame({'gene_id': ids, 'chromosome_resolved': True,
                              'matching_stratum': ['a']*6+['b']*2})
    effects = pd.DataFrame({'gene_id': ids, 'pooled_log2_count_ratio': [3., 3., .1, -.1, 99., 0., 0., 0.],
                             'control_expected_ge10': [True]*8})
    return baseline, effects


def test_matches_exclude_focal_and_target_and_are_deterministic():
    baseline, effects = match_fixture()
    args = (baseline, effects, ['0', '1'], {'0', '1'}, '4')
    kwargs = dict(target='X', pathway_id='R-HSA-1', seed=7, draws=9)
    summary, strata, draws = matched_gene_sets(*args, **kwargs)
    assert summary['matching_evaluable'] and summary['beyond_matched_gene_sets']
    assert strata.candidate_genes.tolist() == [3]
    for ids in draws.matched_gene_ids:
        assert len(ids) == len(set(ids)) == 2 and set(ids) <= {'2', '3', '5'}
    pd.testing.assert_frame_equal(draws, matched_gene_sets(*args, **kwargs)[2])
    baseline = baseline.iloc[::-1]
    pd.testing.assert_frame_equal(draws, matched_gene_sets(baseline, *args[1:], **kwargs)[2])


def test_insufficient_exact_stratum_does_not_borrow_nearby_genes():
    baseline, effects = match_fixture()
    baseline.loc[baseline.gene_id.eq('1'), 'matching_stratum'] = 'c'
    summary, strata, draws = matched_gene_sets(baseline, effects, ['0', '1'], {'0', '1'}, '4',
        target='X', pathway_id='R-HSA-1', seed=7)
    assert not summary['matching_evaluable'] and draws.empty
    assert not summary['beyond_matched_gene_sets']
    assert not strata.stratum_matchable.all()


def test_single_extreme_gene_does_not_count_as_direction_stability():
    members = pd.DataFrame({'gene_id': ['1', '2', '3'], 'pooled_log2_count_ratio': [10., -1., -1.]})
    result, audit = member_sensitivity(members, target='X', pathway_id='R-HSA-1')
    assert not result['driver_direction_stable']
    assert result['top_driver_removed_mean'] == -1
    assert not audit.loc[audit.gene_id.eq('1'), 'leave_one_out_same_nonzero_direction'].iloc[0]


@pytest.mark.parametrize('values', [[1., 1., 1.], [-1., -2., -3.]])
def test_distributed_member_response_retains_direction(values):
    result, _ = member_sensitivity(pd.DataFrame({'gene_id': ['1', '2', '3'],
        'pooled_log2_count_ratio': values}), target='X', pathway_id='R-HSA-1')
    assert result['driver_direction_stable']


def test_empty_or_single_member_does_not_pass_robustness():
    for values, ids in [([], []), ([1.], ['1'])]:
        result, _ = member_sensitivity(pd.DataFrame({'gene_id': ids, 'pooled_log2_count_ratio': values}),
            target='X', pathway_id='R-HSA-1')
        assert not result['driver_direction_stable']


def test_simultaneous_reference_uses_heldout_draws_and_both_methods():
    comparison = pd.DataFrame({'target': ['X', 'Y'], 'pathway_id': ['R1', 'R1'],
        'balanced_median': [10., 10.], 'pooled_count_delta': [10., 0.],
        'evaluable_gene_coverage': True, 'pooled_count_evaluable': True})
    values = np.tile([-1., 0., 1.], 66).tolist()+[0.]
    draws = pd.DataFrame([{'target': target, 'pathway_id': 'R1', 'draw': i,
        'balanced_null_delta': v, 'pooled_count_null_delta': v} for target in ['X', 'Y'] for i, v in enumerate(values)])
    pairs, methods, calibration = technical_family_reference(comparison, draws)
    assert pairs.both_methods_beyond_technical_family.tolist() == [True, False]
    assert calibration.draw.tolist() == list(range(99, 199))
    np.testing.assert_allclose(methods.reference_null_SD, np.sqrt(66/98))
    draws.loc[draws.draw.eq(198), 'balanced_null_delta'] = 20.
    _, changed, altered = technical_family_reference(comparison, draws)
    np.testing.assert_allclose(methods.reference_null_SD, changed.reference_null_SD)
    assert altered.maximum_abs_standardized_deviation.iloc[-1] == pytest.approx(20/np.sqrt(66/98))


def test_zero_variance_is_audited_instead_of_infinite_evidence():
    comparison = pd.DataFrame({'target': ['X'], 'pathway_id': ['R1'], 'balanced_median': [10.],
        'pooled_count_delta': [10.], 'evaluable_gene_coverage': [True], 'pooled_count_evaluable': [True]})
    draws = pd.DataFrame({'target': 'X', 'pathway_id': 'R1', 'draw': range(199),
        'balanced_null_delta': 0., 'pooled_count_null_delta': np.arange(199)%3-1.})
    pairs, methods, _ = technical_family_reference(comparison, draws)
    assert not pairs.both_methods_beyond_technical_family.any()
    assert methods.loc[methods.method.eq('balanced'), 'technical_exclusion_reason'].tolist() == ['zero_null_SD']


def test_overlaps_retain_shared_members_and_do_not_count_empty_as_equal():
    sets = {('X', 'A'): {'1', '2'}, ('X', 'B'): {'1', '2'}, ('X', 'C'): set()}
    result = program_overlaps(['A', 'B', 'C'], sets)
    assert result.identical_nonempty_gene_sets.tolist() == [True, False, False]
    assert result.Jaccard.iloc[0] == 1
    assert result.Jaccard.iloc[1:].isna().all()
