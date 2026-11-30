"""Synthetic tests for count-depth matching, disjoint nulls and denominator guards."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cardio_mechanism_system.hepg2_depth_audit import (
    balanced_draws, compile_programs, count_ratio, make_batches, pooled_effects,
    stable_rng, thin_molecules,
)


def test_thinning_preserves_full_denominator_with_complement():
    a = thin_molecules(np.array([20, 30]), 100, 40, stable_rng(4, 'T', 0))
    b = thin_molecules(np.array([20, 30]), 100, 40, stable_rng(4, 'T', 0))
    np.testing.assert_array_equal(a, b)
    assert (a >= 0).all() and (a <= np.array([20, 30])).all() and a.sum() <= 40
    np.testing.assert_array_equal(thin_molecules(np.array([20, 30]), 100, 100, stable_rng(1, 'T', 0)), [20, 30])
    assert thin_molecules(np.array([20, 80]), 100, 40, stable_rng(4, 'T', 0)).sum() == 40
    with pytest.raises(ValueError, match='Invalid'):
        thin_molecules(np.array([50, 60]), 100, 40, stable_rng(1, 'T', 0))


def test_pooled_count_ratio_does_not_log_unequal_batch_depths_first():
    batches = [{'target_counts': np.array([0, 1]), 'control_counts': np.array([100, 100]),
                'target_total': 2, 'control_total': 200},
               {'target_counts': np.array([100, 100]), 'control_counts': np.array([1, 1]),
                'target_total': 200, 'control_total': 2}]
    observed, expected, effect, measured = pooled_effects(batches)
    np.testing.assert_array_equal(observed, [100, 101])
    np.testing.assert_array_equal(expected, [101, 101])
    assert effect[1] == 0 and effect[0] < 0 and measured.all()


def test_expected_count_filter_uses_controls_and_keeps_zero_target():
    batches = [{'target_counts': np.array([0, 100]), 'control_counts': np.array([50, 0]),
                'target_total': 100, 'control_total': 100}]
    _, _, effect, keep = pooled_effects(batches)
    assert keep.tolist() == [True, False] and effect[0] < 0
    with pytest.raises(ValueError):
        count_ratio(np.array([1]), np.array([-1]))


def test_program_target_exclusion_preserves_unresolved_source_denominator():
    paths = pd.DataFrame({'pathway_id': ['P'], 'pathway_name': ['signature'], 'source_requested_members': [6]})
    membership = pd.DataFrame({'pathway_id': ['P', 'P', 'P'], 'gene_id': ['1', '2', '3']})
    programs, arrays, union = compile_programs(['1', '2', '3'], '1', paths, membership, minimum_members=1)
    assert programs.iloc[0].requested_members == 5 and programs.iloc[0].mapped_measured_members == 2
    assert not programs.iloc[0].evaluable_gene_coverage
    assert arrays[0].tolist() == [1, 2] and union.tolist() == [1, 2]


def fixture():
    metadata = pd.DataFrame({'source_cell_index': range(8), 'target': ['T']+['non-targeting']*7,
        'gem_group': [1]*8})
    matrix = sparse.csr_matrix([[4, 6], [8, 12], [12, 18], [4, 6], [6, 9], [10, 15], [2, 3], [16, 24]])
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    return metadata, matrix, totals


def test_matched_null_cells_are_disjoint_and_draws_deterministic():
    cells, matrix, totals = fixture()
    batches, audit = make_batches(matrix, cells, totals, 'T', minimum_controls=4)
    assert len(batches) == 1 and not audit.strict_old_gate_pass.any()
    kwargs = dict(target='T', seed=42, draws=5, pooled_gene_mask=np.ones(2, bool),
        minimum_members=1, requested_members=np.array([2]))
    result, picked = balanced_draws(matrix, cells, totals, batches, [np.array([0, 1])], np.array([0, 1]), **kwargs)
    again, selected = balanced_draws(matrix, cells, totals, batches, [np.array([0, 1])], np.array([0, 1]), **kwargs)
    pd.testing.assert_frame_equal(result, again)
    pd.testing.assert_frame_equal(picked, selected)
    for row in picked.itertuples(index=False):
        assert len(row.control_source_indices) == row.target_cells == 1
        assert not set(row.control_source_indices) & set(row.pseudo_target_source_indices)
        assert row.real_equalized_UMI == min(row.target_total_UMI, row.matched_control_total_UMI)


def test_missing_controls_and_duplicate_cells_are_audited_or_rejected():
    cells, matrix, totals = fixture()
    _, audit = make_batches(matrix, cells, totals, 'T', minimum_controls=20)
    assert not audit.eligible.any() and audit.exclusion_reason.ne('').all()
    cells.loc[1, 'source_cell_index'] = 0
    with pytest.raises(ValueError, match='identity'):
        make_batches(matrix, cells, totals, 'T', minimum_controls=4)
