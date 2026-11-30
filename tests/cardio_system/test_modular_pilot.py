"""Small fixtures for identity, training boundaries, evidence mapping and probabilities."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import linregress
from sklearn.metrics import balanced_accuracy_score

from cardio_mechanism_system.modular_pilot import (
    acquire_asset, align_feature_table, digest_file, log_cpm_from_counts,
    make_group_folds, map_regulatory_targets, module_features_train_only,
    paired_bootstrap_difference, prediction_metrics, save_json,
    score_regulatory_ulm, training_expression_mask,
)


def test_repeated_participant_stays_in_one_fold_deterministically() -> None:
    samples = [str(i) for i in range(48)]
    people = [str(i//2) for i in range(48)]
    y = np.array([(i//2) % 4 for i in range(48)])
    a = make_group_folds(samples, people, y, folds=3, seed=6)
    b = make_group_folds(samples, people, y, folds=3, seed=6)
    pd.testing.assert_frame_equal(a, b)
    assert a.groupby('subject_id').fold.nunique().eq(1).all()


def test_feature_identity_cannot_join_by_row_position() -> None:
    f = pd.DataFrame({'sample_id': ['b', 'a'], 'x': [20, 10]})
    assert align_feature_table(f, ['a', 'b']).x.tolist() == [10, 20]
    with pytest.raises(ValueError):
        align_feature_table(f, ['a', 'c'])
    with pytest.raises(ValueError):
        align_feature_table(pd.concat([f, f.iloc[:1]]), ['a', 'b'])


@pytest.mark.parametrize('bad', [np.array([[.2, .2], [.1, .9]]), np.array([[1.1, -.1], [.2, .8]]),
                                 np.array([[np.nan, 0], [.2, .8]])])
def test_invalid_probability_matrices_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        prediction_metrics(np.array([0, 1]), bad)


def test_ordinal_metrics_respect_ordered_class_columns() -> None:
    metrics = prediction_metrics(np.array([0, 1, 2, 3]), np.eye(4)[[0, 1, 2, 0]])
    assert metrics['balanced_accuracy'] == .75
    assert metrics['ordinal_mae'] == .75


def test_fixed_module_normalization_is_training_only() -> None:
    expr = pd.DataFrame({'1': [0., 2., 100.], '2': [0., 2., 100.]})
    members = pd.DataFrame({'module_key': ['m', 'm'], 'gene_id': ['1', '2']})
    train, test, names, audit = module_features_train_only(expr, members, np.array([0, 1]), np.array([2]), minimum_genes=2)
    assert train[:, 0].tolist() == [-1, 1]
    assert test[0, 0] == 99
    assert audit.eligible.all() and names == ['m']


def test_low_expression_filter_cannot_see_test_values() -> None:
    expr = pd.DataFrame({'train_low': [-1., -1., 20.], 'train_high': [2., 3., -1.]})
    assert training_expression_mask(expr, np.array([0, 1])).tolist() == [False, True]


def test_invariant_training_genes_do_not_pass_module_coverage() -> None:
    expr = pd.DataFrame({'1': [1., 1., 20.], '2': [1., 2., 30.]})
    members = pd.DataFrame({'module_key': ['m', 'm'], 'gene_id': ['1', '2']})
    with pytest.raises(ValueError, match='No fixed modules'):
        module_features_train_only(expr, members, np.array([0, 1]), np.array([2]), minimum_genes=2)


def test_symbol_ambiguity_and_conflicting_edges_are_retained_in_audit() -> None:
    catalog = pd.DataFrame({'gene_id': ['1', '2', '3', '4'], 'gene_symbol': ['A', 'B', 'B', 'C']})
    net = pd.DataFrame({'source': ['TF']*5, 'target': ['A', 'B', 'missing', 'C', 'C'], 'weight': [1, 1, 1, 1, -1]})
    mapped, audit = map_regulatory_targets(net, catalog)
    assert mapped.target.tolist() == ['1']
    assert len(audit) == 5
    assert audit.mapping_status.tolist()[1:3] == ['ambiguous_exact_symbol', 'unresolved_symbol']
    assert audit.conflicting_weight.sum() == 2


def test_sparse_ulm_matches_independent_simple_regression_with_intercept() -> None:
    expr = pd.DataFrame([[1., 3., 2., 4., 2.5], [2., 0., 4., 1., 5.]], columns=list('abcde'))
    net = pd.DataFrame({'source': ['S']*3, 'target': list('abc'), 'weight': [1., -1., .5]})
    scores, audit = score_regulatory_ulm(expr, net, minimum_targets=3)
    for i, row in enumerate(expr.to_numpy()):
        fit = linregress([1, -1, .5, 0, 0], row)
        assert scores.iloc[i, 0] == pytest.approx(fit.slope/fit.stderr)
    assert audit.measured_targets.tolist() == [3]


def test_ulm_target_coverage_and_zero_samples_are_explicit() -> None:
    expr = pd.DataFrame([[0., 0., 0., 0.]], columns=list('abcd'))
    net = pd.DataFrame({'source': ['S']*3, 'target': list('abc'), 'weight': [1., -1., .5]})
    scores, _ = score_regulatory_ulm(expr, net, minimum_targets=3)
    assert scores.iloc[0, 0] == 0
    scores, audit = score_regulatory_ulm(expr, net, minimum_targets=4)
    assert scores.empty and not audit.eligible.any()


def test_complete_library_denominator_survives_unmapped_gene_exclusion() -> None:
    raw = pd.DataFrame({'ens_gene': ['a', 'b', 'c'], 's': [10., 20., 70.]})
    mapping = pd.DataFrame({'published_ensembl_id': ['a', 'b', 'c'], 'gene_id': ['1', '1', None]})
    expr, audit = log_cpm_from_counts(raw, mapping, ['s'])
    assert expr.loc['s', '1'] == pytest.approx(np.log2(300000+.5))
    assert audit.unresolved_or_ambiguous_rows.iloc[0] == 1
    assert audit.complete_library_expected_counts.iloc[0] == 100
    assert audit.output_NCBI_genes.iloc[0] == 1


def test_count_mapping_cannot_drop_unaccounted_original_rows() -> None:
    raw = pd.DataFrame({'ens_gene': ['a', 'b'], 's': [10., 20.]})
    mapping = pd.DataFrame({'published_ensembl_id': ['a'], 'gene_id': ['1']})
    with pytest.raises(ValueError, match='every original'):
        log_cpm_from_counts(raw, mapping, ['s'])


def test_receipt_protects_existing_raw_and_checks_requested_checksum(tmp_path: Path) -> None:
    path = tmp_path / 'raw.bin'
    path.write_bytes(b'original')
    save_json(path.with_name(path.name+'.receipt.json'), {'sha256': digest_file(path)})
    assert acquire_asset('https://example.invalid/', path)['sha256'] == digest_file(path)
    with pytest.raises(ValueError, match='requested author checksum'):
        acquire_asset('https://example.invalid/', path, expected_sha256='bad')
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Raw asset changed'):
        acquire_asset('https://example.invalid/', path)


def test_identical_paired_predictions_have_zero_difference() -> None:
    y = np.tile(np.arange(4), 4)
    p = np.eye(4)[y]
    result = paired_bootstrap_difference(y, p, p, seed=5, draws=25)
    assert result['ci_95'] == [0, 0]
    assert result['balanced_accuracy_difference'] == 0


def test_paired_bootstrap_matches_explicit_stratified_resampling() -> None:
    y = np.array([0, 0, 0, 1, 1, 2, 2, 3])
    first = np.eye(4)[[0, 1, 0, 1, 2, 2, 1, 3]]
    second = np.eye(4)[[1, 1, 0, 1, 1, 0, 2, 0]]
    rng = np.random.default_rng(17)
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    expected = []
    for _ in range(40):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        expected.append(balanced_accuracy_score(y[ix], first[ix].argmax(axis=1)) -
                        balanced_accuracy_score(y[ix], second[ix].argmax(axis=1)))
    result = paired_bootstrap_difference(y, first, second, seed=17, draws=40)
    assert result['ci_95'] == pytest.approx(np.quantile(expected, [.025, .975]))
