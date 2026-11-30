"""Synthetic safeguards for background calibration and fair screening."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.public_background import (
    fit_background, relative_support, calibrated_partition, selected_gene_indices,
    empirical_upper_p, assert_pool_separation, maximum_module_support,
)
from cardio_mechanism_system.simplified import partition_potentials


def test_zero_variance_is_unscorable_not_large_z():
    bg = fit_background(np.array([[1., 1., 1.], [0., 1., 2.], [0., 0., 0.]]))
    z = relative_support(np.array([2., 2., 1.]), bg)
    assert np.isnan(z[[0, 2]]).all()
    assert z[1] == 1.


def test_no_positive_support_does_not_fill_quota():
    chosen = selected_gene_indices(np.ones(4), np.array([1, 2, 3]),
                                   np.array([-1., np.nan, 0.]), method='background', maximum_genes=3)
    assert len(chosen) == 0


def test_null_pool_separation_is_global_even_in_joint_profiles():
    with pytest.raises(ValueError, match='overlap'):
        assert_pool_separation([['A', 'B']], [['C', 'A']])
    with pytest.raises(ValueError, match='Duplicate HPO'):
        assert_pool_separation([['A', 'A']], [['B', 'C']])
    assert_pool_separation([['A', 'B']], [['C', 'D']])


def test_calibration_rejects_malformed_or_negative_values():
    with pytest.raises(ValueError):
        fit_background(np.array([[1., -1., 2.]]))
    with pytest.raises(ValueError):
        fit_background(np.ones((2, 2)))


def test_raw_arm_exactly_reproduces_existing_partition():
    nodes = pd.DataFrame({'node_index': range(6), 'node_type': ['phenotype'] + ['gene'] * 4 + ['pathway'],
                          'node_id': ['HP:1', '1', '2', '3', '4', 'R-HSA-1']})
    a = np.zeros((6, 6)); a[1:5, 1:5] = 1.; np.fill_diagonal(a, 0.)
    p = np.zeros((6, 6)); p[1:5, 5] = 1.
    r = {'gene_gene': csr_matrix(a), 'gene_pathway': csr_matrix(p),
         'pathway_gene': csr_matrix(p.T), 'pathway_pathway': csr_matrix((6, 6))}
    config = {'top_genes': 3, 'top_pathways': 1, 'minimum_genes': 1, 'maximum_genes': 10, 'resolution': 1.}
    scores = np.array([1., .4, .3, .2, .1, .25])
    expected = partition_potentials(scores, r, nodes, config, seed=42)
    got, chosen = calibrated_partition(scores, np.ones(4), r, nodes, config, method='raw', seed=42)
    pd.testing.assert_frame_equal(expected, got)
    assert chosen.tolist() == [1, 2, 3]


def test_corrected_arm_preserves_raw_weight_scale():
    # Eligibility favors low raw-potential genes without turning z into weights.
    ix = np.array([1, 2, 3])
    chosen = selected_gene_indices(np.array([1., .9, .1, .2]), ix,
                                   np.array([.1, 5., 3.]), method='background', maximum_genes=2)
    assert chosen.tolist() == [2, 3]


def test_plus_one_null_and_empty_search():
    assert empirical_upper_p(3., np.array([1., 2., 2.])) == .25
    assert maximum_module_support(pd.DataFrame(columns=['gene_ids']), np.array([]), pd.DataFrame()) == 0.
