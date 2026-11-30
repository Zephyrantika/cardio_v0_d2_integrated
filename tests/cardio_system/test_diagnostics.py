"""Synthetic tests for absolute boundaries and isolated paired perturbations."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.diagnostics import combine_boundary, diagnostic_matches, graph_change_audit, harmonic_basis, isolate_family


def test_basis_matches_direct_linear_solution_and_is_homogeneous():
    kernel = csr_matrix([[0., .5, .5, 0], [.5, 0, .25, .25], [.5, .25, 0, .25], [0, .5, .5, 0]])
    basis = harmonic_basis(kernel, [0, 3], tolerance=1e-13)
    values = np.array([.2, .7])
    actual = combine_boundary(basis, values)
    free = [1, 2]
    expected = np.linalg.solve(np.eye(2)-.7*kernel.toarray()[np.ix_(free, free)],
        .7*kernel.toarray()[np.ix_(free, [0, 3])] @ values)
    assert np.allclose(actual[free], expected, atol=1e-12)
    assert np.array_equal(actual[[0, 3]], values)
    assert np.allclose(combine_boundary(basis, values * .25), actual * .25, atol=1e-14)


def test_joint_anchor_basis_is_not_sum_of_separately_free_anchor_models():
    kernel = csr_matrix([[0., .5, .5], [.5, 0, .5], [.5, .5, 0]])
    joint = combine_boundary(harmonic_basis(kernel, [0, 1]), np.array([.2, .8]))
    separate = (combine_boundary(harmonic_basis(kernel, [0]), np.array([.2])) +
                combine_boundary(harmonic_basis(kernel, [1]), np.array([.8])))
    assert not np.allclose(joint, separate)
    assert np.allclose(joint[[0, 1]], [.2, .8])


@pytest.mark.parametrize("anchors", [[], [0, 0], [-1], [3]])
def test_invalid_anchor_sets_rejected(anchors):
    with pytest.raises(ValueError):
        harmonic_basis(csr_matrix(np.eye(3)), anchors)


def test_zero_values_must_use_different_active_basis_and_nonconvergence_fails():
    basis = harmonic_basis(csr_matrix([[0., 1], [1., 0]]), [0])
    for values in [np.array([0.]), np.array([-1.]), np.array([np.nan]), np.array([.2, .3])]:
        with pytest.raises(ValueError):
            combine_boundary(basis, values)
    with pytest.raises(ValueError):
        harmonic_basis(csr_matrix([[0., 1], [1., 0]]), [0], max_iterations=1)
    with pytest.raises(ValueError):
        harmonic_basis(csr_matrix([[2., 0], [0, 1]]), [0])


def test_relation_family_preserves_unselected_and_reverse_pairs():
    original = {k: csr_matrix(np.eye(3)) for k in ['hpo_gene', 'gene_hpo', 'gene_gene']}
    perturbed = {k: a * .5 for k, a in original.items()}
    selected = isolate_family(original, perturbed, ['hpo_gene', 'gene_hpo'])
    assert selected['gene_gene'] is original['gene_gene']
    assert selected['hpo_gene'] is perturbed['hpo_gene']
    with pytest.raises(ValueError):
        isolate_family(original, perturbed, ['hpo_gene'])
    audit = graph_change_audit(original, selected).set_index('relation')
    assert audit.loc['gene_gene', 'changed_entries'] == 0
    assert audit.loc['hpo_gene', 'changed_entries'] == 3


def test_matches_keep_primary_swap_and_candidate_scope_separate():
    base = pd.DataFrame([{'module_id': 'M001', 'gene_ids': ['1', '2']}])
    trial = pd.DataFrame([{'module_id': 'M001', 'gene_ids': ['3']}, {'module_id': 'M002', 'gene_ids': ['1', '2']}])
    row = diagnostic_matches(base, trial, {'1', '2'}, {'2', '3'}, {1, 2}, {2, 3})[0]
    assert row['matched_gene_jaccard'] == 1 and row['primary_gene_jaccard'] == 0
    assert row['top100_overlap'] == 1 and row['candidate_jaccard'] == pytest.approx(1/3)
