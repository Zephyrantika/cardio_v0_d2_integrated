from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.models.qdgp import (
    build_ppi_transition,
    build_proxy_gene_seeds,
    run_qdgp_time_grid,
)


def test_qdgp_matches_dense_reference_and_is_deterministic() -> None:
    adjacency = csr_matrix(
        [[0.0, 1.0, 0.2], [1.0, 0.0, 0.5], [0.2, 0.5, 0.0]],
    )
    result = run_qdgp_time_grid(
        adjacency, [0, 2], times=[0.1, 0.2], seed_diagonal=5.0, seed=7,
    )
    hamiltonian = adjacency.toarray()
    hamiltonian[[0, 2], [0, 2]] += 5.0
    expected = []
    for time in (0.1, 0.2):
        score = np.zeros(3)
        for seed_index in (0, 2):
            state = np.zeros(3, dtype=complex)
            state[seed_index] = 1.0
            term = state.copy()
            evolved = state.copy()
            for order in range(1, 80):
                term = (-1j * time / order) * (hamiltonian @ term)
                evolved += term
                if np.max(np.abs(term)) < 1e-16:
                    break
            score += np.abs(evolved) ** 2
        expected.append(score)
    np.testing.assert_allclose(result.scores, expected, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(result.scores.sum(axis=1), 2.0, atol=1e-13)
    repeated = run_qdgp_time_grid(
        adjacency, [0, 2], times=[0.1, 0.2], seed_diagonal=5.0, seed=7,
    )
    np.testing.assert_array_equal(result.scores, repeated.scores)


def test_proxy_gene_seeds_are_label_free_weighted_and_tie_broken_by_gene_id() -> None:
    relation = csr_matrix(
        ([2.0, 1.0, 1.0], ([0, 1, 1], [3, 3, 4])), shape=(5, 5),
    )
    queries = np.zeros((5, 2))
    queries[[0, 1], 0] = [0.5, 0.5]
    queries[1, 1] = 1.0
    result = build_proxy_gene_seeds(
        relation,
        queries,
        np.array([3, 4]),
        ["20", "10"],
        seed_gene_count=1,
    )
    np.testing.assert_allclose(result.evidence_scores, [[1.5, 1.0], [0.5, 1.0]])
    np.testing.assert_array_equal(result.seed_matrix, [[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_array_equal(result.seed_indices[0], [0])
    np.testing.assert_array_equal(result.seed_indices[1], [1])
    assert result.available_gene_counts == (2, 2)


def test_ppi_transition_normalizes_rows_and_preserves_isolates() -> None:
    adjacency = csr_matrix([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    transition = build_ppi_transition(adjacency)
    np.testing.assert_allclose(np.asarray(transition.sum(axis=1)).ravel(), 1.0)
    np.testing.assert_allclose(transition.toarray(), [[0, 1, 0], [1, 0, 0], [0, 0, 1]])


def test_qdgp_preserves_adjacency_and_global_random_state() -> None:
    adjacency = csr_matrix([[0., 1.], [1., 0.]])
    before = adjacency.copy()
    state = np.random.get_state()
    try:
        np.random.seed(123)
        expected = np.random.random(4)
        np.random.seed(123)
        run_qdgp_time_grid(adjacency, [0], times=[0.1], seed_diagonal=5., seed=7)
        np.testing.assert_array_equal(np.random.random(4), expected)
    finally:
        np.random.set_state(state)
    np.testing.assert_array_equal(adjacency.toarray(), before.toarray())


@pytest.mark.parametrize(
    ("adjacency", "seeds", "times", "message"),
    [
        (csr_matrix([[0.0, 1.0], [0.0, 0.0]]), [0], [0.1], "symmetric"),
        (csr_matrix([[0.0, 1.0], [1.0, 0.0]]), [], [0.1], "at least one"),
        (csr_matrix([[0.0, 1.0], [1.0, 0.0]]), [0], [0.1, 0.25], "multiples"),
    ],
)
def test_qdgp_rejects_invalid_inputs(adjacency, seeds, times, message) -> None:
    with pytest.raises(ValueError, match=message):
        run_qdgp_time_grid(adjacency, seeds, times=times, seed_diagonal=5.0)
