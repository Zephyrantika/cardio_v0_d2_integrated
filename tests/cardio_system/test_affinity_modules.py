"""Small graphs discriminate symmetric affinity from a receiving kernel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.affinity_modules import partition_from_adjacency, partition_with_affinity
from cardio_mechanism_system.simplified import partition_potentials


def example() -> tuple[pd.DataFrame, np.ndarray, csr_matrix, dict[str, int | float]]:
    nodes = pd.DataFrame(dict(node_index=range(6), node_id=["HP:1", "1", "2", "3", "4", "R-HSA-1"],
        node_type=["phenotype", "gene", "gene", "gene", "gene", "pathway"]))
    a = np.zeros((6, 6))
    for i, j, w in [(0,1,99.), (1,2,3.), (2,3,.1), (3,4,5.), (1,5,.2), (4,5,.4)]:
        a[i,j] = a[j,i] = w
    return nodes, np.array([1.,.3,.2,.1,.01,.05]), csr_matrix(a), dict(top_genes=4, top_pathways=1, minimum_genes=1, maximum_genes=5, resolution=1.)


def test_affinity_rejects_asymmetric_Q_and_preserves_input_scores() -> None:
    nodes, scores, w, settings = example()
    q = w.multiply(1/np.asarray(w.sum(axis=1))).tocsr()
    assert (q-q.T).nnz
    with pytest.raises(ValueError, match="Symmetric"):
        partition_with_affinity(scores, q, nodes, settings, seed=4)
    before = scores.copy()
    first = partition_with_affinity(scores, w, nodes, settings, seed=4)
    second = partition_with_affinity(scores, w, nodes, settings, seed=4)
    pd.testing.assert_frame_equal(first, second)
    assert np.array_equal(before, scores)
    assert all(0 not in ids for ids in first.node_indices)


def test_same_adjacency_exactly_reproduces_legacy_selection_and_signal_weighting() -> None:
    nodes, scores, w, settings = example()
    zero = csr_matrix(w.shape)
    relations = dict(gene_gene=w, gene_pathway=zero, pathway_gene=zero, pathway_pathway=zero)
    expected = partition_potentials(scores, relations, nodes, settings, seed=23)
    actual, audit = partition_from_adjacency(scores, w, nodes, settings, seed=23)
    pd.testing.assert_frame_equal(actual[list(expected.columns)], expected)
    assert audit.eligible.all()
    assert set(i for xs in actual.node_indices for i in xs) == {1,2,3,4,5}
    for r in actual.itertuples():
        indices = nodes.loc[nodes.node_id.isin(r.gene_ids), "node_index"].to_numpy(int)
        assert r.module_statistic == pytest.approx(scores[indices].sum()/np.sqrt(len(indices)))


def test_top_candidates_and_size_rejections_remain_explicit() -> None:
    nodes, scores, w, settings = example()
    settings.update(top_genes=2, top_pathways=0, minimum_genes=3)
    found, audit = partition_from_adjacency(scores, w, nodes, settings, seed=0)
    assert found.empty
    assert set(i for xs in audit.node_indices for i in xs) <= {1,2}
    assert not audit.eligible.any() and set(audit.reason) == {"below_minimum_genes"}
    zero, _ = partition_from_adjacency(np.zeros(6), w, nodes, settings, seed=0)
    assert zero.empty


def test_invalid_edge_or_node_dimensions_fail_instead_of_silent_truncation() -> None:
    nodes, scores, w, settings = example()
    with pytest.raises(ValueError):
        partition_from_adjacency(scores[:-1], w, nodes, settings, seed=0)
    with pytest.raises(ValueError):
        partition_from_adjacency(scores, w, nodes.iloc[::-1], settings, seed=0)
    with pytest.raises(ValueError):
        partition_from_adjacency(scores, -w, nodes, settings, seed=0)
