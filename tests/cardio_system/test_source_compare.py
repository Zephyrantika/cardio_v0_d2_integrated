"""Small fixtures protect grouped-source isolation and per-query boundaries."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.source_compare import (
    association_relations, batched_clamped, explicit_pmids, harmonic_kernel,
    mondo_is_a, ontology_closure, shared_publication_sources, strict_train_diseases,
)
from phenotype_network_v0.data.fold_builder import build_train_phenotype_gene_edges


def test_training_ic_preserves_old_embargo_and_applies_new_holdout() -> None:
    assert strict_train_diseases({"A", "B", "C"}, {"A", "X"}, {"B", "Y"}) == {"C"}


def test_only_explicit_pmids_are_publications() -> None:
    assert explicit_pmids(pd.Series(["OMIM:1234", None, "PMID:42; PMID: 43", "pmid:42"])) == {"42", "43"}


def test_shared_reference_blocks_entire_source_group() -> None:
    query = pd.DataFrame({"reference": ["PMID:42", "OMIM:500"]})
    source = pd.DataFrame({"disease_id": ["A", "A", "B", "C"], "reference": ["PMID:42", "", "PMID:500", ""]})
    blocked, qc = shared_publication_sources(query, source)
    assert blocked == {"A"}
    assert qc["query_rows_without_explicit_pmid"] == 1


def test_family_closure_keeps_siblings_out() -> None:
    edges = pd.DataFrame({"child": ["A", "B", "C", "D"], "parent": ["R", "R", "A", "C"]})
    assert ontology_closure({"A"}, edges) == {"A", "R", "C", "D"}


def test_obo_parser_drops_obsolete_terms(tmp_path: Path) -> None:
    path = tmp_path / "mini.obo"
    path.write_text("[Term]\nid: A\nis_a: R ! root\n[Term]\nid: B\nis_a: R\nis_obsolete: true\n", encoding="utf-8")
    assert mondo_is_a(path).to_dict("records") == [{"child": "A", "parent": "R"}]


def test_aggregated_edges_keep_unblocked_contributors_and_reweight() -> None:
    p = pd.DataFrame({"disease_id": ["A", "B", "C"], "hpo_id": ["H", "H", "J"], "frequency_weight": [1., 1., 1.]})
    g = pd.DataFrame({"disease_id": ["A", "B", "C"], "gene_id": ["1", "1", "2"]})
    ic = pd.DataFrame({"hpo_id": ["H", "J"], "ic": [2., 3.]})
    before = build_train_phenotype_gene_edges({"A", "B", "C"}, p, g, ic, 1.)
    after = build_train_phenotype_gene_edges({"B", "C"}, p, g, ic, 1.)
    retained = after[after.gene_id.eq("1")].iloc[0]
    assert retained.contributing_disease_ids == ["B"]
    assert retained.raw_weight == 2.
    assert retained.weight < before[before.gene_id.eq("1")].iloc[0].weight


def test_association_endpoint_fail_closed_and_reverse() -> None:
    nodes = pd.DataFrame({"node_type": ["phenotype", "gene"], "node_id": ["H", "1"], "node_index": [0, 1]})
    edges = pd.DataFrame({"hpo_id": ["H"], "gene_id": ["1"], "weight": [.5]})
    forward, reverse = association_relations(nodes, edges)
    assert forward[0, 1] == reverse[1, 0] == .5
    with pytest.raises(ValueError):
        association_relations(nodes, edges.assign(gene_id="9"))


def test_batched_boundary_masks_are_column_specific_and_match_dense_solve() -> None:
    transition = csr_matrix([[0., 1., 0.], [.5, 0., .5], [0., 1., 0.]])
    kernel = harmonic_kernel(transition)
    seeds = np.array([[1., 0.], [0., 0.], [0., 1.]])
    result, qc = batched_clamped(kernel, seeds, continuation=.7, tolerance=1e-13, max_iterations=500)
    for col in range(2):
        anchors = seeds[:, col] > 0
        matrix = np.eye(3) - .7 * kernel.toarray()
        matrix[anchors] = np.eye(3)[anchors]
        assert np.allclose(result[:, col], np.linalg.solve(matrix, seeds[:, col]), atol=1e-12)
    assert qc["boundary_error"] == 0
    assert result[2, 0] > 0  # An unobserved phenotype remains free.


def test_batched_clamped_rejects_empty_boundary_and_nonconvergence() -> None:
    kernel = csr_matrix([[0., 1.], [1., 0.]])
    with pytest.raises(ValueError):
        batched_clamped(kernel, np.zeros((2, 1)), continuation=.7, tolerance=1e-10, max_iterations=500)
    with pytest.raises(ValueError):
        batched_clamped(kernel, np.array([1., 0.]), continuation=.7, tolerance=1e-10, max_iterations=1)
