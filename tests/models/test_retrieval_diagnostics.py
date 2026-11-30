import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.models.retrieval_diagnostics import (
    ABLATIONS, GeneSemanticIndex, ablated_transition, rank_scores,
)
from phenotype_network_v0.graph.graph_builder import RELATION_BUDGET_KEYS


def inputs():
    ontology = pd.DataFrame({
        "child_hpo_id": ["A", "B", "C", "D", "D"],
        "parent_hpo_id": ["R", "A", "R", "B", "C"],
    })
    ic = pd.DataFrame({"hpo_id": ["R", "A", "B", "C", "D"], "ic": [0., 1., 2., 1.5, 3.]})
    edges = pd.DataFrame({
        "hpo_id": ["A", "B", "D", "C", "A"],
        "gene_id": ["2", "2", "10", "30", "30"], "weight": [1., 2., 1., 1., 0.],
    })
    return ontology, ic, edges


def test_sparse_resnik_matches_exact_bma_with_multiple_inheritance():
    ontology, ic, edges = inputs()
    index = GeneSemanticIndex(ontology, ic, edges, ("2", "10", "30", "99"))
    query = pd.DataFrame({"hpo_id": ["B", "C"], "frequency_weight": [.3, .8]})
    result = index.score(query)
    profiles = {"2": {"A", "B"}, "10": {"D"}, "30": {"C"}}
    for position, gene in enumerate(index.candidates):
        expected = index.model.bma({"B", "C"}, profiles[gene]) if gene in profiles else 0.
        assert result["semantic_bma"][position] == pytest.approx(expected)
    weights = np.array([.3 * 2., .8 * 1.5])
    weights /= weights.sum()
    expected = [
        sum(weight * max(index.model.resnik(q, a) for a in profiles[gene])
            for weight, q in zip(weights, ("B", "C"), strict=True))
        if gene in profiles else 0. for gene in index.candidates
    ]
    np.testing.assert_allclose(result["semantic_query_weighted"], expected)
    repeated = index.score(pd.concat([query, query], ignore_index=True))
    for name in result:
        np.testing.assert_array_equal(result[name], repeated[name])
    assert index.qc["removed_zero_weight_records"] == 1


def test_semantics_audits_zero_and_duplicate_edges_and_rejects_unknown():
    ontology, ic, edges = inputs()
    edges = pd.concat([edges, edges.iloc[[0]]], ignore_index=True)
    index = GeneSemanticIndex(ontology, ic, edges, ("2", "10", "30"))
    assert index.qc["removed_duplicate_records"] == 1
    with pytest.raises(ValueError, match="Query HPO"):
        index.score(pd.DataFrame({"hpo_id": ["UNKNOWN"], "frequency_weight": [1.]}))
    with pytest.raises(ValueError, match="positive-frequency"):
        index.score(pd.DataFrame({"hpo_id": ["A"], "frequency_weight": [0.]}))
    edges.loc[0, "gene_id"] = "999"
    with pytest.raises(ValueError, match="outside candidate"):
        GeneSemanticIndex(ontology, ic, edges, ("2", "10", "30"))


def test_empty_annotation_background_returns_zeros():
    ontology, ic, edges = inputs()
    index = GeneSemanticIndex(ontology, ic, edges.iloc[:0], ("2", "10"))
    result = index.score(pd.DataFrame({"hpo_id": ["B"], "frequency_weight": [1.]}))
    for values in result.values():
        np.testing.assert_array_equal(values, [0., 0.])


def test_numeric_ties_and_full_candidate_ranking():
    first = rank_scores("D", np.array([0., 1., 0.]), ("30", "10", "2"))
    second = rank_scores("D", np.array([0., 1., 0.]), ("30", "10", "2"))
    pd.testing.assert_frame_equal(first, second)
    assert list(first.gene_id) == ["10", "2", "30"]
    assert list(first["rank"]) == [1, 2, 3]
    with pytest.raises(ValueError, match="Invalid"):
        rank_scores("D", np.array([np.nan]), ("1",))


def test_ablation_removes_relations_and_preserves_stochastic_dimensions():
    # 0=HPO, 1/2=gene, 3=pathway. Removed connectivity becomes a self-loop.
    shape = (4, 4)
    relations = {name: csr_matrix(shape) for name in RELATION_BUDGET_KEYS}
    relations["hpo_gene"] = csr_matrix(([1.], ([0], [1])), shape=shape)
    relations["gene_hpo"] = relations["hpo_gene"].T.tocsr()
    relations["gene_gene"] = csr_matrix(([1., 1.], ([1, 2], [2, 1])), shape=shape)
    relations["gene_pathway"] = csr_matrix(([1.], ([1], [3])), shape=shape)
    relations["pathway_gene"] = relations["gene_pathway"].T.tocsr()
    budget = {
        "phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6,
                 "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3},
    }
    for method in ABLATIONS:
        transition = ablated_transition(relations, budget, method)
        assert transition.shape == shape
        np.testing.assert_allclose(np.asarray(transition.sum(axis=1)).ravel(), 1.)
        repeated = ablated_transition(relations, budget, method)
        np.testing.assert_array_equal(transition.toarray(), repeated.toarray())
    direct = ablated_transition(relations, budget, "rwr_hpo_gene")
    assert direct[1, 2] == 0 and direct[1, 3] == 0
    assert direct[1, 0] == 1 and direct[2, 2] == 1
    no_ppi = ablated_transition(relations, budget, "rwr_no_ppi")
    assert no_ppi[1, 2] == 0 and no_ppi[1, 3] > 0
