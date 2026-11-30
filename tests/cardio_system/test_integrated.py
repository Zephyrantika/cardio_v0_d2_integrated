"""Synthetic contracts for preserving C0 and auditing optional module feedback."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.integrated import (
    PhenotypeInputError, audited_partition, fit_integrated, infer_integrated,
)
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.mechanism import _feedback
from cardio_mechanism_system.simplified import partition_potentials


@pytest.fixture
def toy() -> tuple:
    nodes = pd.DataFrame({"node_index": range(8), "node_id": ["HP:0000001", "HP:0000002", "1", "2", "3", "4", "5", "R-HSA-1"],
        "node_type": ["phenotype"] * 2 + ["gene"] * 5 + ["pathway"]})
    def matrix(edges: list[tuple[int, int]]) -> csr_matrix:
        return csr_matrix((np.ones(len(edges)), ([a for a, _ in edges], [b for _, b in edges])), shape=(8, 8))
    graph = {"hpo_hpo": matrix([(0, 1), (1, 0)]), "hpo_gene": matrix([(0, 2), (0, 3), (1, 6)]),
        "gene_gene": matrix([(2, 3), (3, 2), (3, 4), (4, 3), (5, 6), (6, 5)]),
        "gene_pathway": matrix([(2, 7), (3, 7), (4, 7)]), "pathway_pathway": matrix([])}
    graph["gene_hpo"] = graph["hpo_gene"].T.tocsr()
    graph["pathway_gene"] = graph["gene_pathway"].T.tocsr()
    budget = {"phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3}}
    modules = dict(top_genes=4, top_pathways=1, minimum_genes=1, maximum_genes=5, resolution=1.)
    solver = dict(continuation=.7, tolerance=1e-12, max_iterations=500, trajectory_steps=20)
    return nodes, graph, budget, modules, solver


def test_zero_feedback_exactly_preserves_scores_trace_and_partition(toy: tuple) -> None:
    nodes, graph, budget, modules, solver = toy
    seeds = np.eye(8)[0]
    integrated = fit_integrated(graph, nodes, seeds, budget, modules, solver, seed=42)
    old = sparse_graph_solve(JointOperator.from_relations(graph, budget), seeds, np.zeros(8), **solver)
    expected = partition_potentials(old.scores, graph, nodes, modules, seed=42)
    np.testing.assert_array_equal(integrated.result.scores, old.scores)
    np.testing.assert_array_equal(integrated.result.trajectory_support, old.trajectory_support)
    for name in expected.columns:
        assert integrated.modules[name].tolist() == expected[name].tolist()
    assert integrated.result.diagnostics["outer_stop"] == "feedback_disabled"
    assert integrated.selection_audit.included.sum() == 5


def test_all_rejected_components_and_capped_scores_are_retained(toy: tuple) -> None:
    nodes, graph, budget, modules, solver = toy
    result = fit_integrated(graph, nodes, np.eye(8)[0], budget, {**modules, "minimum_genes": 5}, solver, seed=42)
    assert result.modules.empty
    assert len(result.component_audit) > 0
    assert not result.component_audit.eligible.any()
    capped = result.selection_audit.loc[result.selection_audit.reason.eq("outside_fixed_module_cap_score_retained")]
    assert len(capped) > 0
    assert (result.result.scores[capped.node_index] > 0).all()


def test_feedback_is_seeded_keeps_hpo_and_never_mutates_raw_graph(toy: tuple) -> None:
    nodes, graph, budget, modules, solver = toy
    original = {key: value.copy() for key, value in graph.items()}
    seeds = np.array([.7, .3, 0., 0., 0., 0., 0., 0.])
    first = fit_integrated(graph, nodes, seeds, budget, modules, solver, seed=7, feedback_strength=.5)
    second = fit_integrated(graph, nodes, seeds, budget, modules, solver, seed=7, feedback_strength=.5)
    np.testing.assert_array_equal(first.result.scores, second.result.scores)
    for snapshot in first.round_scores:
        np.testing.assert_array_equal(snapshot[:2], seeds[:2])
    for key in graph:
        assert (graph[key] - original[key]).nnz == 0
        assert first.relations[key].nnz == graph[key].nnz
        if graph[key].nnz:
            ratio = first.relations[key].data / graph[key].data
            assert np.isin(ratio, [1., 1.5]).all()
    assert first.result.diagnostics["feedback_updates"] <= 3


def test_feedback_always_starts_from_original_edges(toy: tuple) -> None:
    nodes, graph, _, _, _ = toy
    memberships = pd.DataFrame({"node_indices": [[2, 3, 4, 7]]})
    one = _feedback(graph, memberships, .5)
    another = _feedback(graph, memberships, .5)
    assert one["gene_gene"][2, 3] == graph["gene_gene"][2, 3] * 1.5
    assert (one["gene_gene"] - another["gene_gene"]).nnz == 0


def test_update_limit_is_not_reported_as_outer_convergence(toy: tuple) -> None:
    nodes, graph, budget, modules, solver = toy
    result = fit_integrated(graph, nodes, np.eye(8)[0], budget, modules, solver,
        seed=7, feedback_strength=.5, maximum_updates=0)
    assert not result.result.diagnostics["outer_fixed_point"]
    assert result.result.diagnostics["outer_stop"] == "update_limit"


def test_public_interface_preserves_original_record_and_audits_duplicates(toy: tuple) -> None:
    nodes, graph, budget, modules, solver = toy
    ontology = pd.DataFrame({"child_hpo_id": ["HP:0000002"], "parent_hpo_id": ["HP:0000001"]})
    records = [{"hpo_id": "HP:0000001", "weight": .7, "source": "synthetic", "unit": "arbitrary"},
        {"hpo_id": "HP:0000001", "weight": .3, "source": "synthetic"}]
    result, audit, counts = infer_integrated(records, graph, nodes, ontology, budget, modules, solver, seed=1)
    assert counts == dict(input_count=2, output_count=1, removed_count=1, unresolved_count=0)
    assert "arbitrary" in audit.original_record.iloc[0]
    assert result.result.scores[0] == 1.


def test_rejected_input_carries_persistable_audit(toy: tuple) -> None:
    nodes, graph, budget, modules, solver = toy
    ontology = pd.DataFrame(columns=["child_hpo_id", "parent_hpo_id"])
    with pytest.raises(PhenotypeInputError) as caught:
        infer_integrated([{"hpo_id": "HP:9999999", "weight": 1., "source": "synthetic"}],
            graph, nodes, ontology, budget, modules, solver, seed=1)
    assert caught.value.counts["unresolved_count"] == 1
    assert caught.value.audit.reason.tolist() == ["unknown_hpo"]


@pytest.mark.parametrize("strength,updates", [(-1., 3), (np.nan, 3), (.5, -1), (.5, True)])
def test_invalid_feedback_settings(toy: tuple, strength: float, updates: int) -> None:
    nodes, graph, budget, modules, solver = toy
    with pytest.raises(ValueError, match="feedback"):
        fit_integrated(graph, nodes, np.eye(8)[0], budget, modules, solver, seed=1,
            feedback_strength=strength, maximum_updates=updates)
