"""Synthetic tests for association-only and fixed-operator interventions."""
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve
import yaml

from cardio_mechanism_system.entry_ablation import (
    block_fixed_kernel_entries, mask_query_gene_edges, propagate_fixed_kernel, support_change,
)
from cardio_mechanism_system.mechanism import delete_node
from cardio_mechanism_system.simplified import clamped_diffusion

ROOT = Path(__file__).resolve().parents[2]
BUDGET = yaml.safe_load((ROOT / "configs/cardio_simplified.yaml").read_text(encoding="utf-8"))["relation_budget"]


@pytest.fixture
def graph():
    relations = {name: csr_matrix((5, 5)) for name in ("hpo_hpo", "hpo_gene", "gene_hpo",
        "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")}
    relations["hpo_gene"] = csr_matrix(([2., 1., 3.], ([0, 0, 1], [2, 3, 2])), shape=(5, 5))
    relations["gene_hpo"] = relations["hpo_gene"].T.tocsr()
    relations["hpo_hpo"] = csr_matrix(([1., 1.], ([0, 1], [1, 0])), shape=(5, 5))
    relations["gene_gene"] = csr_matrix(([1., 1.], ([2, 3], [3, 2])), shape=(5, 5))
    relations["gene_pathway"] = csr_matrix(([1., 1.], ([2, 3], [4, 4])), shape=(5, 5))
    relations["pathway_gene"] = relations["gene_pathway"].T.tocsr()
    return relations, np.array([1., 0, 0, 0, 0])


def test_mask_keeps_other_phenotypes_gene_interactions_and_pathways(graph):
    relations, _ = graph
    changed, records = mask_query_gene_edges(relations, 0, [2])
    assert changed["hpo_gene"][0, 2] == changed["gene_hpo"][2, 0] == 0
    assert changed["hpo_gene"][1, 2] == changed["gene_hpo"][2, 1] == 3
    assert changed["hpo_gene"][0, 3] == 1
    for name in ("gene_gene", "gene_pathway", "pathway_gene", "hpo_hpo", "pathway_pathway"):
        assert changed[name] is relations[name]
    assert relations["hpo_gene"][0, 2] == 2
    assert records[0]["effective_mask"]


def test_already_absent_edge_does_not_count_as_effective(graph):
    relations, _ = graph
    changed, records = mask_query_gene_edges(relations, 1, [3])
    assert not records[0]["effective_mask"]
    assert all((changed[name] - matrix).nnz == 0 for name, matrix in relations.items())


def test_joint_mask_has_exact_edge_union(graph):
    relations, _ = graph
    joint, records = mask_query_gene_edges(relations, 0, [2, 3])
    separate, _ = mask_query_gene_edges(relations, 0, [2])
    separate, _ = mask_query_gene_edges(separate, 0, [3])
    assert len(records) == 2
    assert all((joint[name] - matrix).nnz == 0 for name, matrix in separate.items())


@pytest.mark.parametrize("genes", [[0], [2, 2], [], [5], [-1]])
def test_invalid_mask_indices_rejected(graph, genes):
    with pytest.raises(ValueError):
        mask_query_gene_edges(graph[0], 0, genes)


def test_reverse_relation_mismatch_rejected(graph):
    relations, _ = graph
    relations["gene_hpo"] = relations["gene_hpo"] * 2
    with pytest.raises(ValueError, match="reverse"):
        mask_query_gene_edges(relations, 0, [2])


def test_entry_mask_then_delete_equals_direct_whole_node_deletion(graph):
    relations, _ = graph
    edge, _ = mask_query_gene_edges(relations, 0, [2])
    first, second = delete_node(edge, 2), delete_node(relations, 2)
    assert all((first[name] - matrix).nnz == 0 for name, matrix in second.items())


def test_fixed_operator_mask_matches_independent_equations_and_preserves_other_entries(graph):
    relations, seeds = graph
    base = clamped_diffusion(relations, seeds, BUDGET, tolerance=1e-13)
    masked = block_fixed_kernel_entries(base.kernel, 0, [2])
    difference = (base.kernel - masked).tocoo()
    assert set(zip(difference.row, difference.col)) == {(0, 2), (2, 0)}
    assert masked[1, 2] == base.kernel[1, 2]
    assert np.all(np.asarray(masked.sum(axis=1)).ravel() <= 1 + 1e-12)
    scores, diag = propagate_fixed_kernel(masked, seeds, continuation=.7, tolerance=1e-13, max_iterations=500)
    free = np.array([1, 2, 3, 4])
    expected = spsolve((eye(4) - .7 * masked[free][:, free]).tocsc(), .7 * masked[free, 0].toarray().ravel())
    assert np.allclose(scores[free], expected, atol=1e-12)
    assert scores[0] == 1
    assert scores[2] > 0  # alternate phenotype and interaction paths remain available
    assert np.all(scores <= base.scores + 1e-12)
    assert diag["free_equation_max_residual"] < 1e-12


def test_fixed_kernel_failure_and_bad_parameters_are_not_success(graph):
    base = clamped_diffusion(graph[0], graph[1], BUDGET)
    with pytest.raises(ValueError, match="converge"):
        propagate_fixed_kernel(base.kernel, graph[1], continuation=.7, tolerance=1e-13, max_iterations=1)
    with pytest.raises(ValueError):
        propagate_fixed_kernel(base.kernel * 2, graph[1], continuation=.7, tolerance=1e-10, max_iterations=500)


def test_signal_exclusion_is_symmetric_and_retains_negative_results():
    before, after = np.array([1., .8, .1, .1]), np.array([1., 0, .2, .2])
    found = support_change(before, after, [1, 2, 3], {1}, before_residual=0, after_residual=0, continuation=.7)
    assert found["reference_gene_count"] == 2
    assert found["relative_signal_drop"] == -1
    assert found["effect_sign"] == "negative"
    missing = support_change(np.zeros(4), np.zeros(4), [1, 2, 3], {1}, before_residual=0, after_residual=0, continuation=.7)
    assert missing["relative_signal_drop"] is None
    with pytest.raises(ValueError):
        support_change(before, after, [1], {1}, before_residual=0, after_residual=0, continuation=.7)
