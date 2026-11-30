from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from phenotype_network_v0.graph.graph_builder import build_heterogeneous_graph
from phenotype_network_v0.graph.mouse_evidence import add_mouse_evidence, mix_evidence_rows
from phenotype_network_v0.models.rwr import run_rwr

BUDGET = {
    "phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
    "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6,
             "gene_participates_in_pathway": .25},
    "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3},
}


def baseline():
    return build_heterogeneous_graph(
        pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "hpo_name": ["a", "b"]}),
        pd.DataFrame({"child_hpo_id": ["HP:2"], "parent_hpo_id": ["HP:1"]}),
        pd.DataFrame({"gene_id": ["1", "2", "3"]}),
        pd.DataFrame({"hpo_id": ["HP:2"], "gene_id": ["1"], "weight": [.8]}),
        pd.DataFrame({"gene_a": ["1"], "gene_b": ["2"], "weight": [.9]}),
        pd.DataFrame({"gene_id": ["2"], "pathway_id": ["R-HSA-1"], "weight": [.5]}),
        pd.DataFrame({"pathway_id": ["R-HSA-1"], "pathway_name": ["p"],
                      "included_in_primary_graph": [True]}),
        pd.DataFrame(columns=["parent_pathway_id", "child_pathway_id"]), BUDGET,
    )


def test_source_mixing_separate_normalization_and_absent_source_redistribution() -> None:
    human = csr_matrix([[100., 0, 0], [0, 2, 0], [0, 0, 0], [0, 0, 0]])
    mouse = csr_matrix([[0, 1., 0], [0, 0, 0], [0, 0, 5], [0, 0, 0]])
    mixed = mix_evidence_rows(human, mouse, mouse_fraction=.2)
    np.testing.assert_allclose(mixed.toarray(), [[.8, .2, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    np.testing.assert_array_equal(mix_evidence_rows(human, mouse, mouse_fraction=0).toarray(), human.toarray())


def test_mouse_graph_preserves_dimensions_other_relations_and_rwr_determinism() -> None:
    base = baseline()
    edges = pd.DataFrame({"hpo_id": ["HP:2", "HP:1"], "gene_id": ["2", "3"], "weight": [1., 1.]})
    result = add_mouse_evidence(base, edges, BUDGET, mouse_fraction=.2)
    pd.testing.assert_frame_equal(base.node_map, result.node_map)
    assert result.transition.shape == base.transition.shape == (6, 6)
    np.testing.assert_allclose(np.asarray(result.transition.sum(axis=1)).ravel(), 1.)
    assert result.qc["maximum_row_sum_error"] < 1e-12
    for name in set(base.relations) - {"hpo_gene", "gene_hpo"}:
        assert result.qc["relation_sha256"][name] == base.qc["relation_sha256"][name]
    assert add_mouse_evidence(base, edges, BUDGET, mouse_fraction=0) is base
    seeds = np.zeros(6)
    seeds[0] = 1
    first = run_rwr(result.transition, seeds, max_iterations=500)
    second = run_rwr(result.transition, seeds, max_iterations=500)
    assert first.converged
    np.testing.assert_array_equal(first.scores, second.scores)
    assert first.iterations == second.iterations
    np.testing.assert_allclose(first.scores.sum(), 1.)


@pytest.mark.parametrize("problem", ["duplicate", "unknown", "negative", "nan"])
def test_invalid_mouse_edges_fail_before_propagation(problem) -> None:
    edges = pd.DataFrame({"hpo_id": ["HP:2"], "gene_id": ["2"], "weight": [1.]})
    if problem == "duplicate":
        edges = pd.concat([edges, edges])
    elif problem == "unknown":
        edges.loc[0, "gene_id"] = "999"
    else:
        edges.loc[0, "weight"] = -1 if problem == "negative" else np.nan
    with pytest.raises(ValueError):
        add_mouse_evidence(baseline(), edges, BUDGET, mouse_fraction=.2)


@pytest.mark.parametrize("value", [-.1, 1., float("nan")])
def test_invalid_source_fraction_is_rejected(value) -> None:
    with pytest.raises(ValueError):
        mix_evidence_rows(csr_matrix((2, 2)), csr_matrix((2, 2)), mouse_fraction=value)
