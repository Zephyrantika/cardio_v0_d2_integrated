"""Small graph checks for rooted module selection and paired stability gates."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from cardio_mechanism_system.branch_modules import (
    candidate_projection, conductance, local_modules, match_trials, summarize_stability,
)


def fixture_graph():
    nodes = pd.DataFrame({"node_index": range(7), "node_type": ["gene"] * 6 + ["pathway"],
                          "node_id": ["1", "2", "3", "4", "5", "6", "R-X"]})
    edges = [(0, 1), (1, 2), (2, 6), (6, 3), (3, 4), (4, 5), (1, 6)]
    rows, cols = zip(*edges)
    upper = csr_matrix((np.ones(len(edges)), (rows, cols)), shape=(7, 7))
    graph = (upper + upper.T).tocsr()
    config = {"minimum_genes": 2, "maximum_genes": 4, "top_genes": 6, "top_pathways": 1}
    return nodes, graph, config


def test_projection_matches_existing_signal_edge_formula():
    nodes, graph, config = fixture_graph()
    relations = {key: csr_matrix(graph.shape) for key in ["gene_pathway", "pathway_gene", "pathway_pathway"]}
    relations["gene_gene"] = graph
    scores = np.arange(7, 0, -1, dtype=float)
    selected, actual = candidate_projection(scores, relations, nodes, config)
    signal = np.log1p(scores / scores.sum() * len(scores))
    expected = graph.toarray() * np.sqrt(signal[:, None] * signal[None, :])
    assert np.array_equal(selected, np.arange(7))
    assert np.allclose(actual.toarray(), expected)


@pytest.mark.parametrize("members", [[0], [0, 1], [0, 1, 2], [0, 1, 2, 6]])
def test_conductance_against_explicit_edge_sum(members):
    _, graph, _ = fixture_graph()
    a = graph.toarray()
    outside = sorted(set(range(7)) - set(members))
    cut = sum(a[i, j] for i in members for j in outside)
    volume = sum(a[i].sum() for i in members)
    other = sum(a[i].sum() for i in outside)
    result = conductance(graph, members)
    assert result["cut"] == cut
    assert result["conductance"] == cut / min(volume, other)


def test_zero_volume_is_undefined_and_invalid_vertices_fail():
    _, graph, _ = fixture_graph()
    assert conductance(graph, list(range(7)))["conductance"] is None
    with pytest.raises(ValueError):
        conductance(graph, [0, 0])


def test_local_root_connected_scan_determinism_and_objective():
    nodes, graph, config = fixture_graph()
    scores = np.array([7., 6., 5., 4., 3., 2., 5.5])
    modules, scan, audit = local_modules(scores, np.arange(7), graph, nodes, config)
    again, _, _ = local_modules(scores, np.arange(7), graph, nodes, config)
    pd.testing.assert_frame_equal(modules, again)
    assert audit["root_node_index"] == 0
    assert scan.selected.sum() == 1
    assert 2 <= modules.iloc[0].gene_count <= 4
    for row in scan.itertuples():
        assert 0 in row.node_indices
        assert connected_components(graph[row.node_indices][:, row.node_indices], directed=False)[0] == 1
    expected = min(scan.loc[scan.eligible].to_dict("records"), key=lambda r: (
        r["conductance"], r["gene_count"], r["vertex_count"], tuple(r["node_indices"])))
    assert modules.iloc[0].node_indices == expected["node_indices"]


def test_isolated_highest_gene_skipped_and_empty_audited():
    nodes, graph, config = fixture_graph()
    graph = graph.tolil()
    graph[0, :] = 0
    graph[:, 0] = 0
    graph = graph.tocsr()
    graph.eliminate_zeros()
    modules, _, audit = local_modules(np.arange(7, 0, -1.), np.arange(7), graph, nodes, config)
    assert audit["root_node_index"] == 1
    assert not modules.empty
    empty, _, audit = local_modules(np.ones(7), np.arange(7), csr_matrix((7, 7)), nodes, config)
    assert empty.empty and audit["reason"] == "no_component_with_minimum_genes"


def test_no_size_admissible_candidate_returns_no_module():
    nodes, graph, config = fixture_graph()
    config.update(minimum_genes=6, maximum_genes=6)
    modules, scan, audit = local_modules(np.arange(7, 0, -1.), np.arange(7), graph, nodes, config)
    assert modules.empty and not scan.eligible.any()
    assert audit["reason"] == "no_admissible_set"


def test_graph_core_gate_and_no_phantom_dropout():
    base = pd.DataFrame([{"module_id": "M001", "gene_ids": ["1", "2", "3", "4", "5"]}])
    settings = {"graph_modes": ["edge_noise", "network_subsample"], "runs_per_mode": 2,
                "random_seed_runs": 2, "minimum_core_genes": 5, "core_frequency": .8,
                "threshold_mode_mean_jaccard": .6}
    records = []
    for mode in settings["graph_modes"] + ["algorithm_seed"]:
        for run in range(2):
            for item in match_trials(base, base):
                records.append({**item, "mode": mode, "run": run, "effective_perturbation": True})
    table = pd.DataFrame(records)
    stable, membership = summarize_stability(base, table, settings, method="weighted_leiden")
    assert stable.iloc[0].passes_graph_and_seed_gate
    assert not stable.iloc[0].hpo_dropout_evaluable
    assert stable.iloc[0].effective_graph_runs == 4
    assert len(membership) == 15
    table.loc[table["mode"].eq("network_subsample"), "effective_perturbation"] = False
    unstable, _ = summarize_stability(base, table, settings, method="local_conductance")
    assert not unstable.iloc[0].passes_graph_gate


def test_matching_exposes_primary_swap():
    base = pd.DataFrame([{"module_id": "M001", "gene_ids": ["1", "2"]}])
    trial = pd.DataFrame([{"module_id": "M001", "gene_ids": ["3", "4"]},
                          {"module_id": "M002", "gene_ids": ["1", "2"]}])
    record = match_trials(base, trial)[0]
    assert record["matched_gene_jaccard"] == 1 and record["primary_gene_jaccard"] == 0
    assert match_trials(base, trial.iloc[:0])[0]["matched_gene_jaccard"] == 0
