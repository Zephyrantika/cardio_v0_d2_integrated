"""Small synthetic assets; no external data or downloads."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.typed_graph_trial_assets import projection_matrix, receiving_mass_summary


@pytest.fixture
def nodes():
    return pd.DataFrame(dict(node_index=[0, 1, 2, 3], node_type=["phenotype", "gene", "gene", "pathway"],
        node_id=["HP:0000001", "1", "2", "R-HSA-1"]))


def test_projection_uses_exact_canonical_node_order(nodes):
    edges = pd.DataFrame(dict(hpo_id=["HP:0000001"], gene_id=["2"], weight=[.7]))
    matrix = projection_matrix(nodes, edges)
    assert matrix.shape == (4, 4)
    assert matrix[0, 2] == .7 and matrix.nnz == 1


@pytest.mark.parametrize("gene,weight", [("missing", .1), ("1", -1.), ("1", float("nan")), ("1", 0.)])
def test_projection_rejects_unknown_and_invalid_without_silent_filter(nodes, gene, weight):
    with pytest.raises(ValueError, match="Unresolved"):
        projection_matrix(nodes, pd.DataFrame(dict(hpo_id=["HP:0000001"], gene_id=[gene], weight=[weight])))


def test_projection_rejects_duplicate_pairs(nodes):
    edges = pd.DataFrame(dict(hpo_id=["HP:0000001"] * 2, gene_id=["1"] * 2, weight=[.1, .2]))
    with pytest.raises(ValueError, match="Duplicate"):
        projection_matrix(nodes, edges)


def test_receiving_mass_denominator_keeps_isolated_nodes_explicit(nodes):
    k = csr_matrix(([.25, .75], ([1, 1], [0, 3])), shape=(4, 4))
    report = receiving_mass_summary(nodes, k, background="D0", context="outer_0", method="B")
    row = report.loc[report.receiver_type.eq("gene") & report.sender_type.eq("phenotype")].iloc[0]
    assert row.nodes == 2 and row.nonisolated_nodes == 1
    assert row.mean_mass_all == .125 and row.mean_mass_nonisolated == .25
    assert np.isclose(report.loc[report.receiver_type.eq("gene"), "mean_mass_nonisolated"].sum(), 1.)
