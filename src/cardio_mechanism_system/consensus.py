"""Small candidate-graph ensemble consensus with explicit missing-node support."""
from __future__ import annotations

from typing import Any

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

from cardio_mechanism_system.branch_modules import MODULE_COLUMNS


def complete_partition(selected: np.ndarray, graph: csr_matrix, *, resolution: float, seed: int) -> pd.DataFrame:
    """Label every candidate, including communities excluded by later size rules."""
    vertices = np.asarray(selected, dtype=int)
    if graph.shape != (len(vertices), len(vertices)) or len(np.unique(vertices)) != len(vertices):
        raise ValueError("Candidate graph/identifier mismatch")
    if (graph != graph.T).nnz or not np.isfinite(graph.data).all() or (graph.data < 0).any() or resolution <= 0:
        raise ValueError("Expected a finite nonnegative undirected graph")
    edges = triu(graph, k=1).tocoo()
    if not len(vertices):
        return pd.DataFrame(columns=["node_index", "community"])
    if not edges.nnz:
        return pd.DataFrame({"node_index": vertices, "community": np.arange(len(vertices))})
    g = ig.Graph(n=len(vertices), edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False)
    result = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition,
        weights=edges.data.tolist(), resolution_parameter=resolution, seed=int(seed))
    return pd.DataFrame({"node_index": vertices, "community": result.membership})


def coassignment_counts(selected: np.ndarray, partitions: list[pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
    """Count coassigned AND jointly present separately; absence never joins nodes."""
    vertices = np.asarray(selected, dtype=int)
    if len(np.unique(vertices)) != len(vertices) or not partitions:
        raise ValueError("Unique vertices and at least one partition required")
    count = np.zeros((len(vertices), len(vertices)), dtype=np.int32)
    present_count = np.zeros_like(count)
    for table in partitions:
        if table.node_index.duplicated().any() or table.community.isna().any() or (table.community < 0).any():
            raise ValueError("Malformed partition")
        labels = table.set_index("node_index").community.reindex(vertices).fillna(-1).to_numpy(int)
        present = labels >= 0
        joint = present[:, None] & present[None, :]
        count += joint & (labels[:, None] == labels[None, :])
        present_count += joint
    return count, present_count


def consensus_modules(
    scores: np.ndarray, selected: np.ndarray, graph: csr_matrix, nodes: pd.DataFrame,
    counts: np.ndarray, runs: int, config: dict[str, Any], *, threshold: float = .8,
    numeric_tolerance: float = 1e-12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Complete-link coassignment clusters, split by actual graph connectivity."""
    vertices = np.asarray(selected, dtype=int)
    n = len(vertices)
    if runs < 1 or not 0 < threshold <= 1 or numeric_tolerance < 0 or counts.shape != (n, n) or graph.shape != (n, n):
        raise ValueError("Invalid consensus dimensions or threshold")
    if (counts < 0).any() or (counts > runs).any() or not np.array_equal(counts, counts.T):
        raise ValueError("Invalid coassignment counts")
    if not np.array_equal(vertices, np.sort(np.unique(vertices))):
        raise ValueError("Vertices must be unique and sorted for deterministic ties")
    audit_columns = ["cluster_label", "component", "node_indices", "gene_count", "included", "exclusion_reason", "minimum_pair_coassignment"]
    if n == 0:
        return pd.DataFrame(columns=MODULE_COLUMNS), pd.DataFrame(columns=audit_columns)
    support = counts / runs
    distance = 1-support
    np.fill_diagonal(distance, 0.)
    labels = (fcluster(linkage(squareform(distance, checks=False), method="complete"),
        t=1-threshold+numeric_tolerance, criterion="distance") if n > 1 else np.ones(1, dtype=int))
    records, audits = [], []
    normalized = scores / scores.sum() if scores.sum() else scores
    for cluster in sorted(set(labels)):
        subset = np.flatnonzero(labels == cluster)
        _, components = connected_components(graph[subset][:, subset], directed=False)
        for component in sorted(set(components)):
            local = subset[components == component]
            indices = vertices[local].tolist()
            frame = nodes.iloc[indices]
            genes = sorted(frame.loc[frame.node_type.eq("gene"), "node_id"].astype(str), key=int)
            count = len(genes)
            reason = ("below_minimum_genes" if count < config["minimum_genes"] else
                      "above_maximum_genes" if count > config["maximum_genes"] else "")
            block = support[np.ix_(local, local)]
            minimum = float(block[np.triu_indices(len(local), 1)].min()) if len(local) > 1 else None
            audits.append({"cluster_label": int(cluster), "component": int(component), "node_indices": indices,
                "gene_count": count, "included": not reason, "exclusion_reason": reason,
                "minimum_pair_coassignment": minimum})
            if reason:
                continue
            mass = float(normalized[indices].sum())
            records.append({"node_indices": indices, "gene_ids": genes,
                "pathway_ids": sorted(frame.loc[frame.node_type.eq("pathway"), "node_id"].astype(str)),
                "gene_count": count, "signal_mass": mass,
                "uniform_occupancy_ratio": mass / (len(indices) / len(nodes))})
    records.sort(key=lambda r: (-r["signal_mass"], tuple(map(int, r["gene_ids"]))))
    for i, row in enumerate(records, start=1):
        row["module_id"] = f"M{i:03d}"
    return pd.DataFrame(records, columns=MODULE_COLUMNS), pd.DataFrame(audits, columns=audit_columns)
