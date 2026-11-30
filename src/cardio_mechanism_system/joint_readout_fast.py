"""Array implementation of the frozen component readout, with identical output."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def fast_sparse_components(
    scores: np.ndarray, molecular: csr_matrix, nodes: pd.DataFrame, *,
    minimum_genes: int = 5, maximum_genes: int = 150,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve indices, reductions, ordering, IDs, exclusions and table schema."""
    values = np.asarray(scores, float)
    if (values.shape != (len(nodes),) or molecular.shape != (len(nodes), len(nodes))
            or not np.isfinite(values).all() or (values < 0).any()
            or minimum_genes < 1 or maximum_genes < minimum_genes):
        raise ValueError("Invalid component readout inputs")
    types = nodes.node_type.to_numpy()
    ids = nodes.node_id.astype(str).to_numpy()
    selected = np.flatnonzero(np.isin(types, ["gene", "pathway"]) & (values > 0))
    columns = ["module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count",
               "signal_mass", "module_statistic", "eligible", "reason"]
    records: list[dict[str, Any]] = []
    if len(selected):
        count, labels = connected_components(molecular[selected][:, selected], directed=False)
        for label in range(count):
            ix = selected[labels == label]
            gene_indices = ix[types[ix] == "gene"]
            genes = sorted(ids[gene_indices].tolist(), key=int)
            count_genes = len(genes)
            eligible = minimum_genes <= count_genes <= maximum_genes
            reason = "eligible" if eligible else ("below_minimum_genes" if count_genes < minimum_genes else "above_maximum_genes")
            records.append({"node_indices": ix.tolist(), "gene_ids": genes,
                "pathway_ids": sorted(ids[ix[types[ix] == "pathway"]].tolist()), "gene_count": count_genes,
                "signal_mass": float(values[ix].sum()),
                "module_statistic": float(values[gene_indices].sum() / np.sqrt(count_genes)) if count_genes else 0.,
                "eligible": eligible, "reason": reason})
    records.sort(key=lambda r: (-r["module_statistic"], tuple(r["node_indices"])))
    for number, row in enumerate(records, 1):
        row["module_id"] = f"M{number:04d}"
    all_components = pd.DataFrame(records, columns=columns)
    return all_components.loc[all_components.eligible].reset_index(drop=True), all_components


def enable_fast_readout() -> None:
    """Use the exact readout replacement; solver and scientific inputs stay fixed."""
    import cardio_mechanism_system.joint_fused as fused
    fused.sparse_components = fast_sparse_components
