"""Mix independent evidence channels inside the existing HPO/gene relation budget."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from phenotype_network_v0.graph.graph_builder import (
    GraphResult,
    _sparse_hash,
    compose_transition_matrix,
)


def mix_evidence_rows(
    human: csr_matrix, mouse: csr_matrix, *, mouse_fraction: float,
) -> csr_matrix:
    """Normalize each source separately; redistribute weight if a source is absent."""
    if not 0 <= mouse_fraction < 1 or not np.isfinite(mouse_fraction):
        raise ValueError("mouse_fraction must be finite and in [0, 1)")
    if human.shape != mouse.shape:
        raise ValueError("Evidence matrices must have equal shapes")
    if mouse_fraction == 0:
        return human.copy()
    matrices, available = [], []
    for matrix in (human, mouse):
        matrix = matrix.tocsr()
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError("Evidence weights must be finite and nonnegative")
        sums = np.asarray(matrix.sum(axis=1)).ravel()
        present = sums > 0
        inverse = np.divide(1., sums, out=np.zeros_like(sums, dtype=float), where=present)
        matrices.append((diags(inverse) @ matrix).tocsr())
        available.append(present)
    denominator = (1 - mouse_fraction) * available[0] + mouse_fraction * available[1]
    mixed = csr_matrix(human.shape, dtype=float)
    for matrix, present, fraction in zip(
        matrices, available, (1 - mouse_fraction, mouse_fraction), strict=True,
    ):
        weight = np.divide(fraction * present, denominator,
                           out=np.zeros_like(denominator), where=denominator > 0)
        mixed += diags(weight) @ matrix
    mixed.eliminate_zeros()
    return mixed.tocsr()


def add_mouse_evidence(
    baseline: GraphResult, edges: pd.DataFrame, relation_budget: dict[str, dict[str, float]],
    *, mouse_fraction: float,
) -> GraphResult:
    """Change only HPO->gene and gene->HPO; keep all nodes and other relations."""
    if not 0 <= mouse_fraction < 1 or not np.isfinite(mouse_fraction):
        raise ValueError("Invalid mouse fraction")
    if edges.duplicated(["hpo_id", "gene_id"]).any():
        raise ValueError("Mouse edges must be deduplicated before propagation")
    if not np.isfinite(edges.weight).all() or not edges.weight.gt(0).all():
        raise ValueError("Mouse edges must have finite positive weights")
    lookup = {(row.node_type, str(row.node_id)): int(row.node_index)
              for row in baseline.node_map.itertuples(index=False)}
    rows, columns = [], []
    for row in edges.itertuples(index=False):
        hpo, gene = ("phenotype", str(row.hpo_id)), ("gene", str(row.gene_id))
        if hpo not in lookup or gene not in lookup:
            raise ValueError(f"Unmapped mouse graph identifier: {hpo} {gene}")
        rows.append(lookup[hpo])
        columns.append(lookup[gene])
    if mouse_fraction == 0 or edges.empty:
        return baseline
    mouse = csr_matrix((edges.weight.to_numpy(), (rows, columns)), shape=baseline.transition.shape)
    relations = dict(baseline.relations)
    for name, matrix in (("hpo_gene", mouse), ("gene_hpo", mouse.T.tocsr())):
        relations[name] = mix_evidence_rows(
            relations[name], matrix, mouse_fraction=mouse_fraction,
        )
    transition = compose_transition_matrix(relations, relation_budget)
    degree = sum(np.asarray(matrix.getnnz(axis=1)).ravel() for matrix in relations.values())
    row_sums = np.asarray(transition.sum(axis=1)).ravel()
    qc = {
        **baseline.qc,
        "relation_nnz": {name: int(matrix.nnz) for name, matrix in relations.items()},
        "relation_sha256": {name: _sparse_hash(matrix) for name, matrix in relations.items()},
        "transition_nnz": int(transition.nnz),
        "transition_sha256": _sparse_hash(transition),
        "isolated_nodes_with_self_loop": int((degree == 0).sum()),
        "row_sum_min": float(row_sums.min()), "row_sum_max": float(row_sums.max()),
        "maximum_row_sum_error": float(np.abs(row_sums - 1).max()),
        "hpo_gene_seed_terms": int((relations["hpo_gene"].getnnz(axis=1) > 0).sum()),
        "baseline_transition_sha256": baseline.qc["transition_sha256"],
        "mouse_fraction": mouse_fraction,
        "source_mixing": "row-normalized within each direction; absent-source budget redistributed",
        "mouse_unique_edges": len(edges),
    }
    return GraphResult(baseline.node_map.copy(), relations, transition, qc)
