"""Targeted phenotype-edge masks with explicit normalization diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix


def mask_query_gene_edges(
    relations: dict[str, csr_matrix], query_index: int, gene_indices: list[int],
) -> tuple[dict[str, csr_matrix], list[dict[str, Any]]]:
    """Remove both relation directions, preserving all other matrices and weights."""
    size = relations["hpo_gene"].shape[0]
    if (not 0 <= query_index < size or not gene_indices
            or len(set(gene_indices)) != len(gene_indices)
            or any(not 0 <= gene < size or gene == query_index for gene in gene_indices)):
        raise ValueError("Invalid query/gene mask indices")
    genes = np.asarray(gene_indices, dtype=int)
    changed = dict(relations)
    records = []
    for gene in gene_indices:
        forward = float(relations["hpo_gene"][query_index, gene])
        reverse = float(relations["gene_hpo"][gene, query_index])
        if not np.isclose(forward, reverse, rtol=0, atol=1e-14):
            raise ValueError("Association reverse relation weights disagree")
        records.append({"gene_node": gene, "query_node": query_index,
            "forward_weight_before": forward, "reverse_weight_before": reverse,
            "edge_present_before": forward > 0, "effective_mask": forward > 0})
    for name in ("hpo_gene", "gene_hpo"):
        coo = relations[name].tocoo()
        selected = ((coo.row == query_index) & np.isin(coo.col, genes) if name == "hpo_gene"
                    else (coo.col == query_index) & np.isin(coo.row, genes))
        changed[name] = csr_matrix((coo.data[~selected], (coo.row[~selected], coo.col[~selected])), shape=coo.shape)
    return changed, records


def block_fixed_kernel_entries(
    kernel: csr_matrix, query_index: int, gene_indices: list[int],
) -> csr_matrix:
    """Zero just the direct query/gene transitions without redistributing mass."""
    if (kernel.shape[0] != kernel.shape[1] or not 0 <= query_index < kernel.shape[0]
            or not gene_indices or len(set(gene_indices)) != len(gene_indices)
            or any(not 0 <= gene < kernel.shape[0] or gene == query_index for gene in gene_indices)):
        raise ValueError("Invalid fixed-kernel mask indices")
    coo = kernel.tocoo()
    selected = (((coo.row == query_index) & np.isin(coo.col, gene_indices))
                | ((coo.col == query_index) & np.isin(coo.row, gene_indices)))
    result = csr_matrix((coo.data[~selected], (coo.row[~selected], coo.col[~selected])), shape=coo.shape)
    if np.max(np.asarray(result.sum(axis=1))) > 1 + 1e-12:
        raise ValueError("Masked kernel is not substochastic")
    return result


def propagate_fixed_kernel(
    kernel: csr_matrix, seeds: np.ndarray, *, continuation: float,
    tolerance: float, max_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve free-node equations with the original positive boundary fixed."""
    vector = np.asarray(seeds, dtype=float)
    if (kernel.shape != (len(vector), len(vector)) or (vector < 0).any()
            or not np.isfinite(vector).all() or vector.sum() <= 0
            or not 0 < continuation < 1 or tolerance <= 0 or max_iterations < 1
            or (kernel.data < 0).any() or not np.isfinite(kernel.data).all()
            or np.max(np.asarray(kernel.sum(axis=1))) > 1 + 1e-12):
        raise ValueError("Invalid fixed-kernel propagation")
    boundary = vector / vector.sum()
    anchors = boundary > 0
    scores = boundary.copy()
    for iteration in range(1, max_iterations + 1):
        updated = continuation * (kernel @ scores)
        updated[anchors] = boundary[anchors]
        difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if difference <= tolerance:
            break
    else:
        raise ValueError("Fixed-kernel propagation did not converge")
    residual = scores - continuation * (kernel @ scores)
    residual[anchors] = 0.
    return scores, {"converged": True, "iterations": iteration,
        "maximum_iteration_difference": difference,
        "free_equation_max_residual": float(np.abs(residual).max()),
        "maximum_boundary_error": float(np.abs(scores[anchors] - boundary[anchors]).max()),
        "scope": "fixed_operator_direct_entry_block_not_renormalized_or_biological_intervention"}


def support_change(
    before: np.ndarray, after: np.ndarray, indices: list[int], exclude: set[int], *,
    before_residual: float, after_residual: float, continuation: float,
) -> dict[str, Any]:
    """Compare the same reference genes after excluding all intervened reference targets."""
    others = sorted(set(map(int, indices)) - set(map(int, exclude)))
    if (not others or before.shape != after.shape or before.ndim != 1
            or min(others) < 0 or max(others) >= len(before)
            or not np.isfinite(before).all() or not np.isfinite(after).all()
            or not np.isfinite([before_residual, after_residual]).all()
            or min(before_residual, after_residual) < 0 or not 0 < continuation < 1):
        raise ValueError("Invalid support comparison")
    original = float(before[others].sum())
    changed = float(after[others].sum())
    delta = original - changed
    bound = len(others) * (before_residual + after_residual) / (1 - continuation)
    return {"reference_gene_count": len(others), "signal_before": original, "signal_after": changed,
        "signed_signal_drop": delta, "relative_signal_drop": delta / original if original > 0 else None,
        "numerical_sum_error_bound": float(bound),
        "effect_sign": "positive" if delta > bound else "negative" if delta < -bound else "numerically_indeterminate"}
