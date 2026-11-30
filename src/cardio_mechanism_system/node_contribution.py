"""Paired node deletion effects and remaining-module diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def signal_effect(
    before: np.ndarray, after: np.ndarray, targets: list[int], deleted: int, *,
    before_residual: float, after_residual: float, continuation: float,
) -> dict[str, Any]:
    """Measure other-node signal changes and bound solver-error sign ambiguity."""
    if (before.shape != after.shape or before.ndim != 1 or not 0 < continuation < 1
            or not np.isfinite(before).all() or not np.isfinite(after).all()
            or not np.isfinite([before_residual, after_residual]).all()
            or before_residual < 0 or after_residual < 0
            or not 0 <= deleted < len(before)):
        raise ValueError("Invalid paired signal inputs")
    indices = sorted(set(map(int, targets)) - {int(deleted)})
    if not indices or min(indices) < 0 or max(indices) >= len(before):
        raise ValueError("At least one valid other target is required")
    delta = before[indices] - after[indices]
    total_before = float(before[indices].sum())
    total_after = float(after[indices].sum())
    bound = len(indices) * (before_residual + after_residual) / (1 - continuation)
    change = total_before - total_after
    return {"other_gene_count": len(indices), "signal_before": total_before,
        "signal_after": total_after, "signed_signal_drop": change,
        "relative_signed_signal_drop": change / total_before if total_before > 0 else None,
        "absolute_signal_change": float(np.abs(delta).sum()),
        "positive_drop_sum": float(np.maximum(delta, 0).sum()),
        "redistributed_gain_sum": float(np.maximum(-delta, 0).sum()),
        "numerical_sum_error_bound": float(bound),
        "effect_sign": "positive" if change > bound else "negative" if change < -bound else "numerically_indeterminate"}


def best_survivor_match(
    reference: set[str], found: pd.DataFrame, deleted_gene: str,
) -> dict[str, Any]:
    """Remove the ablated gene from both candidate sets before matching Jaccard."""
    reference = set(reference) - {deleted_gene}
    if not reference:
        raise ValueError("Empty surviving reference")
    matches = []
    for row in found.itertuples(index=False):
        other = set(map(str, row.gene_ids)) - {deleted_gene}
        if other:
            matches.append((len(reference & other) / len(reference | other), str(row.module_id), other))
    if not matches:
        return {"matched_module": "", "matched_jaccard": 0., "matched_genes": [], "retained_reference_genes": []}
    # Preserve deterministic first-module tie resolution used by the parent.
    value, module, genes = max(matches, key=lambda x: x[0])
    return {"matched_module": module, "matched_jaccard": float(value),
        "matched_genes": sorted(genes, key=int),
        "retained_reference_genes": sorted(reference & genes, key=int)}


def connectivity(
    adjacency: csr_matrix, indices: list[int], gene_indices: set[int], deleted: int | None = None,
) -> dict[str, Any]:
    """Count gene-bearing components in the original module's induced graph."""
    selected = sorted(set(map(int, indices)) - (set() if deleted is None else {int(deleted)}))
    genes = [i for i, index in enumerate(selected) if index in gene_indices]
    if not selected or not genes:
        raise ValueError("A measured module must contain surviving gene nodes")
    small = adjacency[selected][:, selected].tocsr()
    count, labels = connected_components(small, directed=False)
    gene_labels, sizes = np.unique(labels[genes], return_counts=True)
    return {"remaining_module_nodes": len(selected), "remaining_module_genes": len(genes),
        "node_component_count": int(count), "gene_component_count": len(gene_labels),
        "largest_gene_component_count": int(sizes.max()),
        "largest_gene_component_fraction": float(sizes.max() / len(genes)),
        "isolated_gene_nodes": int(sum(small[i].nnz == 0 for i in genes))}


def fixed_kernel_zero_clamp(
    kernel: csr_matrix, seeds: np.ndarray, deleted: int, *, continuation: float,
    tolerance: float, max_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Block propagation through one gene without renormalizing its neighbors."""
    boundary = np.asarray(seeds, dtype=float)
    if (kernel.shape != (len(boundary), len(boundary)) or boundary.sum() <= 0
            or not np.isfinite(boundary).all() or (boundary < 0).any()
            or not 0 <= deleted < len(boundary) or boundary[deleted] > 0
            or not 0 < continuation < 1 or tolerance <= 0 or max_iterations < 1):
        raise ValueError("Invalid fixed-kernel zero clamp")
    boundary = boundary / boundary.sum()
    anchors = boundary > 0
    scores = boundary.copy()
    for iteration in range(1, max_iterations + 1):
        updated = continuation * (kernel @ scores)
        updated[anchors] = boundary[anchors]
        updated[deleted] = 0.
        difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if difference <= tolerance:
            break
    else:
        raise ValueError("Fixed-kernel clamp did not converge")
    residual = scores - continuation * (kernel @ scores)
    residual[anchors] = 0.
    residual[deleted] = 0.
    return scores, {"iterations": iteration, "maximum_iteration_difference": difference,
        "free_equation_max_residual": float(np.abs(residual).max()),
        "scope": "fixed_operator_zero_clamp_not_structural_deletion_or_biological_knockout"}


def retention_summary(rows: pd.DataFrame, reference: set[str], deleted: str,
                      settings: dict[str, Any]) -> dict[str, Any]:
    """Apply declared per-mode retention and stable-core gates to surviving genes."""
    required = {"edge_noise", "network_subsample", "leiden_seed"}
    selected = rows[rows["mode"].isin(required)]
    active = set(selected["mode"])
    means = selected.groupby("mode").matched_jaccard.mean().to_dict()
    core = set(reference) - {deleted}
    for mode in sorted(required):
        runs = selected[selected["mode"].eq(mode)]
        core &= {g for g in core if len(runs) and sum(g in set(x) for x in runs.retained_reference_genes)
                 / len(runs) >= settings["remaining_core_frequency_each_mode"]}
    minimum = min(means.values()) if means else None
    passed = (required <= active and minimum is not None
              and minimum >= settings["remaining_module_minimum_mode_jaccard"]
              and len(core) >= settings["remaining_core_minimum_genes"])
    return {"minimum_mode_jaccard": minimum, "mean_jaccard": float(selected.matched_jaccard.mean()) if len(selected) else None,
        "stable_remaining_core": sorted(core, key=int), "stable_remaining_core_count": len(core),
        "passes_remaining_module_gate": bool(passed), "effective_partition_runs": len(selected),
        **{mode + "_mean_jaccard": means.get(mode) for mode in sorted(required)}}
