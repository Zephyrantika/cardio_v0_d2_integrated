"""Amplitude-preserving harmonic bases and paired relation-family diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.branch_modules import match_trials


@dataclass(frozen=True)
class BoundaryBasis:
    """Unit boundary responses for one fixed, explicitly active anchor set."""

    anchors: np.ndarray
    responses: np.ndarray
    diagnostics: dict[str, Any]


def harmonic_basis(
    kernel: csr_matrix, anchors: list[int] | np.ndarray, *, continuation: float = .7,
    tolerance: float = 1e-10, max_iterations: int = 500,
) -> BoundaryBasis:
    """Keep each unit RHS fixed at all active anchors, without L1 normalization."""
    if kernel.shape[0] != kernel.shape[1] or not np.isfinite(kernel.data).all() or (kernel.data < 0).any():
        raise ValueError("Expected a finite nonnegative square kernel")
    row_sums = np.asarray(kernel.sum(axis=1)).ravel()
    if (row_sums > 1 + 1e-12).any():
        raise ValueError("Kernel rows must be substochastic")
    anchors = np.asarray(anchors, dtype=int)
    if anchors.ndim != 1 or not len(anchors) or len(np.unique(anchors)) != len(anchors) or (anchors < 0).any() or (anchors >= kernel.shape[0]).any():
        raise ValueError("Invalid anchors")
    if not 0 < continuation < 1 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid solver settings")
    values = np.zeros((kernel.shape[0], len(anchors)))
    identity = np.eye(len(anchors))
    values[anchors] = identity
    for iteration in range(1, max_iterations + 1):
        updated = continuation * (kernel @ values)
        updated[anchors] = identity
        difference = float(np.max(np.abs(updated - values)))
        values = updated
        if difference <= tolerance:
            break
    else:
        raise ValueError("Boundary basis failed to converge")
    residual = values - continuation * (kernel @ values); residual[anchors] = 0
    return BoundaryBasis(anchors, values, {"iterations": iteration,
        "free_equation_max_residual": float(np.max(np.abs(residual))),
        "maximum_iteration_difference": difference, "continuation": continuation,
        "absolute_boundary_preserved": True, "negative_labels_added": False})


def combine_boundary(basis: BoundaryBasis, values: np.ndarray) -> np.ndarray:
    """Combine only RHS values with the same active-anchor mask as this basis."""
    vector = np.asarray(values, dtype=float)
    if vector.shape != (len(basis.anchors),) or not np.isfinite(vector).all() or (vector <= 0).any():
        raise ValueError("Every value must be positive for this explicitly active basis")
    return basis.responses @ vector


def isolate_family(
    original: dict[str, csr_matrix], perturbed: dict[str, csr_matrix], family: list[str],
) -> dict[str, csr_matrix]:
    """Reuse actual paired masks while changing only declared relation matrices."""
    if set(original) != set(perturbed) or not family or len(set(family)) != len(family) or not set(family) <= set(original):
        raise ValueError("Invalid relation family")
    for first, second in [("hpo_gene", "gene_hpo"), ("gene_pathway", "pathway_gene")]:
        if (first in family) != (second in family):
            raise ValueError("Forward and reverse relations must change together")
    if any(original[k].shape != perturbed[k].shape for k in original):
        raise ValueError("Graph dimensions differ")
    return {k: perturbed[k] if k in family else original[k] for k in original}


def graph_change_audit(
    original: dict[str, csr_matrix], changed: dict[str, csr_matrix],
) -> pd.DataFrame:
    """Count stored directed entries, including all unchanged relation families."""
    records = []
    for key, before in original.items():
        after = changed[key]
        difference = (after - before).tocsr(); difference.eliminate_zeros()
        records.append({"relation": key, "input_nonzero_entries": before.nnz,
            "output_nonzero_entries": after.nnz, "removed_entries": before.nnz - after.nnz,
            "changed_entries": difference.nnz, "unresolved_identifiers": 0})
    return pd.DataFrame(records)


def diagnostic_matches(
    base: pd.DataFrame, trial: pd.DataFrame, base_top100: set[str], trial_top100: set[str],
    base_candidates: set[int], trial_candidates: set[int],
) -> list[dict[str, Any]]:
    """Attach scope-accounted candidate and ranking comparisons to each module."""
    union = base_candidates | trial_candidates
    return [{**row, "top100_overlap": len(base_top100 & trial_top100),
             "candidate_overlap": len(base_candidates & trial_candidates),
             "base_candidate_count": len(base_candidates), "trial_candidate_count": len(trial_candidates),
             "candidate_jaccard": len(base_candidates & trial_candidates) / len(union) if union else 1.}
            for row in match_trials(base, trial)]
