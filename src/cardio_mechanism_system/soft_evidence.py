"""Bounded genetic forcing on an unchanged, persistently HPO-clamped graph."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.joint_model import JointOperator, JointResult


def bounded_gene_input(
    nodes: pd.DataFrame, evidence: pd.DataFrame, *, total_budget: float,
    maximum_gene_fraction: float = .05,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Audit every source row, aggregate by max, and preserve confidence magnitude.

    The denominator counts distinct eligible genes, including zero confidence;
    it never depends on confidence sums or duplicate source-row counts.
    """
    if (not np.isfinite(total_budget) or total_budget < 0
            or not 0 < maximum_gene_fraction <= 1
            or nodes.node_index.tolist() != list(range(len(nodes)))
            or not {"included", "gene_id", "l2g_score"} <= set(evidence)):
        raise ValueError("Invalid input budget, node ordering or evidence schema")
    genes = nodes.loc[nodes.node_type.eq("gene")].set_index("node_id").node_index
    if not genes.index.is_unique:
        raise ValueError("Duplicate canonical gene identity")
    audit = evidence.copy().reset_index(drop=True)
    audit["source_record"] = np.arange(len(audit))
    audit["confidence"] = pd.to_numeric(audit.l2g_score, errors="coerce")
    audit["soft_rejection_reason"] = ""
    outside = ~audit.gene_id.isin(genes.index)
    invalid = ~np.isfinite(audit.confidence) | ~audit.confidence.between(0, 1)
    invalid_flag = ~audit.included.isin([True, False])
    audit.loc[invalid_flag, "soft_rejection_reason"] = "nonboolean_parent_selection"
    audit.loc[~invalid_flag & ~audit.included.eq(True).fillna(False), "soft_rejection_reason"] = "parent_pair_not_novel_or_not_selected"
    audit.loc[audit.soft_rejection_reason.eq("") & outside, "soft_rejection_reason"] = "unresolved_or_outside_graph_gene"
    audit.loc[audit.soft_rejection_reason.eq("") & invalid, "soft_rejection_reason"] = "invalid_confidence"
    selected = audit.loc[audit.soft_rejection_reason.eq("")]
    aggregate = selected.groupby("gene_id", sort=True).agg(
        confidence=("confidence", "max"), source_row_count=("source_record", "size"),
        source_records=("source_record", list)).reset_index()
    count = len(aggregate)
    scale = min(total_budget / count, maximum_gene_fraction * total_budget) if count else 0.
    aggregate["node_index"] = aggregate.gene_id.map(genes).astype(int)
    aggregate["bounded_input"] = aggregate.confidence * scale
    aggregate["per_gene_scale"] = scale
    aggregate["aggregation"] = "maximum_per_canonical_gene"
    source = np.zeros(len(nodes))
    source[aggregate.node_index.to_numpy(int)] = aggregate.bounded_input.to_numpy(float)
    counts = dict(input_count=len(evidence), output_count=count,
        removed_records=len(evidence) - count, unresolved_identifiers=int(outside.sum()),
        eligible_source_rows=len(selected), merged_source_rows=len(selected) - count,
        rejected_records=len(audit) - len(selected), total_budget=float(total_budget),
        actual_total_input=float(source.sum()), maximum_input=float(source.max(initial=0.)),
        per_gene_cap=float(maximum_gene_fraction * total_budget))
    return source, aggregate, audit, counts


def original_gene_drive_budget(
    operator: JointOperator, seeds: np.ndarray, gene_mask: np.ndarray, *,
    continuation: float = .7, fraction: float = .1, matching_anchors: np.ndarray | None = None,
) -> tuple[float, float]:
    """Derive a fixed input budget from original HPO-to-gene drive, without labels."""
    b, mask = np.asarray(seeds, float), np.asarray(gene_mask, bool)
    if (b.ndim != 1 or b.shape != mask.shape or len(b) != operator.kernel.shape[0]
            or not np.isfinite(b).all() or (b < 0).any() or b.sum() <= 0
            or not 0 < continuation < 1 or not 0 <= fraction <= 1
            or (mask & (b > 0)).any()):
        raise ValueError("Invalid phenotype boundary or budget reference")
    normalized = b / b.sum()
    if matching_anchors is not None:
        anchors = np.asarray(matching_anchors, bool)
        if anchors.shape != b.shape or (anchors & mask).any():
            raise ValueError("Invalid matching phenotype anchor mask")
        normalized = np.where(anchors, normalized, 0.)
    drive = continuation * (operator.kernel @ normalized)
    reference = float(drive[mask].sum())
    return reference * fraction, reference


def solve_soft_evidence(
    operator: JointOperator, seeds: np.ndarray, source: np.ndarray, *,
    continuation: float = .7, tolerance: float = 1e-10,
    max_iterations: int = 500, trajectory_steps: int = 20,
) -> JointResult:
    """Solve x_F=alpha*Q_F*x+u_F while holding positive HPO boundary values.

    For a substochastic Q, the map contracts by alpha. Against the identical
    zero-input solve, max score increment is at most max(u)/(1-alpha).
    """
    b, u = np.asarray(seeds, float), np.asarray(source, float)
    if (b.ndim != 1 or b.shape != u.shape or len(b) != operator.kernel.shape[0]
            or not np.isfinite(b).all() or (b < 0).any() or b.sum() <= 0
            or not np.isfinite(u).all() or (u < 0).any()
            or not 0 < continuation < 1 or not np.isfinite(tolerance) or tolerance <= 0
            or not isinstance(max_iterations, int) or isinstance(max_iterations, bool)
            or not isinstance(trajectory_steps, int) or isinstance(trajectory_steps, bool)
            or not 1 <= trajectory_steps <= max_iterations):
        raise ValueError("Invalid soft solver dimensions, values or settings")
    q = operator.kernel
    if (not np.isfinite(q.data).all() or (q.data < 0).any()
            or (np.asarray(q.sum(axis=1)).ravel() > 1 + 1e-12).any()):
        raise ValueError("Soft solver requires a nonnegative substochastic kernel")
    b = b / b.sum()
    anchors = b > 0
    if u[anchors].any():
        raise ValueError("Soft input cannot alter a clamped phenotype")
    scores = b.copy()
    support = np.zeros_like(b)
    for iteration in range(1, max_iterations + 1):
        incoming = continuation * (q @ scores) + u
        if iteration <= trajectory_steps:
            support += incoming
        updated = np.maximum(incoming, 0.)
        updated[anchors] = b[anchors]
        difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if difference <= tolerance and iteration >= trajectory_steps:
            break
    else:
        raise ValueError("Soft evidence solver failed to converge")
    fixed = continuation * (q @ scores) + u
    fixed[anchors] = b[anchors]
    diagnostics: dict[str, Any] = dict(algorithm="persistent_HPO_with_bounded_additive_genetic_input",
        converged=True, iterations=iteration, maximum_iteration_difference=difference,
        fixed_point_max_residual=float(np.max(np.abs(fixed - scores))),
        boundary_error=float(np.max(np.abs(scores[anchors] - b[anchors]))),
        continuation=continuation, total_soft_input=float(u.sum()),
        maximum_soft_input=float(u.max(initial=0.)),
        maximum_increment_bound=float(u.max(initial=0.) / (1 - continuation)),
        trajectory_steps=trajectory_steps, trajectory_scope="fixed_numerical_horizon_not_biological_time",
        source_scope="genetic_priority_not_causal_effect", kernel_changed=False)
    return JointResult(scores, support, diagnostics)
