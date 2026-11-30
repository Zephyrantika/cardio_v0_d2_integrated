"""Convex nonnegative sparse graph inference with persistent phenotype anchors.

The sparse active support is part of every update; connected components only
read out the solution. Numerical dynamics and deletion effects are not causal
biological dynamics. No assay labels are used by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components

from phenotype_network_v0.graph.graph_builder import compose_transition_matrix


@dataclass(frozen=True)
class JointOperator:
    """Symmetric conductances and their substochastic random-walk operator."""

    affinity: csr_matrix
    kernel: csr_matrix
    degrees: np.ndarray

    @classmethod
    def from_relations(
        cls, relations: dict[str, csr_matrix], budget: dict[str, dict[str, float]],
    ) -> JointOperator:
        transition = compose_transition_matrix(relations, budget)
        affinity = ((transition + transition.T) * 0.5).tocsr()
        affinity.setdiag(0)
        affinity.eliminate_zeros()
        return cls.from_affinity(affinity)

    @classmethod
    def from_affinity(cls, affinity: csr_matrix) -> JointOperator:
        w = csr_matrix(affinity, dtype=float, copy=True)
        if (w.shape[0] != w.shape[1] or not np.isfinite(w.data).all()
                or (w.data < 0).any() or (w - w.T).nnz):
            raise ValueError("Finite nonnegative symmetric square affinity required")
        w.setdiag(0)
        w.eliminate_zeros()
        degrees = np.asarray(w.sum(axis=1)).ravel()
        inverse = np.divide(1., degrees, out=np.zeros_like(degrees), where=degrees > 0)
        return cls(w, (diags(inverse) @ w).tocsr(), degrees)


@dataclass(frozen=True)
class JointResult:
    scores: np.ndarray
    trajectory_support: np.ndarray
    diagnostics: dict[str, Any]


def sparse_graph_solve(
    operator: JointOperator, seeds: np.ndarray, penalty: np.ndarray, *,
    continuation: float = 0.7, tolerance: float = 1e-10,
    max_iterations: int = 500, trajectory_steps: int = 20,
    normalize_boundary: bool = True,
) -> JointResult:
    """Solve one or many persistent-boundary convex problems simultaneously.

    In degree-weighted coordinates the KKT fixed point is
    x_F=max(alpha*Q*x-tau,0), x_H=b. The map contracts by alpha in
    infinity norm, including active-set changes. All columns are independently
    normalized and constrained. Isolated free nodes have canonical value zero.
    """
    b = np.asarray(seeds, dtype=float)
    single = b.ndim == 1
    b = b[:, None] if single else b.copy()
    tau = np.asarray(penalty, dtype=float)
    if tau.ndim == 1:
        tau = tau[:, None]
    if (b.ndim != 2 or b.shape[0] != operator.kernel.shape[0]
            or not np.isfinite(b).all() or (b < 0).any() or (b.sum(axis=0) <= 0).any()
            or tau.ndim != 2 or tau.shape[0] != len(b) or tau.shape[1] not in {1, b.shape[1]}
            or not np.isfinite(tau).all() or (tau < 0).any()
            or not 0 < continuation < 1 or tolerance <= 0 or max_iterations < 1
            or trajectory_steps < 1 or trajectory_steps > max_iterations):
        raise ValueError("Invalid joint solver dimensions, boundary, penalty or settings")
    if normalize_boundary:
        b = b / b.sum(axis=0)
    anchors = b > 0
    scores = b.copy()
    support = np.zeros_like(b)
    stop_difference = float("inf")
    for iteration in range(1, max_iterations + 1):
        incoming = continuation * (operator.kernel @ scores)
        if iteration <= trajectory_steps:
            support += incoming
        updated = np.maximum(incoming - tau, 0.)
        updated[anchors] = b[anchors]
        stop_difference = float(np.max(np.abs(updated - scores)))
        scores = updated
        if stop_difference <= tolerance and iteration >= trajectory_steps:
            break
    else:
        raise ValueError("Joint sparse solver failed to converge")
    fixed = np.maximum(continuation * (operator.kernel @ scores) - tau, 0.)
    fixed[anchors] = b[anchors]
    residual = float(np.max(np.abs(fixed - scores)))
    boundary_error = float(np.max(np.abs(scores[anchors] - b[anchors])))
    objective = joint_objective(operator, scores, tau, continuation=continuation)
    diagnostics = {
        "algorithm": "convex_degree_weighted_nonnegative_sparse_harmonic_extension",
        "iterations": iteration, "maximum_iteration_difference": stop_difference,
        "fixed_point_max_residual": residual, "boundary_error": boundary_error,
        "converged": True, "contraction_factor_bound": continuation,
        "continuation": continuation, "objective_by_column": objective.tolist(),
        "trajectory_steps": trajectory_steps, "trajectory_scope": "fixed_numerical_horizon_not_biological_time",
        "boundary_normalized": normalize_boundary, "columns": b.shape[1],
        "causal_interpretation_allowed": False,
    }
    return JointResult(scores[:, 0] if single else scores,
                       support[:, 0] if single else support, diagnostics)


def joint_objective(
    operator: JointOperator, values: np.ndarray, penalty: np.ndarray, *, continuation: float,
) -> np.ndarray:
    """Evaluate the declared convex objective, including clamped coordinates."""
    x = np.asarray(values, float)
    x = x[:, None] if x.ndim == 1 else x
    tau = np.asarray(penalty, float)
    tau = tau[:, None] if tau.ndim == 1 else tau
    quadratic = 0.5 * np.sum(x * (operator.degrees[:, None] * x
                                   - continuation * (operator.affinity @ x)), axis=0)
    return quadratic + np.sum(operator.degrees[:, None] * tau * x, axis=0)


def sparse_components(
    scores: np.ndarray, molecular: csr_matrix, nodes: pd.DataFrame, *,
    minimum_genes: int = 5, maximum_genes: int = 150,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every positive molecular component without a Top-k truncation."""
    values = np.asarray(scores, float)
    if (values.shape != (len(nodes),) or molecular.shape != (len(nodes), len(nodes))
            or not np.isfinite(values).all() or (values < 0).any()
            or minimum_genes < 1 or maximum_genes < minimum_genes):
        raise ValueError("Invalid component readout inputs")
    selected = np.flatnonzero(nodes.node_type.isin(["gene", "pathway"]).to_numpy() & (values > 0))
    columns = ["module_id", "node_indices", "gene_ids", "pathway_ids", "gene_count",
               "signal_mass", "module_statistic", "eligible", "reason"]
    records: list[dict[str, Any]] = []
    if len(selected):
        count, labels = connected_components(molecular[selected][:, selected], directed=False)
        for label in range(count):
            ix = selected[labels == label]
            part = nodes.iloc[ix]
            genes = sorted(part.loc[part.node_type.eq("gene"), "node_id"].astype(str), key=int)
            valid = minimum_genes <= len(genes) <= maximum_genes
            reason = "eligible" if valid else ("below_minimum_genes" if len(genes) < minimum_genes else "above_maximum_genes")
            gi = part.loc[part.node_type.eq("gene"), "node_index"].to_numpy(int)
            records.append({"node_indices": ix.tolist(), "gene_ids": genes,
                            "pathway_ids": sorted(part.loc[part.node_type.eq("pathway"), "node_id"].astype(str)),
                            "gene_count": len(genes), "signal_mass": float(values[ix].sum()),
                            "module_statistic": float(values[gi].sum() / np.sqrt(len(gi))) if len(gi) else 0.,
                            "eligible": valid, "reason": reason})
    records.sort(key=lambda r: (-r["module_statistic"], tuple(r["node_indices"])))
    for i, row in enumerate(records, 1):
        row["module_id"] = f"M{i:04d}"
    all_components = pd.DataFrame(records, columns=columns)
    return all_components.loc[all_components.eligible].reset_index(drop=True), all_components


def phenotype_boundary(
    records: Sequence[dict[str, Any]], nodes: pd.DataFrame, ontology: pd.DataFrame,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, int]]:
    """Canonical input with explicit duplicate/ancestor/malformed-record audits."""
    lookup = nodes.loc[nodes.node_type.eq("phenotype")].set_index("node_id").node_index.to_dict()
    parents: dict[str, set[str]] = {}
    for row in ontology.itertuples(index=False):
        parents.setdefault(str(row.child_hpo_id), set()).add(str(row.parent_hpo_id))
    kept: dict[str, float] = {}
    audit: list[dict[str, Any]] = []
    for number, row in enumerate(records):
        hpo = str(row.get("hpo_id", ""))
        try:
            weight = float(row.get("weight", 1.))
        except (ValueError, TypeError):
            weight = float("nan")
        reason = ("unknown_hpo" if hpo not in lookup else
                  "invalid_weight" if not np.isfinite(weight) or weight <= 0 else
                  "missing_source" if not row.get("source") else
                  "duplicate_max_weight" if hpo in kept else "accepted")
        audit.append({"input_row": number, "hpo_id": hpo, "reason": reason,
                      "original_record": str(dict(row)), "included": reason == "accepted"})
        if reason in {"accepted", "duplicate_max_weight"}:
            kept[hpo] = max(weight, kept.get(hpo, 0.))
    redundant: set[str] = set()
    for hpo in kept:
        visited, pending = {hpo}, list(parents.get(hpo, ()))
        while pending:
            term = pending.pop()
            if term in visited:
                continue
            visited.add(term)
            if term in kept:
                redundant.add(term)
            pending.extend(parents.get(term, ()))
    for row in audit:
        if row["included"] and row["hpo_id"] in redundant:
            row.update(included=False, reason="redundant_explicit_ancestor")
    result = np.zeros(len(nodes))
    for hpo, weight in kept.items():
        if hpo not in redundant:
            result[int(lookup[hpo])] = weight
    frame = pd.DataFrame(audit, columns=["input_row", "hpo_id", "reason", "original_record", "included"])
    unresolved = int(frame.reason.isin(["unknown_hpo", "invalid_weight", "missing_source"]).sum())
    return result, frame, {"input_count": len(records), "output_count": int((result > 0).sum()),
                           "removed_count": len(records) - int((result > 0).sum()), "unresolved_count": unresolved}


def validate_evidence_roles(ledger: pd.DataFrame) -> pd.DataFrame:
    """Reject circular or exposed evidence from the independent-validation role."""
    required = {"source_id", "role", "used_in_graph", "used_in_calibration", "used_in_selection",
                "previously_exposed", "endpoint_matched", "complete_measured_universe", "source_isolated"}
    if not required <= set(ledger):
        raise ValueError("Evidence ledger missing required role/isolation fields")
    out = ledger.copy()
    rows = []
    for row in out.to_dict("records"):
        failures = []
        for key in ("used_in_graph", "used_in_calibration", "used_in_selection", "previously_exposed"):
            if row[key]:
                failures.append(key)
        for key in ("endpoint_matched", "complete_measured_universe", "source_isolated"):
            if not row[key]:
                failures.append("missing_" + key)
        rows.append({"independent_approved": row["role"] == "independent_validation" and not failures,
                     "independent_rejection_reason": ";".join(failures) if failures else
                         ("not_requested_independent_role" if row["role"] != "independent_validation" else "")})
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
