"""Keep the frozen diffusion/Leiden core and add audited, optional feedback."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_model import (
    JointOperator, JointResult, phenotype_boundary, sparse_graph_solve,
)
from cardio_mechanism_system.mechanism import _feedback
from cardio_mechanism_system.simplified import partition_potentials


class PhenotypeInputError(ValueError):
    """Carry the audit so a caller can persist rejected records before failing."""

    def __init__(self, audit: pd.DataFrame, counts: dict[str, int]) -> None:
        super().__init__("Invalid phenotype input; see input audit")
        self.audit, self.counts = audit, counts


@dataclass(frozen=True)
class IntegratedResult:
    """Inference artifacts, including the actual graph used for explanations."""

    result: JointResult
    modules: pd.DataFrame
    component_audit: pd.DataFrame
    selection_audit: pd.DataFrame
    rounds: pd.DataFrame
    round_scores: tuple[np.ndarray, ...]
    operator: JointOperator
    relations: dict[str, csr_matrix]


def audited_partition(
    scores: np.ndarray, relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    settings: dict[str, Any], *, seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use the old partition exactly; expose every size rejection and node cap."""
    unrestricted = {**settings, "minimum_genes": 0, "maximum_genes": len(nodes)}
    audit = partition_potentials(scores, relations, nodes, unrestricted, seed=seed)
    audit = audit.rename(columns={"module_id": "component_id"})
    audit["eligible"] = audit.gene_count.between(settings["minimum_genes"], settings["maximum_genes"])
    audit["reason"] = np.where(audit.eligible, "eligible", np.where(
        audit.gene_count < settings["minimum_genes"], "below_minimum_genes", "above_maximum_genes"))
    genes = nodes.node_type.eq("gene").to_numpy()
    audit["module_statistic"] = [float(scores[np.asarray(ix, int)[genes[np.asarray(ix, int)]]].sum()
        / np.sqrt(count)) if count else 0. for ix, count in zip(audit.node_indices, audit.gene_count, strict=True)]
    modules = audit.loc[audit.eligible].drop(columns="component_id").copy().reset_index(drop=True)
    modules.insert(0, "module_id", [f"M{i:03d}" for i in range(1, len(modules) + 1)])
    selected: set[int] = set()
    for kind, cap in (("gene", settings["top_genes"]), ("pathway", settings["top_pathways"])):
        ix = nodes.loc[nodes.node_type.eq(kind), "node_index"].to_numpy(int)
        chosen = ix[np.lexsort((ix, -scores[ix]))[:int(cap)]]
        selected.update(int(i) for i in chosen if scores[i] > 0)
    selection = nodes.loc[nodes.node_type.isin(["gene", "pathway"]), ["node_index", "node_id", "node_type"]].copy()
    selection["score"] = scores[selection.node_index.to_numpy(int)]
    selection["included"] = selection.node_index.isin(selected)
    selection["reason"] = np.where(selection.included, "selected_for_module_readout", np.where(
        selection.score.le(0), "no_positive_network_support", "outside_fixed_module_cap_score_retained"))
    return modules, audit, selection


def partition_signature(modules: pd.DataFrame) -> frozenset[frozenset[int]]:
    """Compare memberships, independently of module labels and row order."""
    return frozenset(frozenset(map(int, ix)) for ix in modules.node_indices)


def fit_integrated(
    relations: dict[str, csr_matrix], nodes: pd.DataFrame, seeds: np.ndarray,
    budget: dict[str, dict[str, float]], module_settings: dict[str, Any],
    solver: dict[str, Any], *, seed: int, feedback_strength: float = 0.,
    maximum_updates: int = 3,
) -> IntegratedResult:
    """Persistent HPO boundary with optional original-edge module feedback.

    Each inner solve is the frozen zero-penalty C0 solve. The outer partition
    loop is heuristic; its fixed/cycle/limit status is never hidden by inner
    numerical convergence. The final 20-step trace is conditional on final graph.
    """
    if (not np.isfinite(feedback_strength) or feedback_strength < 0 or maximum_updates < 0
            or isinstance(maximum_updates, bool) or not isinstance(maximum_updates, int)
            or not isinstance(seed, int) or seed < 0):
        raise ValueError("Invalid integrated feedback settings")
    current = relations
    previous: frozenset[frozenset[int]] | None = None
    seen: set[frozenset[frozenset[int]]] = set()
    rounds, snapshots = [], []
    stop = "feedback_disabled" if feedback_strength == 0 else "update_limit"
    fixed = feedback_strength == 0
    for update in range((maximum_updates if feedback_strength else 0) + 1):
        operator = JointOperator.from_relations(current, budget)
        result = sparse_graph_solve(operator, seeds, np.zeros(len(nodes)), **solver)
        modules, audit, selection = audited_partition(result.scores, current, nodes, module_settings, seed=seed)
        signature = partition_signature(modules)
        rounds.append({"update": update, "modules": len(modules), "components": len(audit),
            "rejected_components": int((~audit.eligible).sum()), "active_genes": int((result.scores[nodes.node_type.eq("gene")] > 0).sum()),
            "maximum_score_change": float(np.max(np.abs(result.scores - snapshots[-1]))) if snapshots else 0.,
            "boundary_error": result.diagnostics["boundary_error"],
            "fixed_point_max_residual": result.diagnostics["fixed_point_max_residual"]})
        snapshots.append(result.scores.copy())
        if feedback_strength == 0:
            break
        if signature == previous:
            fixed, stop = True, "partition_fixed_point"
            break
        if signature in seen:
            stop = "partition_cycle"
            break
        if update == maximum_updates:
            break
        seen.add(signature)
        previous = signature
        current = _feedback(relations, modules, feedback_strength)
    diagnostics = {**result.diagnostics, "feedback_strength": feedback_strength,
        "feedback_updates": len(rounds) - 1, "outer_fixed_point": fixed, "outer_stop": stop,
        "trajectory_scope": "fixed_horizon_final_conditioned_graph_not_biological_time",
        "hard_score_sparsity": False, "TV_penalty": False, "feedback_compounded": False}
    return IntegratedResult(JointResult(result.scores, result.trajectory_support, diagnostics),
        modules, audit, selection, pd.DataFrame(rounds), tuple(snapshots), operator, current)


def infer_integrated(
    records: Sequence[dict[str, Any]], relations: dict[str, csr_matrix], nodes: pd.DataFrame,
    ontology: pd.DataFrame, budget: dict[str, dict[str, float]], module_settings: dict[str, Any],
    solver: dict[str, Any], *, seed: int, feedback_strength: float = 0., maximum_updates: int = 3,
) -> tuple[IntegratedResult, pd.DataFrame, dict[str, int]]:
    """Public source-preserving phenotype interface; assay outcomes are not inputs."""
    vector, audit, counts = phenotype_boundary(records, nodes, ontology)
    if counts["unresolved_count"] or vector.sum() <= 0:
        raise PhenotypeInputError(audit, counts)
    return fit_integrated(relations, nodes, vector, budget, module_settings, solver,
        seed=seed, feedback_strength=feedback_strength, maximum_updates=maximum_updates), audit, counts
