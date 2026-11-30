"""Graph-total-variation extension of the frozen convex sparse graph model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, triu

from cardio_mechanism_system.joint_model import JointOperator, JointResult, sparse_components


@dataclass(frozen=True)
class FusedOperator:
    """Normalized molecular incidence; phenotype fidelity remains in JointOperator."""

    base: JointOperator
    incidence: csr_matrix
    edge_rows: np.ndarray
    edge_cols: np.ndarray
    inverse_sqrt_degree: np.ndarray

    @classmethod
    def build(cls, base: JointOperator, molecular_mask: np.ndarray) -> FusedOperator:
        edges = triu(base.affinity, k=1).tocoo()
        keep = molecular_mask[edges.row] & molecular_mask[edges.col]
        rows, cols, weights = edges.row[keep], edges.col[keep], edges.data[keep]
        inv = np.divide(1., np.sqrt(base.degrees), out=np.zeros_like(base.degrees), where=base.degrees > 0)
        count = len(rows)
        incidence = csr_matrix((np.r_[np.sqrt(weights) * inv[rows], -np.sqrt(weights) * inv[cols]],
                               (np.r_[np.arange(count), np.arange(count)], np.r_[rows, cols])),
                              shape=(count, base.kernel.shape[0]))
        return cls(base, incidence, rows, cols, inv)


@dataclass(frozen=True)
class FusedResult:
    result: JointResult
    dual: np.ndarray
    beta: float


def fused_solve(
    operator: FusedOperator, seeds: np.ndarray, penalty: np.ndarray, *, beta: float,
    initial: np.ndarray | None = None, continuation: float = .7, tolerance: float = 1e-8,
    max_iterations: int = 4000, trajectory_steps: int = 20,
) -> FusedResult:
    """Primal-dual forward-backward solve of E(x)+beta*||B*sqrt(D)*x||_1.

    In u=sqrt(D)x coordinates, smooth gradient has Lipschitz constant <=1+a;
    molecular normalized incidence has norm squared <=2. Primal/dual steps
    1/4 satisfy t*L/2+t*s*||B||^2<1. Positive-degree free coordinates have a
    strictly convex quadratic. Convergence is checked by both KKT fixed points.
    """
    base = operator.base
    b = np.asarray(seeds, float)
    single = b.ndim == 1
    b = b[:, None] if single else b.copy()
    tau = np.asarray(penalty, float)
    tau = tau[:, None] if tau.ndim == 1 else tau
    if (b.ndim != 2 or b.shape[0] != len(base.degrees) or not np.isfinite(b).all()
            or (b < 0).any() or (b.sum(axis=0) <= 0).any()
            or tau.shape[0] != len(b) or tau.ndim != 2 or not np.isfinite(tau).all() or (tau < 0).any()
            or beta <= 0 or not np.isfinite(beta) or not 0 < continuation < 1 or tolerance <= 0
            or max_iterations < trajectory_steps):
        raise ValueError("Invalid fused solver settings")
    b /= b.sum(axis=0)
    anchors = b > 0
    sqrt_degree = np.sqrt(base.degrees)
    fixed = sqrt_degree[:, None] * b
    u = fixed.copy() if initial is None else sqrt_degree[:, None] * np.asarray(initial).reshape(b.shape)
    u[anchors] = fixed[anchors]
    inv = operator.inverse_sqrt_degree
    symmetric = (diags(inv) @ base.affinity @ diags(inv)).tocsr()
    incidence = operator.incidence
    transpose = incidence.T.tocsr()
    dual = np.zeros((incidence.shape[0], b.shape[1]))
    extrapolated = u.copy()
    linear = sqrt_degree[:, None] * tau
    support = np.zeros_like(u)
    step = .25
    primal_residual, dual_residual = float("inf"), float("inf")
    for iteration in range(1, max_iterations + 1):
        new_dual = np.clip(dual + step * (incidence @ extrapolated), -beta, beta)
        gradient = u - continuation * (symmetric @ u) + transpose @ new_dual + linear
        updated = np.maximum(u - step * gradient, 0.)
        updated[anchors] = fixed[anchors]
        if iteration <= trajectory_steps:
            support += continuation * (base.kernel @ (inv[:, None] * u))
        primal_residual = float(np.max(np.abs(updated - u))) / step
        dual_residual = float(np.max(np.abs(new_dual - dual))) / step if dual.size else 0.
        extrapolated = 2 * updated - u
        u, dual = updated, new_dual
        if iteration >= trajectory_steps and max(primal_residual, dual_residual) <= tolerance:
            break
    else:
        raise ValueError(f"Fused solver failed KKT tolerance: primal={primal_residual}, dual={dual_residual}")
    scores = inv[:, None] * u
    scores[anchors] = b[anchors]
    objective_tv = beta * np.abs(incidence @ u).sum(axis=0)
    diagnostics: dict[str, Any] = {"algorithm": "convex_sparse_graph_total_variation_primal_dual",
        "iterations": iteration, "primal_KKT_residual": primal_residual, "dual_KKT_residual": dual_residual,
        "beta": beta, "tolerance": tolerance, "continuation": continuation,
        "TV_objective_by_column": objective_tv.tolist(), "boundary_error": float(np.max(np.abs(scores[anchors] - b[anchors]))),
        "converged": True, "trajectory_steps": trajectory_steps, "causal_interpretation_allowed": False}
    result = JointResult(scores[:, 0] if single else scores, support[:, 0] if single else support, diagnostics)
    return FusedResult(result, dual[:, 0] if single else dual, beta)


def fused_components(
    result: FusedResult, operator: FusedOperator, nodes: pd.DataFrame, *,
    minimum_genes: int = 5, maximum_genes: int = 150,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read approximately fused plateaus certified by dual slack and primal gaps.

    This is a readout of the TV optimization variables, not a new community
    optimization on a Top-k list. All small/large components remain in audit.
    """
    scores = result.result.scores
    if scores.ndim != 1 or result.dual.ndim != 1:
        raise ValueError("Module readout requires one phenotype profile")
    tolerance = float(result.result.diagnostics["tolerance"])
    slack = np.abs(result.dual) < max(0., result.beta - 2 * tolerance)
    difference = np.abs(scores[operator.edge_rows] - scores[operator.edge_cols])
    keep = slack & (difference <= 8 * tolerance)
    edges = csr_matrix((np.ones(int(keep.sum())), (operator.edge_rows[keep], operator.edge_cols[keep])),
                       shape=operator.base.kernel.shape)
    return sparse_components(scores, edges + edges.T, nodes, minimum_genes=minimum_genes, maximum_genes=maximum_genes)
