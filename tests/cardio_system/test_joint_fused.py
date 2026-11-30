"""A small independent epigraph optimizer verifies the TV extension."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_fused import FusedOperator, fused_components, fused_solve
from cardio_mechanism_system.joint_model import JointOperator, joint_objective


def test_fused_solution_matches_independent_epigraph_optimizer() -> None:
    base = JointOperator.from_affinity(csr_matrix([[0., 1., 0., 0.], [1., 0., 1., .5],
                                                  [0., 1., 0., 1.], [0., .5, 1., 0.]]))
    operator = FusedOperator.build(base, np.array([False, True, True, True]))
    seeds, penalty, beta = np.array([1., 0., 0., 0.]), np.array([0., .01, .01, .01]), .15
    result = fused_solve(operator, seeds, penalty, beta=beta, tolerance=1e-10)
    edge_count = operator.incidence.shape[0]

    def value(z: np.ndarray) -> float:
        x = np.r_[1., z[:3]]
        return float(joint_objective(base, x, penalty, continuation=.7)[0] + beta * z[3:].sum())

    def constraints(z: np.ndarray) -> np.ndarray:
        x = np.r_[1., z[:3]]
        delta = operator.incidence @ (np.sqrt(base.degrees) * x)
        return np.r_[z[3:] - delta, z[3:] + delta]

    ref = minimize(value, np.ones(3 + edge_count) * .2, method="SLSQP",
                   bounds=[(0., None)] * (3 + edge_count), constraints=[{"type": "ineq", "fun": constraints}],
                   options={"ftol": 1e-13, "maxiter": 1000})
    assert ref.success
    np.testing.assert_allclose(result.result.scores[1:], ref.x[:3], atol=3e-6)
    assert result.result.diagnostics["boundary_error"] == 0
    assert max(result.result.diagnostics[k] for k in ["primal_KKT_residual", "dual_KKT_residual"]) <= 1e-10


def test_fused_batch_matches_separate_solutions() -> None:
    base = JointOperator.from_affinity(csr_matrix([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]]))
    operator = FusedOperator.build(base, np.array([False, True, True]))
    seeds = np.array([[1., 1.], [0., 0.], [0., 0.]])
    batch = fused_solve(operator, seeds, np.zeros(3), beta=.05)
    single = fused_solve(operator, seeds[:, 0], np.zeros(3), beta=.05)
    np.testing.assert_allclose(batch.result.scores[:, 0], single.result.scores, atol=2e-8)
    nodes = pd.DataFrame({"node_index": range(3), "node_id": ["HP:1", "1", "2"], "node_type": ["phenotype", "gene", "gene"]})
    found, audit = fused_components(single, operator, nodes, minimum_genes=1, maximum_genes=5)
    assert audit.gene_count.sum() == 2
    assert found.gene_count.sum() == 2
