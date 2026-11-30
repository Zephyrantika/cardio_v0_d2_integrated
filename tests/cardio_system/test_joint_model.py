"""Small convex-reference and biomedical-contract checks; no external data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_model import (
    JointOperator, joint_objective, phenotype_boundary, sparse_components,
    sparse_graph_solve, validate_evidence_roles,
)
from cardio_mechanism_system.public_background import assert_pool_separation


def small_operator() -> JointOperator:
    return JointOperator.from_affinity(csr_matrix([
        [0., 1., 0.2, 0., 0.], [1., 0., 0.6, 0.2, 0.],
        [0.2, 0.6, 0., 0.7, 0.], [0., 0.2, 0.7, 0., 0.],
        [0., 0., 0., 0., 0.],
    ]))


@pytest.mark.parametrize("tau", [0., 0.02, 0.2])
def test_solution_matches_independent_bounded_convex_optimizer(tau: float) -> None:
    op = small_operator()
    penalty = np.full(5, tau)
    seeds = np.array([1., 0., 0., 0., 0.])
    result = sparse_graph_solve(op, seeds, penalty, tolerance=1e-12)

    def objective(free: np.ndarray) -> float:
        full = np.r_[1., free, 0.]
        return float(joint_objective(op, full, penalty, continuation=.7)[0])

    reference = minimize(objective, np.ones(3) * .1, bounds=[(0., None)] * 3,
                         method="L-BFGS-B", options={"ftol": 1e-14, "gtol": 1e-9})
    assert reference.success
    np.testing.assert_allclose(result.scores[1:4], reference.x, atol=2e-6)
    assert result.scores[4] == 0.
    assert result.diagnostics["fixed_point_max_residual"] < 1e-12


def test_zero_penalty_matches_direct_harmonic_linear_system() -> None:
    op = small_operator()
    result = sparse_graph_solve(op, np.array([1., 0., 0., 0., 0.]), np.zeros(5))
    q = op.kernel.toarray()
    expected = np.linalg.solve(np.eye(4) - .7 * q[1:, 1:], .7 * q[1:, 0])
    np.testing.assert_allclose(result.scores[1:], expected, atol=4e-10)


def test_fixed_horizon_is_independent_of_convergence_tolerance() -> None:
    op = small_operator()
    seeds = np.array([1., 0., 0., 0., 0.])
    a = sparse_graph_solve(op, seeds, np.zeros(5), tolerance=1e-8)
    b = sparse_graph_solve(op, seeds, np.zeros(5), tolerance=1e-13)
    np.testing.assert_array_equal(a.trajectory_support, b.trajectory_support)


def test_batch_columns_and_seed_normalization_are_independent() -> None:
    op = small_operator()
    a = np.array([1., 0., 0., 0., 0.])
    b = np.array([0., 0., 0., 1., 0.])
    batch = sparse_graph_solve(op, np.column_stack([a, b * 4]), np.ones(5) * .02)
    for column, seed in enumerate([a, b]):
        single = sparse_graph_solve(op, seed, np.ones(5) * .02)
        np.testing.assert_allclose(single.scores, batch.scores[:, column], atol=1e-10)
        np.testing.assert_allclose(single.trajectory_support, batch.trajectory_support[:, column], atol=1e-15)


def test_sparse_solution_is_not_linear_superposition() -> None:
    op = small_operator()
    a, b = np.eye(5)[0], np.eye(5)[3]
    penalty = np.ones(5) * .08
    x = sparse_graph_solve(op, a, penalty).scores
    y = sparse_graph_solve(op, b, penalty).scores
    joint = sparse_graph_solve(op, (a + b) / 2, penalty).scores
    assert not np.allclose(joint[[1, 2]], ((x + y) / 2)[[1, 2]])


@pytest.mark.parametrize("case", ["negative", "nonfinite", "empty", "dimension", "nonconvergence"])
def test_invalid_solver_contracts(case: str) -> None:
    seeds = np.eye(5)[0]
    penalty = np.zeros(5)
    kwargs = {}
    if case == "negative": penalty[1] = -1.
    if case == "nonfinite": seeds[1] = np.nan
    if case == "empty": seeds[:] = 0.
    if case == "dimension": seeds = seeds[:-1]
    if case == "nonconvergence": kwargs = {"max_iterations": 1, "trajectory_steps": 1}
    with pytest.raises(ValueError):
        sparse_graph_solve(small_operator(), seeds, penalty, **kwargs)


def test_component_readout_keeps_oversized_and_small_audit_components() -> None:
    nodes = pd.DataFrame({"node_index": range(6), "node_type": ["phenotype"] + ["gene"] * 4 + ["pathway"],
                          "node_id": ["HP:1", "1", "2", "3", "4", "R-HSA-1"]})
    molecular = csr_matrix(([1.] * 4, ([1, 2, 2, 3], [2, 1, 3, 2])), shape=(6, 6))
    modules, audit = sparse_components(np.ones(6), molecular, nodes, minimum_genes=2, maximum_genes=2)
    assert modules.empty
    assert audit.gene_count.sum() == 4
    assert set(audit.reason) == {"above_maximum_genes", "below_minimum_genes"}
    assert all(0 not in x for x in audit.node_indices)


def test_input_duplicate_ancestor_and_unknown_records_are_audited() -> None:
    nodes = pd.DataFrame({"node_index": range(3), "node_type": ["phenotype"] * 3,
                          "node_id": ["HP:1", "HP:2", "HP:3"]})
    edges = pd.DataFrame({"child_hpo_id": ["HP:2", "HP:3"], "parent_hpo_id": ["HP:1", "HP:2"]})
    records = [{"hpo_id": h, "weight": w, "source": "synthetic"} for h, w in
               [("HP:1", 1.), ("HP:3", .5), ("HP:3", 2.), ("HP:unknown", 1.)]]
    boundary, audit, counts = phenotype_boundary(records, nodes, edges)
    np.testing.assert_array_equal(boundary, [0., 0., 2.])
    assert counts == {"input_count": 4, "output_count": 1, "removed_count": 3, "unresolved_count": 1}
    assert set(audit.reason) == {"redundant_explicit_ancestor", "accepted", "duplicate_max_weight", "unknown_hpo"}


@pytest.mark.parametrize("field", ["used_in_graph", "used_in_calibration", "used_in_selection", "previously_exposed"])
def test_independent_validation_rejects_reused_source(field: str) -> None:
    row = dict(source_id="study", role="independent_validation", used_in_graph=False,
               used_in_calibration=False, used_in_selection=False, previously_exposed=False,
               endpoint_matched=True, complete_measured_universe=True, source_isolated=True)
    assert validate_evidence_roles(pd.DataFrame([row])).independent_approved.iloc[0]
    row[field] = True
    result = validate_evidence_roles(pd.DataFrame([row]))
    assert not result.independent_approved.iloc[0]
    assert field in result.independent_rejection_reason.iloc[0]


def test_calibration_and_random_evaluation_pool_overlap_fails() -> None:
    with pytest.raises(ValueError, match="overlap"):
        assert_pool_separation([["HP:1", "HP:2"]], [["HP:2", "HP:3"]])
