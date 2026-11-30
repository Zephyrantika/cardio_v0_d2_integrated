"""Synthetic regression tests for leaf amplification and bounded genetic input."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.data_chain import assert_evidence_roles
from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.soft_evidence import bounded_gene_input, original_gene_drive_budget, solve_soft_evidence


def _toy():
    nodes = pd.DataFrame(dict(node_index=range(4), node_type=["phenotype", "gene", "gene", "gene"],
        node_id=["HP:0000001", "1", "2", "3"]))
    w = csr_matrix(([1., 1., .3, .3], ([0, 1, 1, 2], [1, 0, 2, 1])), shape=(4, 4))
    return nodes, JointOperator.from_affinity(w), np.array([1., 0., 0., 0.])


def _evidence():
    return pd.DataFrame(dict(gene_id=["2", "3"], included=[True, True], l2g_score=[.8, .4]))


def test_zero_soft_input_exactly_reproduces_C0_scores_and_trajectory():
    nodes, op, seeds = _toy()
    expected = sparse_graph_solve(op, seeds, np.zeros(4))
    actual = solve_soft_evidence(op, seeds, np.zeros(4))
    np.testing.assert_array_equal(actual.scores, expected.scores)
    np.testing.assert_array_equal(actual.trajectory_support, expected.trajectory_support)


def test_isolated_gene_keeps_confidence_and_does_not_acquire_unit_transition_support():
    nodes, op, seeds = _toy()
    u, _, _, _ = bounded_gene_input(nodes, _evidence(), total_budget=.02)
    first = solve_soft_evidence(op, seeds, u)
    second = solve_soft_evidence(op, seeds, .5 * u)
    assert first.scores[3] == pytest.approx(.0004)
    assert second.scores[3] == pytest.approx(.0002)
    assert first.scores[3] < .7
    assert op.kernel.getrow(3).nnz == 0


def test_old_leaf_construction_reproduces_saturation_and_explains_why_scaling_an_edge_fails():
    for weight in (.1, .00001):
        op = JointOperator.from_affinity(csr_matrix(([weight, weight], ([0, 1], [1, 0])), shape=(2, 2)))
        result = sparse_graph_solve(op, np.array([1., 0.]), np.zeros(2))
        assert result.scores[1] == pytest.approx(.7)


def test_fixed_gene_and_total_budgets_retain_uniform_confidence_scaling_and_duplicate_invariance():
    nodes, op, seeds = _toy()
    facts = _evidence()
    u, _, _, counts = bounded_gene_input(nodes, facts, total_budget=.02)
    duplicate = pd.concat([facts, facts, facts.assign(l2g_score=[.1, .1])], ignore_index=True)
    again, _, audit, merged = bounded_gene_input(nodes, duplicate, total_budget=.02)
    np.testing.assert_array_equal(u, again)
    assert len(audit) == 6 and merged["merged_source_rows"] == 4
    weaker, *_ = bounded_gene_input(nodes, facts.assign(l2g_score=facts.l2g_score / 2), total_budget=.02)
    np.testing.assert_allclose(weaker, u / 2)
    assert u.sum() <= .02 and u.max() <= counts["per_gene_cap"]


def test_single_gene_never_consumes_more_than_its_fixed_budget_cap():
    nodes, _, _ = _toy()
    u, *_ = bounded_gene_input(nodes, _evidence().iloc[:1], total_budget=1.)
    assert u.max() == pytest.approx(.04)


@pytest.mark.parametrize("field,value,reason", [("gene_id", "999", "outside_graph"),
    ("l2g_score", float("nan"), "invalid_confidence"), ("l2g_score", 1.1, "invalid_confidence"),
    ("included", False, "parent_pair"), ("included", "yes", "nonboolean")])
def test_invalid_evidence_is_preserved_with_reason(field, value, reason):
    nodes, _, _ = _toy()
    facts = _evidence().iloc[:1].copy(); facts[field] = value
    u, _, audit, counts = bounded_gene_input(nodes, facts, total_budget=1.)
    assert not u.any() and len(audit) == 1 and counts["rejected_records"] == 1
    assert reason in audit.soft_rejection_reason.iloc[0]


def test_budget_reference_uses_original_gene_drive_and_no_matching_trait_is_zero_input():
    nodes, op, seeds = _toy()
    budget, reference = original_gene_drive_budget(op, seeds, nodes.node_type.eq("gene").to_numpy())
    assert budget == pytest.approx(.1 * reference)
    assert reference == pytest.approx(.7 / 1.3)
    u, *_ = bounded_gene_input(nodes, _evidence().assign(included=False), total_budget=budget)
    assert not u.any()
    np.testing.assert_array_equal(solve_soft_evidence(op, seeds, u).scores,
        sparse_graph_solve(op, seeds, np.zeros(4)).scores)


def test_matching_trait_budget_retains_joint_weight_without_borrowing_other_phenotype_drive():
    nodes, op, seeds = _toy()
    # An extra phenotype can be isolated; it still consumes half the input weight.
    mask = np.array([False, True, True, False])
    base, _ = original_gene_drive_budget(op, seeds, mask, matching_anchors=np.array([True, False, False, False]))
    joint, _ = original_gene_drive_budget(op, np.array([1., 0., 0., 1.]), mask,
        matching_anchors=np.array([True, False, False, False]))
    assert joint == pytest.approx(base / 2)
    absent, _ = original_gene_drive_budget(op, seeds, mask, matching_anchors=np.zeros(4, bool))
    assert absent == 0.


def test_soft_input_is_monotone_bounded_deterministic_and_preserves_the_original_kernel():
    nodes, op, seeds = _toy()
    before = op.kernel.copy()
    u, *_ = bounded_gene_input(nodes, _evidence(), total_budget=.02)
    base = solve_soft_evidence(op, seeds, np.zeros(4))
    result = solve_soft_evidence(op, seeds, u)
    again = solve_soft_evidence(op, seeds, u)
    np.testing.assert_array_equal(result.scores, again.scores)
    assert (op.kernel != before).nnz == 0
    assert result.scores[0] == 1. and result.diagnostics["boundary_error"] == 0.
    delta = result.scores - base.scores
    assert delta.min() >= -1e-12 and delta.max() <= u.max() / .3 + 1e-9
    assert result.diagnostics["fixed_point_max_residual"] <= 1e-10


@pytest.mark.parametrize("mode", ["negative", "nan", "dimensions", "anchor", "iterations"])
def test_solver_rejects_invalid_inputs(mode):
    _, op, seeds = _toy(); u = np.zeros(4); kwargs = {}
    if mode == "negative": u[1] = -.1
    elif mode == "nan": u[1] = np.nan
    elif mode == "dimensions": u = np.zeros(3)
    elif mode == "anchor": u[0] = .1
    elif mode == "iterations": kwargs = dict(max_iterations=1, trajectory_steps=1, tolerance=1e-30)
    with pytest.raises(ValueError):
        solve_soft_evidence(op, seeds, u, **kwargs)


def test_functional_source_overlap_remains_forbidden_for_soft_input():
    roles = pd.DataFrame(dict(source_family=["study", "study"],
        used_to_extend_graph=[True, False], evaluation_outcome=[False, True]))
    with pytest.raises(ValueError, match="leaks"):
        assert_evidence_roles(roles)
