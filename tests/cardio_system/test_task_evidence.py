"""Small synthetic checks for the task-evidence factorial experiment."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_model import JointOperator, sparse_graph_solve
from cardio_mechanism_system.task_evidence import (
    MATCH_COLUMNS, METHODS, borrowed_positives, first_step, matched_pathway_controls,
    paired_contrasts, pathway_features, related_pathways, task_boundary,
)
from cardio_mechanism_system.task_evidence_cycle import TaskEvidenceCycle


def nodes():
    return pd.DataFrame(dict(node_index=range(6), node_id=["HP:0000001", "1", "2", "3", "R-HSA-1", "R-HSA-2"],
        node_type=["phenotype", "gene", "gene", "gene", "pathway", "pathway"]))


def hierarchy():
    return pd.DataFrame(dict(parent_pathway_id=["parent", "target", "parent"],
        child_pathway_id=["target", "child", "sibling"]))


def matching_features():
    frame = pd.DataFrame(dict(pathway_id=["target"]+["p"+str(i) for i in range(12)]))
    for i, column in enumerate(MATCH_COLUMNS):
        frame[column] = (np.arange(len(frame))+i)/len(frame)
    return frame


def test_boundary_preserves_hpo_channel_and_fixed_total_mass():
    n = nodes()
    old = task_boundary(n, ["HP:0000001"], [1.])
    task = task_boundary(n, ["HP:0000001"], [1.], ["R-HSA-1", "R-HSA-2"])
    assert old.tolist() == [1, 0, 0, 0, 0, 0]
    assert task.tolist() == [.5, 0, 0, 0, .25, .25]
    assert task.sum() == 1


@pytest.mark.parametrize("paths", [["R-HSA-1", "R-HSA-1"], ["R-HSA-9"], ["1"]])
def test_boundary_rejects_duplicate_missing_and_wrong_type_nodes(paths):
    with pytest.raises(ValueError):
        task_boundary(nodes(), ["HP:0000001"], [1.], paths)


def test_direct_step_and_iterative_solve_use_same_operator_but_different_reach():
    adjacency = csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float))
    op = JointOperator.from_affinity(adjacency)
    b = np.array([1., 0, 0, 0])
    direct = first_step(op.kernel, b, continuation=.7)
    result = sparse_graph_solve(op, b, np.zeros(4))
    assert direct[1] > 0 and direct[2] == 0
    assert result.scores[2] > 0 and result.scores[0] == 1
    np.testing.assert_allclose(np.asarray(op.kernel.sum(axis=1)).ravel(), 1.)
    assert result.diagnostics["converged"]
    np.testing.assert_array_equal(result.scores, sparse_graph_solve(op, b, np.zeros(4)).scores)


def test_control_exclusion_keeps_siblings_but_removes_all_ancestors_and_descendants():
    assert related_pathways(hierarchy(), ["target"]) == {"target", "parent", "child"}


def test_matched_controls_are_seeded_unique_complete_and_outcome_free():
    features = matching_features()
    one, pool = matched_pathway_controls(features, hierarchy(), ["target"], pool_size=5, draws=11, seed=3)
    two, _ = matched_pathway_controls(features, hierarchy(), ["target"], pool_size=5, draws=11, seed=3)
    pd.testing.assert_frame_equal(one, two)
    assert len(one) == 11 and one.draw.nunique() == 11
    assert not one.control_pathway_id.isin(related_pathways(hierarchy(), ["target"])).any()
    assert len(pool) == 5
    extended = features.copy()
    extended["forbidden_test_labels"] = [True, False]*6+[True]
    other, _ = matched_pathway_controls(extended, hierarchy(), ["target"], pool_size=5, draws=11, seed=3)
    pd.testing.assert_frame_equal(one, other)


def test_multiple_control_seeds_are_unique_within_each_draw():
    features = matching_features()
    controls, _ = matched_pathway_controls(features, hierarchy(), ["target", "p0"], pool_size=5, draws=8, seed=8)
    assert controls.groupby("draw").control_pathway_id.nunique().eq(2).all()


def test_membership_audit_keeps_duplicate_and_unresolved_records():
    memberships = pd.DataFrame(dict(gene_id=["1", "1", "99", "2"], pathway_id=["R-HSA-1"]*3+["outside"]))
    metadata = pd.DataFrame(dict(pathway_id=["R-HSA-1"], pathway_name=["process"]))
    genes = pd.DataFrame(dict(gene_id=["1", "2"], PPI_degree=[2, 0], expression_percentile_HuH7=[.4, np.nan]))
    summary, audit = pathway_features(memberships, metadata, genes, ["R-HSA-1"])
    assert len(audit) == 4 and audit.used.sum() == 1
    assert audit.decision.tolist() == ["used", "duplicate_pair", "unresolved_gene_feature", "pathway_outside_graph"]
    assert summary.members.item() == 1


def test_borrowed_positive_diagnostic_never_uses_heldout_or_unknown_outcomes():
    facts = pd.DataFrame(dict(study_id=["test", "other", "other", "other"], gene_id=["1", "2", "3", "4"],
        binary_defined=[True, True, True, False], detected_increase=[True, False, False, True],
        detected_decrease=[False, True, False, False]))
    assert borrowed_positives(facts, "test") == {"2"}


def test_paired_contrasts_retain_all_planned_comparisons_and_interaction():
    y = np.array([1, 0, 1, 0, 0])
    scores = dict(zip(METHODS, [np.array(v, float) for v in
        [[1, 0, 1, 0, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 1, 0, 0]]], strict=True))
    one = paired_contrasts(y, scores, draws=30, seed=10)
    two = paired_contrasts(y, scores, draws=30, seed=10)
    pd.testing.assert_frame_equal(one, two)
    assert len(one) == 5
    assert one.iloc[-1].AP_difference == pytest.approx(one.iloc[3].AP_difference-one.iloc[2].AP_difference)


def test_stage_reuse_rejects_modified_frozen_artifacts(tmp_path):
    cfg = tmp_path/"config.json"
    cfg.write_text(json.dumps(dict(processed="data/processed/run", output="outputs/run")), encoding="utf-8")
    cycle = TaskEvidenceCycle(tmp_path, cfg)
    output = cycle.save("records", pd.DataFrame(dict(gene_id=["1"])))
    cycle.count("test_transform", 2, 1, 1)
    cycle.complete("prepare", [output])
    assert cycle.done("prepare")
    output.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        cycle.done("prepare")


def test_outputs_cannot_escape_workspace_or_write_raw(tmp_path):
    cfg = tmp_path/"config.json"
    cfg.write_text(json.dumps(dict(processed="data/raw/forbidden", output="outputs/run")), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe"):
        TaskEvidenceCycle(tmp_path, cfg)
