"""Small outcome-free fixtures for node calibration and separated null roles."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.joint_model import sparse_components
from cardio_mechanism_system.node_calibrated_modules import (
    MATCH_COLUMNS, assign_family_roles, matched_profiles, node_penalties, semantic_family_audit,
)
from cardio_mechanism_system.typed_graph import typed_solve


def test_penalties_are_node_specific_and_leave_HPO_boundary_unpenalized() -> None:
    states = np.array([[1., 1., 1., 1.], [.01, .02, .03, .04], [.4, .5, .6, .7]])
    penalty = node_penalties(states, np.array([False, True, True]))
    assert penalty[0] == 0
    assert 0 < penalty[1] < penalty[2]
    with pytest.raises(ValueError):
        node_penalties(states[:, :2], np.ones(3, bool))
    with pytest.raises(ValueError):
        node_penalties(-states, np.ones(3, bool))


def test_node_penalty_changes_active_support_with_persistent_boundary() -> None:
    kernel = csr_matrix(np.array([[0., .5, .5, 0.], [1., 0., 0., 0.], [.01, 0., 0., 0.], [0., 0., 0., 0.]]))
    b = np.array([1., 0., 0., 0.])
    penalty = np.array([0., .01, .02, 0.])
    first = typed_solve(kernel, b, penalty)
    second = typed_solve(kernel, b, penalty)
    assert np.array_equal(first.scores, second.scores)
    assert first.scores[0] == 1 and first.scores[1] > 0
    assert first.scores[2] == 0 and first.scores[3] == 0
    assert first.diagnostics["fixed_point_max_residual"] <= 1e-10
    assert first.diagnostics["boundary_error"] == 0


def test_positive_components_keep_full_size_rejections() -> None:
    nodes = pd.DataFrame(dict(node_index=range(5), node_id=[str(v) for v in range(5)], node_type=["gene"]*5))
    graph = csr_matrix(np.array([[0,1,0,0,0],[1,0,0,0,0],[0,0,0,1,0],[0,0,1,0,1],[0,0,0,1,0]], float))
    found, audit = sparse_components(np.ones(5), graph, nodes, minimum_genes=2, maximum_genes=2)
    assert found.gene_count.tolist() == [2]
    assert sorted(audit.gene_count.tolist()) == [2,3]
    assert "above_maximum_genes" in audit.reason.tolist()


def test_semantic_ambiguity_and_observed_family_are_audited() -> None:
    ids = ["HP:0000118", "A", "B", "a1", "b1", "ambiguous"]
    nodes = pd.DataFrame(dict(node_index=range(len(ids)), node_id=ids, node_type="phenotype"))
    edges = pd.DataFrame(dict(child_hpo_id=["A","B","a1","b1","ambiguous","ambiguous"], parent_hpo_id=["HP:0000118","HP:0000118","A","B","A","B"]))
    audit = semantic_family_audit(nodes, edges, [dict(hpo_ids=["a1"])])
    by = audit.set_index("hpo_id")
    assert by.loc["a1", "eligibility_reason"] == "observed_semantic_family"
    assert by.loc["A", "eligibility_reason"] == "observed_semantic_family"
    assert by.loc["ambiguous", "eligibility_reason"] == "multiple_semantic_families"
    assert by.loc["b1", "eligibility_reason"] == "eligible_family"


def test_whole_families_stay_separate_and_sampling_is_deterministic() -> None:
    rows = []
    for family in range(9):
        for member in range(12):
            rows.append(dict(hpo_id=f"h{family}_{member}", semantic_family=f"f{family}",
                eligibility_reason="eligible_family", direct_gene_degree=1,
                **{c:float(member+1) for c in MATCH_COLUMNS}))
    frame = pd.DataFrame(rows)
    counts = dict(calibration=3, development=2, evaluation=5)
    features = assign_family_roles(frame, counts=counts, seed=9)
    assert features.groupby("semantic_family").role.nunique().max() == 1
    query = [dict(name="q", hpo_ids=["h0_0"], weights=[1.])]
    first, audit = matched_profiles(features, query, counts=counts, seed=11)
    second, _ = matched_profiles(features, query, counts=counts, seed=11)
    pd.testing.assert_frame_equal(first, second)
    assert first.groupby("role").size().to_dict() == counts
    assert not audit.empty
    role_terms = {r:{h for xs in first.loc[first.role.eq(r), "hpo_ids"] for h in xs} for r in counts}
    assert not role_terms["calibration"] & role_terms["evaluation"]


def test_too_few_families_fails_closed() -> None:
    frame = pd.DataFrame(dict(semantic_family=["one"]*3, eligibility_reason=["eligible_family"]*3, direct_gene_degree=[1]*3))
    with pytest.raises(ValueError, match="Insufficient"):
        assign_family_roles(frame, counts=dict(calibration=1, development=1, evaluation=1), seed=1)
