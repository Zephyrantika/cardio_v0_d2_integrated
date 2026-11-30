"""Small source/family leakage and ranking-learning tests without downloads."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.shared_supervision import (
    FEATURES, SharedSupervisionCycle, ancestor_sets, assign_shared_families,
    blocked_diseases, evaluation_positive_sets, fit_pairwise_linear, qualify_gene_labels, query_metrics,
)


def test_unknown_assertions_and_duplicates_do_not_become_main_positives() -> None:
    source = pd.DataFrame([
        dict(disease_id="MONDO:0000002", gene_id="1", association_type="MENDELIAN"),
        dict(disease_id="MONDO:0000002", gene_id="1", association_type="MENDELIAN"),
        dict(disease_id="MONDO:0000002", gene_id="2", association_type="UNKNOWN"),
        dict(disease_id="MONDO:0000002", gene_id="3", association_type="POLYGENIC"),
        dict(disease_id="MONDO:0000002", gene_id="4", association_type="MENDELIAN"),
        dict(disease_id="bad", gene_id="?", association_type="MENDELIAN"),
    ])
    positives, audit = qualify_gene_labels(source, {"1", "2", "3"})
    assert positives.gene_id.tolist() == ["1"]
    assert positives.assertion_rows.tolist() == [2]
    assert len(audit) == len(source)
    assert audit.included.sum() == 2
    assert audit.decision.eq("unsupported_association_type_not_main_supervision").sum() == 2
    assert audit.decision.eq("malformed_canonical_identifier").sum() == 1
    assert evaluation_positive_sets(audit) == {"MONDO:0000002": {"1", "4"}}


def test_multiple_specific_anchors_stay_in_one_family() -> None:
    parents = {"root": set(), "a": {"root"}, "b": {"root"}, "c": {"root"},
        "a1": {"a"}, "b1": {"b"}, "ab": {"a", "b"}, "c1": {"c"}}
    frame, ancestors, _ = assign_shared_families({"a1", "b1", "ab", "c1"}, parents,
        root="root", anchor_depth=2, seed=13, maximum_anchor_diseases=3)
    lookup = frame.set_index("disease_id")
    assert lookup.loc["a1", "family_id"] == lookup.loc["b1", "family_id"] == lookup.loc["ab", "family_id"]
    assert lookup.loc["a1", "outer_fold"] == lookup.loc["b1", "outer_fold"]
    assert lookup.loc["c1", "family_id"] != lookup.loc["ab", "family_id"]
    blocked = blocked_diseases({"a1"}, frame, ancestors)
    assert {"a1", "b1", "ab", "root", "a"} <= blocked
    assert "c1" not in blocked


def test_broad_shared_root_does_not_define_specific_family() -> None:
    parents = {"r": set(), "broad": {"r"}, "x": {"broad"}, "y": {"broad"},
        "x1": {"x"}, "x2": {"x"}, "y1": {"y"}, "y2": {"y"}}
    frame, _, summary = assign_shared_families({"x1", "x2", "y1", "y2"}, parents,
        root="r", anchor_depth=2, maximum_anchor_diseases=2, seed=42)
    assert summary["families"] == 2
    assert all("broad" not in values for values in frame.anchor_candidates)
    assert frame.set_index("disease_id").loc["x1", "family_id"] == "x"


def test_family_assignment_is_seeded_and_reports_missing_anchor() -> None:
    parents = {"r": set(), "a": {"r"}, "b": {"r"}, "x": {"a"}, "y": {"b"}, "unplaced": set()}
    a, _, _ = assign_shared_families({"x", "y", "unplaced"}, parents, root="r", anchor_depth=2, seed=3)
    b, _, _ = assign_shared_families({"x", "y", "unplaced"}, parents, root="r", anchor_depth=2, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.set_index("disease_id").loc["unplaced", "eligible"]


def test_ranking_retains_outside_positives_and_deterministic_numeric_ties() -> None:
    result = query_metrics(np.array(["10", "2", "3"]), np.array([0., 0., 0.]), {"2", "99"})
    assert result["first_positive_rank"] == 1
    assert result["mrr"] == 1
    assert result["recall_at_500"] == .5
    assert result["outside_candidate_positives"] == 1


def test_pairwise_model_has_only_global_nonnegative_weights() -> None:
    features = np.zeros((40, len(FEATURES)))
    features[:, 0] = 1.
    features[:, 1] = -1.
    weights, info = fit_pairwise_linear(features, l2=.01)
    assert info["converged"] and info["parameters"] == len(FEATURES)
    assert weights[0] > 0 and weights[1] == pytest.approx(0.)
    assert (weights >= 0).all()
    assert not info["intercept"]


def test_unlabelled_sampler_excludes_all_known_assertions_and_is_repeatable() -> None:
    cycle = object.__new__(SharedSupervisionCycle)
    cycle.c = {"model": {"unlabelled_per_positive": 20}}
    cycle.candidates = np.asarray([str(i) for i in range(1, 41)])
    cycle.gene_lookup = {g: i for i, g in enumerate(cycle.candidates)}
    cycle.positive_sets = {"d": {"1"}}
    cycle.all_label_sets = {"d": {"1", "2", "3"}}
    features = np.ones((40, len(FEATURES)))
    a = cycle.sample_one("d", features, "crossfit", 7)
    b = cycle.sample_one("d", features, "crossfit", 7)
    assert a == b and len(a) == 20
    assert not {r["comparison_gene_id"] for r in a} & {"1", "2", "3"}
    assert len({r["comparison_gene_id"] for r in a}) == 20
    assert {r["comparison_role"] for r in a} == {"unlabelled_not_confirmed_negative"}
    assert all(0 < r["sampling_probability"] <= 1 for r in a)


def test_background_removes_heldout_projection_and_ic_contribution(tmp_path: Path) -> None:
    cycle = object.__new__(SharedSupervisionCycle)
    cycle.root = tmp_path
    cycle.proc = tmp_path/"processed"
    cycle.proc.mkdir()
    cycle.families = pd.DataFrame({"disease_id": ["train", "heldout"]})
    cycle.nodes = pd.DataFrame({"node_index": range(6), "node_type": ["phenotype"]*3+["gene"]*3,
        "node_id": ["HP:0000001", "HP:0000002", "HP:0000003", "1", "2", "3"]})
    cycle.hpo_ids = tuple(cycle.nodes.node_id[:3])
    cycle.candidates = cycle.nodes.node_id[3:].to_numpy()
    cycle.hpo_lookup = {h: i for i, h in enumerate(cycle.hpo_ids)}
    cycle.gene_lookup = {g: i for i, g in enumerate(cycle.candidates)}
    cycle.hp_parents = {"HP:0000002": {"HP:0000001"}, "HP:0000003": {"HP:0000001"}}
    cycle.hp_ancestors = ancestor_sets(cycle.hp_parents, cycle.hpo_ids)
    cycle.phenotypes = pd.DataFrame({"disease_id": ["train", "heldout"],
        "hpo_id": ["HP:0000002", "HP:0000003"], "frequency_weight": [1., 1.]})
    cycle.qualified = pd.DataFrame({"disease_id": ["train", "heldout"], "gene_id": ["1", "2"]})
    cycle.phenotype_sets = {"train": {"HP:0000002"}, "heldout": {"HP:0000003"}}
    cycle.positive_sets = {"train": {"1"}, "heldout": {"2"}}
    cycle.base_relations = {r: csr_matrix((6, 6)) for r in ("hpo_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")}
    cycle.b = {"relation_budget": {"phenotype": {"phenotype_is_a_phenotype": .4, "phenotype_associated_with_gene": .6},
        "gene": {"gene_associated_with_phenotype": .15, "gene_interacts_with_gene": .6, "gene_participates_in_pathway": .25},
        "pathway": {"pathway_contains_gene": .7, "pathway_part_of_pathway": .3}}}
    background = cycle.background({"train"}, "safe")
    assert set(background.edges.gene_id) == {"1"}
    assert {d for values in background.edges.contributing_disease_ids for d in values} == {"train"}
    table = background.ic_table.set_index("hpo_id")
    assert table.loc["HP:0000003", "annotation_disease_count"] == 0
    assert table.training_disease_count.eq(1).all()
    assert background.operator.kernel.shape == (6, 6)
    assert np.asarray(background.operator.kernel.sum(axis=1)).max() <= 1.+1e-12
