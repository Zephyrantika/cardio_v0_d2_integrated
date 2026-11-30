"""Synthetic source qualification and outcome-free conditional-null controls."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cardio_mechanism_system.evidence_resolution_qualification import (
    canonical_source_decisions, conditional_null_feasibility,
    fine_semantic_clusters, statistical_power_selfcheck, semantic_background, semantic_query_scores,
)
from cardio_mechanism_system.node_calibrated_modules import MATCH_COLUMNS


def test_source_specific_qualification_audits_every_exclusion_without_relabelling() -> None:
    diseases = [f"MONDO:{i:07d}" for i in range(1, 8)]
    table = pd.DataFrame(dict(disease_id=diseases, gene_id=["1", "2", "3", "4", "5", "6", "7"],
        decision=["eligible"]*6+["disputed"], classification=["Strong"]*7,
        association_type=["source_specific_validity"]*7))
    result = canonical_source_decisions(table, source="ClinGen", kind="gene",
        candidates={str(i) for i in range(1, 7)}, hpo_ids=set(),
        common_allowed=set(diseases)-{diseases[2]}, forbidden={diseases[3]},
        rooted_diseases=set(diseases)-{diseases[4]}, existing_pairs={(diseases[1], "2")})
    assert len(result) == len(table)
    assert result.qualified_shared_increment.tolist() == [True, False, False, False, False, True, False]
    assert result.association_type.eq("source_specific_validity").all()
    assert result.classification.eq("Strong").all()
    assert result.resolution_decision.tolist()[1:5] == ["already_in_shared_input",
        "not_in_all_original_five_fold_allowed", "original_query_or_embargo", "no_reliable_mondo_root_path"]


def test_phenotype_qualification_never_accepts_unmapped_hpo_or_zero_eligible_override() -> None:
    table = pd.DataFrame(dict(disease_id=["MONDO:0000002"]*3,
        hpo_id=["HP:0000003", "HP:9999999", "HP:0000004"],
        decision=["eligible", "eligible", "negative_or_zero_frequency"]))
    result = canonical_source_decisions(table, source="HPO", kind="phenotype", candidates=set(),
        hpo_ids={"HP:0000003", "HP:0000004"}, common_allowed={"MONDO:0000002"},
        forbidden=set(), rooted_diseases={"MONDO:0000002"}, existing_pairs=set())
    assert result.qualified_shared_increment.tolist() == [True, False, False]
    assert result.resolution_decision.tolist()[1:] == ["outside_registered_candidate_or_hpo", "source_contract_not_eligible"]


def test_fine_cluster_merges_dag_anchor_overlap_and_excludes_target_lineage() -> None:
    edges = pd.DataFrame(dict(child_hpo_id=["A", "B", "C", "X", "X", "Y", "T", "TD"],
                              parent_hpo_id=["R", "R", "R", "A", "B", "C", "A", "T"]))
    features = pd.DataFrame(dict(hpo_id=["R", "A", "B", "C", "X", "Y", "T", "TD"], direct_gene_degree=[1]*8))
    result = fine_semantic_clusters(features, edges, root="R", anchor_depth=1, observed_terms={"T"}).set_index("hpo_id")
    assert result.loc["X", "fine_cluster"] == result.loc["B", "fine_cluster"]
    assert result.loc["Y", "fine_cluster"] != result.loc["X", "fine_cluster"]
    assert result.loc[["R", "A", "T", "TD"], "null_qualification_reason"].eq("target_equivalent_ancestor_or_descendant").all()
    assert result.loc["X", "null_qualification_reason"] == "eligible_conditional_term"


def test_null_feasibility_deterministic_mc_repeats_are_reported_and_do_not_mean_new_profiles() -> None:
    rows = []
    for i in range(10):
        rows.append(dict(hpo_id=f"HP:{i:07d}", fine_cluster=f"cluster_{i}",
            null_qualification_reason="eligible_conditional_term", log_reachable_gene_count=1.,
            **{k: 1. for k in MATCH_COLUMNS}))
    frame = pd.DataFrame(rows)
    query = [dict(name="toy", hpo_ids=["HP:0000000"], weights=[1.])]
    args = dict(counts={"calibration": 2, "development": 1, "evaluation": 20}, seed=12,
        maximum_component_sd=2., minimum_fraction_within=.95, maximum_median_distance=2.5)
    a, profiles, quality = conditional_null_feasibility(frame, query, **args)
    b, again, q2 = conditional_null_feasibility(frame, query, **args)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(profiles, again)
    pd.testing.assert_frame_equal(quality, q2)
    evaluation = quality.loc[quality.role.eq("evaluation")].iloc[0]
    assert evaluation.passes_matching
    assert evaluation.generated_draws == 20
    assert evaluation.unique_profiles < evaluation.generated_draws
    assert evaluation.repeated_profiles > 0
    assert evaluation.effective_sampled_profile_count <= evaluation.unique_profiles
    roles = [set(xs) for xs in profiles.groupby("role").fine_clusters.apply(lambda items: [v for xs in items for v in xs])]
    assert all(not x & y for i, x in enumerate(roles) for y in roles[i+1:])


def test_synthetic_max_selection_detects_injection_but_not_uninformative_control() -> None:
    first = statistical_power_selfcheck(20261124)
    pd.testing.assert_frame_equal(first, statistical_power_selfcheck(20261124))
    assert first.passed.all()
    assert np.isfinite(first.statistic).all()
    assert first.synthetic_only.all()


def test_source_specific_background_semantic_scores_do_not_require_mendelian_relabelling() -> None:
    hp = pd.DataFrame(dict(disease_id=["MONDO:1", "MONDO:2"], hpo_id=["HP:1", "HP:2"], frequency_weight=[1., 1.]))
    dg = pd.DataFrame(dict(disease_id=["MONDO:1", "MONDO:2"], gene_id=["1", "2"], classification=["Strong", "Moderate"]))
    background = semantic_background({"MONDO:1", "MONDO:2"}, hp, dg, ("HP:0", "HP:1", "HP:2"), np.array(["1", "2", "3"]), {"HP:1":{"HP:0"}, "HP:2":{"HP:0"}})
    scores = semantic_query_scores({"HP:1"}, background, ("HP:0", "HP:1", "HP:2"))
    assert scores[0] == 1.
    assert scores[1] == 0.
    assert scores[2] == 0.
