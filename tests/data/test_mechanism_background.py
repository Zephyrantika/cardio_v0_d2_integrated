"""Small synthetic safeguards for the fixed-ranker background adapter."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phenotype_network_v0.data.background_expansion import build_background_edges, source_fingerprint
from phenotype_network_v0.data.background_scope import verify_edge_sources
from phenotype_network_v0.data.mechanism_background import (
    audit_case_input, check_recorded_files, filter_graph_table, mouse_support_table,
    restrict_sources, safe_path,
)


def case() -> tuple[dict, pd.DataFrame, dict]:
    payload = {
        "query_id": "synthetic", "disease_id": "MONDO:0000001", "fold": 0,
        "phenotypes": [{"id": "HP:0000001", "weight": 1., "source": "frozen ontology"}],
        "clinical_measurements": [],
    }
    frame = pd.DataFrame({
        "hpo_id": ["HP:0000001", "HP:0000002"], "role": ["defining", "risk_factor"],
        "review_status": ["ontology_defining_research_only", "not_approved_for_query"],
        "active_in_minimal_query": [True, False], "patient_observed": [False, False],
    })
    manifest = {
        "disease_id": "MONDO:0000001", "fold": 0, "patient_data_used": False,
        "clinical_profile_approved": False, "gene_recovery_evaluation_enabled": False,
        "independent_validation_approved_count": 0,
    }
    return payload, frame, manifest


def test_case_decisions_are_not_automatic_approvals() -> None:
    payload, frame, manifest = case()
    original = deepcopy(payload)
    audit, qc = audit_case_input(payload, frame, manifest)
    assert payload == original
    assert audit.decision.tolist() == ["active_research_only", "quarantined"]
    assert qc["input_count"] == qc["output_count"] + qc["removed_count"]
    assert not qc["patient_data_used"] and not qc["independent_validation_available"]


@pytest.mark.parametrize("change", ["pending", "promote", "patient", "weight", "clinical", "labels", "validation", "missing"])
def test_unapproved_case_changes_fail_closed(change: str) -> None:
    payload, frame, manifest = case()
    if change == "pending":
        payload["phenotypes"].append({"id": "HP:0000002", "weight": 1., "source": "guessed"})
    elif change == "promote":
        frame.loc[0, "role"] = "conditional_imaging"
    elif change == "patient":
        frame.loc[0, "patient_observed"] = True
    elif change == "weight":
        payload["phenotypes"][0]["weight"] = 0
    elif change == "clinical":
        payload["clinical_measurements"] = [{"feature": "ldl_c"}]
    elif change == "labels":
        manifest["gene_recovery_evaluation_enabled"] = True
    elif change == "validation":
        manifest["independent_validation_approved_count"] = 1
    else:
        frame["active_in_minimal_query"] = frame.active_in_minimal_query.astype("boolean")
        frame.loc[1, "active_in_minimal_query"] = None
    with pytest.raises(ValueError):
        audit_case_input(payload, frame, manifest)


def sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.DataFrame({
        "disease_id": ["MONDO:0000001", "MONDO:0000002", "MONDO:0000003"],
        "hpo_id": ["HP:0000001"] * 3, "frequency_weight": [1.] * 3,
        "evidence_decision": ["eligible_positive_parent"] * 3,
        "original_disease_id": ["OMIM:1", "OMIM:2", "OMIM:3"],
    })
    g = pd.DataFrame({
        "disease_id": ["MONDO:0000001", "MONDO:0000002", "MONDO:0000003", "MONDO:0000002"],
        "gene_id": ["1", "2", "3", "99"], "reference": ["paper1", "paper2", "paper3", "paper99"],
    })
    return p, g


def test_extra_case_embargo_is_applied_before_projection_and_outside_genes_are_audited() -> None:
    p, g = sources()
    blocked = {"MONDO:0000001"}
    allowed = set(p.disease_id)
    selected_p, selected_g, audit, qc = restrict_sources(p, g, allowed, blocked, {"HP:0000001"})
    assert len(audit) == 2 and set(audit.reason) == {"case_or_fold_embargo"}
    for count in qc.values():
        assert count["input_count"] == count["output_count"] + count["removed_count"]
    ic = pd.DataFrame({"hpo_id": ["HP:0000001"], "ic": [2.]})
    edges, outside, _ = build_background_edges(
        selected_p, selected_g, allowed - blocked, ic, {"1", "2", "3"}, .99,
    )
    assert outside.reference.tolist() == ["paper99"]
    # Outside-candidate gene is still in the disease-2 weight denominator.
    assert edges.loc[edges.gene_id.eq("2"), "raw_weight"].item() == 1.
    assert edges.loc[edges.gene_id.eq("3"), "raw_weight"].item() == 2.
    verify_edge_sources(edges, allowed - blocked, blocked, {"1", "2", "3"})
    assert "1" not in set(edges.gene_id)
    pd.testing.assert_frame_equal(
        edges, build_background_edges(selected_p, selected_g, allowed - blocked, ic, {"1", "2", "3"}, .99)[0],
        check_exact=True,
    )


def test_malformed_source_kept_in_audit_not_silently_dropped() -> None:
    p, g = sources()
    g.loc[1, "gene_id"] = "not-a-GeneID"
    _, selected_g, audit, qc = restrict_sources(p, g, set(p.disease_id), set(), {"HP:0000001"})
    assert "not-a-GeneID" in set(audit.gene_id)
    assert "not-a-GeneID" not in set(selected_g.gene_id)
    assert qc["genes"]["unresolved_identifiers"] == 1


def test_matched_cohort_excludes_only_other_diseases() -> None:
    p, g = sources()
    args = (p, g, set(p.disease_id), set(), {"HP:0000001"})
    restricted = restrict_sources(*args, cohort={"MONDO:0000002"})
    assert set(restricted[0].disease_id) == set(restricted[1].disease_id) == {"MONDO:0000002"}
    assert set(restricted[2].reason) == {"outside_cohort_scope"}


def test_graph_filter_max_dedup_and_counts() -> None:
    frame = pd.DataFrame({
        "gene_id": ["1", "1", "99"], "pathway_id": ["R-HSA-1"] * 3,
        "weight": [.3, .8, 1.], "source": ["old", "new", "outside"],
    })
    result, audit, qc = filter_graph_table(
        frame, "reactome", ["gene_id", "pathway_id"], [{"1"}, {"R-HSA-1"}],
    )
    assert result.weight.tolist() == [.8]
    assert set(audit.source) == {"old", "outside"}
    assert qc["input_count"] == qc["output_count"] + qc["removed_count"]
    assert qc["duplicate_records"] == 1 and qc["unresolved_identifiers"] == 1
    frame.loc[0, "weight"] = np.nan
    with pytest.raises(ValueError, match="Invalid weights"):
        filter_graph_table(frame, "reactome", ["gene_id"], [{"1"}])


def test_mouse_sidecar_never_enters_primary_or_human_graph() -> None:
    matches = pd.DataFrame({
        "hpo_id": ["HP:0000001", "HP:0000001"], "mp_id": ["MP:0000001", "MP:0000002"],
        "resnik_ic": [1., 2.],
    })
    edges = pd.DataFrame({"mp_id": ["MP:0000001", "MP:0000002"], "gene_id": ["1", "1"]})
    result = mouse_support_table(matches, edges, ("HP:0000001",), np.array([1.]), ("1", "2"))
    assert result.mouse_semantic_support.tolist() == [2., 0.]
    assert not result.used_in_primary_ranking.any()
    assert not result.used_in_mechanism_graph.any()
    assert not result.independent_validation.any()


def test_recorded_checksums_and_portable_paths(tmp_path: Path) -> None:
    path = tmp_path / "frozen.txt"
    path.write_text("small synthetic", encoding="utf-8")
    original = source_fingerprint(path)
    check_recorded_files(tmp_path, {"frozen.txt": original})
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Frozen artifact changed"):
        check_recorded_files(tmp_path, {"frozen.txt": original})
    with pytest.raises(ValueError, match="escaping"):
        safe_path(tmp_path, "../outside.txt")
    with pytest.raises(ValueError, match="escaping"):
        safe_path(tmp_path, str(tmp_path / "absolute.txt"))
