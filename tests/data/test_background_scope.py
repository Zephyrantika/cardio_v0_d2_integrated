"""Small scope-only comparisons: source gates, family embargo and recovery."""

import pandas as pd
import pytest

from phenotype_network_v0.data.background_scope import (
    edge_coverage, reviewed_supports, select_scope, verify_edge_sources,
)


def sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:4"],
        "original_disease_id": ["OMIM:1", "ORPHANET:4"],
        "hpo_id": ["HP:1", "HP:2"], "frequency_weight": [1., 1.],
        "evidence_decision": ["eligible_positive_parent"] * 2,
    })
    g = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:4"],
        "original_disease_id": ["OMIM:1", "ORPHANET:4"], "gene_id": ["10", "20"],
    })
    return p, g


def test_scope_is_only_difference_and_all_exclusions_are_retained() -> None:
    p, g = sources()
    args = (p, g, {"MONDO:1", "MONDO:4"}, {"MONDO:1"}, {"MONDO:3"})
    cohort = select_scope(*args, expanded=False)
    all_disease = select_scope(*args, expanded=True)
    assert set(cohort[0].disease_id) == {"MONDO:1"}
    assert set(all_disease[0].disease_id) == {"MONDO:1", "MONDO:4"}
    assert len(cohort[2]) == 2
    assert all_disease[2].empty
    for table in ("phenotypes", "genes"):
        qc = cohort[3][table]
        assert qc["input_records"] == qc["output_records"] + qc["removed_records"]
        assert qc["unresolved_identifiers"] == 0


@pytest.mark.parametrize("failure", ["forbidden", "unqualified", "missing", "nan", "negative"])
def test_scope_rejects_unsafe_sources(failure: str) -> None:
    p, g = sources()
    allowed, blocked = {"MONDO:1", "MONDO:4"}, {"MONDO:3"}
    if failure == "forbidden":
        blocked.add("MONDO:4")
    elif failure == "unqualified":
        p.loc[1, "evidence_decision"] = "conflicting_parent"
    elif failure == "missing":
        g.loc[1, "gene_id"] = None
    elif failure == "nan":
        p.loc[1, "frequency_weight"] = float("nan")
    else:
        p.loc[1, "frequency_weight"] = -1
    with pytest.raises(ValueError):
        select_scope(p, g, allowed, {"MONDO:1"}, blocked, expanded=True)


def test_exact_recovery_requires_original_source_identity_and_unblocked_disease() -> None:
    p, g = sources()
    edges = pd.DataFrame({
        "hpo_id": ["HP:2"], "gene_id": ["20"], "weight": [1.],
        "contributing_disease_ids": [["MONDO:4"]],
    })
    review = pd.DataFrame({
        "original_disease_id": ["ORPHA:4", "OMIM:999", "ORPHA:4"],
        "disease_id": ["MONDO:4", "MONDO:4", "MONDO:3"],
        "match_hpo_id": ["HP:2"] * 3, "gene_id": ["20"] * 3,
    })
    recovered = reviewed_supports(review, p, g, edges, {"MONDO:3"})
    assert recovered.recovered_exact_support.tolist() == [True, False, False]
    assert edge_coverage(edges, ["HP:2"])["direct_query_genes"] == 1
    assert edge_coverage(edges, ["HP:3"])["direct_query_genes"] == 0


@pytest.mark.parametrize("failure", ["blocked", "unknown", "duplicate", "candidate", "weight", "empty"])
def test_edge_isolation_and_identity(failure: str) -> None:
    edges = pd.DataFrame({
        "hpo_id": ["HP:2"], "gene_id": ["20"], "weight": [1.],
        "contributing_disease_ids": [["MONDO:4"]],
    })
    allowed, blocked, candidates = {"MONDO:4"}, {"MONDO:3"}, {"20"}
    if failure == "blocked":
        blocked.add("MONDO:4")
    elif failure == "unknown":
        allowed.clear()
    elif failure == "duplicate":
        edges = pd.concat([edges, edges])
    elif failure == "candidate":
        candidates.clear()
    elif failure == "weight":
        edges.loc[0, "weight"] = float("nan")
    else:
        edges.at[0, "contributing_disease_ids"] = []
    with pytest.raises(ValueError):
        verify_edge_sources(edges, allowed, blocked, candidates)
