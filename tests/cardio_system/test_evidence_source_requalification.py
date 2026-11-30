"""Synthetic regression coverage for qualified-versus-raw deduplication."""
from __future__ import annotations

import pandas as pd

from cardio_mechanism_system.evidence_source_requalification import (
    requalify_source_assertions, source_allowed_context,
)


def test_raw_shared_unqualified_trusted_source_is_restored_without_relabelling() -> None:
    table = pd.DataFrame(dict(disease_id=["MONDO:0000002"], gene_id=["1"], decision=["eligible"],
        classification=["Strong"], association_type=["clinical_validity_assertion"]))
    result = requalify_source_assertions(table, source="ClinGen", candidates={"1"}, hpo_ids=set(),
        common_allowed={"MONDO:0000002"}, forbidden=set(), rooted_diseases={"MONDO:0000002"},
        qualified_pairs=set(), raw_shared_pairs={("MONDO:0000002", "1")})
    assert result.qualified_shared_increment.tolist() == [True]
    assert result.requalification_category.tolist() == ["raw_shared_but_not_qualified_restored"]
    assert result.classification.tolist() == ["Strong"]
    assert result.association_type.tolist() == ["clinical_validity_assertion"]


def test_already_qualified_duplicate_and_untrusted_source_are_not_added() -> None:
    table = pd.DataFrame(dict(disease_id=["MONDO:0000002"]*2, gene_id=["1", "2"],
        decision=["eligible", "disputed"], classification=["Definitive", "Disputed"]))
    result = requalify_source_assertions(table, source="ClinGen", candidates={"1", "2"}, hpo_ids=set(),
        common_allowed={"MONDO:0000002"}, forbidden=set(), rooted_diseases={"MONDO:0000002"},
        qualified_pairs={("MONDO:0000002", "1")}, raw_shared_pairs={("MONDO:0000002", "1"), ("MONDO:0000002", "2")})
    assert not result.qualified_shared_increment.any()
    assert result.requalification_category.tolist() == ["already_qualified_duplicate", "rejected_by_source_or_scope"]
    assert result.resolution_decision.iloc[1] == "source_contract_not_eligible"


def test_current_embargo_uses_new_source_disease_full_ancestor_closure() -> None:
    families = pd.DataFrame(dict(disease_id=["Q", "S"], family_id=["FQ", "FS"], anchor_candidates=[["A"], ["B"]]))
    # X is absent from the old family registry but descends from query anchor A.
    closure = {"Q": {"Q", "A", "R"}, "S": {"S", "B", "R"}, "X": {"X", "A", "R"}}
    allowed, banned = source_allowed_context({"S", "X"}, {"Q"}, families, closure, {"S"})
    assert allowed == {"S"}
    assert "X" in banned


def test_original_benchmark_embargo_applies_before_source_restoration() -> None:
    table = pd.DataFrame(dict(disease_id=["MONDO:0000002"], gene_id=["1"], decision=["eligible"]))
    result = requalify_source_assertions(table, source="Orphadata", candidates={"1"}, hpo_ids=set(),
        common_allowed={"MONDO:0000002"}, forbidden={"MONDO:0000002"}, rooted_diseases={"MONDO:0000002"},
        qualified_pairs=set(), raw_shared_pairs={("MONDO:0000002", "1")})
    assert not result.qualified_shared_increment.any()
    assert result.resolution_decision.tolist() == ["original_query_or_embargo"]
