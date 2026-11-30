"""Synthetic-only tests for read-only export and provenance-gated human evidence."""

from pathlib import Path
import runpy

import pandas as pd
import pytest

from phenotype_network_v0.data.hiphive_knowledge import (
    PAIR, TRIPLE, explode_profiles, gap_diagnostics, original_identity,
    qualify_genes, qualify_phenotypes, same_identity_triples, support_diagnostics,
)
from phenotype_network_v0.data.orphadata import fold_scope

ROOT = Path(__file__).resolve().parents[2]
H1, H2, H3 = "HP:0000002", "HP:0000003", "HP:0000004"
D1, D2 = "MONDO:0000001", "MONDO:0000002"


def mapping() -> pd.DataFrame:
    return pd.DataFrame({
        "original_disease_id": ["OMIM:1", "ORPHA:2", "OMIM:3", "OMIM:4"],
        "disease_id": [D1, D1, D2, None],
    })


def parent_rows(records: list[tuple[str, str, str]]) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=["original_disease_id", "hpo_id", "parent_status"])
    frame["source_record_key"] = [f"source:{n}" for n in range(len(frame))]
    return frame


def phenotypes(records: list[tuple[str, str]], parents: pd.DataFrame) -> pd.DataFrame:
    return qualify_phenotypes(
        explode_profiles(pd.DataFrame(records, columns=["DISEASE_ID", "HP_ID"])),
        mapping(), pd.DataFrame({"hpo_id": [H1, H2, H3, "HP:0000006"]}),
        pd.DataFrame({"original_hpo_id": ["HP:9999999"], "replacement_hpo_id": [H1]}),
        {H1, H2, H3}, parents,
    )


def genes(records: list[tuple[str, str, str]], **kwargs) -> pd.DataFrame:
    raw = pd.DataFrame(records, columns=["DISEASE_ID", "GENE_ID", "TYPE"])
    raw["INHERITANCE"] = "AD"
    return qualify_genes(
        raw, mapping(), {"1", "2"}, kwargs.get("prior_pairs", {(D1, "1"), (D2, "2")}),
        kwargs.get("adverse_pairs", set()),
    )


def test_namespace_normalization_is_not_disease_transfer() -> None:
    assert original_identity(" Orphanet:2 ") == "ORPHA:2"
    assert original_identity("OMIM:1") == "OMIM:1"
    assert original_identity("ORPHA:20") != original_identity("ORPHA:2")


def test_explosion_preserves_empty_malformed_and_duplicate_tokens() -> None:
    result = explode_profiles(pd.DataFrame({
        "DISEASE_ID": ["OMIM:1", "ORPHA:2"],
        "HP_ID": [f"{H1},,{H1},bad", ""],
    }))
    assert len(result) == 5
    assert result.original_hpo_id.tolist() == [H1, "", H1, "bad", ""]
    assert result.phenotype_ordinal.tolist() == [0, 1, 2, 3, 0]
    assert not result.qualifier_available.any()
    with pytest.raises(ValueError, match="Missing"):
        explode_profiles(pd.DataFrame({"HP_ID": []}))


def test_positive_obsolete_duplicate_and_unverified_phenotypes() -> None:
    result = phenotypes(
        [("OMIM:1", f"HP:9999999,{H1},{H2},HP:0000006,bad,"),
         ("OMIM:4", H1)],
        parent_rows([("OMIM:1", H1, "positive")]),
    )
    assert result.decision.tolist() == [
        "eligible", "duplicate_original_phenotype", "missing_verifiable_positive_parent",
        "not_phenotypic_abnormality", "malformed_hpo", "empty_phenotype_token",
        "unresolved_disease",
    ]
    assert result.iloc[0].hpo_id == H1
    assert result.iloc[0].hpo_mapping == "unique_obsolete_replacement"


@pytest.mark.parametrize("status,decision", [
    ("negative_or_zero", "negative_or_zero_original_parent"),
    ("unresolved", "unresolved_original_parent"),
])
def test_nonpositive_parents_are_not_promoted(status: str, decision: str) -> None:
    result = phenotypes([("OMIM:1", H1)], parent_rows([("OMIM:1", H1, status)]))
    assert result.iloc[0].decision == decision


def test_conflict_and_canonical_negative_veto() -> None:
    result = phenotypes([("OMIM:1", f"{H1},{H2}")], parent_rows([
        ("OMIM:1", H1, "positive"), ("OMIM:1", H1, "negative_or_zero"),
        ("OMIM:1", H2, "positive"), ("ORPHA:2", H2, "negative_or_zero"),
    ]))
    assert result.decision.tolist() == [
        "conflicting_original_parent", "conflicting_canonical_parent",
    ]
    assert result.parent_record_count.tolist() == [2, 1]


def test_positive_profile_is_not_transferred_between_aliases() -> None:
    result = phenotypes(
        [("OMIM:1", H1), ("ORPHA:2", H1)],
        parent_rows([("OMIM:1", H1, "positive")]),
    )
    assert result.decision.tolist() == ["eligible", "missing_verifiable_positive_parent"]


def test_gene_type_conflict_identifier_novelty_and_duplicates() -> None:
    result = genes([
        ("OMIM:1", "1", "D"), ("OMIM:1", "1", "D"), ("OMIM:1", "1", "S"),
        ("OMIM:1", "2", "D"), ("OMIM:4", "1", "D"), ("OMIM:1", "x", "D"),
        ("OMIM:1", "99", "D"),
    ])
    assert result.decision.tolist() == [
        "eligible", "duplicate_original_dg", "nonprespecified_disease_type",
        "missing_verifiable_positive_dg", "unresolved_disease", "malformed_gene",
        "unresolved_approved_ncbi_gene",
    ]
    adverse = genes([("OMIM:1", "1", "D")], adverse_pairs={(D1, "1")})
    assert adverse.iloc[0].decision == "conflicting_adverse_pair"
    assert result.INHERITANCE.eq("AD").all()


def test_original_identity_join_prevents_canonical_cross_product() -> None:
    p = phenotypes(
        [("ORPHA:2", H1), ("OMIM:3", H2)],
        parent_rows([("ORPHA:2", H1, "positive"), ("OMIM:3", H2, "positive")]),
    )
    g = genes([("OMIM:1", "1", "D"), ("OMIM:3", "2", "D")])
    result = same_identity_triples(g, p)
    assert len(result) == 1
    assert result[TRIPLE].iloc[0].tolist() == [D2, "2", H2]


def test_fold_scope_projection_and_support_set_difference() -> None:
    triples = pd.DataFrame({
        "disease_id": [D1, D2, D1, D1, D1],
        "gene_id": ["1", "2", "9", "1", "1"],
        "hpo_id": [H1, H1, H1, H2, H3],
        "decision": ["eligible"] * 4 + ["ineligible_phenotype_parent"],
    })
    scoped = fold_scope(triples, {D2}, {D1, D2}, {D1})
    projected, qc = support_diagnostics(
        scoped, pd.DataFrame({"hpo_id": [H1, H2], "ic": [2.0, 0.0]}), {"1", "2"},
        {"all_prior": pd.DataFrame({"hpo_id": [H1], "gene_id": ["2"]})},
    )
    assert projected.projection_decision.tolist() == [
        "eligible", "embargoed_or_not_training", "outside_fixed_candidates",
        "nonpositive_or_missing_training_ic", "unqualified_source_assertion",
    ]
    assert qc["new_support_vs_all_prior"] == 1
    assert qc["new_annotated_candidates_vs_all_prior"] == 1
    assert qc["input_records"] == qc["output_records"] + qc["removed_records"]
    with pytest.raises(ValueError, match="Invalid strict"):
        fold_scope(triples, {D1}, {D1, D2}, {D1})


def test_raw_gap_listing_is_not_verified_recovery() -> None:
    p = phenotypes(
        [("OMIM:1", H1), ("OMIM:3", H2)],
        parent_rows([("OMIM:3", H2, "positive")]),
    )
    g = genes([("OMIM:1", "1", "D"), ("OMIM:3", "2", "D")])
    triples = same_identity_triples(g, p)
    result = gap_diagnostics(pd.DataFrame([
        (D1, "1"), (D1, "2"), (D2, "2"),
    ], columns=PAIR), g, p, triples)
    assert result.database_listed_abnormality_count.tolist() == [1, 1, 1]
    assert result.exact_database_model_with_listed_hpo.tolist() == [True, False, True]
    assert result.recovered_verified_exact_model.tolist() == [False, False, True]


def test_readonly_jdbc_requires_existing_database_and_safe_path(tmp_path: Path) -> None:
    exporter = runpy.run_path(str(ROOT / "scripts/export_hiphive_knowledge.py"))
    source = tmp_path / "fixture.mv.db"
    source.touch()
    url = exporter["jdbc_url"](source)
    assert "ACCESS_MODE_DATA=r" in url and "IFEXISTS=TRUE" in url
    with pytest.raises(FileNotFoundError):
        exporter["jdbc_url"](tmp_path / "missing.mv.db")
    unsafe = tmp_path / "unsafe;MODE=MySQL.mv.db"
    unsafe.touch()
    with pytest.raises(ValueError, match="plain H2"):
        exporter["jdbc_url"](unsafe)
    assert exporter["sql_quote"]("a'b") == "'a''b'"


def test_audit_destinations_cannot_overlap_raw_or_previous_inputs(tmp_path: Path) -> None:
    runner = runpy.run_path(str(ROOT / "scripts/audit_hiphive_knowledge.py"))
    from phenotype_network_v0.config import load_config
    config = load_config(ROOT / "configs/hiphive_knowledge_audit.yaml")
    with pytest.raises(ValueError, match="Unsafe run"):
        runner["roots"](config, "../overwrite")
    config["hiphive_knowledge_audit"]["processed_dir"] = config["paths"]["raw"]
    with pytest.raises(ValueError, match="Unsafe audit"):
        runner["roots"](config, "safe_run_id")
