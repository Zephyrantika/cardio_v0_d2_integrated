"""Small synthetic tests; public services are never used by unit tests."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import pronto
import pytest

from phenotype_network_v0.data.background_expansion import _mondo_mapping
from phenotype_network_v0.data.gene_validity import (
    audit_fold, canonicalize_assertions, hgnc_mapping, read_assertions,
)


def mapping() -> pd.DataFrame:
    return pd.DataFrame({
        "original_disease_id": ["MONDO:1", "MONDO:2", "OMIM:1", "MONDO:9"],
        "disease_id": ["MONDO:1", "MONDO:2", "MONDO:1", None],
        "reason": ["", "", "", "unmapped_to_mondo"],
    })


def genes() -> pd.DataFrame:
    return pd.DataFrame({"hgnc_id": ["HGNC:1", "HGNC:2"], "gene_id": ["10", "20"]})


def assertions(rows: list[dict[str, str]]) -> pd.DataFrame:
    defaults = {
        "source_dataset": "gencc", "record_id": "SGC-1", "version_number": "1",
        "original_gene_id": "HGNC:1", "original_disease_id": "MONDO:1",
        "original_moi": "HP:0000006", "classification": "Strong",
        "source_family": "other", "submitted_as_hgnc_id": "",
        "disease_original_curie": "", "submitted_as_disease_id": "",
    }
    return pd.DataFrame([
        {**defaults, **row, "source_row": index + 2, "assertion_key": f"row:{index}"}
        for index, row in enumerate(rows)
    ])


def test_hgnc_mapping_rejects_unapproved_ambiguous_and_malformed(tmp_path: Path) -> None:
    path = tmp_path / "hgnc.txt"
    path.write_text(
        "hgnc_id\tstatus\tentrez_id\tsymbol\n"
        "HGNC:1\tApproved\t10\tONE\n"
        "HGNC:2\tApproved\t20\tTWO\n"
        "HGNC:2\tApproved\t30\tTWO\n"
        "HGNC:3\tEntry Withdrawn\t40\tOLD\n"
        "HGNC:4\tApproved\t\tNONE\n"
        "broken\n", encoding="utf-8",
    )
    retained, audit, qc = hgnc_mapping(path)
    assert retained.gene_id.tolist() == ["10"]
    assert qc["input_records"] == len(audit) == 6
    assert qc["output_records"] + qc["removed_records"] == 6
    assert qc["malformed_records"] == 1
    assert audit.decision.value_counts()["ambiguous_gene_mapping"] == 2


def test_latest_version_wins_before_classification_filter() -> None:
    raw = assertions([
        {"version_number": "1"},
        {"version_number": "2", "classification": "Refuted Evidence"},
        {"record_id": "SGC-2", "version_number": "bad"},
    ])
    audit, pairs, qc = canonicalize_assertions(raw, mapping(), genes())
    assert pairs.empty
    assert audit.decision.tolist() == [
        "superseded_version", "classification_not_prespecified_positive",
        "invalid_submission_version_or_id",
    ]
    assert qc["input_records"] == 3


def test_invalid_later_version_never_resurrects_older_positive() -> None:
    raw = assertions([{}, {"version_number": "unknown"}])
    audit, pairs, _ = canonicalize_assertions(raw, mapping(), genes())
    assert pairs.empty
    assert set(audit.decision) == {
        "invalid_submission_version_or_id", "uncertain_submission_version_history",
    }


def test_conflicts_quarantine_all_modes_and_gencc_clingen_overlap() -> None:
    raw = assertions([
        {"source_family": "clingen"},
        {"source_dataset": "clingen", "record_id": "report", "source_family": "clingen",
         "original_moi": "AD", "version_number": ""},
        {"record_id": "SGC-2", "original_disease_id": "MONDO:2"},
        {"record_id": "SGC-3", "original_disease_id": "MONDO:2",
         "classification": "Disputed Evidence", "original_moi": "HP:0000007"},
    ])
    audit, pairs, qc = canonicalize_assertions(raw, mapping(), genes())
    assert len(pairs) == 1
    assert pairs.source_family_count.tolist() == [1]
    assert audit.iloc[0].decision == "same_source_assertion_overlap"
    assert audit.iloc[1].decision == "eligible"
    assert qc["conflicting_unique_pairs"] == 1
    assert audit.decision.eq("conflicting_pair_quarantined").sum() == 2


def test_inconsistent_identifiers_and_equal_version_conflicts_are_not_guessed() -> None:
    raw = assertions([
        {"disease_original_curie": "MONDO:2"},
        {"record_id": "SGC-2", "original_gene_id": "HGNC:999"},
        {"record_id": "SGC-3"},
        {"record_id": "SGC-3", "classification": "Moderate"},
        {"record_id": "SGC-4", "submitted_as_hgnc_id": "HGNC:2"},
    ])
    audit, pairs, _ = canonicalize_assertions(raw, mapping(), genes())
    assert pairs.empty
    assert audit.iloc[0].disease_mapping_reason == "ambiguous_or_conflicting_disease_identity"
    assert audit.iloc[1].decision == "unresolved_gene"
    assert audit.iloc[2:4].decision.eq("conflicting_same_submission_version").all()
    assert audit.iloc[4].decision == "conflicting_gene_identity"


def test_obsolete_replaced_by_not_consider() -> None:
    text = """format-version: 1.2
ontology: mondo

[Term]
id: MONDO:1
name: active

[Term]
id: MONDO:8
name: replaced
is_obsolete: true
replaced_by: MONDO:1

[Term]
id: MONDO:9
name: consider only
is_obsolete: true
consider: MONDO:1

"""
    result = _mondo_mapping({"MONDO:8", "MONDO:9"}, pronto.Ontology(BytesIO(text.encode())))
    raw = assertions([
        {"original_disease_id": "MONDO:8"},
        {"record_id": "SGC-2", "original_disease_id": "MONDO:9"},
    ])
    audit, pairs, _ = canonicalize_assertions(raw, result, genes())
    assert pairs.disease_id.tolist() == ["MONDO:1"]
    assert audit.iloc[1].decision == "unresolved_or_conflicting_disease"


def test_fold_embargo_novel_hpo_sources_and_existing_edges() -> None:
    pairs = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4", "MONDO:5", "MONDO:6"],
        "gene_id": ["10", "20", "20", "10", "99", "10"],
    })
    phenotypes = pd.DataFrame({
        "disease_id": ["MONDO:1", "MONDO:1", "MONDO:2", "MONDO:3", "MONDO:4", "MONDO:5"],
        "hpo_id": ["HP:1", "HP:2", "HP:1", "HP:1", "HP:1", "HP:1"],
        "frequency_weight": [1, 1, 1, 1, 1, 1],
    })
    old_g = pd.DataFrame({"disease_id": ["MONDO:4"], "gene_id": ["10"]})
    old_edges = pd.DataFrame({"gene_id": ["10"], "hpo_id": ["HP:1"], "weight": [1.]})
    ic = pd.DataFrame({"hpo_id": ["HP:1", "HP:2"], "ic": [1., 2.]})
    decisions, triples, qc = audit_fold(
        pairs, phenotypes, old_g, old_edges, {"10", "20"}, ic,
        {"MONDO:2"}, {"MONDO:2", "MONDO:3"}, set(),
    )
    assert decisions.decision.tolist() == [
        "permitted", "embargoed_disease", "benchmark_not_training", "permitted",
        "outside_fixed_candidates", "no_qualified_positive_hpo",
    ]
    assert qc["new_permitted_disease_gene_pairs"] == 1
    assert qc["new_positive_hpo_gene_pairs"] == 1
    assert qc["newly_annotated_candidates"] == 0
    assert qc["forbidden_permitted_pairs"] == 0
    assert qc["forbidden_permitted_triples"] == 0
    assert len(triples) == 3
    with pytest.raises(ValueError, match="overlap embargo"):
        audit_fold(pairs, phenotypes, old_g, old_edges, {"10"}, ic,
                   {"MONDO:2"}, {"MONDO:2"}, {"MONDO:2"})


def test_parsers_preserve_provenance_and_audit_malformed(tmp_path: Path) -> None:
    gencc = tmp_path / "gencc.tsv"
    gencc.write_text(
        "sgc_id\tversion_number\tgene_curie\tdisease_curie\tclassification_title\tmoi_curie\t"
        "submitter_title\tsubmitted_as_date\tsubmitted_as_pmids\n"
        "SGC-1\t1\tHGNC:1\tMONDO:1\tStrong\tHP:0000006\tClinGen\t2026-01-01\tPMID:1\n"
        "bad\trow\n", encoding="utf-8",
    )
    clingen = tmp_path / "clingen.csv"
    clingen.write_text(
        '"CLINGEN GENE DISEASE VALIDITY CURATIONS"\n'
        '"FILE CREATED: synthetic"\n'
        '"GENE ID (HGNC)","DISEASE ID (MONDO)","CLASSIFICATION","MOI","ONLINE REPORT"\n'
        '"+++","+++","+++","+++","+++"\n'
        '"HGNC:1","MONDO:1","Strong","AD","report"\n',
        encoding="utf-8",
    )
    frame, bad, qc = read_assertions(gencc, clingen)
    assert qc["input_records"] == 3
    assert len(bad) == 1
    assert frame.iloc[0].submitted_as_pmids == "PMID:1"
    assert frame.iloc[1].source_table == "clingen.csv"
    assert frame.source_family.tolist() == ["clingen", "clingen"]


def test_record_order_deterministic_and_duplicate_versions_not_double_support() -> None:
    raw = assertions([{}, {}, {"record_id": "SGC-2", "classification": "Moderate"}])
    _, first, _ = canonicalize_assertions(raw, mapping(), genes())
    _, second, _ = canonicalize_assertions(raw.iloc[::-1], mapping(), genes())
    pd.testing.assert_frame_equal(first, second)
    assert first.source_family_count.tolist() == [1]


def test_clingen_only_scope_never_claims_missing_gencc_as_an_input(tmp_path: Path) -> None:
    clingen = tmp_path / "clingen.csv"
    clingen.write_text(
        '"GENE ID (HGNC)","DISEASE ID (MONDO)","CLASSIFICATION","MOI","ONLINE REPORT"\n'
        '"HGNC:1","MONDO:1","Strong","AD","report"\n',
        encoding="utf-8",
    )
    frame, malformed, qc = read_assertions(None, clingen)
    _, pairs, _ = canonicalize_assertions(frame, mapping(), genes())
    assert malformed.empty
    assert qc["source_scope"] == ["clingen"]
    assert qc["source_counts"] == {"clingen": 1}
    assert pairs.gene_id.tolist() == ["10"]


def test_unknown_moi_never_hides_current_mapped_adverse_pair() -> None:
    raw = assertions([
        {},
        {"record_id": "SGC-2", "original_moi": "UD", "classification": "Disputed"},
    ])
    audit, pairs, qc = canonicalize_assertions(raw, mapping(), genes())
    assert pairs.empty
    assert audit.decision.eq("conflicting_pair_quarantined").all()
    assert qc["conflicting_unique_pairs"] == 1
