from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.mouse_phenotypes import (
    CURATED_ALIGNMENT_HEADER,
    ORTHOLOG_COLUMNS,
    build_mouse_evidence,
    clean_alignments,
    clean_orthologs,
    read_source_table,
)


def sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assertions = pd.DataFrame({
        "source_row": [2, 3], "marker_accession_id": ["MGI:1", "MGI:1"],
        "mp_term_id": ["MP:0000001", "MP:0000001"], "p_value": ["0", "0.00001"],
        "statistical_method": ["GLS", "GLS"], "resource_name": ["IMPC", "IMPC"],
        "allele_accession_id": ["MGI:11", "MGI:12"], "sex": ["male", "female"],
        "zygosity": ["homozygote", "homozygote"],
    })
    orthologs = pd.DataFrame([
        [1, "MGI:1", "One", "11", "HGNC:1", "ONE", "1"],
        [2, "MGI:2", "Two", "12", "HGNC:2", "TWO", "2"],
    ], columns=["source_row", *ORTHOLOG_COLUMNS])
    alignments = pd.DataFrame({
        "source_row": [2], "subject_id": ["MP:0000001"], "object_id": ["HP:0000001"],
        "predicate_id": ["skos:exactMatch"], "confidence": ["1"],
        "mapping_justification": ["semapv:ManualMappingCuration"],
    })
    replacements = pd.DataFrame({
        "original_hpo_id": ["HP:0000999"], "replacement_hpo_id": ["HP:0000001"],
        "mapping_method": ["unique_replaced_by"],
    })
    return assertions, orthologs, alignments, replacements


def test_deduplicated_binary_edges_keep_full_experimental_provenance() -> None:
    assertions, orth, align, obsolete = sources()
    before = assertions.copy(deep=True)
    result = build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, {"1", "2"})
    pd.testing.assert_frame_equal(before, assertions)
    assert len(result.edges) == 1
    assert result.edges.iloc[0].weight == 1
    assert result.edges.iloc[0].assertion_count == 2
    assert result.edges.iloc[0].source_rows == [2, 3]
    assert result.evidence.sex.tolist() == ["male", "female"]
    assert result.qc["retained_zero_p_values"] == 1
    assert result.qc["human_disease_labels_used"] is False
    assert result.qc["duplicate_mapped_edge_records"] == 1
    for name in ("orthologs", "alignments", "assertions"):
        counts = result.qc[name]
        assert counts["input_records"] == counts["output_records"] + counts["removed_records"]


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("marker_accession_id", "One", "invalid_assertion_identifier"),
        ("marker_accession_id", "MGI:999", "no_unique_one_to_one_ortholog"),
        ("mp_term_id", "MP:0000999", "no_accepted_mp_hpo_exact_mapping"),
        ("p_value", "nan", "invalid_p_value"),
        ("p_value", "-1", "invalid_p_value"),
        ("p_value", "0.1", "above_p_value_threshold"),
        ("resource_name", "MGI", "not_impc_experimental_source"),
        ("statistical_method", "Supplied as data", "non_statistical_supplied_assertion"),
    ],
)
def test_unusable_assertions_are_audited_not_silently_dropped(column, value, reason) -> None:
    assertions, orth, align, obsolete = sources()
    assertions.loc[0, column] = value
    result = build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, {"1"})
    audit = result.audit.loc[result.audit.source.eq("assertions")]
    assert len(audit) == 1
    assert audit.iloc[0].source_row == 2
    assert audit.iloc[0].reason == reason
    assert result.qc["assertions"] == {"input_records": 2, "output_records": 1, "removed_records": 1}


def test_all_candidate_filtering_and_no_positive_targeted_expansion() -> None:
    assertions, orth, align, obsolete = sources()
    assertions.loc[1, "marker_accession_id"] = "MGI:2"
    result = build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, {"1", "2"})
    assert set(result.edges.gene_id) == {"1", "2"}
    result = build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, {"2"})
    assert set(result.edges.gene_id) == {"2"}
    assert "outside_fixed_candidate_universe" in set(result.audit.reason)


def test_no_usable_evidence_is_an_explicit_empty_output() -> None:
    assertions, orth, align, obsolete = sources()
    result = build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, set())
    assert result.edges.empty
    assert result.qc["assertions"]["removed_records"] == 2


def test_human_disease_model_match_columns_are_rejected() -> None:
    assertions, orth, align, obsolete = sources()
    assertions["disease_id"] = "MONDO:test"
    with pytest.raises(ValueError, match="forbidden"):
        build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, {"1"})


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("predicate_id", "skos:relatedMatch", "not_exact_match"),
        ("predicate_id", "skos:narrowMatch", "not_exact_match"),
        ("predicate_id", "skos:broadMatch", "not_exact_match"),
        ("subject_id", "HP:0000001", "invalid_mapping_direction_or_identifier"),
        ("confidence", "0.89", "insufficient_mapping_confidence"),
        ("confidence", "NaN", "insufficient_mapping_confidence"),
        ("mapping_justification", "semapv:LexicalMatching", "not_manual_mapping"),
        ("object_id", "HP:9999999", "unresolved_hpo_identifier"),
    ],
)
def test_only_high_confidence_manual_exact_forward_mapping_is_accepted(column, value, reason) -> None:
    _, _, align, obsolete = sources()
    align.loc[0, column] = value
    kept, audit = clean_alignments(align, {"HP:0000001"}, obsolete, minimum_confidence=.9)
    assert kept.empty
    assert audit.iloc[0].reason == reason


def test_unique_obsolete_replacement_and_duplicate_mapping_preference() -> None:
    _, _, align, obsolete = sources()
    align.loc[0, "object_id"] = "HP:0000999"
    other = align.copy()
    other["source_row"], other["confidence"] = 3, ".9"
    kept, audit = clean_alignments(
        pd.concat([align, other]), {"HP:0000001"}, obsolete, minimum_confidence=.9,
    )
    assert kept.hpo_id.tolist() == ["HP:0000001"]
    assert kept.original_hpo_id.tolist() == ["HP:0000999"]
    assert kept.source_row.tolist() == [2]
    assert audit.reason.tolist() == ["duplicate_alignment"]
    obsolete["mapping_method"] = "consider"
    kept, audit = clean_alignments(align, {"HP:0000001"}, obsolete, minimum_confidence=.9)
    assert kept.empty
    assert audit.reason.tolist() == ["unresolved_hpo_identifier"]


@pytest.mark.parametrize("ambiguous_direction", ["mouse", "human"])
def test_many_to_one_orthologs_are_all_rejected(ambiguous_direction) -> None:
    _, orth, _, _ = sources()
    if ambiguous_direction == "mouse":
        orth.loc[1, "mouse_id"] = "MGI:1"
    else:
        orth.loc[1, "gene_id"] = "1"
    kept, audit = clean_orthologs(orth)
    assert kept.empty
    assert set(audit.reason) == {"not_unique_one_to_one_ortholog"}


def test_identical_ortholog_duplicates_are_audited() -> None:
    _, orth, _, _ = sources()
    other = orth.iloc[[0]].copy()
    other["source_row"] = 3
    kept, audit = clean_orthologs(pd.concat([orth, other]))
    assert len(kept) == 2
    assert audit.reason.tolist() == ["duplicate_ortholog"]


def test_reader_audits_malformed_rows_and_retains_source_line(tmp_path: Path) -> None:
    path = tmp_path / "mapping.tsv"
    path.write_text("#metadata: test\nx\ty\na\tb\nmalformed\n", encoding="utf-8")
    frame, audit, count = read_source_table(path, source="alignments")
    assert count == 2
    assert frame.source_row.tolist() == [3]
    assert audit.source_row.tolist() == [4]
    assert audit.reason.tolist() == ["malformed_field_count"]


def curated_row() -> list[str]:
    return [
        "HP:0000001", "human phenotype", "skos:exactMatch", "1", "MP:0000001",
        "mouse phenotype", "semapv:ManualMappingCuration", "orcid:0000-0001-2345-678X",
        "2026-10-19", "",
    ]


def test_optional_final_cell_repair_preserves_raw_and_original_fields(tmp_path: Path) -> None:
    import json
    path = tmp_path / "mapping.tsv"
    raw = "\t".join(CURATED_ALIGNMENT_HEADER) + "\n" + "\t".join(curated_row()) + "\n"
    path.write_text(raw, encoding="utf-8")
    frame, audit, count = read_source_table(path, source="alignments", repair_trailing_optional=True)
    assert path.read_text(encoding="utf-8") == raw
    assert count == 1 and len(frame) == 1 and frame.iloc[0].other == ""
    assert frame.iloc[0].source_row_repaired
    assert audit.action.tolist() == ["repaired"]
    assert json.loads(audit.iloc[0].original_fields) == curated_row()
    # Default strict reader still rejects the same source row.
    strict, rejected, _ = read_source_table(path, source="alignments")
    assert strict.empty and rejected.action.tolist() == ["removed"]


@pytest.mark.parametrize("change", ["header", "middle", "extra", "date", "orcid", "direction"])
def test_optional_cell_repair_is_narrow_not_generic_padding(tmp_path: Path, change: str) -> None:
    header, row = list(CURATED_ALIGNMENT_HEADER), curated_row()
    if change == "header":
        header[-1] = "another_column"
    elif change == "middle":
        row.pop(3)
    elif change == "extra":
        row.extend(["", "unexpected"])
    elif change == "date":
        row[8] = "2026-99-99"
    elif change == "orcid":
        row[7] = "unknown"
    else:
        row[0], row[4] = row[4], row[0]
    path = tmp_path / "mapping.tsv"
    path.write_text("\t".join(header) + "\n" + "\t".join(row) + "\n", encoding="utf-8")
    frame, audit, count = read_source_table(path, source="alignments", repair_trailing_optional=True)
    assert count == 1 and frame.empty
    assert audit.action.tolist() == ["removed"]


@pytest.mark.parametrize(("column", "value", "reason"), [
    (2, "skos:relatedMatch", "not_exact_match"),
    (3, "0.5", "insufficient_mapping_confidence"),
])
def test_repaired_mapping_still_obeys_semantic_filters(tmp_path: Path, column: int, value: str, reason: str) -> None:
    row = curated_row()
    row[column] = value
    path = tmp_path / "mapping.tsv"
    path.write_text("\t".join(CURATED_ALIGNMENT_HEADER) + "\n" + "\t".join(row) + "\n", encoding="utf-8")
    frame, audit, _ = read_source_table(path, source="alignments", repair_trailing_optional=True)
    assert audit.action.tolist() == ["repaired"]
    _, _, _, obsolete = sources()
    kept, rejected = clean_alignments(frame, {"HP:0000001"}, obsolete, minimum_confidence=.9)
    assert kept.empty and rejected.reason.tolist() == [reason]


def supplied_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assertions, orth, align, obsolete = sources()
    assertions.loc[0, "statistical_method"] = "Supplied as data"
    assertions["colony_id"] = "colony-1"
    assertions["procedure_stable_id"] = "IMPC_ECG_001"
    assertions["parameter_stable_id"] = "IMPC_ECG_001_001"
    return assertions, orth, align, obsolete


@pytest.mark.parametrize("p_value", ["", "0", "0.00001"])
def test_supplied_binary_assertions_are_not_measured_significance(p_value: str) -> None:
    assertions, orth, align, obsolete = supplied_sources()
    assertions.loc[0, "p_value"] = p_value
    result = build_mouse_evidence(
        assertions, orth, align, {"HP:0000001"}, obsolete, {"1"},
        supplied_policy="upstream_assertion_binary",
    )
    assert len(result.edges) == 1 and result.edges.iloc[0].weight == 1.
    assert result.edges.iloc[0].assertion_count == 2
    evidence = result.evidence.set_index("source_row")
    assert evidence.loc[2, "evidence_class"] == "upstream_supplied_assertion"
    assert pd.isna(evidence.loc[2, "statistical_p_value"])
    assert evidence.loc[3, "evidence_class"] == "statistical_association"
    assert evidence.loc[3, "statistical_p_value"] == .00001
    assert result.qc["assertions"]["output_records"] == 2


@pytest.mark.parametrize(("column", "value", "reason"), [
    ("p_value", "nan", "invalid_p_value"),
    ("p_value", "-1", "invalid_p_value"),
    ("p_value", ".1", "above_p_value_threshold"),
    ("allele_accession_id", "", "incomplete_supplied_experimental_provenance"),
    ("colony_id", "", "incomplete_supplied_experimental_provenance"),
    ("procedure_stable_id", "unknown", "incomplete_supplied_experimental_provenance"),
    ("parameter_stable_id", "", "incomplete_supplied_experimental_provenance"),
    ("sex", "unknown", "incomplete_supplied_experimental_provenance"),
    ("zygosity", "wildtype", "incomplete_supplied_experimental_provenance"),
])
def test_supplied_assertions_require_provenance_and_valid_explicit_p(column: str, value: str, reason: str) -> None:
    assertions, orth, align, obsolete = supplied_sources()
    assertions.loc[0, column] = value
    result = build_mouse_evidence(
        assertions, orth, align, {"HP:0000001"}, obsolete, {"1"},
        supplied_policy="upstream_assertion_binary",
    )
    assert result.audit.loc[result.audit.source.eq("assertions"), "reason"].tolist() == [reason]
    counts = result.qc["assertions"]
    assert counts["input_records"] == counts["output_records"] + counts["removed_records"]


def test_supplied_mode_rejects_missing_schema_and_unknown_policy() -> None:
    assertions, orth, align, obsolete = sources()
    with pytest.raises(ValueError, match="Missing required columns"):
        build_mouse_evidence(
            assertions, orth, align, {"HP:0000001"}, obsolete, {"1"},
            supplied_policy="upstream_assertion_binary",
        )
    with pytest.raises(ValueError, match="Unknown supplied"):
        build_mouse_evidence(assertions, orth, align, {"HP:0000001"}, obsolete, {"1"}, supplied_policy="all")
