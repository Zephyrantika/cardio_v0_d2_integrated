from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.candidate_scope import (
    define_candidate_scope, parse_gene_summaries, trace_reactome_entities,
)


def identity_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    catalogue = pd.DataFrame([
        ["1", "A", "protein-coding", "9606"],
        ["2", "B", "ncRNA", "9606"],
        ["3", "C", "biological-region", "9606"],
        ["4", "D", "pseudo", "9606"],
    ], columns=["gene_id", "gene_symbol", "type_of_gene", "tax_id"])
    mapping = pd.DataFrame([
        ["1", "1", "current_identifier", True, True],
        ["10", "1", "unique_history_replacement", True, True],
        ["2", "2", "current_identifier", True, True],
        ["90", None, "absent_from_human_catalogue_and_history", False, True],
    ], columns=["original_gene_id", "gene_id", "decision", "retained", "legacy_candidate"])
    metadata = pd.DataFrame([{
        "original_gene_id": "90", "tax_id": "10090", "scientific_name": "Mus musculus",
        "gene_symbol": "MouseGene",
    }])
    return catalogue, mapping, metadata


def scope(catalogue: pd.DataFrame, mapping: pd.DataFrame, metadata: pd.DataFrame):
    return define_candidate_scope(
        catalogue, mapping, metadata,
        included_types={"protein-coding", "ncRNA", "pseudo"}, excluded_types={"biological-region"},
    )


def test_scope_keeps_zero_evidence_genes_and_non_coding_and_audits_every_legacy_id() -> None:
    result = scope(*identity_inputs())
    assert result.candidates.gene_id.tolist() == ["1", "2", "4"]
    assert result.protein_coding.gene_id.tolist() == ["1"]
    assert result.candidates.index.tolist() == [0, 1, 2]
    assert result.protein_coding.index.tolist() == [0]
    assert len(result.catalogue_decisions) == 4
    assert len(result.legacy_decisions) == 4
    assert result.qc["legacy"]["collapsed_duplicate_records"] == 1
    assert result.qc["legacy"]["canonical_unique_candidates"] == 2
    assert result.qc["legacy"]["decision_counts"]["excluded_confirmed_nonhuman"] == 1
    assert result.qc["identity_gate_passed"] is True
    for field in ("catalogue", "legacy"):
        counts = result.qc[field]
        assert counts["input_records"] == counts["output_records"] + counts["removed_records"]


def test_live_human_identity_does_not_override_frozen_catalogue() -> None:
    catalogue, mapping, metadata = identity_inputs()
    metadata["tax_id"], metadata["scientific_name"] = "9606", "Homo sapiens"
    result = scope(catalogue, mapping, metadata)
    assert result.qc["identity_gate_passed"] is False
    assert result.legacy_decisions.iloc[-1].reason == "unresolved_human_catalogue_conflict"
    assert "90" not in set(result.candidates.gene_id)


def test_missing_metadata_is_retained_as_unresolved_not_nonhuman() -> None:
    catalogue, mapping, metadata = identity_inputs()
    result = scope(catalogue, mapping, metadata.iloc[:0])
    assert result.qc["legacy"]["unresolved_identifiers"] == 1
    assert result.legacy_decisions.iloc[-1].reason == "unresolved_identity_metadata"


@pytest.mark.parametrize("mutation", ["type", "taxon", "duplicate", "overbroad_metadata"])
def test_invalid_or_unfrozen_identity_policy_fails_closed(mutation: str) -> None:
    catalogue, mapping, metadata = identity_inputs()
    if mutation == "type":
        catalogue.loc[0, "type_of_gene"] = "unseen-type"
    elif mutation == "taxon":
        catalogue.loc[0, "tax_id"] = "10090"
    elif mutation == "duplicate":
        catalogue.loc[1, "gene_id"] = "1"
    else:
        metadata.loc[0, "original_gene_id"] = "1"
    with pytest.raises(ValueError):
        scope(catalogue, mapping, metadata)


def response(taxon=10090) -> dict:
    return {"result": {"uids": ["90"], "90": {
        "uid": "90", "name": "X", "organism": {"taxid": taxon, "scientificname": "Species"},
        "status": "", "currentid": "", "summary": "DO NOT USE FUNCTION OR DISEASE TEXT",
        "mim": ["12345"],
    }}}


def test_metadata_parser_uses_only_identity_and_provenance_fields() -> None:
    metadata, audit, qc = parse_gene_summaries([("batch.json", ["90"], response("0010090"))])
    assert len(metadata) == 1 and audit.empty
    assert metadata.iloc[0].tax_id == "10090"
    assert "summary" not in metadata and "mim" not in metadata
    assert metadata.iloc[0].json_pointer == "/result/90"
    assert qc["input_records"] == qc["output_records"] + qc["removed_records"]


@pytest.mark.parametrize("taxon", [None, 0, -1, True, "bad"])
def test_invalid_taxonomy_is_audited(taxon) -> None:
    metadata, audit, qc = parse_gene_summaries([("batch.json", ["90"], response(taxon))])
    assert metadata.empty
    assert audit.iloc[0].reason == "missing_or_invalid_taxonomy"
    assert qc["unresolved_identifiers"] == 1


def test_missing_response_and_record_error_are_audited() -> None:
    payload = {"result": {"uids": ["90"], "90": {"error": "not found"}}}
    _, audit, qc = parse_gene_summaries([("batch.json", ["90", "91"], payload)])
    assert set(audit.reason) == {"response_record_error", "missing_response_record"}
    assert qc["unresolved_identifiers"] == 2


def test_unrequested_response_is_not_accepted() -> None:
    with pytest.raises(ValueError, match="Unexpected"):
        parse_gene_summaries([("batch.json", ["91"], response())])


def test_duplicate_requested_gene_is_not_accepted() -> None:
    with pytest.raises(ValueError, match="Duplicate requested"):
        parse_gene_summaries([("batch.json", ["90", "90"], response())])


def test_human_pathway_label_is_not_used_as_gene_species_and_malformed_rows_are_audited(tmp_path: Path) -> None:
    raw = tmp_path / "reactome.txt"
    raw.write_text(
        "90\tR-HSA-1\turl\tInfection\tTAS\tHomo sapiens\n"
        "1\tR-HSA-2\turl\tMetabolism\tTAS\tHomo sapiens\n"
        "90\tR-MMU-1\turl\tInfection\tIEA\tMus musculus\n"
        "1\ttruncated\n", encoding="utf-8",
    )
    processed = pd.DataFrame([["90", "R-HSA-1", "TAS"]], columns=["gene_id", "pathway_id", "evidence_code"])
    trace, audit, qc = trace_reactome_entities(raw, processed, {"90"})
    assert len(trace) == 2 and len(audit) == 1
    assert trace.retained_in_legacy_processed.sum() == 1
    assert qc["human_pathway_label_records"] == 1
    assert qc["malformed_requested_records"] == 0
    assert qc["input_records"] == qc["output_records"] + qc["removed_records"]
    assert qc["outside_requested_scope_records"] + len(audit) == qc["removed_records"]
