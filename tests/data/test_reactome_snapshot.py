from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.reactome_snapshot import (
    clean_reactome_snapshot, compare_pathway_edges, read_reactome_source,
)


def fixture(tmp_path: Path) -> dict:
    catalogue = pd.DataFrame([
        ["1", "A", "protein-coding", "9606", 1],
        ["2", "B", "ncRNA", "9606", 2],
        ["3", "C", "biological-region", "9606", 3],
        ["4", "D", "protein-coding", "9606", 4],
    ], columns=["gene_id", "gene_symbol", "type_of_gene", "tax_id", "source_row"])
    candidates = catalogue.loc[catalogue.gene_id.ne("3")].reset_index(drop=True)
    candidates["in_matched_legacy_scope"] = candidates.gene_id.eq("1")
    history = pd.DataFrame([["9606", "1", "10", 1]],
                           columns=["tax_id", "GeneID", "Discontinued_GeneID", "source_row"])
    gene = tmp_path / "gene.txt"
    gene.write_text(
        "1\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "10\tR-HSA-1\turl\tImmune\tIEA\tHomo sapiens\n"
        "2\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "3\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "90\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "99\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n"
        "100\tR-MMU-1\turl\tMouse\tTAS\tMus musculus\n"
        "1\tR-HSA-2\turl\tLipid\tTAS\tHomo sapiens\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "metadata.txt"
    metadata.write_text("R-HSA-1\tImmune system\tHomo sapiens\nR-HSA-2\tLipid metabolism\tHomo sapiens\n"
                        "R-MMU-1\tMouse pathway\tMus musculus\n", encoding="utf-8")
    hierarchy = tmp_path / "hierarchy.txt"
    hierarchy.write_text("R-HSA-1\tR-HSA-2\nR-HSA-1\tR-HSA-2\nR-HSA-1\tR-HSA-1\n"
                         "R-HSA-1\tR-HSA-99\nR-MMU-1\tR-MMU-2\n", encoding="utf-8")
    return {
        "gene_pathway_path": gene, "metadata_path": metadata, "hierarchy_path": hierarchy,
        "catalogue": catalogue, "candidates": candidates, "history": history,
        "known_nonhuman_ids": {"90"}, "minimum_genes": 1, "maximum_genes": 2, "version": "97",
    }


def test_human_entity_identity_required_even_in_human_pathways(tmp_path: Path) -> None:
    result = clean_reactome_snapshot(**fixture(tmp_path))
    decisions = result.tables["gene_pathway_decisions"].set_index("original_gene_id")
    assert decisions.loc["90", "decision"] == "confirmed_nonhuman_entity"
    assert decisions.loc["99", "decision"] == "unresolved_gene_identity"
    assert decisions.loc["3", "decision"] == "excluded_candidate_type"
    assert decisions.loc["100", "decision"] == "not_human_pathway"
    assert set(result.tables["gene_pathway"].gene_id) == {"1", "2"}
    assert result.qc["gene_pathway"]["unresolved_identifiers"] == 1
    identity = result.qc["participant_identity"]
    assert identity["input_unique_original_ids"] == 6
    assert identity["confirmed_human_original_ids"] == 4
    assert identity["confirmed_nonhuman_original_ids"] == 1
    assert identity["unresolved_original_ids"] == 1
    assert identity["confirmed_human_outside_candidate_scope"] == 1


def test_history_merges_and_duplicate_evidence_do_not_multiply_edge_weight(tmp_path: Path) -> None:
    result = clean_reactome_snapshot(**fixture(tmp_path))
    edges = result.tables["gene_pathway"]
    row = edges.loc[edges.gene_id.eq("1") & edges.pathway_id.eq("R-HSA-1")].iloc[0]
    assert row.evidence_codes == ["IEA", "TAS"]
    assert row.source_rows == [1, 2]
    assert row.original_gene_ids == ["1", "10"]
    assert row.weight == pytest.approx(1 / math.sqrt(2))
    assert not edges.duplicated(["gene_id", "pathway_id"]).any()
    assert result.qc["gene_pathway"]["decision_counts"]["duplicate_canonical_edge"] == 1


def test_nc_rna_kept_and_zero_evidence_candidates_not_deleted(tmp_path: Path) -> None:
    arguments = fixture(tmp_path)
    result = clean_reactome_snapshot(**arguments)
    edges = result.tables["gene_pathway"]
    changes, coverage, summary = compare_pathway_edges(edges, edges.iloc[:0], edges, arguments["candidates"])
    assert set(coverage.gene_id) == {"1", "2", "4"}
    assert coverage.set_index("gene_id").loc["4", "complete_pathways"] == 0
    assert summary["main_scope"]["candidates"] == 3
    assert summary["main_scope"]["newly_supported"] == 2
    assert summary["main_scope"]["complete_without_pathways"] == 1
    assert set(changes.comparison) == {"historical_to_legacy_recleaned", "legacy_recleaned_to_complete"}


@pytest.mark.parametrize("minimum", [1, 3])
@pytest.mark.parametrize("parent_flags", [False, True])
def test_all_tables_preserve_schema_in_parquet(
    tmp_path: Path, minimum: int, parent_flags: bool,
) -> None:
    arguments = fixture(tmp_path)
    arguments["minimum_genes"], arguments["maximum_genes"] = minimum, 3
    if parent_flags:
        arguments["catalogue"]["in_legacy_candidates"] = arguments["catalogue"].gene_id.eq("1")
        arguments["catalogue"]["candidate_source"] = "frozen_parent"
    result = clean_reactome_snapshot(**arguments)
    for name, table in result.tables.items():
        path = tmp_path / f"{name}.parquet"
        table.to_parquet(path, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(path), table)
    assert "in_legacy_candidates" not in result.tables["gene_identity_audit"]


def test_all_source_rows_and_malformed_records_are_accounted_for(tmp_path: Path) -> None:
    arguments = fixture(tmp_path)
    raw = arguments["gene_pathway_path"]
    raw.write_text(raw.read_text(encoding="utf-8") + "1\ttruncated", encoding="utf-8")
    result = clean_reactome_snapshot(**arguments)
    assert result.qc["schema_gate_passed"] is False
    audit = result.tables["gene_pathway_format_audit"]
    assert audit.iloc[0].original_fields == "1\ttruncated"
    assert audit.iloc[0].source_row == 9
    for kind in ("gene_pathway", "metadata", "hierarchy"):
        counts = result.qc[kind]
        assert counts["input_records"] == counts["output_records"] + counts["removed_records"]
        assert counts["input_records"] == (
            len(result.tables[f"{kind}_decisions"]) + len(result.tables[f"{kind}_format_audit"])
        )


def test_hierarchy_filters_unknown_self_and_duplicate_relations(tmp_path: Path) -> None:
    result = clean_reactome_snapshot(**fixture(tmp_path))
    assert result.tables["hierarchy"][["parent_pathway_id", "child_pathway_id"]].to_dict("records") == [
        {"parent_pathway_id": "R-HSA-1", "child_pathway_id": "R-HSA-2"},
    ]
    counts = result.qc["hierarchy"]["decision_counts"]
    assert counts == {"included": 1, "duplicate_hierarchy_relation": 1,
                      "self_relation": 1, "unknown_hierarchy_endpoint": 1, "not_human_pathway": 1}


def test_ambiguous_human_pathway_names_are_quarantined(tmp_path: Path) -> None:
    arguments = fixture(tmp_path)
    raw = arguments["metadata_path"]
    raw.write_text(raw.read_text(encoding="utf-8") + "R-HSA-1\tDifferent name\tHomo sapiens\n",
                   encoding="utf-8")
    result = clean_reactome_snapshot(**arguments)
    assert result.qc["metadata"]["decision_counts"]["ambiguous_pathway_metadata"] == 2
    assert "R-HSA-1" not in set(result.tables["gene_pathway"].pathway_id)
    assert result.qc["gene_pathway"]["decision_counts"]["missing_human_pathway_metadata"] == 6


@pytest.mark.parametrize("gene", ["bad", "0", "001"])
def test_invalid_identifiers_are_not_silently_coerced(tmp_path: Path, gene: str) -> None:
    arguments = fixture(tmp_path)
    raw = arguments["gene_pathway_path"]
    raw.write_text(f"{gene}\tR-HSA-1\turl\tImmune\tTAS\tHomo sapiens\n", encoding="utf-8")
    result = clean_reactome_snapshot(**arguments)
    assert result.tables["gene_pathway"].empty
    assert result.qc["gene_pathway"]["decision_counts"] == {"invalid_gene_identifier": 1}


@pytest.mark.parametrize("minimum,maximum,expected", [(1, 1, {"R-HSA-2"}), (2, 2, {"R-HSA-1"}), (3, 3, set())])
def test_size_filter_uses_unique_eligible_human_genes(
    tmp_path: Path, minimum: int, maximum: int, expected: set[str],
) -> None:
    arguments = fixture(tmp_path)
    arguments["minimum_genes"], arguments["maximum_genes"] = minimum, maximum
    result = clean_reactome_snapshot(**arguments)
    assert set(result.tables["gene_pathway"].pathway_id) == expected


@pytest.mark.parametrize("kind", ["gene_pathway", "metadata", "hierarchy"])
def test_strict_width_is_checked_for_every_source(tmp_path: Path, kind: str) -> None:
    raw = tmp_path / "malformed.txt"
    raw.write_text("wrong\n\n", encoding="utf-8")
    result = read_reactome_source(raw, kind)
    assert result.rows.empty
    assert len(result.audit) == 2
    assert result.qc["input_records"] == 2


@pytest.mark.parametrize("kind", ["duplicate", "species"])
def test_invalid_candidate_scope_is_rejected(tmp_path: Path, kind: str) -> None:
    arguments = fixture(tmp_path)
    if kind == "duplicate":
        arguments["candidates"] = pd.concat([arguments["candidates"], arguments["candidates"].iloc[:1]])
    else:
        arguments["candidates"].loc[0, "tax_id"] = "10090"
    with pytest.raises(ValueError, match="Candidate"):
        clean_reactome_snapshot(**arguments)
