from __future__ import annotations

import gzip
import io
import logging
from pathlib import Path

import pandas as pd
import pytest

from phenotype_network_v0.data.evidence_acquisition import acquire_sources
from phenotype_network_v0.data.gene_catalog import build_gene_catalogue, read_human_gene_table
from phenotype_network_v0.data.mouse_native import build_native_mouse_evidence
from phenotype_network_v0.data.mouse_phenotypes import ORTHOLOG_COLUMNS
from phenotype_network_v0.data.phenotype_ontology import parse_phenotype_obo


def catalogue():
    info = pd.DataFrame([
        [2, "9606", "1", "A", "protein-coding"],
        [3, "9606", "2", "B", "ncRNA"],
        [4, "9606", "3", "C", "pseudo"],
    ], columns=["source_row", "tax_id", "GeneID", "Symbol", "type_of_gene"])
    history = pd.DataFrame([
        [2, "9606", "1", "10"], [3, "9606", "10", "20"],
        [4, "9606", "-", "30"], [5, "9606", "41", "40"],
        [6, "9606", "40", "41"], [7, "9606", "1", "50"], [8, "9606", "2", "50"],
    ], columns=["source_row", "tax_id", "GeneID", "Discontinued_GeneID"])
    return info, history


def test_global_catalogue_keeps_all_gene_types_and_only_unambiguous_history() -> None:
    info, history = catalogue()
    result = build_gene_catalogue(info, history, ["20", "30", "40", "50", "99"], additional_ids=["3"])
    assert result.candidates.gene_id.tolist() == ["1", "2", "3"]
    decision = result.legacy_mapping.set_index("original_gene_id")
    assert decision.loc["20", "gene_id"] == "1"
    assert decision.loc["30", "decision"] == "discontinued_without_replacement"
    assert decision.loc["40", "decision"] == "cyclic_gene_history"
    assert decision.loc["50", "decision"] == "ambiguous_gene_history"
    assert result.qc["canonical_legacy_candidates"] == 1
    assert result.qc["new_candidates"] == 2
    assert result.qc["evaluation_labels_used"] is False


def test_current_and_discontinued_snapshot_conflict_is_not_silently_resolved() -> None:
    info, history = catalogue()
    history.loc[0, "Discontinued_GeneID"] = "1"
    with pytest.raises(ValueError, match="current and discontinued"):
        build_gene_catalogue(info, history, ["1"])


def test_stream_parser_counts_species_and_malformed_records(tmp_path: Path) -> None:
    path = tmp_path / "table.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write("#tax_id\tGeneID\n9606\t1\n10090\t11\n9606\n10090\t12\n")
    frame, audit, qc = read_human_gene_table(path, required={"tax_id", "GeneID"})
    assert frame.GeneID.tolist() == ["1"]
    assert qc["input_records"] == 4
    assert qc["output_records"] + qc["removed_records"] == 4
    assert audit.loc[audit.reason.eq("not_human_taxon"), "record_count"].sum() == 2
    assert qc["malformed_records"] == 1


def mouse_sources(tmp_path: Path):
    path = tmp_path / "mp.obo"
    path.write_text(
        "[Term]\nid: MP:0000001\nname: native mouse phenotype\n\n"
        "[Term]\nid: MP:0000002\nis_obsolete: true\nreplaced_by: MP:0000001",
        encoding="utf-8",
    )
    mp = parse_phenotype_obo(path, prefixes=("MP:",))
    orth = pd.DataFrame([
        [1, "MGI:1", "One", "11", "HGNC:1", "ONE", "10"],
    ], columns=["source_row", *ORTHOLOG_COLUMNS])
    assertions = pd.DataFrame([{
        "source_row": row, "marker_accession_id": "MGI:1", "mp_term_id": term,
        "p_value": p, "statistical_method": method, "resource_name": "IMPC",
        "allele_accession_id": "MGI:11", "sex": "male", "zygosity": "homozygote",
        "colony_id": "colony1", "procedure_stable_id": "IMPC_ECG_001",
        "parameter_stable_id": "IMPC_ECG_001_001",
    } for row, term, p, method in [
        (2, "MP:0000001", "0.00001", "GLS"), (3, "MP:0000002", "0", "Supplied as data"),
        (4, "MP:0000001", "", "Supplied as data"), (5, "MP:0000001", "0.1", "GLS"),
        (6, "MP:0000999", "0.00001", "GLS"), (7, "MP:0000001", "0", "GLS"),
    ]])
    info, history = catalogue()
    mapping = build_gene_catalogue(info, history, [], additional_ids=["10"]).legacy_mapping
    return assertions, orth, mapping, mp


def test_native_mouse_retains_no_exact_map_and_deduplicates_experiments(tmp_path: Path) -> None:
    assertions, orth, mapping, mp = mouse_sources(tmp_path)
    result = build_native_mouse_evidence(assertions, orth, mapping, mp, {"1", "2", "3"})
    assert len(result.evidence) == 3
    assert len(result.edges) == 1
    assert result.edges.iloc[0].source_rows == [2, 3, 4]
    assert result.edges.iloc[0].weight == 1
    assert result.orthologs.iloc[0].original_gene_id == "10"
    assert result.orthologs.iloc[0].gene_id == "1"
    assert result.evidence.loc[result.evidence.evidence_class.eq("upstream_supplied_assertion"),
                               "statistical_p_value"].isna().all()
    assert result.qc["replaced_mp_records"] == 1
    assert set(result.audit.reason) == {
        "above_p_value_threshold", "unresolved_mp_identifier", "unverified_zero_statistical_p_value",
    }
    counts = result.qc["assertions"]
    assert counts["input_records"] == counts["output_records"] + counts["removed_records"]


@pytest.mark.parametrize("column", ["disease_id", "OMIM", "phenodigm_score", "human_match_score"])
def test_native_mouse_rejects_human_disease_labels(tmp_path: Path, column: str) -> None:
    assertions, orth, mapping, mp = mouse_sources(tmp_path)
    assertions[column] = "forbidden"
    with pytest.raises(ValueError, match="forbidden"):
        build_native_mouse_evidence(assertions, orth, mapping, mp, {"1"})


def test_native_supplied_provenance_is_required(tmp_path: Path) -> None:
    assertions, orth, mapping, mp = mouse_sources(tmp_path)
    assertions.loc[1, "colony_id"] = ""
    result = build_native_mouse_evidence(assertions, orth, mapping, mp, {"1"})
    assert "incomplete_supplied_experimental_provenance" in set(result.audit.reason)


class Response(io.BytesIO):
    headers = {}


def test_download_retries_without_overwriting_failed_raw_bytes(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def open_url(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise OSError("interrupted")
        return Response(b"synthetic source\n")

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    logger = logging.getLogger(__name__)
    specs = {"small": {"filename": "small.txt", "url": "https://example.invalid/data", "maximum_bytes": 100}}
    with pytest.raises(OSError):
        acquire_sources(tmp_path, specs, logger=logger)
    failed = list(tmp_path.glob("*.part"))
    assert len(failed) == 1
    result = acquire_sources(tmp_path, specs, logger=logger)
    assert failed[0].exists()
    assert (tmp_path / "small.txt").read_bytes() == b"synthetic source\n"
    assert acquire_sources(tmp_path, specs, logger=logger) == result
    (tmp_path / "small.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        acquire_sources(tmp_path, specs, logger=logger)


@pytest.mark.parametrize("filename", ["../bad", "/bad", ".."])
def test_download_path_safety(tmp_path: Path, filename: str) -> None:
    with pytest.raises(ValueError, match="basename"):
        acquire_sources(tmp_path, {"bad": {"filename": filename}}, logger=logging.getLogger(__name__))


def test_download_checksum_failure_retains_part_not_published_raw(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response(b"bad"))
    with pytest.raises(ValueError, match="checksum"):
        acquire_sources(tmp_path, {"bad": {
            "filename": "bad", "url": "https://example.invalid", "maximum_bytes": 10, "sha256": "0" * 64,
        }}, logger=logging.getLogger(__name__))
    assert not (tmp_path / "bad").exists()
    assert len(list(tmp_path.glob("*.part"))) == 1
