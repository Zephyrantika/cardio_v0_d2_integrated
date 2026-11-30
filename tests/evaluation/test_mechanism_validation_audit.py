"""Tiny synthetic fixtures for post-freeze diagnostics; no biomedical downloads."""

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from phenotype_network_v0.evaluation.mechanism_validation_audit import (
    RAW_REQUIRED, audit_gwas_candidates, diagnose_stability, exploratory_module_overlap,
    read_target_gwas,
)


def write_archive(path: Path, rows: list[dict], *, malformed: bool = False) -> None:
    """Create a small raw-source fixture with stable original fields."""
    header = sorted(RAW_REQUIRED | {"REPORTED GENE(S)", "CHR_ID"})
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([row.get(name, "") for name in header])
    if malformed:
        writer.writerow(["too", "short"])
    with ZipFile(path, "w") as archive:
        archive.writestr("tiny.tsv", buffer.getvalue())


@pytest.fixture
def inputs(tmp_path: Path) -> tuple:
    archive = tmp_path / "gwas.zip"
    raw_rows = [
        {"DISEASE/TRAIT": "exact", "PUBMEDID": "101", "SNPS": "rs1", "P-VALUE": "1E-10",
         "MAPPED_GENE": "A - B", "SNP_GENE_IDS": "ENSG1;ENSG2", "INITIAL SAMPLE SIZE": "10 cases",
         "CONTEXT": "intron_variant"},
        {"DISEASE/TRAIT": "broad", "PUBMEDID": "102", "SNPS": "rs2", "P-VALUE": "NaN",
         "MAPPED_GENE": "C, UNKNOWN, AMBIG", "INITIAL SAMPLE SIZE": "20 cases"},
        {"DISEASE/TRAIT": "other", "PUBMEDID": "103"},
    ]
    write_archive(archive, raw_rows)
    raw, _, _ = read_target_gwas(archive, {"exact", "broad"})
    legacy = pd.DataFrame({
        "trait": ["exact"], "pubmed_id": ["101"], "snps": ["rs1"],
        "p_value": [1e-10], "gene_symbol": ["A"], "gene_id": ["1"],
        "original_mapped_gene": ["A - B"], "original_ensembl_gene_ids": ["ENSG1;ENSG2"],
        "review_status": ["quarantined_not_active_evidence"],
        "usable_as_independent_evidence": [False],
    })
    catalogue = pd.DataFrame({
        "gene_id": ["1", "2", "3", "4", "5"], "gene_symbol": ["A", "B", "C", "AMBIG", "AMBIG"],
        "tax_id": ["9606"] * 5,
    })
    ranking = pd.DataFrame({"gene_id": ["1", "2"], "rank": [2, 1], "score": [0.1, 0.9]})
    proposals = pd.DataFrame({
        "trait": ["exact", "broad"], "scope": ["pending_exact", "not_equivalent"],
        "review_status": ["pending"] * 2, "usable_as_independent_evidence": [False] * 2,
    })
    sources = pd.DataFrame({"pmid": ["101", None]})
    return archive, raw, legacy, catalogue, ranking, proposals, sources


def test_raw_fields_and_all_exclusions_are_preserved(tmp_path: Path) -> None:
    path = tmp_path / "tiny.zip"
    write_archive(path, [{"DISEASE/TRAIT": "exact", "PUBMEDID": "101", "CHR_ID": "9"},
                         {"DISEASE/TRAIT": "outside"}], malformed=True)
    table, audit, qc = read_target_gwas(path, {"exact"})
    assert qc == {"input_count": 3, "output_count": 1, "removed_count": 2, "unresolved_identifiers": 1}
    assert json.loads(table.iloc[0].raw_fields_json)["CHR_ID"] == "9"
    assert table.iloc[0].source_row == 2
    assert set(audit.reason) == {"outside_predefined_traits", "malformed_field_count"}
    assert audit.record_count.sum() == 2


def test_literal_unescaped_quotes_in_catalog_title(tmp_path: Path) -> None:
    path = tmp_path / "quotes.zip"
    header = sorted(RAW_REQUIRED)
    row = {"DISEASE/TRAIT": "exact", "STUDY": '"Quoted title" followed by ordinary text'}
    with ZipFile(path, "w") as archive:
        archive.writestr("tiny.tsv", "\t".join(header) + "\n" + "\t".join(
            row.get(key, "") for key in header
        ) + "\n")
    table, _, _ = read_target_gwas(path, {"exact"})
    assert table.iloc[0].study == row["STUDY"]


def test_current_symbol_resolution_is_not_independent_validation(inputs: tuple) -> None:
    _, raw, *tables = inputs
    output, qc = audit_gwas_candidates(raw, *tables, p_threshold=5e-8)
    genes = output["gwas_gene_candidates"]
    assert set(genes.loc[genes.gene_id.notna(), "gene_id"]) == {"1", "2", "3"}
    assert genes.loc[genes.gene_symbol.eq("AMBIG"), "gene_id"].isna().all()
    assert genes.loc[genes.gene_symbol.eq("UNKNOWN"), "gene_id"].isna().all()
    assert not genes.usable_as_independent_evidence.any()
    assert not genes.loc[genes.trait.eq("broad"), "significant"].any()
    assert genes.loc[genes.gene_symbol.eq("B"), "present_in_legacy_same_raw_record"].eq(False).all()
    assert genes.loc[genes.gene_symbol.eq("C"), "in_frozen_ranking"].eq(False).all()
    assert qc["legacy_retrace"]["output_count"] == 1
    assert qc["symbol_resolution"]["unresolved_identifiers"] == 2
    assert qc["approved_independent_evidence_count"] == 0
    assert set(output["gwas_review_audit"].reason) >= {
        "ambiguous_current_symbol", "unresolved_current_symbol", "outside_frozen_ranking",
    }
    inventory = output["study_inventory"]
    assert inventory.raw_rows.sum() == len(raw)
    assert inventory.loc[inventory.pubmed_id.eq("101"), "publication_in_case_registry"].all()


def test_duplicate_raw_loci_are_retained_not_counted_as_independent(inputs: tuple) -> None:
    _, raw, *tables = inputs
    duplicate = raw.iloc[[0]].assign(record_id="duplicate", source_row=99)
    raw = pd.concat([raw, duplicate], ignore_index=True)
    output, _ = audit_gwas_candidates(raw, *tables, p_threshold=5e-8)
    assert len(output["legacy_record_links"]) == 2
    genes = output["gwas_gene_candidates"]
    assert genes.loc[genes.trait.eq("exact"), "duplicate_gene_variant"].all()


def test_original_symbol_lookup_replay_explains_each_raw_exclusion(inputs: tuple) -> None:
    _, raw, *tables = inputs
    lookup = pd.DataFrame({
        "gene_symbol": ["A", "C"], "gene_id": ["1", "3"], "ambiguous_symbol": [False, False],
    })
    output, qc = audit_gwas_candidates(raw, *tables, p_threshold=5e-8, legacy_symbols=lookup)
    coverage = output["raw_record_coverage"].set_index("trait")
    assert coverage.loc["exact", "legacy_loss_reason"] == "retained_in_legacy"
    assert coverage.loc["broad", "legacy_loss_reason"] == "legacy_mapped_genes_outside_frozen_candidates"
    assert coverage.legacy_replay_matches.all()
    assert qc["legacy_symbol_replay"]["unresolved_identifiers"] == 0


def test_retrace_reproduces_legacy_pandas_float_conversion(inputs: tuple) -> None:
    archive, _, legacy, catalogue, ranking, proposals, sources = inputs
    write_archive(archive, [{
        "DISEASE/TRAIT": "exact", "PUBMEDID": "101", "SNPS": "rs1", "P-VALUE": "7E-25",
        "MAPPED_GENE": "A - B", "SNP_GENE_IDS": "ENSG1;ENSG2",
    }])
    raw, _, _ = read_target_gwas(archive, {"exact"})
    legacy.loc[0, "p_value"] = float(pd.to_numeric("7E-25", errors="coerce"))
    output, qc = audit_gwas_candidates(
        raw, legacy, catalogue, ranking, proposals, sources, p_threshold=5e-8,
    )
    assert len(output["legacy_record_links"]) == 1
    assert qc["legacy_retrace"]["unresolved_identifiers"] == 0


def test_unretraced_legacy_record_is_audited(inputs: tuple) -> None:
    _, raw, legacy, *tables = inputs
    legacy = legacy.assign(snps="missing")
    output, qc = audit_gwas_candidates(raw, legacy, *tables, p_threshold=5e-8)
    assert qc["legacy_retrace"]["unresolved_identifiers"] == 1
    assert "legacy_row_not_retraced" in set(output["gwas_review_audit"].reason)


def test_cannot_silently_approve_a_proposal(inputs: tuple) -> None:
    _, raw, legacy, catalogue, ranking, proposals, sources = inputs
    proposals.loc[0, "review_status"] = "approved"
    with pytest.raises(ValueError, match="quarantined"):
        audit_gwas_candidates(raw, legacy, catalogue, ranking, proposals, sources, p_threshold=5e-8)


def stability_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One ineffective dropout and two genuine matched partitions."""
    modules = pd.DataFrame({
        "module_id": ["M001"], "gene_ids": [["1", "2"]], "gene_count": [2],
        "effective_stability_runs": [2], "stability_mean_jaccard": [5 / 12],
    })
    runs = pd.DataFrame({
        "module_id": ["M001"] * 3, "mode": ["hpo_dropout", "edge_noise", "network_subsample"],
        "run": [0, 0, 0], "effective_perturbation": [False, True, True],
        "matched_gene_jaccard": [1., 1 / 3, 1 / 2], "matched_gene_ids": [["1", "2"], ["1", "3"], ["1"]],
    })
    return modules, runs


def test_stability_disentangles_losses_and_entrants() -> None:
    modules, runs = stability_fixture()
    tables, qc = diagnose_stability(modules, runs, core_frequency=.8)
    assert qc == {"input_count": 3, "output_count": 2, "removed_count": 1, "unresolved_identifiers": 0}
    retention = tables["module_gene_retention"]
    pooled = retention.loc[retention["mode"].eq("all_effective")].set_index("gene_id")
    assert pooled.loc["1", "frequency"] == 1
    assert pooled.loc["2", "frequency"] == 0  # ineffective dropout did not inflate this
    assert pooled.loc["3", "frequency"] == .5
    assert not pooled.loc["3", "base_member"]
    diagnostics = tables["stability_run_diagnostics"].set_index("mode")
    assert diagnostics.loc["edge_noise", "entrant_gene_count"] == 1
    assert diagnostics.loc["network_subsample", "lost_gene_count"] == 1


@pytest.mark.parametrize("change", ["jaccard", "duplicate", "effective_count", "flag"])
def test_stability_refuses_inconsistent_frozen_tables(change: str) -> None:
    modules, runs = stability_fixture()
    if change == "jaccard":
        runs.at[1, "matched_gene_ids"] = ["1", "2"]
    elif change == "duplicate":
        runs = pd.concat([runs, runs.iloc[[1]]], ignore_index=True)
    elif change == "effective_count":
        modules["effective_stability_runs"] = 3
    else:
        runs["effective_perturbation"] = ["false", "true", "true"]
    with pytest.raises(ValueError):
        diagnose_stability(modules, runs, core_frequency=.8)


def test_overlap_keeps_broad_and_exact_scopes_separate(inputs: tuple) -> None:
    _, raw, *tables = inputs
    output, _ = audit_gwas_candidates(raw, *tables, p_threshold=5e-8)
    modules, _ = stability_fixture()
    overlap = exploratory_module_overlap(modules, tables[2], output["gwas_gene_candidates"])
    assert len(overlap) == 4
    assert overlap.loc[overlap.trait.eq("exact"), "overlap_gene_count"].eq(2).all()
    assert overlap.loc[overlap.trait.eq("broad"), "overlap_gene_count"].eq(0).all()
    assert overlap.independent_validation_count.eq(0).all()
