from pathlib import Path

import pandas as pd

from phenotype_network_v0.data.human_knowledge import (
    audit_source_overlap, parse_gene_phenotypes, qualify_parent_phenotypes,
)


def test_parser_accounts_for_missing_frequency_mapping_obsolete_and_rejections(tmp_path: Path):
    path = tmp_path / "derived.tsv"
    path.write_text(
        "ncbi_gene_id\thpo_id\tdisease_id\tfrequency\n"
        "2\tOLD\tOMIM:1\t-\n"
        "2\tA\tOMIM:1\t50%\n"
        "10\tB\tOMIM:1\t1/2\n"
        "0\tA\tOMIM:1\t-\n"
        "2\tA\tOMIM:9\t-\n"
        "2\tNO\tOMIM:1\t-\n"
        "3\tA\tOMIM:1\tbad\n"
        "3\tA\tOMIM:1\t0%\n"
        "malformed\n",
        encoding="utf-8",
    )
    mapping = pd.DataFrame({
        "original_disease_id": ["OMIM:1"], "disease_id": ["MONDO:1"],
        "mapping_method": ["unique"],
    })
    retained, removed, qc = parse_gene_phenotypes(
        path, mapping, pd.DataFrame({"hpo_id": ["A", "B"]}),
        pd.DataFrame({"original_hpo_id": ["OLD"], "replacement_hpo_id": ["A"]}),
    )
    assert len(retained) == 2
    assert qc["input_records"] == 9
    assert qc["input_records"] == qc["output_records"] + qc["removed_records"]
    assert qc["hpo_replacements"] == 1
    assert qc["retained_missing_frequency_default"] == 1
    assert qc["independent_evidence_assumed"] is False
    assert retained.iloc[0].original_hpo_id == "OLD"
    assert retained.iloc[0].frequency == "-"
    assert retained.iloc[0].frequency_weight == .5
    assert set(removed.reason) == {
        "duplicate_source_triple", "invalid_gene_id", "unresolved_disease",
        "unresolved_hpo", "unresolved_frequency", "zero_frequency", "malformed_column_count",
    }
    assert set(retained.source_row) == {2, 4}


def test_overlap_distinguishes_canonical_alias_cross_products():
    phenotypes = pd.DataFrame({
        "disease_id": ["D", "D"], "original_disease_id": ["OMIM:1", "ORPHA:2"],
        "hpo_id": ["A", "B"],
    })
    genes = pd.DataFrame({
        "disease_id": ["D"], "original_disease_id": ["OMIM:1"], "gene_id": ["2"],
    })
    derived = pd.DataFrame({
        "disease_id": ["D", "D", "D"], "original_disease_id": ["OMIM:1", "ORPHA:2", "OMIM:1"],
        "hpo_id": ["A", "B", "C"], "gene_id": ["2", "2", "2"],
    })
    rows, summary = audit_source_overlap(derived, phenotypes, genes)
    assert list(rows.already_in_canonical_cross_product) == [True, True, False]
    assert list(rows.already_in_original_disease_cross_product) == [True, False, False]
    assert summary["new_canonical_triples"] == 1
    assert summary["already_derivable_canonical_triples"] == 2


def test_parent_gate_recovers_lost_negation_and_does_not_merge_disease_aliases(tmp_path):
    path = tmp_path / "parent.hpoa"
    path.write_text(
        "database_id\thpo_id\tqualifier\tfrequency\treference\tevidence\n"
        "OMIM:1\tA\t\t50%\tPMID:1\tTAS\n"
        "ORPHA:2\tA\tNOT\t\tORPHA:2\tTAS\n"
        "OMIM:1\tB\tNOT\t\tPMID:2\tTAS\n"
        "OMIM:1\tB\t\t50%\tPMID:3\tTAS\n"
        "OMIM:1\tC\t\t0%\tPMID:4\tTAS\n"
        "OMIM:1\tD\t\tbad\tPMID:5\tTAS\n"
        "malformed\n", encoding="utf-8",
    )
    derived = pd.DataFrame({
        "original_disease_id": ["OMIM:1", "ORPHA:2", "OMIM:1", "OMIM:1", "OMIM:1", "OMIM:9"],
        "hpo_id": ["A", "A", "B", "C", "D", "A"],
        "disease_id": ["SAME", "SAME", "SAME", "SAME", "SAME", "OTHER"],
    })
    qualified, parent, malformed, qc = qualify_parent_phenotypes(
        derived, path, pd.DataFrame({"hpo_id": ["A", "B", "C", "D"]}),
        pd.DataFrame(columns=["original_hpo_id", "replacement_hpo_id"]),
    )
    assert list(qualified.evidence_decision) == [
        "eligible_positive_parent", "negative_or_zero_parent_assertion",
        "conflicting_parent_assertions", "negative_or_zero_parent_assertion",
        "unresolved_parent_assertion", "missing_parent_assertion",
    ]
    assert qc["eligible_records"] == 1
    assert qc["derived_input_records"] == qc["eligible_records"] + qc["rejected_records"]
    assert qc["parent_input_records"] == len(parent) + len(malformed) == 7
    assert parent.loc[parent.assertion_status.eq("positive_phenotype")].reference.tolist() == ["PMID:1", "PMID:3"]
