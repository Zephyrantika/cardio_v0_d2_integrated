"""Synthetic credible-set provenance, mapping and study aggregation tests."""
from copy import deepcopy

import pandas as pd
import pytest

from phenotype_network_v0.data.cardio_l2g import map_l2g_records


def fixture() -> tuple:
    candidates = pd.DataFrame({"gene_id": ["1", "2"], "gene_symbol": ["A", "B"], "tax_id": ["9606", "9606"],
        "dbXrefs": ["Ensembl:ENSG001", "Ensembl:ENSG002"]})
    studies = [{"id": "S1", "pubmedId": "123", "traitFromSource": "CAD", "traitFromSourceMappedIds": ["MONDO_0005010"], "cohorts": ["C1"]},
               {"id": "S2", "pubmedId": "456", "traitFromSource": "CAD", "traitFromSourceMappedIds": ["MONDO_0005010"]}]
    loci = [{"studyId": study, "studyLocusId": locus, "l2GPredictions": {"count": 1, "rows": [
        {"studyLocusId": locus, "score": score, "target": {"id": "ENSG001", "approvedSymbol": "A"}}]}}
        for study, locus, score in [("S1", "L1", .7), ("S2", "L2", .9)]]
    return loci, studies, candidates


def test_correlated_support_maximum_not_summed_and_full_lineage_retained() -> None:
    evidence, lineage, audit, qc = map_l2g_records(*fixture())
    assert len(evidence) == 1 and len(lineage) == 2 and audit.empty
    assert evidence.iloc[0].evidence_score == .9
    assert evidence.iloc[0].study_ids == ["S1", "S2"]
    assert evidence.iloc[0].study_locus_ids == ["L1", "L2"]
    assert evidence.iloc[0].supporting_study_count == 2
    assert qc["row_accounting_passed"] and not qc["maximum_l2g_is_global_disease_probability"]


@pytest.mark.parametrize("mutation,reason", [
    ("unknown_ensembl", "unresolved_ensembl_identifier"),
    ("conflict", "ensembl_official_symbol_conflict"), ("nan", "invalid_l2g_score"),
    ("outside_probability", "invalid_l2g_score"), ("locus_mismatch", "prediction_credible_set_mismatch"),
    ("threshold", "below_published_l2g_threshold"), ("mixed_trait", "mixed_or_missing_trait_mapping_excluded"),
    ("ld_failure", "locus_harmonization_or_ld_reference_failure"),
])
def test_mapping_and_scope_failures_audited(mutation: str, reason: str) -> None:
    loci, studies, candidates = fixture()
    row = loci[0]["l2GPredictions"]["rows"][0]
    if mutation == "unknown_ensembl": row["target"]["id"] = "ENSG999"
    if mutation == "conflict": row["target"]["approvedSymbol"] = "B"
    if mutation == "nan": row["score"] = float("nan")
    if mutation == "outside_probability": row["score"] = 1.1
    if mutation == "locus_mismatch": row["studyLocusId"] = "wrong"
    if mutation == "threshold": row["score"] = .01
    if mutation == "mixed_trait": studies[0]["traitFromSourceMappedIds"].append("EFO_other")
    if mutation == "ld_failure": loci[0]["qualityControls"] = ["Palindrome alleles - cannot harmonize"]
    evidence, lineage, audit, qc = map_l2g_records(loci, studies, candidates)
    assert len(lineage) == 1 and len(audit) == 1 and audit.iloc[0].reason == reason
    assert qc["input_prediction_rows"] == 2 and qc["row_accounting_passed"]


def test_duplicate_locus_gene_prediction_audited_and_conflict_rejected() -> None:
    loci, studies, candidates = fixture()
    loci.append(deepcopy(loci[0]))
    evidence, lineage, audit, qc = map_l2g_records(loci, studies, candidates)
    assert len(lineage) == 2 and len(audit) == 1 and audit.iloc[0].reason == "duplicate_locus_gene_prediction"
    assert qc["row_accounting_passed"]
    loci[-1]["l2GPredictions"]["rows"][0]["score"] = .8
    with pytest.raises(ValueError, match="Conflicting"):
        map_l2g_records(loci, studies, candidates)


def test_missing_study_metadata_and_truncated_page_fail_closed() -> None:
    loci, studies, candidates = fixture()
    with pytest.raises(ValueError, match="metadata"):
        map_l2g_records(loci, studies[1:], candidates)
    loci[0]["l2GPredictions"]["count"] = 2
    with pytest.raises(ValueError, match="Incomplete"):
        map_l2g_records(loci, studies, candidates)
