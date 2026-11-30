"""Synthetic checks for evidence reuse, missingness and mechanism gates."""
import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.evidence_review import (
    audit_publications, canonical_pmid, hiphive_evidence, module_membership,
    numeric_field, publication_role, screen_groups, significant_programs,
)


@pytest.mark.parametrize("value", [None, np.nan, "", "nan", "0", "3.5", "1;2"])
def test_missing_or_malformed_pmid_is_never_approved(value):
    assert canonical_pmid(value) == ""
    assert publication_role(value, set(), set()).startswith("pending")


def test_publication_reuse_blocks_and_inventory_absence_stays_pending():
    validation = pd.DataFrame({"pubmed_id": ["12", "13", "14", "36474045"]})
    studies = pd.DataFrame({"pubmedId": ["12", "13"]})
    lineage = pd.DataFrame({"pmid": ["12", "12"]})
    result = audit_publications(validation, studies, lineage)
    assert result.prediction_lineage_rows_same_pmid.tolist() == [2, 0, 0, 0]
    assert result.independence_decision.str.startswith("blocked").tolist() == [True, False, False, True]
    assert not result.usable_as_independent_evidence.any()
    assert result.pubmed_id.tolist() == validation.pubmed_id.tolist()


def test_screen_requires_all_gates_and_never_uses_assay_missingness_as_negative():
    frame = pd.DataFrame({"has_model_path": [True, True, True, False, True],
        "clamped_signal_excess": [1, 1, 1, 1, 0],
        "clamped_stable_module": [True, True, False, True, True],
        "clamped_stable_core": [True, False, False, True, True]})
    assert screen_groups(frame).tolist() == ["A_stable_core_path_positive_excess",
        "B_stable_module_path_positive_excess", "C_path_and_positive_excess", "evidence_gap", "evidence_gap"]


def test_unstable_module_core_is_not_stable_core():
    modules = pd.DataFrame({"module_id": ["M1"], "gene_ids": [["1", "2"]],
        "stable_core_gene_ids": [["1"]], "passes_stability_gate": [False],
        "minimum_mode_jaccard": [.4]})
    frame = module_membership(modules, "clamped")
    assert not frame.clamped_stable_core.any()
    assert len(frame) == 2


def test_duplicate_module_gene_rejected():
    modules = pd.DataFrame({"module_id": ["M1", "M2"], "gene_ids": [["1"], ["1"]],
        "stable_core_gene_ids": [[], []], "passes_stability_gate": [True, True],
        "minimum_mode_jaccard": [.8, .8]})
    with pytest.raises(ValueError, match="multiple"):
        module_membership(modules, "rwr")


def test_human_direct_anchor_and_ppi_anchor_are_distinct():
    evidence = {"score": 1., "model": {"modelId": "OMIM:x_1", "organism": "HUMAN",
        "disease": {"diseaseId": "OMIM:x", "associatedGeneId": 1}},
        "bestPhenotypeMatches": [{"query": {"id": "HP:1"}, "match": {"id": "HP:1"}}]}
    response = {"results": [{"geneId": 1, "phenotypeEvidence": [evidence], "ppiEvidence": [evidence]},
                            {"geneId": 2, "phenotypeEvidence": [evidence]}]}
    result = hiphive_evidence(response, {"1"}, "HP:1")
    assert len(result) == 2
    assert set(result.evidence_channel) == {"phenotypeEvidence", "ppiEvidence"}
    assert result.query_exact_phenotype_match.all()
    assert result.source_pmids_status.str.contains("not_independently_cleared").all()


def test_missing_readout_remains_missing_and_bad_number_rejected():
    result = numeric_field(pd.Series(["0", "NA", "", ".05", "#N/A"]))
    assert result.iloc[0] == 0
    assert result.iloc[1:3].isna().all()
    assert np.isnan(result.iloc[4])
    with pytest.raises(ValueError):
        numeric_field(pd.Series(["unreviewed"]))


def test_program_fdr_pairing_and_multi_target_exclusion():
    assert significant_programs("P1|P2|P3", ".01|.8|.03", True) == ["P1", "P3"]
    assert significant_programs("P1|P2", ".01|.02", False) == []
    with pytest.raises(ValueError, match="cardinalities"):
        significant_programs("P1|P2", ".01", True)
    with pytest.raises(ValueError, match="FDR"):
        significant_programs("P1", "-1", True)
