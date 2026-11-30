"""Synthetic endpoint rule and missingness checks, without external downloads."""
import pandas as pd
import pytest

from cardio_mechanism_system.new_source_evaluation import eligible_assay, lovastatin_outcomes, lpa_outcomes


def test_lovastatin_inclusive_author_cutoffs_and_invalid_numeric():
    frame = pd.DataFrame({"Vehicle": [-0.1, -0.1, -0.2, "bad", -0.1],
        "Lovastatin": [-0.3, -0.299, -0.31, -0.4, -0.4],
        "Lovastatin - Vehicle": [-0.2, -0.199, -0.11, -0.3, -0.9]})
    result = lovastatin_outcomes(frame)
    assert result.assay_hit.iloc[:3].tolist() == [True, False, False]
    assert result.assay_hit.iloc[3:].isna().all()
    assert result.numeric_exclusion.iloc[3:].tolist() == [
        "nonfinite_or_malformed_beta", "inconsistent_beta_difference"]


@pytest.mark.parametrize("negative,positive,expected", [
    (0.049, 0.9, True), (0.9, 0.049, True), (0.05, 0.9, False),
    (0.9, 0.05, False), (0, 1, True), (None, 0.01, None),
    (-0.1, 0.8, None), (0.8, 1.1, None), ("bad", 0.8, None)])
def test_lpa_strict_fdr_and_never_impute_missing(negative, positive, expected):
    result = lpa_outcomes(pd.DataFrame({"neg|fdr": [negative], "pos|fdr": [positive]}))
    if expected is None:
        assert pd.isna(result.assay_hit.iloc[0])
        assert not result.numeric_valid.iloc[0]
    else:
        assert bool(result.assay_hit.iloc[0]) is expected
        assert result.numeric_valid.iloc[0]


def test_mapping_and_numeric_exclusions_preserve_all_rows():
    catalogue = pd.DataFrame({"gene_id": ["1", "2", "3"], "gene_symbol": ["A", "B", "C"],
                              "tax_id": ["9606"] * 3, "dbXrefs": [""] * 3})
    frame = lpa_outcomes(pd.DataFrame({"id": ["A", "A", "B", "C", "UNKNOWN"],
        "neg|fdr": [.01, .01, None, .01, .01], "pos|fdr": [.9] * 5}))
    full, selected, counts = eligible_assay(frame, catalogue, "id")
    assert len(full) == 5 and selected.gene_id.tolist() == ["3"]
    assert counts["excluded_rows"] == 4 and counts["row_accounting_passed"]
    assert counts["excluded_assay_hits"] == 3
    assert full.exclusion_reason.tolist() == ["multiple_source_rows_for_current_gene"] * 2 + [
        "nonfinite_or_malformed_fdr", "", "unresolved_current_identifier"]


def test_synonym_sensitivity_is_explicit_and_excludes_new_canonical_duplicates():
    catalogue = pd.DataFrame({"gene_id": ["1", "2", "3"], "gene_symbol": ["A", "B", "C"],
        "tax_id": ["9606"] * 3, "Synonyms": ["OLD_A|SHARED", "OLD_B|SHARED|A", "-"], "dbXrefs": [""] * 3})
    frame = lpa_outcomes(pd.DataFrame({"id": ["A", "OLD_A", "OLD_B", "SHARED"],
        "neg|fdr": [.01] * 4, "pos|fdr": [.9] * 4}))
    _, primary, _ = eligible_assay(frame, catalogue, "id")
    assert primary.gene_id.tolist() == ["1"]
    full, sensitivity, _ = eligible_assay(frame, catalogue, "id", mapping_policy="unique_ncbi_synonym_sensitivity")
    assert sensitivity.gene_id.tolist() == ["2"]
    assert full.mapping_status.tolist() == ["exact_current_official_symbol", "unique_NCBI_gene_info_synonym",
        "unique_NCBI_gene_info_synonym", "ambiguous_current_identifier"]
    assert full.exclusion_reason.iloc[:2].tolist() == ["multiple_source_rows_for_current_gene"] * 2
