"""Protect public-data namespaces, source embargo and expression-scale contracts."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.data_optimization import (
    assert_role_contract, context_values, geo_matrix, geo_platform, map_gene_rows,
    reference_allele_audit, trait_semantics, rank_correlation,
)


def catalog() -> pd.DataFrame:
    return pd.DataFrame({"gene_id":["1", "2", "3"], "gene_symbol":["A", "B", "C"], "Synonyms":["OLD|SHARED", "SHARED", "-"]})


def test_ambiguous_alias_and_multiple_rows_never_choose_arbitrary_gene() -> None:
    mapped = map_gene_rows(pd.Series(["A", "OLD", "SHARED", "UNKNOWN"]), catalog(), kind="symbol")
    assert len(mapped) == 4
    assert mapped.gene_id.tolist()[:2] == ["1", "1"]
    assert not mapped.usable.any()
    assert mapped.loc[2, "mapping_status"] == "ambiguous"


def test_old_entrez_ids_are_preserved_without_symbol_fallback() -> None:
    mapped = map_gene_rows(pd.Series(["1", "999", "A", "1 /// 2"]), catalog(), kind="ncbi")
    assert mapped.usable.tolist() == [True, False, False, False]
    assert mapped.original_id.tolist() == ["1", "999", "A", "1 /// 2"]


def test_external_study_controls_cannot_be_used_as_context() -> None:
    records = pd.DataFrame([dict(source_family="paper", role="external_validation", used_for_model=False, is_external_validation=True),
        dict(source_family="paper", role="context_reference", used_for_model=True, is_external_validation=False)])
    with pytest.raises(ValueError, match="embargo"):
        assert_role_contract(records)
    records.loc[1, "source_family"] = "other_paper"
    assert_role_contract(records)


def test_expression_mean_preserves_scale_missingness_and_detection_denominator() -> None:
    mapped = map_gene_rows(pd.Series(["A", "B", "C"]), catalog(), kind="symbol")
    values = pd.DataFrame({"s1":[0., 4., np.nan], "s2":[2., 6., 5.]})
    result, audit = context_values(values, mapped, {"donor:hepatocyte":["s1", "s2"]},
        source_id="synthetic", role="context_reference", scale="log2CPM", detect=True)
    assert result.mean_expression.tolist() == [1., 5., 5.]
    assert result.detected_fraction.tolist() == [.5, 1., 1.]
    assert result.usable.tolist() == [True, True, False]
    assert result.valid_fraction.tolist() == [1., 1., .5]
    assert not result.confirmed_negative.any()
    assert len(audit) == 1 and audit.invalid_values.iloc[0] == 1
    assert set(result.expression_scale) == {"log2CPM"}


def test_microarray_scale_does_not_invent_detection_cutoff() -> None:
    mapped = map_gene_rows(pd.Series(["1"]), catalog(), kind="ncbi")
    result, _ = context_values(pd.DataFrame({"x":[5.]}), mapped, {"CCLE":["x"]},
        source_id="test", role="context_reference", scale="RMA", detect=False)
    assert result.detected_fraction.isna().all()


def test_geo_matrix_checks_sample_identity_and_metadata_width(tmp_path: Path) -> None:
    p = tmp_path / "tiny.txt"
    p.write_text('!Sample_geo_accession\t"S1"\t"S2"\n!Sample_title\t"HuH-7"\t"Hep G2"\n!series_matrix_table_begin\n"ID_REF"\t"S1"\t"S2"\n"1_at"\t5\t6\n!series_matrix_table_end\n')
    table, samples = geo_matrix(p, ["S2"])
    assert table.columns.tolist() == ["ID_REF", "S2"] and table.S2.tolist() == [6]
    assert samples.title.tolist() == ["HuH-7", "Hep G2"]
    with pytest.raises(ValueError, match="absent"):
        geo_matrix(p, ["MISSING"])
    p.write_text(p.read_text().replace('"HuH-7"\t"Hep G2"', '"HuH-7"'))
    with pytest.raises(ValueError, match="width"):
        geo_matrix(p)


def test_platform_row_ids_remain_distinct_from_current_gene_symbols(tmp_path: Path) -> None:
    p = tmp_path / "GPL.txt"
    p.write_text('^PLATFORM = GPLtiny\n!platform_table_begin\nID\tORF\n1_at\t1\n!platform_table_end\n')
    table = geo_platform(p)
    assert table.ID.tolist() == ["1_at"] and table.ORF.tolist() == ["1"]


@pytest.mark.parametrize("label,trait,kind", [
    ("Minimum LDL cholesterol inverse normal", "minimum_LDL_C", "proxy_for_serum_LDL_C"),
    ("LDL_INV", "serum_LDL_C", "blood_quantitative_trait"),
    ("LDL uptake", "cellular_LDL_uptake", "cellular_function"),
    ("uric acid", "serum_urate", "blood_quantitative_trait"),
])
def test_trait_semantics_distinguish_proxies_and_function(label: str, trait: str, kind: str) -> None:
    result = trait_semantics(label)
    assert result["canonical_trait"] == trait and result["semantic_type"] == kind


def test_reference_check_uses_explicit_ref_not_effect_or_variant_text() -> None:
    variants = pd.DataFrame({"position_GRCh38":[101, 102, 103], "qtl_reference_allele":["A", "G", "C"]})
    result = reference_allele_audit(variants, "ATC", 101)
    assert result.reference_allele_matches.tolist() == [True, False, True]
    with pytest.raises(ValueError, match="Explicit QTL"):
        reference_allele_audit(variants.drop(columns="qtl_reference_allele"), "ATC", 101)


def test_rank_correlation_is_scale_invariant_and_averages_ties() -> None:
    assert rank_correlation(pd.Series([1., 2., 3.]), pd.Series([7., 5., 1.])) == -1.
    assert rank_correlation(pd.Series([1., 1., 2.]), pd.Series([3., 3., 8.])) == 1.
    assert rank_correlation(pd.Series([1., np.nan, 3.]), pd.Series([5., 2., 7.])) == 1.
    assert np.isnan(rank_correlation(pd.Series([1., 1.]), pd.Series([3., 4.])))
