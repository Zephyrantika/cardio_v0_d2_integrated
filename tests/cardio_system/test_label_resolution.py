"""Synthetic checks for source identity, author rules, and study-use isolation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.label_resolution import (
    endpoint_pairs, identifier_channels, replicate_rules, source_use_contract, study_hit_pairs,
)
from cardio_mechanism_system.label_resolution_cycle import LabelResolutionCycle


def catalog() -> pd.DataFrame:
    return pd.DataFrame({"gene_id": ["1", "2", "3"], "gene_symbol": ["A", "B", "C"],
        "Synonyms": ["oldA|shared|B", "oldB|shared", "-"]})


def source(symbols: list[str], ids: list[str] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame({"source_record": [str(i) for i in range(len(symbols))], "symbol": symbols})
    if ids is not None:
        frame["ncbi"] = ids
    return frame


def test_explicit_and_symbol_channels_confirm_identity_independently():
    result = identifier_channels(source(["oldA", "B", "absent"], ["1", "2", "3"]),
        catalog(), symbol="symbol", explicit_id="ncbi")
    assert result.gene_id.tolist() == ["1", "2", "3"]
    assert result.identity_eligible.all()
    assert result.symbol_independently_agrees.tolist() == [True, True, False]
    assert result.symbol_channel.tolist() == ["alias", "official", "unresolved"]


@pytest.mark.parametrize("symbol,ncbi,reason", [
    ("A", "2", "explicit_ID_symbol_conflict"),
    ("A", "999", "explicit_ID_not_current_no_symbol_rescue"),
    ("shared", "", "ambiguous_symbol"),
    ("not_known", "", "unresolved_symbol"),
])
def test_conflicts_retired_ids_and_ambiguity_are_not_silently_rescued(symbol, ncbi, reason):
    result = identifier_channels(source([symbol], [ncbi]), catalog(), symbol="symbol", explicit_id="ncbi")
    assert not result.identity_eligible.iloc[0]
    assert result.identifier_reason.iloc[0] == reason
    assert result.original_symbol.iloc[0] == symbol and result.original_explicit_id.iloc[0] == ncbi


def test_official_symbol_takes_precedence_over_another_genes_alias():
    result = identifier_channels(source(["B"]), catalog(), symbol="symbol")
    assert result.gene_id.tolist() == ["2"] and result.identity_eligible.all()


def test_primary_canonical_duplicates_all_rejected_without_best_record_selection():
    result = identifier_channels(source(["A", "oldA", "C"]), catalog(), symbol="symbol")
    assert result.duplicate_canonical_gene.tolist() == [True, True, False]
    assert result.identity_eligible.tolist() == [False, False, True]
    assert len(result) == 3


def test_probe_audit_does_not_poison_primary_gene_duplicate_resolution():
    frame = source(["A", "A", "B"], ["1", "1", "2"])
    scope = pd.Series([True, False, True])
    result = identifier_channels(frame, catalog(), symbol="symbol", explicit_id="ncbi", duplicate_scope=scope)
    assert not result.duplicate_canonical_gene.any()
    assert result.in_primary_duplicate_scope.tolist() == [True, False, True]
    assert len(result) == len(frame)
    scope.iloc[1] = True
    repeated = identifier_channels(frame, catalog(), symbol="symbol", explicit_id="ncbi", duplicate_scope=scope)
    assert repeated.identity_eligible.tolist() == [False, False, True]


@pytest.mark.parametrize("bad_scope", [pd.Series([True]), pd.Series([True, None]),
    pd.Series([True, False], index=[1, 0]), pd.Series(["yes", "no"])])
def test_duplicate_scope_cannot_lose_or_reorder_source_rows(bad_scope):
    with pytest.raises(ValueError, match="scope"):
        identifier_channels(source(["A", "B"]), catalog(), symbol="symbol", duplicate_scope=bad_scope)


@pytest.mark.parametrize("kind", ["source_identity", "canonical_catalog"])
def test_duplicate_source_or_catalog_identity_fails(kind):
    frame, genes = source(["A", "B"]), catalog()
    if kind == "source_identity":
        frame.loc[1, "source_record"] = "0"
    else:
        genes.loc[1, "gene_id"] = "1"
    with pytest.raises(ValueError):
        identifier_channels(frame, genes, symbol="symbol")


def test_written_rules_audited_without_overriding_authors_or_missing_values():
    values = pd.DataFrame([[0, 0, 0], [3, 4, 0], [2, 2, 0], [-3, -4, 3], [3, np.nan, 0]])
    authors = pd.Series([True, False, False, True, False])
    result, correlations = replicate_rules(values, authors)
    assert result.author_active.tolist() == authors.tolist()
    assert result.rule_two_replicates_strict.iloc[:4].tolist() == [False, True, False, True]
    assert result.rule_two_replicates_inclusive.iloc[:4].tolist() == [False, True, True, True]
    assert pd.isna(result.rule_two_replicates_strict.iloc[4])
    assert pd.isna(result.strict_rule_disagrees_with_author.iloc[4])
    assert result.any_replicate_threshold_direction_conflict.tolist() == [False, False, False, True, False]
    assert not result.source_label_overridden.any()
    assert result.missing_valid_cell_count_for_cytotoxicity_QC.all()
    assert len(correlations) == 3
    assert sorted(correlations.common_rows) == [4, 4, 5]


def test_ties_missing_and_constant_replicates_use_pairwise_finite_measurements():
    values = pd.DataFrame([[1, 2, 0], [1, 2, 0], [2, 1, 0], [3, np.inf, 0]])
    result, corr = replicate_rules(values, pd.Series([False]*4))
    assert corr.common_rows.tolist() == [3, 4, 3]
    assert corr.spearman.iloc[0] == pytest.approx(-1)
    assert corr.spearman.iloc[1:].isna().all()
    assert not result.all_three_finite.iloc[-1]


@pytest.mark.parametrize("values,states", [
    (pd.DataFrame([[1, 2]]), pd.Series([False])),
    (pd.DataFrame([[1, 2, 3]]), pd.Series([False, True])),
    (pd.DataFrame([[1, 2, 3]]), pd.Series([None])),
])
def test_missing_explicit_author_states_and_invalid_replicate_shape_fail(values, states):
    with pytest.raises(ValueError):
        replicate_rules(values, states)


def endpoints() -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = pd.DataFrame([
        dict(assay_id="a", study_id="Emmer2021", cell_context="Huh7", perturbation="KO", binary_kind="FDR", effect_scale="LFC"),
        dict(assay_id="a2", study_id="Emmer2021", cell_context="Huh7", perturbation="KO", binary_kind="FDR", effect_scale="LFC"),
        dict(assay_id="b", study_id="Goedeke2021", cell_context="Huh7", perturbation="RNAi", binary_kind="Active", effect_scale="robust_z"),
        dict(assay_id="c", study_id="Lucero2022", cell_context="HepG2", perturbation="KO", binary_kind="none", effect_scale="LFC"),
    ])
    facts = []
    specs = {"a": [("1", 3, True, False), ("2", 1, False, False), ("3", 0, False, False)],
        "a2": [("1", 2, True, False), ("2", 1, False, False), ("3", 0, False, False)],
        "b": [("1", -1, False, True), ("2", -2, False, False), ("3", -3, False, False), ("4", -4, True, False)],
        "c": [("1", 2, False, False), ("2", 1, False, False), ("3", 0, False, False)]}
    for assay, rows in specs.items():
        for gene, effect, increase, decrease in rows:
            facts.append(dict(assay_id=assay, study_id=registry.set_index("assay_id").loc[assay, "study_id"],
                gene_id=gene, effect=effect, detected_increase=increase, detected_decrease=decrease))
    return pd.DataFrame(facts), registry


def test_all_pairs_keep_full_common_universe_and_no_binary_threshold_for_continuous():
    facts, registry = endpoints()
    effects, binary = endpoint_pairs(facts, registry)
    assert len(effects) == 6 and len(binary) == 9
    assert not binary.left_assay.eq("c").any() and not binary.right_assay.eq("c").any()
    pair = binary.loc[binary.left_assay.eq("a") & binary.right_assay.eq("b") & binary.direction.eq("any")].iloc[0]
    assert pair.shared_measured_genes == 3
    assert pair.left_author_hits == pair.right_author_hits == pair.overlap_author_hits == 1
    assert pair.hit_Jaccard == 1 and pair.independence_expected_hits == pytest.approx(1/3)
    assert pair.shared_gene_opposite_direction_hits == 1
    assert not effects.direction_flipped_to_improve_correlation.any()
    assert not effects.independently_validated.any()


@pytest.mark.parametrize("kind", ["fact_duplicate", "registry_duplicate", "missing_registry"])
def test_endpoint_identity_cannot_be_duplicated_or_drop_studies(kind):
    facts, registry = endpoints()
    if kind == "fact_duplicate":
        facts = pd.concat([facts, facts.iloc[[0]]])
    elif kind == "registry_duplicate":
        registry = pd.concat([registry, registry.iloc[[0]]])
    else:
        registry = registry.iloc[:-1]
    with pytest.raises(ValueError):
        endpoint_pairs(facts, registry)


def test_study_union_does_not_count_repeated_conditions_as_independent_studies():
    facts, registry = endpoints()
    result = study_hit_pairs(facts, registry)
    assert len(result) == 3
    assert result.shared_measured_genes.eq(3).all()
    row = result.loc[result.direction.eq("any")].iloc[0]
    assert row.left_author_hits == row.right_author_hits == row.overlap_author_hits == 1
    assert row.union_of_paper_conditions and not row.matched_condition_replication


def test_source_contract_keeps_authors_and_all_conditions_separate():
    _, registry = endpoints()
    registry = pd.concat([registry, pd.DataFrame([dict(assay_id="h", study_id="Hamilton2023", binary_kind="FDR")])], ignore_index=True)
    original = registry.copy(deep=True)
    contract = source_use_contract(registry, rule_disagreements=2)
    pd.testing.assert_frame_equal(registry, original)
    assert len(contract) == 5 and set(contract.assay_id) == set(registry.assay_id)
    assert contract.author_classification_preserved.all() and contract.retrospective_endpoint_eligible.all()
    assert not contract.unconditional_pooled_binary_training_eligible.any()
    assert not contract.current_C0_input.any() and not contract.new_independent_validation.any()
    assert contract.loc[contract.study_id.eq("Goedeke2021"), "rule_disagreements_requiring_source_clarification"].iloc[0] == 2
    assert not contract.loc[contract.assay_id.eq("c"), "binary_definition_eligible"].iloc[0]
    assert "selected_library" in contract.loc[contract.assay_id.eq("h"), "reason"].iloc[0]


def test_original_numeric_and_universe_comparison_fails_closed(tmp_path: Path):
    cycle = object.__new__(LabelResolutionCycle)
    cycle.proc, cycle.out = tmp_path/"processed", tmp_path/"outputs"
    cycle.proc.mkdir()
    cycle.out.mkdir()
    old = pd.DataFrame({"gene_id": ["1", "2"], "effect": [0.25, -1.0]})
    checks = []
    cycle._compare("synthetic", old.iloc[::-1], old, ["effect"], checks)
    assert len(checks) == 2 and all(item["passed"] for item in checks)
    altered = old.copy()
    altered.loc[0, "effect"] = 25
    with pytest.raises(ValueError, match="numeric"):
        cycle._compare("synthetic", altered, old, ["effect"], [])
    with pytest.raises(ValueError, match="universe"):
        cycle._compare("synthetic", old.iloc[:1], old, ["effect"], [])
    audit = pd.read_parquet(cycle.proc/"unexpected_synthetic_universe_difference.parquet")
    assert audit.gene_id.tolist() == ["2"]
