"""Synthetic checks for expression-context controls, full denominators and freezing."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from cardio_mechanism_system.context_effect import (
    METHODS, bounded_rerank, centered_percentile, complete_metrics,
    conditioned_percentile, degree_strata, frozen_scores,
    hepatocyte_reference, matched_expression_null,
)
from cardio_mechanism_system.context_effect_cycle import ContextEffectCycle
from cardio_mechanism_system.joint_cycle import verify_hashes


def liver_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = pd.DataFrame([
        dict(context_id="a1", sample_id="A", cells=90, cell_context="Hepatocyte_1", source_id="GSE115469"),
        dict(context_id="a2", sample_id="A", cells=10, cell_context="Hepatocyte_2", source_id="GSE115469"),
        dict(context_id="b", sample_id="B", cells=20, cell_context="Hepatocyte_1", source_id="GSE115469"),
        dict(context_id="c", sample_id="C", cells=1, cell_context="Hepatocyte_1", source_id="GSE115469"),
        dict(context_id="m", sample_id="A", cells=900, cell_context="Macrophage", source_id="GSE115469"),
    ])
    contexts = pd.DataFrame([
        dict(context_id=context, gene_id=gene, mean_expression=value,
            source_id="GSE115469", usable=True, role="context_reference")
        for context, values in [("a1", [10., 0.]), ("a2", [0., 10.]), ("b", [0., 10.]),
                ("c", [100., 0.]), ("m", [0., 100.])]
        for gene, value in zip(["1", "2"], values)
    ])
    return contexts, registry


def feature_fixture() -> pd.DataFrame:
    return pd.DataFrame(dict(gene_id=["1", "2", "3"], C0_score=[2., 1., 0.],
        PPI_degree=[10, 1, 0], degree_percentile=[.9, .5, .1],
        expression_percentile_HuH7=[.1, .9, np.nan],
        expression_percentile_HepG2=[.9, .1, np.nan],
        conditioned_percentile_HuH7=[.1, .9, np.nan],
        conditioned_percentile_HepG2=[.9, .1, np.nan],
        conditioned_percentile_primary_hepatocyte=[.5, .5, np.nan]))


def test_percentile_ties_constants_and_missing_are_not_low_expression() -> None:
    result = centered_percentile(pd.Series([1., 1., 3., np.nan]))
    np.testing.assert_allclose(result[:3], [1/3, 1/3, 5/6])
    assert pd.isna(result.iloc[3])
    assert centered_percentile(pd.Series([5., 5.])).tolist() == [.5, .5]
    assert centered_percentile(pd.Series([np.nan])).isna().all()
    with pytest.raises(ValueError, match="Nonfinite"):
        centered_percentile(pd.Series([np.inf]))


def test_degree_zero_and_gene_type_strata_keep_equal_degrees_together() -> None:
    result = degree_strata(pd.Series([0, 0, 1, 1, 9, 9]),
        pd.Series(["protein-coding"] * 5 + ["ncRNA"]), bins=5)
    assert result.iloc[0] == result.iloc[1] == "protein_coding:zero"
    assert result.iloc[2] == result.iloc[3]
    assert result.iloc[4] != result.iloc[5]
    assert "zero" not in result.iloc[2]


def test_conditioned_expression_ranks_within_fixed_strata_only() -> None:
    result = conditioned_percentile(pd.Series([1., 3., 100., np.nan]), pd.Series(["a", "a", "b", "b"]))
    np.testing.assert_allclose(result[:3], [.25, .75, .5])
    assert pd.isna(result.iloc[3])


def test_fixed_multiplier_preserves_unknown_and_zero_baseline() -> None:
    result = bounded_rerank(np.array([1., 2., 0.]), np.array([0., np.nan, 1.]), weight=.2)
    np.testing.assert_array_equal(result, [.8, 2., 0.])


@pytest.mark.parametrize("reference,weight", [([1.1], .2), ([np.inf], .2), ([.5], 1.), ([.5], -.1)])
def test_invalid_context_or_weight_fails_closed(reference: list[float], weight: float) -> None:
    with pytest.raises(ValueError):
        bounded_rerank(np.array([1.]), np.array(reference), weight=weight)


def test_hepatocyte_subtypes_are_cell_weighted_but_donors_are_equal() -> None:
    contexts, registry = liver_fixture()
    genes, audit = hepatocyte_reference(contexts, registry, minimum_cells=20, minimum_donors=2)
    # A ranks gene1 high, B ranks gene2 high; A's 100 cells cannot outweigh B's 20.
    assert genes.primary_hepatocyte_percentile.tolist() == [.5, .5]
    assert genes.donors.tolist() == [2, 2]
    assert set(audit.context_id) == {"a1", "a2", "b", "c"}
    assert not audit.loc[audit.context_id.eq("c"), "included_donor"].any()


def test_insufficient_donors_are_unknown_and_duplicates_rejected() -> None:
    contexts, registry = liver_fixture()
    genes, _ = hepatocyte_reference(contexts, registry, minimum_cells=20, minimum_donors=3)
    assert genes.primary_hepatocyte_percentile.isna().all()
    with pytest.raises(ValueError, match="Duplicate usable"):
        hepatocyte_reference(pd.concat([contexts, contexts.iloc[:1]]), registry, minimum_cells=20, minimum_donors=2)


def test_matching_and_mismatched_controls_follow_cell_identity() -> None:
    features = feature_fixture()
    huh7, present = frozen_scores(features, cell="HuH7", weight=.2)
    hepg2, _ = frozen_scores(features, cell="HepG2", weight=.2)
    assert tuple(huh7) == METHODS
    assert present.tolist() == [True, True, False]
    np.testing.assert_array_equal(huh7["C0_expression_fixed"], hepg2["C0_mismatched_cell_control"])
    np.testing.assert_array_equal(huh7["C0_original"], features.C0_score)
    assert huh7["expression_only"][2] == .5


def test_endothelial_never_borrows_liver_expression_as_matching_background() -> None:
    features = feature_fixture()
    scores, present = frozen_scores(features, cell="endothelial", weight=.2)
    assert not present.any()
    for arm in ["C0_expression_fixed", "C0_mismatched_cell_control", "C0_primary_hepatocyte_reference"]:
        np.testing.assert_array_equal(scores[arm], features.C0_score)


def test_metrics_retain_all_genes_and_report_tie_expectations() -> None:
    result = complete_metrics(np.array(["10", "2", "1"]), np.array([True, False, True]),
        np.ones(3), top_k=[1, 2, 500])
    assert result["measured_genes"] == 3
    assert result["AP"] == pytest.approx(2/3)
    assert result["first_hit_rank"] == 1
    assert result["positive_rank_median"] == 2
    assert result["top1_hits"] == 1
    assert result["top1_tie_expected_hits"] == pytest.approx(2/3)
    assert result["top500_actual_k"] == 3
    assert result["recall_at_500"] == 1


def test_matched_permutation_is_seeded_and_retains_unknowns() -> None:
    labels = np.array([1, 0, 1, 0, 0, 0])
    base = np.array([.7, .8, .5, .6, .9, .1])
    reference = np.array([.1, .9, .2, .8, np.nan, .5])
    strata = np.array(["a", "a", "b", "b", "b", "zero"])
    first, summary = matched_expression_null(labels, base, reference, strata, weight=.2, draws=19, seed=4)
    second, other = matched_expression_null(labels, base, reference, strata, weight=.2, draws=19, seed=4)
    pd.testing.assert_frame_equal(first, second)
    assert summary == other
    assert summary["available_genes"] == 5
    assert 1/20 <= summary["empirical_upper_p"] <= 1


def test_prediction_stage_uses_no_functional_rows_or_same_study_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    contexts, registry = liver_fixture()
    contexts["source_record"] = np.arange(len(contexts)).astype(str)
    contexts["original_id"] = contexts.gene_id
    contexts["mapping_status"] = "mapped"
    extra = pd.DataFrame([dict(context_id=key, gene_id=gene, mean_expression=value,
        source_id=source, usable=True, role=role, source_record=key+gene, original_id=gene, mapping_status="mapped")
        for key, source, role, values in [("CCLE:HuH-7", "GSE36133", "context_reference", [1., 9.]),
            ("CCLE:HepG2", "GSE36133", "context_reference", [9., 1.]),
            ("CTRL", "GSE229650", "external_validation", [999., 0.])]
        for gene, value in zip(["1", "2"], values)])
    contexts = pd.concat([contexts, extra], ignore_index=True)
    data = tmp_path / "data"
    data.mkdir()
    contexts.to_parquet(data / "gene_context.parquet", index=False)
    registry.to_parquet(data / "context_registry.parquet", index=False)
    pd.DataFrame(dict(gene_id=["1", "2", "3"], gene_symbol=["A", "B", "C"],
        type_of_gene=["protein-coding"] * 3)).to_parquet(data / "catalog.parquet", index=False)
    pd.DataFrame(dict(node_index=[0, 1, 2], node_type=["gene"] * 3, node_id=["1", "2", "3"])).to_parquet(data / "node_map.parquet", index=False)
    save_npz(data / "A_gene_gene.npz", csr_matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]]))
    pd.DataFrame(dict(gene_id=["1", "2", "3"], query=["lipid"] * 3, method=["C0_original_data"] * 3,
        score=[2., 1., 0.])).to_parquet(data / "ranks.parquet", index=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(methods=list(METHODS), processed="processed", output="output",
        catalog="data/catalog.parquet", graph="data", data_processed="data", rankings="data/ranks.parquet",
        queries=["lipid"], evaluation_contexts=["HuH7", "HepG2", "endothelial"],
        context=dict(degree_bins=5, minimum_hepatocytes_per_donor=20, minimum_donors=2, weight=.2))), encoding="utf-8")
    original = pd.read_parquet
    paths = []

    def tracked_read(path: Path, *args: object, **kwargs: object) -> pd.DataFrame:
        paths.append(str(path))
        assert "functional" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", tracked_read)
    cycle = ContextEffectCycle(tmp_path, config)
    cycle.predictions()
    frozen = json.loads((tmp_path / "output/predictions_frozen.json").read_text())
    verify_hashes(tmp_path, frozen["outputs"])
    assert not frozen["outcomes_used_to_fit"] and not frozen["same_study_controls_used"]
    feature = original(tmp_path / "processed/context_features.parquet")
    assert feature.expression_value_HuH7.tolist()[:2] == [1., 9.]
    assert pd.isna(feature.expression_value_HuH7.iloc[2])
    assert not any("functional" in path for path in paths)
    predictions = original(tmp_path / "processed/predictions/lipid_HuH7.parquet")
    assert len(predictions) == 3 * 8
    assert not predictions.outcomes_used_to_fit.any()
