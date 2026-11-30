"""Independent arithmetic and missing-evidence safeguards for late fusion."""
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.fusion import background_adjustment, fuse_rankings


def primary() -> pd.DataFrame:
    return pd.DataFrame({"gene_id": ["1", "2", "3", "4"], "score": [1., 1., .2, 0.],
                         "scored": [True, True, True, False], "rank": [1, 2, 3, 4]})


def test_ties_use_average_rank_and_missing_channel_is_not_last_rank() -> None:
    evidence = {"pops": pd.DataFrame({"gene_id": ["3", "4"], "evidence_score": [1., 2.]})}
    frame, qc = fuse_rankings(primary(), evidence, ["hiphive", "pops"], k=60.)
    by_gene = frame.set_index("gene_id")
    assert by_gene.loc["1", "hiphive_tie_rank"] == 1.5
    assert by_gene.loc["2", "hiphive_tie_rank"] == 1.5
    assert by_gene.loc["4", "hiphive_contribution"] == 0
    assert by_gene.loc["4", "pops_contribution"] == pytest.approx(float(Fraction(1, 61)))
    assert by_gene.loc["3", "score"] == pytest.approx(float(Fraction(1, 63) + Fraction(1, 62)))
    assert frame.gene_id.tolist() == ["3", "4", "1", "2"]
    assert qc["channel_counts"]["pops"]["supported_genes"] == 2
    assert not qc["missing_evidence_is_confirmed_negative"]


def test_order_invariant_to_evidence_input_and_original_score_unchanged() -> None:
    table = pd.DataFrame({"gene_id": ["3", "4"], "evidence_score": [1., 1.]})
    a, _ = fuse_rankings(primary(), {"x": table}, ["hiphive", "x"])
    b, _ = fuse_rankings(primary().iloc[::-1], {"x": table.iloc[::-1]}, ["hiphive", "x"])
    assert a.equals(b)
    assert a.set_index("gene_id").hiphive_score.to_dict() == primary().set_index("gene_id").score.to_dict()
    assert a.set_index("gene_id").x_tie_rank.loc["3"] == 1.5


def test_single_channel_keeps_all_unsupported_candidates() -> None:
    table = pd.DataFrame({"gene_id": ["3"], "evidence_score": [-2.]})
    frame, qc = fuse_rankings(primary(), {"pops": table}, ["pops"])
    assert frame.gene_id.tolist() == ["3", "1", "2", "4"]
    assert frame.scored.tolist() == [True, False, False, False]
    assert len(frame) == 4 and qc["removed_candidates"] == 0


@pytest.mark.parametrize("k", [0., -1., float("nan"), float("inf")])
def test_invalid_k_rejected(k: float) -> None:
    with pytest.raises(ValueError):
        fuse_rankings(primary(), {}, ["hiphive"], k=k)


@pytest.mark.parametrize("channels", [[], ["hiphive", "hiphive"], ["unavailable"]])
def test_missing_or_duplicate_channels_fail_without_fallback(channels: list) -> None:
    with pytest.raises(ValueError):
        fuse_rankings(primary(), {}, channels)


@pytest.mark.parametrize("table", [
    pd.DataFrame({"gene_id": ["3", "3"], "evidence_score": [1., 2.]}),
    pd.DataFrame({"gene_id": ["999"], "evidence_score": [1.]}),
    pd.DataFrame({"gene_id": ["3"], "evidence_score": [float("nan")]}),
])
def test_unmapped_duplicate_or_nonfinite_auxiliary_evidence_rejected(table: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        fuse_rankings(primary(), {"pops": table}, ["hiphive", "pops"])


@pytest.mark.parametrize("mutation", ["duplicate", "rank", "nan", "coverage", "numeric"])
def test_invalid_primary_contract_rejected(mutation: str) -> None:
    frame = primary()
    if mutation == "duplicate": frame.loc[1, "gene_id"] = "1"
    if mutation == "rank": frame.loc[1, "rank"] = 1
    if mutation == "nan": frame.loc[1, "score"] = float("nan")
    if mutation == "coverage": frame["scored"] = "false"
    if mutation == "numeric": frame["gene_id"] = [1, 2, 3, 4]
    with pytest.raises(ValueError):
        fuse_rankings(frame, {}, ["hiphive"])


def test_background_tail_and_zero_variance_hand_calculated() -> None:
    samples = np.array([[.4, .25, .35, 0.], [.5, .25, .25, 0.], [.3, .25, .45, 0.]])
    target = np.array([.6, .25, .15, 0.])
    result = background_adjustment(["1", "2", "3", "4"], target, samples).set_index("gene_id")
    assert result.loc["1", "empirical_tail_fraction"] == .25
    assert result.loc["1", "background_mean"] == pytest.approx(.4)
    assert result.loc["1", "z_score"] == pytest.approx(2.)
    assert np.isnan(result.loc["2", "z_score"])
    assert result.loc["2", "z_status"] == "zero_background_variance_equal"
    assert result.loc["4", "rank"] == 4 and not result.loc["4", "target_supported"]


@pytest.mark.parametrize("target,controls", [
    ([1., 0.], [[1., 0.]]), ([2., 0.], [[1., 0.], [1., 0.]]),
    ([1., 0.], [[-1., 2.], [1., 0.]]), ([1., 0.], [[float("nan"), 0.], [1., 0.]]),
])
def test_background_invalid_normalization_fails(target: list, controls: list) -> None:
    with pytest.raises(ValueError):
        background_adjustment(["1", "2"], np.array(target), np.array(controls))
