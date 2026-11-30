"""Synthetic tests of reference isolation, research semantics and graph input."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cardio_mechanism_system.public_research_signal import (
    FEATURES, HPO, encode_measurements, group_profiles, match_modules,
    ranking_comparison, reference_cdf, representative_profiles, seed_from_profile,
    weighted_midrank_reference,
)
from cardio_mechanism_system.simplified import clamped_diffusion
from phenotype_network_v0.graph.graph_builder import RELATION_BUDGET_KEYS


def measurements_fixture() -> pd.DataFrame:
    records = []
    for cycle in ["2015-2016", "2017-2018"]:
        for i in range(1, 7):
            for j, feature in enumerate(FEATURES):
                records.append({"participant_id": cycle + ":" + str(i), "cycle": cycle, "SEQN": i,
                    "feature": feature, "value_2017_scale": float(i + j), "WTSAF2YR": float(i),
                    "SDMVSTRA": 1, "SDMVPSU": 1, "hpo_candidate_id": HPO[j], "hpo_asserted": False,
                    "clinical_calibration_approved": False, "used_by_models": False})
    return pd.DataFrame(records)


def test_weighted_midrank_pools_ties_without_unweighted_shortcut() -> None:
    reference = weighted_midrank_reference(np.array([1., 1., 2.]), np.array([1., 3., 2.]))
    assert reference.value.tolist() == [1., 2.]
    assert reference.tied_n.tolist() == [2, 1]
    assert reference.cdf.tolist() == pytest.approx([1/3, 5/6])
    with pytest.raises(ValueError, match="positive weights"):
        weighted_midrank_reference(np.array([1.]), np.array([0.]))


def test_monotone_interpolation_ties_clipping_and_missingness() -> None:
    reference = weighted_midrank_reference(np.array([1., 3.]), np.ones(2))
    cdf = reference_cdf(np.array([0., 1., 2., 3., 4., np.nan]), reference)
    assert cdf[:5].tolist() == pytest.approx([0., .25, .5, .75, 1.])
    assert np.isnan(cdf[-1])
    with pytest.raises(ValueError, match="Infinite"):
        reference_cdf(np.array([np.inf]), reference)


def test_comparison_cycle_never_refits_reference_or_reference_signals() -> None:
    source = measurements_fixture()
    encoded, _, reference = encode_measurements(source)
    changed = source.copy()
    changed.loc[changed.cycle.eq("2017-2018"), "value_2017_scale"] *= 100
    other, _, other_reference = encode_measurements(changed)
    assert reference.equals(other_reference)
    assert encoded.loc[encoded.cycle.eq("2015-2016"), "research_signal"].equals(other.loc[other.cycle.eq("2015-2016"), "research_signal"])
    assert other.loc[other.cycle.eq("2017-2018"), "research_signal"].eq(1).all()


def test_proxy_encoding_never_asserts_clinical_abnormality() -> None:
    encoded, people, _ = encode_measurements(measurements_fixture())
    assert encoded.research_reference_encoded.all()
    assert encoded.research_proxy_used_for_network.eq(encoded.research_signal.gt(0)).all()
    assert not encoded.hpo_asserted.any() and not encoded.clinical_calibration_approved.any()
    assert not encoded.used_by_models.any() and not people.clinical_HPO_assertion.any()
    active = people.network_evaluable
    assert np.allclose(people.loc[active, [f + "_proportion" for f in FEATURES]].sum(axis=1), 1.)
    assert people.loc[~active, "active_pattern"].eq("000").all()


def test_missing_duplicate_and_inconsistent_measurements_are_rejected() -> None:
    source = measurements_fixture()
    bad = source.copy()
    bad.loc[0, "value_2017_scale"] = np.nan
    with pytest.raises(ValueError, match="upstream exclusion"):
        encode_measurements(bad)
    with pytest.raises(ValueError, match="Duplicate"):
        encode_measurements(pd.concat([source, source.iloc[:1]], ignore_index=True))
    bad = source.copy()
    bad.loc[0, "WTSAF2YR"] = 99
    with pytest.raises(ValueError, match="Inconsistent participant"):
        encode_measurements(bad)


def test_group_profile_uses_individual_ratios_and_accounts_for_no_signal() -> None:
    _, people, _ = encode_measurements(measurements_fixture())
    profiles, counts = group_profiles(people)
    assert counts.n.sum() == len(people)
    assert len(counts) == 16
    assert not profiles.active_pattern.eq("000").any()
    assert not counts.loc[counts.active_pattern.eq("000"), "network_evaluable"].any()
    for row in profiles.itertuples(index=False):
        assert sum(row.seed_weights) == pytest.approx(1.)
        assert [w > 0 for w in row.seed_weights] == [v == "1" for v in row.active_pattern]


def test_seed_mapping_no_inactive_anchors_and_no_hpo_negative_assertion() -> None:
    vector = seed_from_profile(np.array([.3, 0., .7]), [1, 3, 4], 6)
    assert vector.tolist() == [0., .3, 0., 0., .7, 0.]
    with pytest.raises(ValueError, match="No positive"):
        seed_from_profile(np.zeros(3), [1, 3, 4], 6)


def test_single_seed_intensity_is_lost_by_existing_normalization() -> None:
    graph = csr_matrix(np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]]))
    budget = {}
    relations = {key: csr_matrix((3, 3)) for key in RELATION_BUDGET_KEYS}
    for kind, relation in RELATION_BUDGET_KEYS.values():
        budget.setdefault(kind, {})[relation] = 1.
    for values in budget.values():
        for key in values:
            values[key] /= len(values)
    relations["gene_gene"] = graph
    first = clamped_diffusion(relations, np.array([.1, 0., 0.]), budget)
    second = clamped_diffusion(relations, np.array([1., 0., 0.]), budget)
    assert np.array_equal(first.scores, second.scores)
    assert first.diagnostics["unobserved_hpo_clamped_negative"] is False


def test_extreme_examples_use_inputs_and_deterministic_ties() -> None:
    _, people, _ = encode_measurements(measurements_fixture())
    people[[f + "_proportion" for f in FEATURES]] = 1/3
    examples = representative_profiles(people)
    assert len(examples) == 3
    chosen = people.loc[people.cycle.eq("2015-2016") & people.active_pattern.eq("111")].sort_values("SEQN").iloc[0].participant_id
    assert examples.source_participant_id.eq(chosen).all()
    assert examples.scope.eq("selected_input_extreme_not_typical_patient").all()


def test_module_matching_is_one_to_one_and_retains_unmatched() -> None:
    left = pd.DataFrame({"module_id": ["M1", "M2"], "gene_ids": [["1", "2"], ["1", "3"]]})
    right = pd.DataFrame({"module_id": ["N1"], "gene_ids": [["1", "2"]]})
    match = match_modules(left, right)
    assert match.gene_jaccard.tolist() == [1., 0.]
    assert match.right_module_id.tolist() == ["N1", ""]


def test_ranking_comparison_uses_common_ids_without_labels() -> None:
    a = pd.DataFrame({"gene_id": ["1", "2", "3"], "score": [3., 2., 1.], "rank": [1, 2, 3]})
    b = pd.DataFrame({"gene_id": ["3", "2", "1"], "score": [3., 2., 1.], "rank": [1, 2, 3]})
    result = ranking_comparison(a, b, [1, 2])
    assert result["score_spearman"] == pytest.approx(-1.)
    assert result["top1_overlap"] == 0 and result["top2_jaccard"] == pytest.approx(1/3)
