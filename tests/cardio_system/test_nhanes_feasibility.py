"""Small synthetic checks of public input accounting, missingness and isolation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardio_mechanism_system.nhanes_feasibility import (
    COMPONENT_COLUMNS, annotate_cohorts, audit_tables, descriptive_summary,
    harmonize_laboratories, measurements_long, merge_components,
    normalize_participant_keys, questionnaire_status, restore_source_zeros,
)


def fixture_frame() -> pd.DataFrame:
    frame = pd.DataFrame({"cycle": ["2015-2016"] * 5, "participant_id": [f"I:{i}" for i in range(5)],
        "SEQN": [1, 2, 3, 4, 5], "RIDAGEYR": [40., 50, 30, 40, 60], "RIAGENDR": [2., 1, 2, 2, 1],
        "RIDSTATR": [2.] * 5, "RIDEXPRG": [3., np.nan, 1., 2., np.nan],
        "WTSAF2YR": [10., 0., 5., 20., 30.], "PHAFSTHR": [10.] * 5, "PHAFSTMN": [0.] * 5,
        "PHDSESN": [0.] * 5, "LBDLDL": [100., 110., 120., np.nan, 130.],
        "LBDLDLSI": [2.586, 2.8446, 3.1032, np.nan, 3.3618],
        "LBXSUA": [5.] * 5, "LBDSUASI": [297.4] * 5, "LBXHSCRP": [1., 2., 3., 4., 24.],
        "LBDHRPLC": [0.] * 5, "SDMVSTRA": [100.] * 5, "SDMVPSU": [1.] * 5,
        "BMXBMI": [25.] * 5, "LBXSCR": [1.] * 5})
    for component in ["BPQ080", "BPQ060", "BPQ090D", "BPQ100D", "BPQ020", "BPQ040A", "BPQ050A",
                      "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]:
        frame[component] = np.nan
    return frame


def test_only_byte_confirmed_zero_is_restored() -> None:
    values = np.array([2.**-260, 1e-20, np.nan, 0.])
    result = restore_source_zeros(values, np.array([True, False, False, True]))
    assert result[0] == 0 and result[1] == 1e-20 and np.isnan(result[2])
    assert values[0] != 0
    with pytest.raises(ValueError, match="Unexpected decoding"):
        restore_source_zeros(np.array([1.]), np.array([True]))


def test_invalid_keys_audited_and_duplicate_keys_rejected() -> None:
    clean, audit = normalize_participant_keys(pd.DataFrame({"SEQN": [10., 2.5, np.nan, -1.]}), "DEMO")
    assert clean.SEQN.tolist() == [10] and len(audit) == 3
    assert audit.reason.eq("malformed_participant_key").all()
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_participant_keys(pd.DataFrame({"SEQN": [10., 10.]}), "MCQ")


def test_one_to_one_merge_accounts_for_absence_and_orphans() -> None:
    tables = {c: pd.DataFrame({v: [1., 2.] if v == "SEQN" else [np.nan, np.nan] for v in cols})
              for c, cols in COMPONENT_COLUMNS.items()}
    tables["HSCRP"]["SEQN"] = [1., 9.]
    merged, counts, audit = merge_components(tables, "2015-2016")
    assert len(merged) == 2 and merged.present_HSCRP.tolist() == [True, False]
    assert audit.SEQN.tolist() == [9] and counts.removed_rows.sum() == 1
    assert counts.loc[counts.component.eq("HSCRP"), "demo_without_component"].item() == 1


def test_unknown_and_skipped_responses_are_never_confirmed_no() -> None:
    status = questionnaire_status(pd.Series([1., 2., 7., 9., np.nan, 42.]))
    assert status.tolist() == ["yes", "no", "refused", "dont_know", "missing_or_skipped", "unexpected_code"]
    f = fixture_frame()
    f.loc[0, "BPQ090D"] = 2.
    out = annotate_cohorts(f)
    assert out.loc[0, "cholesterol_medication_status"] == "skipped_no_advice_reported_not_confirmed_no_use"
    assert out.loc[0, "BPQ100D_status"] == "missing_or_skipped"


def test_cohort_masks_preserve_unknown_pregnancy_and_missing_labs() -> None:
    out = annotate_cohorts(fixture_frame())
    assert out.adult_fasting_eligible.tolist() == [True, False, False, True, True]
    assert out.triple_complete.tolist() == [True, False, False, False, True]
    assert out.loc[0, "pregnancy_unresolved_in_reporting_range"]
    assert out.loc[0, "pregnancy_status"] == "cannot_ascertain"
    assert np.isnan(out.loc[3, "LBDLDL"])
    assert out.first_exclusion_reason.tolist() == ["included_triple_complete", "no_positive_fasting_weight", "known_pregnancy", "incomplete_three_labs", "included_triple_complete"]


def test_official_bridge_boundaries_and_raw_values_preserved() -> None:
    f = fixture_frame()
    f["LBXHSCRP"] = [23., 23.01, np.nan, 20., 21.]
    f.loc[3:, "cycle"] = "2017-2018"
    out = harmonize_laboratories(annotate_cohorts(f))
    assert out.LBXHSCRP.equals(f.LBXHSCRP)
    assert out.loc[0, "hs_crp_2017_mg_l"] == pytest.approx(.8695 * 23 + .2954)
    assert np.isnan(out.loc[1, "hs_crp_2017_mg_l"]) and np.isnan(out.loc[2, "hs_crp_2017_mg_l"])
    assert not out.loc[0, "hs_crp_common_support"] and out.loc[3, "hs_crp_common_support"]
    assert not out.loc[4, "hs_crp_common_support"]
    assert out.loc[0, "uric_acid_2017_mg_dl"] == pytest.approx(1.073 * 5 - .2495)
    assert out.loc[3, "uric_acid_2017_mg_dl"] == 5


def test_export_preserves_missingness_without_outcomes_or_phenotype_assertion() -> None:
    f = fixture_frame()
    f.loc[0, "LBDHRPLC"] = 1.
    f.loc[0, "MCQ160C"] = 1.
    out = measurements_long(harmonize_laboratories(annotate_cohorts(f)))
    assert len(out) == 9 and out.value_raw.isna().sum() == 1
    assert not out.hpo_asserted.any() and out.hpo_weight.isna().all()
    assert not out.used_by_models.any() and not out.clinical_calibration_approved.any()
    assert not any(c.startswith(("BPQ", "MCQ")) for c in out.columns)
    assert out.loc[out.feature.eq("hs_crp"), "below_detection_limit"].sum() == 1
    assert out.observation_status.eq("CDC_below_LLOD_fill_left_censored").sum() == 1
    assert out.WTSAF4YR_descriptive.eq(out.WTSAF2YR / 2).all()


def test_weighted_summary_ignores_zero_and_missing_without_CI() -> None:
    result = descriptive_summary(pd.Series([1., 3., 100., np.nan]), pd.Series([1., 3., 0., 5.]))
    assert result["n"] == 2 and result["weighted_mean"] == 2.5
    assert result["weight_kish_diagnostic"] == pytest.approx(1.6)
    assert not any("CI" in c for c in result)


def test_missingness_and_attrition_account_for_every_person() -> None:
    f = harmonize_laboratories(annotate_cohorts(fixture_frame()))
    tables = audit_tables(f)
    a = tables["attrition"].query("cycle == 'combined'")
    assert a.removed_rows.sum() + a.iloc[-1].output_rows == len(f)
    patterns = tables["missingness_patterns"].query("cycle == 'combined' and denominator == 'adult_fasting_eligible'")
    assert patterns.n.sum() == 3
    coverage = tables["coverage"].query("cycle == 'combined' and denominator == 'adult_fasting_eligible' and features == 'ldl_c+uric_acid+hs_crp'")
    assert coverage.joint_observed_n.item() == 2
