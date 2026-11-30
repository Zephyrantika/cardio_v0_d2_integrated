"""Observed NHANES measurements for a descriptive, outcome-separated input audit.

No disease prediction, abnormality thresholds, phenotype weights or graph fits
are estimated here. Raw files remain immutable; every person is accounted for.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


COMPONENT_COLUMNS = {
    "DEMO": ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDSTATR", "RIDEXPRG",
             "SDMVSTRA", "SDMVPSU", "WTMEC2YR", "SIAPROXY"],
    "TRIGLY": ["SEQN", "WTSAF2YR", "LBDLDL", "LBDLDLSI", "LBXTR", "LBDTRSI"],
    "BIOPRO": ["SEQN", "LBXSUA", "LBDSUASI", "LBXSCR", "LBDSCRSI"],
    "HSCRP": ["SEQN", "LBXHSCRP", "LBDHRPLC"],
    "FASTQX": ["SEQN", "PHAFSTHR", "PHAFSTMN", "PHDSESN"],
    "BPQ": ["SEQN", "BPQ080", "BPQ060", "BPQ090D", "BPQ100D", "BPQ020", "BPQ040A", "BPQ050A"],
    "MCQ": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"],
    "BMX": ["SEQN", "BMXBMI"],
}
FEATURES = {
    "ldl_c": ("LBDLDL", "LBDLDLSI", "mg/dL", "mmol/L", "HP:0003141", "TRIGLY"),
    "uric_acid": ("LBXSUA", "LBDSUASI", "mg/dL", "umol/L", "HP:0002149", "BIOPRO"),
    "hs_crp": ("LBXHSCRP", None, "mg/L", None, "HP:0011227", "HSCRP"),
}
LAB_COLUMNS = [item[0] for item in FEATURES.values()]
QUESTIONNAIRES = ["BPQ080", "BPQ060", "BPQ090D", "BPQ100D", "BPQ020", "BPQ040A", "BPQ050A",
                  "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]


def restore_source_zeros(values: np.ndarray, source_zero: np.ndarray) -> np.ndarray:
    """Restore only zeros proven by eight zero IBM bytes, never a tolerance rule.

    pandas 3.0.5's XPORT conversion maps an all-zero word to 2**-260.
    Without this repair WTSAF2YR=0 would erroneously pass a >0 filter.
    """
    result = np.asarray(values, dtype=float).copy()
    if result.shape != source_zero.shape:
        raise ValueError("Source-zero mask shape mismatch")
    unexpected = source_zero & ~((result == 0) | (result == 2.**-260))
    if unexpected.any():
        raise ValueError("Unexpected decoding of an all-zero IBM word")
    result[source_zero] = 0.
    return result


def read_numeric_xpt(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read this release's numeric eight-byte XPT fields and audit source zeros."""
    with pd.read_sas(path, format="xport", iterator=True) as reader:
        fields = reader.fields
        if any(f["ntype"] != "numeric" or f["field_length"] != 8 for f in fields):
            raise ValueError("This bounded NHANES reader requires numeric eight-byte fields")
        record_start, record_length, nobs = reader.record_start, reader.record_length, reader.nobs
        frame = reader.read()
    raw = path.read_bytes()[record_start:record_start + nobs * record_length]
    words = np.frombuffer(raw, dtype=np.uint8).reshape(nobs, record_length)
    audit = []
    for field in fields:
        name, offset = field["name"].decode("ascii"), field["npos"]
        source_zero = np.all(words[:, offset:offset + 8] == 0, axis=1)
        before = frame[name].to_numpy()
        frame[name] = restore_source_zeros(before, source_zero)
        audit.append({"file": path.name, "variable": name, "input_rows": nobs,
            "output_rows": len(frame), "removed_rows": 0, "unresolved_identifiers": 0,
            "source_zero_words": int(source_zero.sum()),
            "pandas_nonzero_zero_repairs": int((source_zero & (before != 0)).sum())})
    return frame, pd.DataFrame(audit)


def normalize_participant_keys(frame: pd.DataFrame, component: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit malformed participant keys; reject ambiguous duplicate joins."""
    values = pd.to_numeric(frame["SEQN"], errors="coerce")
    valid = np.isfinite(values) & values.gt(0) & values.eq(np.floor(values)) & values.lt(2**53)
    invalid = frame.loc[~valid, ["SEQN"]].copy()
    invalid["source_row"] = np.flatnonzero(~valid)
    invalid["component"] = component
    invalid["reason"] = "malformed_participant_key"
    clean = frame.loc[valid].copy()
    clean["SEQN"] = values.loc[valid].astype("int64")
    if clean.SEQN.duplicated().any():
        duplicates = clean.loc[clean.SEQN.duplicated(keep=False), "SEQN"].tolist()
        raise ValueError(f"Duplicate participant keys in {component}: {duplicates[:10]}")
    return clean, invalid


def merge_components(tables: dict[str, pd.DataFrame], cycle: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One-to-one DEMO-anchored merge with complete component/identifier accounting."""
    normalized, audits, counts = {}, [], []
    for component, required in COMPONENT_COLUMNS.items():
        source = tables[component]
        missing = set(required) - set(source.columns)
        if missing:
            raise ValueError(f"Missing {component} variables: {sorted(missing)}")
        normalized[component], invalid = normalize_participant_keys(source, component)
        audits.append(invalid)
    demo = normalized["DEMO"][COMPONENT_COLUMNS["DEMO"]].copy()
    demo_ids = set(demo.SEQN)
    demo["present_DEMO"] = True
    for component, required in COMPONENT_COLUMNS.items():
        source = normalized[component]
        orphan = source.loc[~source.SEQN.isin(demo_ids), ["SEQN"]].copy()
        orphan["component"], orphan["reason"] = component, "component_key_absent_from_DEMO"
        orphan["source_row"] = orphan.index
        audits.append(orphan)
        matched = source.SEQN.isin(demo_ids)
        counts.append({"cycle": cycle, "component": component, "input_rows": len(tables[component]),
            "valid_key_rows": len(source), "output_matched_rows": int(matched.sum()),
            "removed_rows": len(tables[component]) - int(matched.sum()),
            "unresolved_identifiers": len(tables[component]) - int(matched.sum()),
            "demo_without_component": len(demo) - int(matched.sum()),
            "selected_columns": len(required), "archived_source_columns": len(tables[component].columns)})
        if component != "DEMO":
            selection = source[required].copy()
            selection["present_" + component] = True
            demo = demo.merge(selection, on="SEQN", how="left", validate="one_to_one")
            demo["present_" + component] = demo["present_" + component].fillna(False).astype(bool)
    demo.insert(0, "cycle", cycle)
    demo.insert(1, "participant_id", cycle + ":" + demo.SEQN.astype(str))
    identifiers = pd.concat(audits, ignore_index=True)
    identifiers["cycle"] = cycle
    return demo, pd.DataFrame(counts), identifiers


def questionnaire_status(values: pd.Series) -> pd.Series:
    """Separate explicit no, refused, unknown and missing/skip responses."""
    status = values.map({1.: "yes", 2.: "no", 7.: "refused", 9.: "dont_know"}).astype("string")
    return status.mask(values.isna(), "missing_or_skipped").fillna("unexpected_code")


def annotate_cohorts(frame: pd.DataFrame) -> pd.DataFrame:
    """Retain all persons and define the frozen adult/fasting/complete-case masks."""
    out = frame.copy()
    eligible_pregnancy = out.RIAGENDR.eq(2) & out.RIDAGEYR.between(20, 44)
    out["pregnancy_status"] = out.RIDEXPRG.map({1.: "known_pregnant", 2.: "confirmed_not_pregnant", 3.: "cannot_ascertain"}).astype("string")
    out["pregnancy_status"] = out.pregnancy_status.fillna("outside_public_reporting_range")
    out.loc[eligible_pregnancy & out.RIDEXPRG.isna(), "pregnancy_status"] = "unknown_missing_in_reporting_range"
    out["pregnancy_unresolved_in_reporting_range"] = eligible_pregnancy & ~out.RIDEXPRG.isin([1, 2])
    out["adult"] = out.RIDAGEYR.ge(20)
    out["adult_examined"] = out.adult & out.RIDSTATR.eq(2)
    out["adult_no_known_pregnancy"] = out.adult_examined & ~out.RIDEXPRG.eq(1)
    out["positive_fasting_weight"] = np.isfinite(out.WTSAF2YR) & out.WTSAF2YR.gt(0)
    out["fasting_hours"] = out.PHAFSTHR + out.PHAFSTMN / 60
    out["documented_8_to_lt24h_fast"] = out.fasting_hours.between(8, 24, inclusive="left")
    out["morning_session"] = out.PHDSESN.eq(0)
    out["adult_fasting_eligible"] = out.adult_no_known_pregnancy & out.positive_fasting_weight
    for feature, spec in FEATURES.items():
        out["observed_" + feature] = out[spec[0]].notna()
    out["triple_complete"] = out.adult_fasting_eligible & out[LAB_COLUMNS].notna().all(axis=1)
    out["WTSAF4YR_descriptive"] = out.WTSAF2YR / 2
    # Mutually exclusive first failure accounts for every source participant.
    conditions = [~out.adult, ~out.RIDSTATR.eq(2), out.RIDEXPRG.eq(1),
                  ~out.positive_fasting_weight, ~out[LAB_COLUMNS].notna().all(axis=1)]
    out["first_exclusion_reason"] = np.select(conditions,
        ["under20_or_age_missing", "not_examined", "known_pregnancy", "no_positive_fasting_weight", "incomplete_three_labs"],
        default="included_triple_complete")
    for variable in QUESTIONNAIRES:
        out[variable + "_status"] = questionnaire_status(out[variable])
    out["cholesterol_medication_status"] = out.BPQ100D_status.copy()
    skipped = out.BPQ100D.isna()
    out.loc[skipped & out.BPQ090D.eq(2), "cholesterol_medication_status"] = "skipped_no_advice_reported_not_confirmed_no_use"
    out.loc[skipped & out.BPQ060.eq(2), "cholesterol_medication_status"] = "skipped_no_prior_cholesterol_check_not_confirmed_no_use"
    return out


def harmonize_laboratories(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the official 2017 scale without overwriting source measurements."""
    out = frame.copy()
    old = out.cycle.eq("2015-2016")
    if not out.cycle.isin(["2015-2016", "2017-2018"]).all():
        raise ValueError("Unsupported NHANES laboratory cycle")
    out["ldl_c_2017_mg_dl"] = out.LBDLDL
    out["uric_acid_2017_mg_dl"] = out.LBXSUA.where(~old, 1.073 * out.LBXSUA - .2495)
    out["uric_acid_2017_umol_l"] = out.uric_acid_2017_mg_dl * 59.48
    supported = old & out.LBXHSCRP.le(23)
    out["hs_crp_2017_mg_l"] = out.LBXHSCRP.where(~old)
    out.loc[supported, "hs_crp_2017_mg_l"] = .8695 * out.loc[supported, "LBXHSCRP"] + .2954
    out["hs_crp_harmonization_status"] = np.select(
        [out.LBXHSCRP.isna(), supported, old & out.LBXHSCRP.gt(23)],
        ["missing_no_imputation", "official_forward_conversion", "above_23_no_supported_conversion"],
        default="native_2017_scale")
    # Conservative common analysis window is an implementation choice, not a
    # diagnostic threshold or proof that missing high values are random.
    out["hs_crp_common_support"] = out.hs_crp_2017_mg_l.le(20)
    out["triple_harmonized_available"] = out.triple_complete & out.hs_crp_2017_mg_l.notna()
    out["triple_common_support"] = out.triple_complete & out.hs_crp_common_support
    return out


def measurements_long(frame: pd.DataFrame) -> pd.DataFrame:
    """Export all fasting eligible measurements, including missing entries.

    HPO IDs describe candidate semantic mappings only: observation of a normal
    value must not assert the corresponding elevated phenotype.
    """
    tables = []
    eligible = frame.loc[frame.adult_fasting_eligible]
    harmonized = {"ldl_c": "ldl_c_2017_mg_dl", "uric_acid": "uric_acid_2017_mg_dl", "hs_crp": "hs_crp_2017_mg_l"}
    for feature, (variable, si, unit, si_unit, hpo, component) in FEATURES.items():
        table = eligible[["cycle", "participant_id", "SEQN", "WTSAF2YR", "WTSAF4YR_descriptive", "SDMVSTRA", "SDMVPSU",
                          "triple_complete", "triple_common_support"]].copy()
        table["feature"], table["source_variable"], table["source_component"] = feature, variable, component
        table["source_file"] = component + "_" + table.cycle.map({"2015-2016": "I", "2017-2018": "J"}) + ".xpt"
        table["value_raw"], table["unit"] = eligible[variable], unit
        table["value_si_published"] = eligible[si] if si else np.nan
        table["unit_si_published"] = si_unit or "not_applicable"
        table["value_2017_scale"] = eligible[harmonized[feature]]
        table["observation_status"] = np.where(eligible[variable].notna(), "observed", "missing_no_imputation")
        table["hpo_candidate_id"], table["hpo_asserted"] = hpo, False
        table["clinical_calibration_approved"], table["used_by_models"] = False, False
        table["hpo_weight"] = np.nan
        table["detection_comment"] = eligible.LBDHRPLC if feature == "hs_crp" else np.nan
        table["below_detection_limit"] = eligible.LBDHRPLC.eq(1) if feature == "hs_crp" else False
        table.loc[table.below_detection_limit & table.value_raw.notna(), "observation_status"] = "CDC_below_LLOD_fill_left_censored"
        table["harmonization_status"] = eligible.hs_crp_harmonization_status if feature == "hs_crp" else np.where(
            eligible[variable].isna(), "missing_no_imputation", np.where(
                eligible.cycle.eq("2015-2016") & (feature == "uric_acid"), "official_forward_conversion", "unchanged_source_scale"))
        tables.append(table)
    return pd.concat(tables, ignore_index=True).sort_values(["cycle", "SEQN", "feature"]).reset_index(drop=True)


def descriptive_summary(values: pd.Series, weights: pd.Series) -> dict[str, Any]:
    """Descriptive finite-value summary; no survey variance or inference."""
    valid = np.isfinite(values) & np.isfinite(weights) & weights.gt(0)
    x, w = values.loc[valid].to_numpy(float), weights.loc[valid].to_numpy(float)
    if not len(x):
        return {"n": 0, "mean": None, "median_unweighted": None, "weighted_mean": None,
                "sum_weights": 0., "weight_kish_diagnostic": None}
    return {"n": len(x), "mean": float(x.mean()), "median_unweighted": float(np.median(x)),
        "weighted_mean": float(np.average(x, weights=w)), "sum_weights": float(w.sum()),
        "weight_kish_diagnostic": float(w.sum()**2 / np.dot(w, w))}


def audit_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create attrition, missingness/intersection, context and laboratory audits."""
    attrition, coverage, missingness, summaries, context, units = [], [], [], [], [], []
    groups = [(cycle, part) for cycle, part in frame.groupby("cycle", sort=True)] + [("combined", frame)]
    for cycle, part in groups:
        previous = len(part)
        for stage in ["all_DEMO", "adult", "adult_examined", "adult_no_known_pregnancy", "adult_fasting_eligible", "triple_complete",
                      "triple_harmonized_available", "triple_common_support"]:
            n = len(part) if stage == "all_DEMO" else int(part[stage].sum())
            attrition.append({"cycle": cycle, "stage": stage, "input_rows": previous, "output_rows": n,
                "removed_rows": previous - n, "unresolved_identifiers": 0})
            previous = n
        for denominator in ["adult_no_known_pregnancy", "adult_fasting_eligible"]:
            population = part.loc[part[denominator]]
            for size in [1, 2, 3]:
                for features in combinations(FEATURES, size):
                    available = population[[FEATURES[f][0] for f in features]].notna().all(axis=1)
                    coverage.append({"cycle": cycle, "denominator": denominator, "features": "+".join(features),
                        "population_n": len(population), "joint_observed_n": int(available.sum()),
                        "fraction": float(available.mean()) if len(population) else None})
            pattern = population[LAB_COLUMNS].notna().astype(int).astype(str).agg("".join, axis=1)
            for code in [f"{i:03b}" for i in range(8)]:
                missingness.append({"cycle": cycle, "denominator": denominator, "observed_LDL_urate_CRP": code,
                    "n": int(pattern.eq(code).sum()), "denominator_n": len(population)})
        for scope in ["triple_complete", "triple_common_support"]:
            population = part.loc[part[scope]]
            weight = population.WTSAF4YR_descriptive if cycle == "combined" else population.WTSAF2YR
            for feature, (raw, _, unit, _, _, _) in FEATURES.items():
                aligned = {"ldl_c": "ldl_c_2017_mg_dl", "uric_acid": "uric_acid_2017_mg_dl", "hs_crp": "hs_crp_2017_mg_l"}[feature]
                for scale, variable in [("source_raw", raw), ("2017_instrument", aligned)]:
                    summaries.append({"cycle": cycle, "scope": scope, "feature": feature, "scale": scale, "unit": unit,
                        "weight_variable": "WTSAF4YR_descriptive" if cycle == "combined" else "WTSAF2YR",
                        "survey_CI_computed": False, **descriptive_summary(population[variable], weight)})
        # Context describes complete-case selection, with explicit missing groups.
        for scope in ["adult_no_known_pregnancy", "adult_fasting_eligible", "triple_complete", "fasting_incomplete"]:
            mask = part.adult_fasting_eligible & ~part.triple_complete if scope == "fasting_incomplete" else part[scope]
            population = part.loc[mask]
            for variable in ["RIDAGEYR", "BMXBMI", "LBXSCR"]:
                observed = population[variable].dropna()
                context.append({"cycle": cycle, "scope": scope, "variable": variable, "category": "unweighted_numeric",
                    "n": len(observed), "denominator_n": len(population), "missing_n": int(population[variable].isna().sum()),
                    "mean_raw_within_cycle_only": float(observed.mean()) if len(observed) and (variable != "LBXSCR" or cycle != "combined") else None})
            for variable in ["RIAGENDR", "pregnancy_status", "cholesterol_medication_status", "MCQ160C_status", "MCQ160D_status", "MCQ160E_status"]:
                for category, n in population[variable].fillna("missing").astype(str).value_counts().items():
                    context.append({"cycle": cycle, "scope": scope, "variable": variable, "category": category,
                        "n": int(n), "denominator_n": len(population), "missing_n": None, "mean_raw_within_cycle_only": None})
        if cycle != "combined":
            for feature, raw, si, factor, tolerance in [("ldl_c", "LBDLDL", "LBDLDLSI", .02586, .00051),
                                                       ("uric_acid", "LBXSUA", "LBDSUASI", 59.48, .051)]:
                pair = part[raw].notna() & part[si].notna()
                error = (part.loc[pair, si] - part.loc[pair, raw] * factor).abs()
                units.append({"cycle": cycle, "feature": feature, "paired_n": int(pair.sum()),
                    "one_sided_missing_n": int((part[raw].notna() ^ part[si].notna()).sum()),
                    "conversion_factor": factor, "rounding_tolerance": tolerance,
                    "maximum_absolute_error": float(error.max()), "outside_tolerance_n": int(error.gt(tolerance).sum())})
    return {"attrition": pd.DataFrame(attrition), "coverage": pd.DataFrame(coverage), "missingness_patterns": pd.DataFrame(missingness),
            "descriptive_laboratories": pd.DataFrame(summaries), "selection_context": pd.DataFrame(context), "unit_audit": pd.DataFrame(units)}
