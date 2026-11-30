"""Independently decode IBM numerics and recount NHANES input/audit exports."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import unescape
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml

from cardio_mechanism_system.io import configure_logger, file_hash, write_json

ROOT = Path(__file__).resolve().parents[1]


def independent_xpt(path: Path) -> pd.DataFrame:
    """Use header layout only from pandas; evaluate IBM floats independently.

    The mantissa/16**exponent evaluation does not invoke pandas' numeric parser
    or the production source-zero restoration helper.
    """
    with pd.read_sas(path, format="xport", iterator=True) as header:
        start, width, n = header.record_start, header.record_length, header.nobs
        fields = header.fields
    payload = path.read_bytes()[start:start + width * n]
    rows = np.frombuffer(payload, dtype=np.uint8).reshape(n, width)
    result = {}
    for field in fields:
        word = rows[:, field["npos"]:field["npos"] + 8].copy()
        packed = word.view(">u8").reshape(-1)
        sign = np.where((packed >> 63) > 0, -1., 1.)
        exponent = ((packed >> 56) & 127).astype(int) - 64
        fraction = (packed & ((1 << 56) - 1)).astype(float) / 2.**56
        value = sign * fraction * np.power(16., exponent)
        special = np.isin(word[:, 0], [46, 95] + list(range(65, 91))) & np.all(word[:, 1:] == 0, axis=1)
        value[special] = np.nan
        result[field["name"].decode("ascii")] = value
    return pd.DataFrame(result)


def codebook_counts(path: Path, variable: str, values: pd.Series) -> bool:
    """Compare official code/range frequencies with independently decoded values."""
    html = path.read_text(encoding="utf-8-sig")
    section = re.split(r'<h3[^>]*id="' + re.escape(variable) + r'"[^>]*>', html, flags=re.I)[1].split("<h3", 1)[0]
    total = 0
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", section, re.S):
        cells = [" ".join(unescape(re.sub(r"<[^>]+>", " ", c)).split()) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(cells) < 4:
            continue
        code, n = cells[0], int(cells[2])
        if code == ".":
            observed = int(values.isna().sum())
        elif " to " in code:
            endpoints = [v.replace(",", "") for v in code.split(" to ")]
            low, high = map(float, endpoints)
            rounding = [.500001 * 10.**(-len(v.split(".")[1])) if "." in v else .500001 for v in endpoints]
            observed = int(values.between(low - rounding[0], high + rounding[1]).sum())
        else:
            observed = int(values.eq(float(code)).sum())
        if observed != n:
            return False
        total += n
    return total == len(values)


def verify(config_path: Path, sealed: bool = False) -> dict:
    """Check counts, source bytes, censoring, sampling design and outcome isolation."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    checks = []

    def check(name: str, condition: bool) -> None:
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"name": name, "passed": True})

    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    check("configuration_frozen", file_hash(config_path) == protocol["config_sha256"])
    check("historical_ranking_preserved", file_hash(ROOT / "outputs/cardio_fusion/fusion_20261027_v1/primary_ranking.parquet") == protocol["historical_ranking_sha256"])
    for receipt_path in raw.glob("*.receipt.json"):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        source = receipt_path.with_name(receipt_path.name.removesuffix(".receipt.json"))
        check("raw_hash_" + source.name, file_hash(source) == receipt["sha256"])
        check("official_source_after_protocol_" + source.name,
            receipt["url"].startswith("https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/") and
            datetime.fromisoformat(receipt["acquired_utc"]) > datetime.fromisoformat(protocol["created_utc"]))
    people = pd.read_parquet(data / "participants_audit.parquet")
    check("participant_keys_unique", not people.participant_id.duplicated().any() and not people[["cycle", "SEQN"]].duplicated().any())
    expected_all = []
    for cycle in config["cycles"]:
        suffix, label = cycle["suffix"], cycle["label"]
        sources = {}
        for component in config["components"]:
            filename = component + "_" + suffix
            source = independent_xpt(raw / (filename + ".xpt"))
            saved = pd.read_parquet(data / "source_tables" / (filename + ".parquet"))
            check("independent_IBM_all_cells_" + filename, source.shape == saved.shape and
                list(source.columns) == list(saved.columns) and np.allclose(source.to_numpy(), saved.to_numpy(), rtol=1e-13, atol=1e-12, equal_nan=True))
            check("source_keys_unique_" + filename, source.SEQN.notna().all() and not source.SEQN.duplicated().any())
            sources[component] = source.set_index("SEQN")
        for component, variables in {"DEMO": ["RIDEXPRG"], "TRIGLY": ["WTSAF2YR", "LBDLDL"],
                "BIOPRO": ["LBXSUA"], "HSCRP": ["LBXHSCRP", "LBDHRPLC"], "FASTQX": ["PHAFSTHR", "PHAFSTMN", "PHDSESN"],
                "MCQ": ["MCQ160C"], "BPQ": ["BPQ100D"]}.items():
            for variable in variables:
                check("official_codebook_frequencies_" + variable + "_" + suffix,
                    codebook_counts(raw / (component + "_" + suffix + ".htm"), variable, sources[component][variable]))
        independent = pd.concat([sources[c] for c in config["components"]], axis=1, join="outer").reindex(sources["DEMO"].index)
        actual = people.loc[people.cycle.eq(label)].set_index("SEQN").reindex(independent.index)
        check("DEMO_anchor_" + suffix, len(actual) == len(sources["DEMO"]) and actual.participant_id.notna().all())
        check("all_selected_source_values_preserved_" + suffix,
            np.allclose(actual[[v for v in actual.columns if v in independent.columns]].to_numpy(float),
                independent[[v for v in actual.columns if v in independent.columns]].to_numpy(float), rtol=1e-13, atol=1e-12, equal_nan=True))
        adult = independent.RIDAGEYR.ge(20)
        examined = adult & independent.RIDSTATR.eq(2)
        base = examined & ~independent.RIDEXPRG.eq(1)
        fasting = base & independent.WTSAF2YR.gt(0)
        triple = fasting & independent[["LBDLDL", "LBXSUA", "LBXHSCRP"]].notna().all(axis=1)
        crp = independent.LBXHSCRP.copy()
        if suffix == "I":
            crp = (crp * .8695 + .2954).where(independent.LBXHSCRP.le(23))
        common = triple & crp.le(20)
        harmonized = triple & crp.notna()
        masks = {"adult": adult, "adult_examined": examined, "adult_no_known_pregnancy": base,
            "adult_fasting_eligible": fasting, "triple_complete": triple, "triple_harmonized_available": harmonized,
            "triple_common_support": common}
        for name, expected in masks.items():
            check("independent_cohort_" + name + "_" + suffix, np.array_equal(actual[name], expected))
        check("positive_weight_requires_documented_fast_" + suffix,
            (independent.loc[fasting, "PHAFSTHR"] + independent.loc[fasting, "PHAFSTMN"] / 60).between(8, 24, inclusive="left").all() and independent.loc[fasting, "PHDSESN"].eq(0).all())
        check("official_CRP_forward_and_no_extrapolation_" + suffix, np.allclose(crp, actual.hs_crp_2017_mg_l, equal_nan=True))
        urate = independent.LBXSUA * 1.073 - .2495 if suffix == "I" else independent.LBXSUA
        check("official_urate_forward_" + suffix, np.allclose(urate, actual.uric_acid_2017_mg_dl, equal_nan=True))
        check("urate_harmonized_SI_" + suffix, np.allclose(urate * 59.48, actual.uric_acid_2017_umol_l, equal_nan=True))
        check("zero_fasting_weights_excluded_" + suffix, not actual.loc[independent.WTSAF2YR.eq(0), "adult_fasting_eligible"].any())
        unknown = independent.RIAGENDR.eq(2) & independent.RIDAGEYR.between(20, 44) & ~independent.RIDEXPRG.isin([1, 2])
        check("unknown_pregnancy_preserved_" + suffix, np.array_equal(actual.pregnancy_unresolved_in_reporting_range, unknown))
        check("medication_skips_never_no_" + suffix, actual.loc[independent.BPQ100D.isna(), "BPQ100D_status"].eq("missing_or_skipped").all())
        check("questionnaire_refused_unknown_preserved_" + suffix,
            actual.loc[independent.MCQ160C.eq(9), "MCQ160C_status"].eq("dont_know").all() and
            actual.loc[independent.MCQ160C.eq(7), "MCQ160C_status"].eq("refused").all())
        llod = .11 if suffix == "I" else .15
        fill = independent.LBXHSCRP.loc[independent.LBDHRPLC.eq(1)]
        check("CDC_censored_CRP_fill_preserved_" + suffix, np.allclose(fill, round(llod / np.sqrt(2), 2), atol=1e-12))
        attrition = pd.read_parquet(data / "attrition.parquet")
        selected = attrition.loc[attrition.cycle.eq(label)].set_index("stage")
        check("attrition_set_arithmetic_" + suffix, all(int(selected.loc[name, "output_rows"]) == int(expected.sum()) for name, expected in masks.items()) and
            int(selected.removed_rows.sum()) + int(selected.iloc[-1].output_rows) == len(independent))
        expected_all.append({"cycle": label, "n": len(independent), "fasting": int(fasting.sum()), "triple": int(triple.sum()), "common": int(common.sum())})
    long = pd.read_parquet(data / "measurements_long.parquet")
    eligible = people.loc[people.adult_fasting_eligible].set_index("participant_id")
    check("measurement_export_cardinality", len(long) == len(eligible) * 3 and not long[["participant_id", "feature"]].duplicated().any())
    check("measurement_participants_exact", set(long.participant_id) == set(eligible.index))
    check("no_questionnaire_or_disease_input", not any(v.startswith(("BPQ", "MCQ")) for v in long.columns))
    check("no_unreviewed_HPO_assertion_or_weight", not long.hpo_asserted.any() and long.hpo_weight.isna().all() and
        not long.used_by_models.any() and not long.clinical_calibration_approved.any())
    for feature, variable in [("ldl_c", "LBDLDL"), ("uric_acid", "LBXSUA"), ("hs_crp", "LBXHSCRP")]:
        exported = long.loc[long.feature.eq(feature)].set_index("participant_id").reindex(eligible.index)
        check("measurement_values_no_imputation_" + feature, np.allclose(exported.value_raw, eligible[variable], equal_nan=True))
        check("survey_design_and_weights_" + feature, all(np.array_equal(exported[v], eligible[v]) for v in ["WTSAF2YR", "SDMVSTRA", "SDMVPSU"]) and np.allclose(exported.WTSAF4YR_descriptive, eligible.WTSAF2YR / 2))
    check("censored_values_explicitly_marked", long.loc[long.below_detection_limit, "observation_status"].eq("CDC_below_LLOD_fill_left_censored").all())
    for filename, flag in [("triple_complete_measurements", "triple_complete"), ("common_support_measurements", "triple_common_support")]:
        selected = pd.read_parquet(data / (filename + ".parquet"))
        check("selected_measurement_export_" + flag, selected.equals(long.loc[long[flag]].reset_index(drop=True)))
    excluded = pd.read_parquet(data / "participant_exclusions.parquet")
    check("all_excluded_participants_recorded", set(excluded.participant_id) == set(people.loc[~people.triple_complete, "participant_id"]))
    check("no_unresolved_ID_or_data_issue", pd.read_parquet(data / "identifier_audit.parquet").empty and pd.read_parquet(data / "data_issues.parquet").empty)
    summary = pd.read_parquet(data / "descriptive_laboratories.parquet")
    for row in summary.itertuples(index=False):
        selected = people if row.cycle == "combined" else people.loc[people.cycle.eq(row.cycle)]
        selected = selected.loc[selected[row.scope]]
        variable = {"ldl_c": "LBDLDL", "uric_acid": "LBXSUA", "hs_crp": "LBXHSCRP"}[row.feature] if row.scale == "source_raw" else {
            "ldl_c": "ldl_c_2017_mg_dl", "uric_acid": "uric_acid_2017_mg_dl", "hs_crp": "hs_crp_2017_mg_l"}[row.feature]
        selected = selected.loc[selected[variable].notna()]
        w = selected.WTSAF2YR.to_numpy() / (2 if row.cycle == "combined" else 1)
        x = selected[variable].to_numpy()
        check("independent_weighted_mean_" + "_".join([row.cycle, row.scope, row.feature, row.scale]),
            row.n == len(x) and np.isclose(row.weighted_mean, np.dot(x, w) / sum(w)) and not row.survey_CI_computed)
    if sealed:
        manifest = json.loads((out / "completion_manifest.json").read_text(encoding="utf-8"))
        for item in manifest["files"]:
            path = ROOT / item["path"]
            check("sealed_hash_" + item["path"], path.exists() and path.stat().st_size == item["bytes"] and file_hash(path) == item["sha256"])
        tests = json.loads((out / "pytest_receipt.json").read_text(encoding="utf-8"))
        check("full_project_tests_passed", tests["exit_code"] == 0 and tests["tests_passed"] >= 886)
    return {"status": "passed", "verified_utc": datetime.now(timezone.utc).isoformat(), "checks_passed": len(checks),
        "sealed_hashes_checked": sealed, "cohorts": expected_all, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/nhanes_feasibility.yaml")
    parser.add_argument("--sealed", action="store_true")
    args = parser.parse_args()
    result = verify(args.config, args.sealed)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    write_json(ROOT / config["output"] / ("verification_sealed.json" if args.sealed else "verification_analysis.json"), result)
    configure_logger().info("stage=nhanes_verification status=passed checks=%s sealed=%s", result["checks_passed"], args.sealed)


if __name__ == "__main__":
    main()
