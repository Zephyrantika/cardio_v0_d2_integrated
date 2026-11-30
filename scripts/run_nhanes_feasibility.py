"""Prepare public continuous measurements and a complete NHANES feasibility audit."""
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

from cardio_mechanism_system.io import configure_logger, file_hash, runtime_versions, write_json
from cardio_mechanism_system.nhanes_feasibility import (
    FEATURES, QUESTIONNAIRES, annotate_cohorts, audit_tables, harmonize_laboratories,
    measurements_long, merge_components, read_numeric_xpt,
)

ROOT = Path(__file__).resolve().parents[1]


def document_text(path: Path) -> str:
    """Normalize an archived official HTML document for equation crosschecks."""
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", path.read_text(encoding="utf-8-sig"))).split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/nhanes_feasibility.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw, data, out = [ROOT / config[k] for k in ("raw", "processed", "output")]
    if (out / "completion_manifest.json").exists():
        raise FileExistsError("Completed run is sealed; use a new run identifier")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    if file_hash(args.config) != protocol["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    # The policy was frozen before individual data; record the subsequently
    # resolved official analyte equation without modifying the frozen policy.
    biopro = document_text(raw / "BIOPRO_J.htm")
    urate = biopro[biopro.index("LBXSUA (mg/dL)"):]
    if not all(token in urate[:900] for token in ["1.073", "0.2495", "Non-weighted Deming"]):
        raise ValueError("Official uric acid bridging row not confirmed")
    crp = document_text(raw / "HSCRP_J.htm")
    if not all(token in crp for token in ["0.8695", "0.2954", "23 mg/L", "20 mg/L"]):
        raise ValueError("Official hs-CRP conversion and limits not confirmed")
    for suffix in ["I", "J"]:
        if "0.02586" not in document_text(raw / f"TRIGLY_{suffix}.htm"):
            raise ValueError("LDL conversion factor not confirmed")
    data.mkdir(parents=True, exist_ok=True)
    (data / "source_tables").mkdir(exist_ok=True)
    frames, merges, identifiers, decodes, registry = [], [], [], [], []
    logger = configure_logger()
    for cycle in config["cycles"]:
        tables = {}
        for component in config["components"]:
            filename = component + "_" + cycle["suffix"]
            for extension in ["htm", "xpt"]:
                path = raw / (filename + "." + extension)
                receipt = json.loads(path.with_suffix(path.suffix + ".receipt.json").read_text(encoding="utf-8"))
                if file_hash(path) != receipt["sha256"]:
                    raise ValueError("Changed raw file: " + str(path))
                registry.append({"cycle": cycle["label"], "component": component, "file": path.name,
                    "kind": extension, "url": receipt["url"], "sha256": receipt["sha256"],
                    "bytes": receipt["bytes"], "acquired_utc": receipt["acquired_utc"],
                    "role": cycle["role"], "independent_model_validation": False})
            tables[component], decode = read_numeric_xpt(raw / (filename + ".xpt"))
            tables[component].to_parquet(data / "source_tables" / (filename + ".parquet"), index=False)
            decodes.append(decode)
        merged, merge, invalid = merge_components(tables, cycle["label"])
        frames.append(harmonize_laboratories(annotate_cohorts(merged)))
        merges.append(merge)
        identifiers.append(invalid)
        logger.info("stage=nhanes_merge cycle=%s participants=%s", cycle["label"], len(merged))
    people = pd.concat(frames, ignore_index=True)
    if people.participant_id.duplicated().any():
        raise ValueError("Nonunique participant identity")
    # Preserve unexpected codes/values rather than converting them to no/missing.
    issues = []
    for variable in QUESTIONNAIRES:
        for row in people.loc[people[variable + "_status"].eq("unexpected_code"), ["participant_id", variable]].itertuples(index=False, name=None):
            issues.append({"participant_id": row[0], "variable": variable, "value": row[1], "reason": "unexpected_questionnaire_code"})
    for variable in [spec[0] for spec in FEATURES.values()]:
        for row in people.loc[people[variable].notna() & (~np.isfinite(people[variable]) | people[variable].lt(0)), ["participant_id", variable]].itertuples(index=False, name=None):
            issues.append({"participant_id": row[0], "variable": variable, "value": row[1], "reason": "invalid_laboratory_value"})
    for variable, expected in [("documented_8_to_lt24h_fast", True), ("morning_session", True)]:
        for identity in people.loc[people.adult_fasting_eligible & people[variable].ne(expected), "participant_id"]:
            issues.append({"participant_id": identity, "variable": variable, "value": None, "reason": "positive_weight_fasting_metadata_conflict"})
    issue_table = pd.DataFrame(issues, columns=["participant_id", "variable", "value", "reason"])
    tables_out = audit_tables(people)
    measurements = measurements_long(people)
    tables_out.update({"participants_audit": people, "component_join_audit": pd.concat(merges, ignore_index=True),
        "identifier_audit": pd.concat(identifiers, ignore_index=True), "numeric_decoding_audit": pd.concat(decodes, ignore_index=True),
        "source_registry": pd.DataFrame(registry), "data_issues": issue_table, "measurements_long": measurements,
        "triple_complete_measurements": measurements.loc[measurements.triple_complete].reset_index(drop=True),
        "common_support_measurements": measurements.loc[measurements.triple_common_support].reset_index(drop=True)})
    context_columns = ["cycle", "participant_id", "SEQN", "RIDAGEYR", "RIAGENDR", "BMXBMI", "LBXSCR", "LBDSCRSI", "SIAPROXY",
        "pregnancy_status", "pregnancy_unresolved_in_reporting_range", "cholesterol_medication_status", "adult_fasting_eligible", "triple_complete"]
    context_columns += QUESTIONNAIRES + [v + "_status" for v in QUESTIONNAIRES]
    tables_out["questionnaire_context_not_model_input"] = people[context_columns].copy()
    tables_out["participant_exclusions"] = people.loc[~people.triple_complete,
        ["cycle", "participant_id", "SEQN", "first_exclusion_reason", "adult", "adult_examined", "pregnancy_status",
         "positive_fasting_weight", "observed_ldl_c", "observed_uric_acid", "observed_hs_crp"]].copy()
    hpo = pd.read_parquet(ROOT / "data/processed/hpo_nodes.parquet").set_index("hpo_id")
    feature_registry = []
    for feature, (variable, si, unit, si_unit, term, component) in FEATURES.items():
        if term not in hpo.index or bool(hpo.loc[term, "is_obsolete"]):
            raise ValueError("HPO mapping is missing or obsolete: " + term)
        feature_registry.append({"feature": feature, "source_variable": variable, "unit": unit,
            "published_si_variable": si, "published_si_unit": si_unit, "hpo_candidate_id": term,
            "hpo_current": True, "clinical_calibration_approved": False,
            "abnormality_asserted_from_observation_alone": False, "source_component": component})
    tables_out["feature_registry"] = pd.DataFrame(feature_registry)
    for name, table in tables_out.items():
        table.to_parquet(data / (name + ".parquet"), index=False)
    write_json(out / "method_decisions.json", {
        "resolved_utc": datetime.now(timezone.utc).isoformat(), "original_protocol_unchanged": True,
        "urate_forward_2015_to_2017": {"slope": 1.073, "intercept_mg_dl": -.2495,
            "reference": "BIOPRO_J.htm", "reference_sha256": file_hash(raw / "BIOPRO_J.htm"),
            "row": "LBXSUA (mg/dL)", "official_interval_not_specified": True},
        "hs_crp_forward_2015_to_2017": {"slope": .8695, "intercept_mg_l": .2954, "max_2015_mg_l": 23,
            "reference": "HSCRP_J.htm", "reference_sha256": file_hash(raw / "HSCRP_J.htm")},
        "hs_crp_common_window": "2017-scale <=20 mg/L plus supported conversion; conservative descriptive subset, not diagnostic threshold",
        "source_zero_repair": "Only all-zero 8-byte IBM words restored; no near-zero heuristic; pandas 3.0.5 artifact 2**-260 audited per variable",
        "main_population": "age>=20, examined, not known pregnant, WTSAF2YR>0, all three source labs observed",
        "pregnancy_unknown": "retained explicitly as unresolved; retained population is not certified nonpregnant",
        "clinical_mapping": "no thresholds or weights estimated, no HPO abnormality asserted, pending numerical calibration",
        "combined_weights": "WTSAF2YR/2, two equal length cycles, descriptive summaries only",
        "selection_bias": "fasting subsample and complete case nonresponse not corrected beyond supplied survey weights",
        "CI_or_population_prevalence": "not estimated", "held_out_model_test": False,
    })
    write_json(out / "transformation_qc.json", {"raw_files": len(registry), "source_components": len(merges) * 8,
        "all_DEMO_rows": len(people), "adult_fasting_eligible": int(people.adult_fasting_eligible.sum()),
        "triple_complete": int(people.triple_complete.sum()), "triple_common_support": int(people.triple_common_support.sum()),
        "excluded_from_triple": int((~people.triple_complete).sum()), "identifier_issues": len(tables_out["identifier_audit"]),
        "unexpected_data_issues": len(issues), "measurements_exported_including_missing": len(measurements),
        "missing_measurements_preserved": int(measurements.value_raw.isna().sum()), "outcomes_used_as_inputs": 0,
        "clinical_calibration_approved": False, "lab_missing_values_imputed_by_this_project": 0,
        "clinical_data_from_user": False, "public_observed_individual_data": True,
        "tables": {name: {"rows": len(table), "columns": len(table.columns)} for name, table in tables_out.items()},
        "runtime": runtime_versions()})
    if issues or not tables_out["identifier_audit"].empty:
        raise ValueError("Unexpected records require review; see saved identifier/data issue audits")
    if tables_out["unit_audit"].outside_tolerance_n.any():
        raise ValueError("Published SI units exceed expected rounding tolerance")
    if file_hash(ROOT / "outputs/cardio_fusion/fusion_20261027_v1/primary_ranking.parquet") != protocol["historical_ranking_sha256"]:
        raise ValueError("Historical ranking changed")
    write_json(out / "analysis_status.json", {"status": "analyzed_pending_independent_verification",
        "scope": "NHANES public input feasibility", "clinical_prediction_proven": False, "algorithm_improvement_proven": False,
        "ranking_or_graph_changed": False, "new_independent_CAD_truth": 0, "next_step": "research encoding with fixed source-aware protocol"})
    logger.info("stage=nhanes_feasibility status=analyzed people=%s triple=%s", len(people), int(people.triple_complete.sum()))


if __name__ == "__main__":
    main()
