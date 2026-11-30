"""Explicitly calibrated measurements as continuous phenotype constraints.

No diagnostic thresholds or approved clinical mappings are supplied here.
Calibration records require an external reviewer, population and reference.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from typing import Any

import pandas as pd

from cardio_mechanism_system.query import CLINICAL_UNITS, PhenotypeQuery, normalize_query


def clinical_calibration_template() -> dict[str, Any]:
    """Return disabled semantic candidates; all numerical calibration is absent."""
    candidates = [("ldl_c", "mmol/L", "HP:0003141"),
                  ("uric_acid", "umol/L", "HP:0002149"),
                  ("hs_crp", "mg/L", "HP:0011227")]
    return {"schema_version": 1, "status": "unreviewed_template_not_clinical_guidance",
        "rules": [{"feature": feature, "unit": unit, "hpo_id": term, "direction": "above",
            "center": None, "scale": None, "weight_cap": None, "approved": False,
            "reviewer": "", "reference_id": "", "population": ""} for feature, unit, term in candidates]}


def calibrate_clinical_query(
    payload: dict[str, Any], calibration: dict[str, Any], hpo_nodes: pd.DataFrame,
    node_map: pd.DataFrame,
) -> tuple[PhenotypeQuery, pd.DataFrame, dict[str, Any]]:
    """Map positive standardized excess through capped log1p, then normalize HPOs.

    Each approved rule defines its own units and applicable population. The
    caller must select a suitable reviewed calibration; no automatic unit
    conversion, missing-value imputation, or pending-rule activation occurs.
    Repeated observations of one feature require upstream selection.
    """
    if calibration.get("schema_version") != 1 or not isinstance(calibration.get("rules"), list):
        raise ValueError("Calibration schema_version=1 with rules required")
    original, _, _ = normalize_query(payload, hpo_nodes, node_map)
    if original.phenotypes.empty:
        raise ValueError("No valid base phenotype available")
    rules = {}
    known = hpo_nodes.set_index("hpo_id")
    graph_terms = set(node_map.loc[node_map.node_type.eq("phenotype"), "node_id"])
    for rule in calibration["rules"]:
        if not isinstance(rule.get("approved"), bool):
            raise ValueError("Calibration approval must be an explicit boolean")
        if rule["approved"] is not True:
            continue
        feature = str(rule["feature"])
        if feature in rules:
            raise ValueError("Multiple approved rules for one feature")
        if feature not in CLINICAL_UNITS or rule.get("unit") not in CLINICAL_UNITS[feature]:
            raise ValueError("Unsupported clinical feature or calibration unit")
        if not all(str(rule.get(key, "")).strip() for key in ("reviewer", "reference_id", "population", "unit")):
            raise ValueError("Approved rule requires reviewer, reference, population and units")
        term = str(rule["hpo_id"])
        if term not in known.index or term not in graph_terms or bool(known.loc[term, "is_obsolete"]):
            raise ValueError("Approved clinical HPO must be current and in the graph")
        try:
            values = [float(rule[k]) for k in ("center", "scale", "weight_cap")]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Approved rule requires numerical calibration") from exc
        if not all(math.isfinite(v) for v in values) or values[1] <= 0 or values[2] <= 0:
            raise ValueError("Calibration requires finite center, positive scale and weight cap")
        if rule["direction"] not in {"above", "below"}:
            raise ValueError("Unknown monotone calibration direction")
        rules[feature] = rule
    updated = deepcopy(payload)
    updated["phenotypes"] = [{"id": row.hpo_id, "weight": float(row.weight), "source": "base_query"}
                              for row in original.phenotypes.itertuples(index=False)]
    base_weights = original.phenotypes.set_index("hpo_id").weight.to_dict()
    audit, seen, activated = [], set(), set()
    for row in original.measurements.itertuples(index=False):
        if row.feature in seen:
            raise ValueError("Repeated measurement feature requires explicit upstream selection")
        seen.add(row.feature)
        rule = rules.get(row.feature)
        weight, term, status = 0., "", "no_approved_calibration"
        if rule is not None:
            if row.unit != rule["unit"]:
                raise ValueError(f"Measurement/calibration unit mismatch: {row.feature}")
            direction = 1. if rule["direction"] == "above" else -1.
            excess = max(0., direction * (row.value - float(rule["center"])) / float(rule["scale"]))
            weight = min(float(rule["weight_cap"]), math.log1p(excess))
            term = rule["hpo_id"]
            status = "no_positive_excess" if weight == 0 else "below_existing_base_weight"
            if weight > float(base_weights.get(term, 0)):
                updated["phenotypes"].append({"id": term, "weight": weight,
                    "source": "approved_calibration:" + str(rule["reference_id"])})
                activated.add(row.feature)
                status = "activated_continuous_constraint"
        audit.append({"feature": row.feature, "unit": row.unit, "hpo_id": term,
            "derived_weight": weight, "status": status, "used_by_models": row.feature in activated})
    for feature in sorted(set(rules) - seen):
        audit.append({"feature": feature, "unit": rules[feature]["unit"], "hpo_id": rules[feature]["hpo_id"],
            "derived_weight": 0., "status": "missing_measurement_no_imputation", "used_by_models": False})
    result, normalization_audit, _ = normalize_query(updated, hpo_nodes, node_map)
    if result.phenotypes.empty:
        raise ValueError("No valid phenotype remained after clinical calibration")
    if not normalization_audit.empty and normalization_audit.reason.isin(
            ["unknown_hpo", "not_in_graph", "obsolete_without_unique_replacement"]).any():
        raise ValueError("Calibrated HPO normalization rejected a term")
    measurements = result.measurements.copy()
    measurements["used_by_models"] = measurements.feature.isin(activated)
    result = replace(result, measurements=measurements)
    frame = pd.DataFrame(audit, columns=["feature", "unit", "hpo_id", "derived_weight", "status", "used_by_models"])
    return result, frame, {"input_measurements": len(original.measurements),
        "output_measurements": len(measurements), "removed_measurements": 0,
        "activated_measurements": len(activated), "unresolved_identifiers": 0,
        "approved_rule_count": len(rules), "missing_approved_rule_measurements": len(set(rules) - seen),
        "hpo_set_changed": set(original.hpo_ids) != set(result.hpo_ids),
        "hiphive_uses_continuous_weights": False,
        "seed_effect_requires_propagation_check": True,
        "clinical_validity_established": False}


def require_matching_hiphive_terms(query: PhenotypeQuery, frozen_hpo_ids: list[str]) -> None:
    """Refuse reuse of official scores when calibration changes the HPO term set."""
    if set(query.hpo_ids) != set(frozen_hpo_ids):
        raise ValueError("HPO set changed: official HiPhive scores must be recomputed")
