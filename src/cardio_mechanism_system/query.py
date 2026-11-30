"""Canonical, weighted phenotype queries and a deliberately inactive clinical port."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re

import numpy as np
import pandas as pd

from cardio_mechanism_system.io import audit_frame, transformation_counts

CLINICAL_UNITS = {
    "ldl_c": {"mmol/L", "mg/dL"}, "uric_acid": {"umol/L", "mg/dL"},
    "hs_crp": {"mg/L"},
}


@dataclass(frozen=True)
class PhenotypeQuery:
    """Only deidentified identifiers and phenotype weights reach algorithms."""

    query_id: str
    disease_id: str | None
    fold: int
    phenotypes: pd.DataFrame
    measurements: pd.DataFrame

    @property
    def hpo_ids(self) -> tuple[str, ...]:
        """Return deterministic canonical HPO identifiers."""
        return tuple(self.phenotypes.hpo_id.astype(str))


def normalize_query(
    payload: dict[str, Any], hpo_nodes: pd.DataFrame, node_map: pd.DataFrame,
) -> tuple[PhenotypeQuery, pd.DataFrame, dict[str, Any]]:
    """Replace obsolete terms, audit exclusions, and max-deduplicate weights."""
    allowed = {"query_id", "disease_id", "fold", "phenotypes", "clinical_measurements"}
    if set(payload) - allowed:
        raise ValueError("Unknown query fields (patient names/identifiers are not supported)")
    disease = payload.get("disease_id")
    if disease is not None and not re.fullmatch(r"MONDO:[0-9]{7}", str(disease)):
        raise ValueError("disease_id must be canonical MONDO or omitted")
    query_id = str(payload.get("query_id") or str(disease).replace(":", "_"))
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", query_id) or query_id in {".", ".."}:
        raise ValueError("query_id must be a safe deidentified file identifier")
    fold = payload["fold"]
    if not isinstance(fold, int) or isinstance(fold, bool) or fold < 0:
        raise ValueError("fold must be a nonnegative integer")
    raw = payload.get("phenotypes")
    if not isinstance(raw, list) or not raw:
        raise ValueError("phenotypes must be a nonempty list of {id, weight, source}")
    if hpo_nodes.hpo_id.duplicated().any():
        raise ValueError("HPO ontology table has duplicate identifiers")
    ontology = hpo_nodes.set_index("hpo_id").to_dict("index")
    graph_terms = set(node_map.loc[node_map.node_type.eq("phenotype"), "node_id"].astype(str))
    records, audit = {}, []
    for item in raw:
        original = str(item.get("id", "")) if isinstance(item, dict) else str(item)
        term, reason = original, None
        try:
            if not isinstance(item, dict) or set(item) - {"id", "weight", "source"}:
                raise ValueError("invalid phenotype record")
            weight = float(item.get("weight", 1))
            if not re.fullmatch(r"HP:[0-9]{7}", term) or not np.isfinite(weight) or weight < 0:
                raise ValueError("malformed HPO identifier or weight")
            if weight == 0:
                audit.append(dict(field="hpo_id", original_id=original, resolved_id=term,
                                  reason="zero_weight_excluded"))
                continue
            visited = set()
            while term in ontology and bool(ontology[term].get("is_obsolete", False)):
                if term in visited:
                    reason = "obsolete_without_unique_replacement"
                    break
                visited.add(term)
                replacement = ontology[term].get("replaced_by")
                if not isinstance(replacement, str) or not replacement:
                    reason = "obsolete_without_unique_replacement"
                    break
                term = replacement
            if reason is None:
                reason = "unknown_hpo" if term not in ontology else "not_in_graph" if term not in graph_terms else None
            if reason is None:
                if original != term:
                    audit.append(dict(field="hpo_id", original_id=original, resolved_id=term, reason="obsolete_replaced"))
                if term in records:
                    audit.append(dict(field="hpo_id", original_id=original, resolved_id=term, reason="duplicate_max_weight"))
                    records[term]["weight"] = max(records[term]["weight"], weight)
                    records[term]["original_ids"].append(original)
                    records[term]["sources"].append(str(item.get("source", "user")))
                else:
                    records[term] = {
                        "hpo_id": term, "weight": weight, "original_ids": [original],
                        "hpo_name": str(ontology[term].get("hpo_name", "")),
                        "sources": [str(item.get("source", "user"))],
                    }
        except (ValueError, TypeError):
            reason = "malformed"
        if reason:
            audit.append(dict(field="hpo_id", original_id=original, resolved_id=term, reason=reason))
    phenotypes = pd.DataFrame(
        [records[key] for key in sorted(records)],
        columns=["hpo_id", "hpo_name", "weight", "original_ids", "sources"],
    )
    measurements = []
    clinical_raw = payload.get("clinical_measurements", [])
    if not isinstance(clinical_raw, list):
        raise ValueError("clinical_measurements must be a list")
    for item in clinical_raw:
        if not isinstance(item, dict) or set(item) - {"feature", "value", "unit", "source"}:
            raise ValueError("Measurements allow only feature, value, unit, source")
        feature, unit = item.get("feature"), item.get("unit")
        value = float(item["value"])
        if feature not in CLINICAL_UNITS or unit not in CLINICAL_UNITS[feature] or not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid clinical measurement or unit: {feature}/{unit}")
        measurements.append({"feature": feature, "value": value, "unit": unit,
                             "source": str(item.get("source", "user")), "used_by_models": False})
        audit.append(dict(field="clinical_measurement", original_id=feature, resolved_id="",
                          reason="reserved_not_used_by_models"))
    frame = audit_frame(audit)
    hpo_audit = frame.loc[frame.field.eq("hpo_id")]
    qc = transformation_counts("query_hpo_normalization", len(raw), len(phenotypes), hpo_audit)
    qc["clinical_input_count"] = len(clinical_raw)
    qc["clinical_output_count"] = len(measurements)
    qc["clinical_removed_count"] = 0
    qc["clinical_used_by_models"] = False
    return PhenotypeQuery(
        query_id, disease, fold, phenotypes,
        pd.DataFrame(measurements, columns=["feature", "value", "unit", "source", "used_by_models"]),
    ), frame, qc


def seed_vector(query: PhenotypeQuery, node_map: pd.DataFrame, hpo_ic: pd.DataFrame) -> np.ndarray:
    """Use query weights times training-only IC; reject undefined IC."""
    if query.phenotypes.empty:
        raise ValueError("No valid HPO remained; see query_audit.parquet")
    if hpo_ic.hpo_id.duplicated().any():
        raise ValueError("Duplicate HPO IC")
    ic = hpo_ic.set_index("hpo_id")["ic"]
    indices = node_map.loc[node_map.node_type.eq("phenotype")].set_index("node_id").node_index
    weights = []
    for row in query.phenotypes.itertuples(index=False):
        if row.hpo_id not in ic.index:
            raise ValueError(f"HPO has no training IC: {row.hpo_id}")
        information = float(ic[row.hpo_id])
        if not np.isfinite(information) or information < 0:
            raise ValueError("Invalid training IC")
        weights.append(float(row.weight) * information)
    values = np.asarray(weights)
    if values.sum() == 0:
        values = query.phenotypes.weight.to_numpy(dtype=float)
    result = np.zeros(len(node_map))
    result[indices.loc[list(query.hpo_ids)].to_numpy(dtype=int)] = values / values.sum()
    return result
