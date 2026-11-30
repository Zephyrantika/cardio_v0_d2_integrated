"""Audited adapters for a fixed-ranker, expanded-background mechanism case."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.data.background_expansion import source_fingerprint

ARMS = ("cohort_legacy", "expanded_legacy", "expanded_complete")


def safe_path(root: Path, relative: str) -> Path:
    """Resolve a portable repository-relative name, rejecting escaping paths."""
    name = Path(relative)
    result = (root / name).resolve()
    if name.is_absolute() or not result.is_relative_to(root.resolve()):
        raise ValueError(f"Nonportable or escaping artifact: {relative}")
    return result


def check_recorded_files(root: Path, expected: dict[str, Any]) -> None:
    """Check pre-existing frozen identities, not newly blessed checksums."""
    for name, identity in expected.items():
        if source_fingerprint(safe_path(root, name)) != identity:
            raise ValueError(f"Frozen artifact changed: {name}")


def audit_case_input(
    payload: dict[str, Any], phenotypes: pd.DataFrame, manifest: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep only the frozen ontology-defining query; never approve pending HPOs."""
    if (
        manifest.get("patient_data_used") is not False
        or manifest.get("clinical_profile_approved") is not False
        or manifest.get("gene_recovery_evaluation_enabled") is not False
        or manifest.get("independent_validation_approved_count") != 0
        or payload.get("clinical_measurements") != []
        or payload.get("disease_id") != manifest.get("disease_id")
        or payload.get("fold") != manifest.get("fold")
    ):
        raise ValueError("Case contract requires explicit re-review, not automatic adoption")
    required = {"hpo_id", "role", "review_status", "active_in_minimal_query", "patient_observed"}
    if not required <= set(phenotypes) or phenotypes.hpo_id.duplicated().any():
        raise ValueError("Missing or duplicated case phenotype decisions")
    for column in ("active_in_minimal_query", "patient_observed"):
        if not pd.api.types.is_bool_dtype(phenotypes[column]) or phenotypes[column].isna().any():
            raise ValueError("Case decisions must be explicit booleans")
    active = phenotypes.loc[phenotypes.active_in_minimal_query]
    requested = payload.get("phenotypes", [])
    ids = [item["id"] for item in requested]
    if (
        not len(active) or len(ids) != len(set(ids)) or set(ids) != set(active.hpo_id)
        or not active.role.eq("defining").all()
        or not active.review_status.eq("ontology_defining_research_only").all()
        or phenotypes.patient_observed.any()
        or any(float(item.get("weight", 0)) != 1. or not item.get("source") for item in requested)
    ):
        raise ValueError("Pending, nondefining, or patient-claimed HPO cannot enter this query")
    audit = phenotypes.copy()
    audit["decision"] = np.where(audit.active_in_minimal_query, "active_research_only", "quarantined")
    audit["used_as_patient_observation"] = False
    return audit, {
        "input_count": len(audit), "output_count": len(active),
        "removed_count": len(audit) - len(active), "unresolved_identifiers": 0,
        "quarantined_count": len(audit) - len(active), "patient_data_used": False,
        "literature_full_text_review_performed": False,
        "independent_validation_available": False,
    }


def restrict_sources(
    phenotypes: pd.DataFrame, genes: pd.DataFrame, allowed: set[str], blocked: set[str],
    hpo_ids: set[str], *, cohort: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply an extra case-family embargo before projection; retain rejected rows."""
    selected, audits, counts = [], [], {}
    scope = (allowed if cohort is None else allowed & cohort) - blocked
    for name, frame, identifier, pattern in (
        ("phenotypes", phenotypes, "hpo_id", r"HP:[0-9]{7}"),
        ("genes", genes, "gene_id", r"[1-9][0-9]*"),
    ):
        if not set(frame.disease_id) <= allowed:
            raise ValueError("Source disease absent from frozen allowed scope")
        if name == "phenotypes" and (
            not frame.evidence_decision.eq("eligible_positive_parent").all()
            or not np.isfinite(frame.frequency_weight).all()
            or frame.frequency_weight.le(0).any()
        ):
            raise ValueError("Unqualified source phenotype")
        reason = pd.Series("", index=frame.index)
        invalid = (
            frame[identifier].isna()
            | ~frame[identifier].astype(str).str.fullmatch(pattern)
            | ~frame.disease_id.astype(str).str.fullmatch(r"MONDO:[0-9]{7}")
        )
        if name == "phenotypes":
            invalid |= ~frame.hpo_id.isin(hpo_ids)
        reason.loc[invalid] = "unresolved_identifier"
        reason.loc[(reason == "") & frame.disease_id.isin(blocked)] = "case_or_fold_embargo"
        reason.loc[(reason == "") & ~frame.disease_id.isin(scope)] = "outside_cohort_scope"
        keep = reason.eq("")
        removed = frame.loc[~keep].copy()
        removed["input_table"] = name
        removed["input_ordinal"] = np.flatnonzero(~keep)
        removed["reason"] = reason.loc[~keep]
        audits.append(removed)
        selected.append(frame.loc[keep].reset_index(drop=True))
        counts[name] = {
            "input_count": len(frame), "output_count": int(keep.sum()),
            "removed_count": int((~keep).sum()),
            "unresolved_identifiers": int(invalid.sum()),
        }
    return (*selected, pd.concat(audits, ignore_index=True, sort=False), counts)


def filter_graph_table(
    table: pd.DataFrame, name: str, keys: list[str], universes: list[set[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit out-of-universe rows and max-deduplicate instead of summing evidence."""
    frame = table.copy()
    weights = frame.get("weight", pd.Series(1., index=frame.index))
    if not np.isfinite(weights).all() or weights.lt(0).any():
        raise ValueError(f"Invalid weights: {name}")
    good = pd.Series(True, index=frame.index)
    for key, universe in zip(keys, universes, strict=True):
        good &= frame[key].notna() & frame[key].astype(str).isin(universe)
    removed = frame.loc[~good].copy()
    removed["reason"] = "outside_graph_universe"
    selected = frame.loc[good].copy()
    if "weight" in selected:
        selected = selected.sort_values("weight", ascending=False, kind="stable")
    duplicate = selected.duplicated(keys)
    repeated = selected.loc[duplicate].copy()
    repeated["reason"] = "duplicate_edge_max_weight"
    selected = selected.loc[~duplicate].sort_values(keys, kind="stable").reset_index(drop=True)
    audit = pd.concat([removed, repeated], ignore_index=True)
    audit["input_table"] = name
    counts = {
        "input_count": len(frame), "output_count": len(selected), "removed_count": len(audit),
        "unresolved_identifiers": int((~good).sum()),
        "duplicate_records": int(duplicate.sum()),
    }
    return selected, audit, counts


def mouse_support_table(
    matches: pd.DataFrame, edges: pd.DataFrame, hpo_ids: tuple[str, ...],
    weights: np.ndarray, candidates: tuple[str, ...],
) -> pd.DataFrame:
    """Keep cross-species matches as a provenance-bearing sidecar, not HPO edges."""
    from phenotype_network_v0.models.evidence_channels import mouse_query_max_scores

    values = mouse_query_max_scores(matches, edges, hpo_ids, weights, candidates)
    result = pd.DataFrame({"gene_id": candidates, "mouse_semantic_support": values})
    result["used_in_primary_ranking"] = False
    result["used_in_mechanism_graph"] = False
    result["independent_validation"] = False
    return result
