"""Metadata-qualified, direction-separated, whole-study functional channels."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


METHODS = ("C0_reference", "C0_expression_reference", "pooled_lookup", "pooled_PPI", "same_cell_lookup", "same_cell_PPI",
           "same_cell_shuffled_PPI", "strict_PPI")


def annotate_cultures(registry: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """Attach source-backed primary-screen culture signatures; retain unknowns."""
    required = {"assay_id", "verified_culture", "source_path", "source_sha256", "source_locator", "source_excerpt"}
    if not required <= set(evidence) or evidence.assay_id.duplicated().any():
        raise ValueError("Unique complete culture evidence required")
    if not set(evidence.assay_id) <= set(registry.assay_id) or evidence[list(required)].isna().any().any():
        raise ValueError("Culture evidence lacks a source or recognized assay")
    if evidence[list(required)].astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Empty culture provenance")
    result = registry.merge(evidence, on="assay_id", how="left", validate="one_to_one", sort=False)
    result["culture_status"] = np.where(result.verified_culture.notna(), "primary_methods_verified", "primary_methods_not_resolved")
    result["verified_culture"] = result.verified_culture.fillna("unknown")
    return result


def compatibility_matrix(registry: pd.DataFrame) -> pd.DataFrame:
    """Keep all ordered pairs; unknown culture never qualifies as a match."""
    required = {"assay_id", "study_id", "cell_context", "perturbation", "endpoint", "binary_kind", "study_role"}
    if not required <= set(registry) or registry.assay_id.duplicated().any():
        raise ValueError("Complete unique assay metadata required")
    rows = []
    for target in registry.to_dict("records"):
        for train in registry.to_dict("records"):
            other = train["study_id"] != target["study_id"]
            core = train["study_role"] == target["study_role"] == "core_hepatic"
            binary = train["binary_kind"] != "none"
            endpoint = train["endpoint"] == target["endpoint"]
            cell = train["cell_context"] == target["cell_context"]
            perturbation = train["perturbation"] == target["perturbation"]
            a, b = train.get("verified_culture", "unknown"), target.get("verified_culture", "unknown")
            culture_known = a not in {None, "", "unknown"} and b not in {None, "", "unknown"}
            culture = culture_known and a == b
            # core_hepatic is the existing complete genomewide screen role.
            strict = other and core and binary and endpoint and cell and perturbation and culture
            relaxed = other and core and binary and endpoint and cell
            failures = [name for name, valid in [("same_publication", other), ("not_core_genomewide", core),
                ("no_author_binary_source", binary), ("endpoint_mismatch", endpoint), ("cell_mismatch", cell),
                ("perturbation_mismatch", perturbation), ("culture_unknown_or_mismatch", culture)] if not valid]
            rows.append(dict(target_assay=target["assay_id"], source_assay=train["assay_id"],
                target_study=target["study_id"], source_study=train["study_id"], different_study=other,
                same_cell=cell, same_perturbation=perturbation, same_endpoint=endpoint,
                culture_known=culture_known, same_verified_culture=culture,
                strict_eligible=bool(strict), same_cell_exploratory_eligible=bool(relaxed),
                pooled_diagnostic_eligible=bool(other and binary and endpoint), strict_failure_reasons=failures,
                matching_used_target_outcomes=False))
    return pd.DataFrame(rows)


def directional_prior(training: pd.DataFrame, genes: pd.Series, *, heldout_study: str,
                      allowed_assays: list[str], direction: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Give each paper equal influence; target labels never enter this function."""
    if direction not in {"any", "increase", "decrease"} or genes.duplicated().any():
        raise ValueError("Invalid direction or gene universe")
    if heldout_study in set(training.study_id) or not set(training.assay_id) <= set(allowed_assays):
        raise ValueError("Heldout study or unqualified source supplied")
    if training.duplicated(["assay_id", "gene_id"]).any() or not training.gene_id.isin(genes).all():
        raise ValueError("Duplicate or noncanonical source identity")
    if not training.binary_defined.eq(True).all():
        raise ValueError("Continuous endpoints cannot become binary labels")
    result = pd.DataFrame(dict(gene_id=genes.astype(str).to_numpy(), source_value=np.zeros(len(genes)),
        measured_source_studies=np.zeros(len(genes), dtype=int), training_any_positive=False))
    if training.empty:
        return result, dict(available=False, reason="no_qualified_training_study", source_rows=0,
            source_studies=[], source_assays=[], positive_genes=0, direction=direction, heldout_label_rows=0)
    if training[["detected_increase", "detected_decrease"]].isna().any().any():
        raise ValueError("Explicit author direction states required")
    frame = training.copy()
    frame["any_hit"] = frame.detected_increase | frame.detected_decrease
    frame["hit"] = frame.any_hit if direction == "any" else frame["detected_"+direction]
    paper = frame.groupby(["study_id", "gene_id"], as_index=False).agg(
        value=("hit", "mean"), any_hit=("any_hit", "max"))
    means = paper.groupby("gene_id").agg(value=("value", "mean"),
        studies=("study_id", "nunique"), any_hit=("any_hit", "max"))
    result["source_value"] = result.gene_id.map(means.value).fillna(0).astype(float)
    result["measured_source_studies"] = result.gene_id.map(means.studies).fillna(0).astype(int)
    result["training_any_positive"] = result.gene_id.map(means.any_hit).fillna(False).astype(bool)
    positives = int(result.source_value.gt(0).sum())
    return result, dict(available=positives > 0, reason="ok" if positives else "no_directional_positive_source",
        source_rows=len(training), source_studies=sorted(set(training.study_id)),
        source_assays=sorted(set(training.assay_id)), positive_genes=positives, direction=direction, heldout_label_rows=0)
