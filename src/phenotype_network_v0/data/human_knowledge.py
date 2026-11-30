"""Source-preserving audit of the HPO derived human gene-phenotype resource."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.data.background_expansion import _read_source
from phenotype_network_v0.data.disease_benchmark import parse_frequency


def parse_gene_phenotypes(
    path: Path, disease_mapping: pd.DataFrame, hpo_nodes: pd.DataFrame,
    obsolete_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Map derived rows without treating them as independent biological evidence."""
    frame, malformed = _read_source(path, {"ncbi_gene_id", "hpo_id", "disease_id"})
    frame = frame.rename(columns={
        "disease_id": "original_disease_id", "hpo_id": "original_hpo_id",
        "ncbi_gene_id": "original_gene_id",
    })
    frame["gene_id"] = frame.original_gene_id.str.extract(
        r"(?i)^(?:NCBIGene:)?([1-9]\d*)$", expand=False,
    )
    lookup = disease_mapping.set_index("original_disease_id")
    frame["disease_id"] = frame.original_disease_id.map(lookup.disease_id)
    frame["mapping_method"] = frame.original_disease_id.map(lookup.mapping_method)
    frame["hpo_id"] = frame.original_hpo_id.map(dict(zip(
        obsolete_mapping.original_hpo_id, obsolete_mapping.replacement_hpo_id,
    ))).fillna(frame.original_hpo_id)
    frame["source_database"] = frame.original_disease_id.str.split(":").str[0]
    frame["evidence_type"] = "hpo_disease_derived_gene_phenotype_not_independent"
    raw_frequency = frame["frequency"] if "frequency" in frame else pd.Series("", index=frame.index)
    # This official resource uses "-" for missing frequency, unlike HPOA's
    # empty field. Preserve the raw token and make the normalization explicit.
    frame["frequency_missing"] = raw_frequency.str.strip().isin({"", "-"})
    parsed_frequency = raw_frequency.mask(frame.frequency_missing, "").map(parse_frequency)
    frame["frequency_weight"] = parsed_frequency.map(lambda value: value[0])
    frame["frequency_method"] = parsed_frequency.map(lambda value: value[1])
    qualifier = frame["qualifier"].str.strip().str.upper() if "qualifier" in frame else pd.Series("", index=frame.index)
    frame["reason"] = np.select(
        [frame.gene_id.isna(), frame.disease_id.isna(),
         ~frame.hpo_id.isin(set(hpo_nodes.hpo_id)),
         qualifier.eq("NOT"), qualifier.ne(""),
         parsed_frequency.map(lambda value: value[2] is not None),
         frame.frequency_weight.le(0)],
        ["invalid_gene_id", "unresolved_disease", "unresolved_hpo",
         "negative_phenotype", "unsupported_qualifier",
         "unresolved_frequency", "zero_frequency"], default="",
    )
    eligible = frame.reason.eq("")
    duplicate = frame.loc[eligible].duplicated(["original_disease_id", "gene_id", "hpo_id"])
    frame.loc[duplicate.index[duplicate], "reason"] = "duplicate_source_triple"
    removed = pd.concat([frame.loc[frame.reason.ne("")], pd.DataFrame(malformed)], ignore_index=True)
    retained = frame.loc[frame.reason.eq("")].copy()
    qc = {
        "input_records": len(frame) + len(malformed), "output_records": len(retained),
        "removed_records": len(removed), "unaccounted_records": 0,
        "unresolved_identifiers": int(removed.reason.isin(
            ["invalid_gene_id", "unresolved_disease", "unresolved_hpo"]).sum()),
        "removed_by_reason": {str(key): int(count) for key, count in removed.reason.value_counts().items()},
        "hpo_replacements": int(retained.original_hpo_id.ne(retained.hpo_id).sum()),
        "retained_missing_frequency_default": int(retained.frequency_missing.sum()),
        "derived_resource": True, "independent_evidence_assumed": False,
        "missing_source_metadata": [
            name for name in ("reference", "evidence", "publication_date") if name not in frame
        ],
    }
    if qc["output_records"] + qc["removed_records"] != qc["input_records"]:
        raise ValueError("Incomplete source audit partition")
    return retained, removed, qc


def audit_source_overlap(
    derived: pd.DataFrame, phenotypes: pd.DataFrame, genes: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check overlap using canonical triples and original disease identities separately."""
    keys = ["disease_id", "gene_id", "hpo_id"]
    triples = (
        phenotypes[["disease_id", "hpo_id"]].drop_duplicates().merge(
            genes[["disease_id", "gene_id"]].drop_duplicates(), on="disease_id",
        ).drop_duplicates(keys)
    )
    joined = derived.merge(triples.assign(already_in_canonical_cross_product=True),
                           on=keys, how="left", validate="m:1")
    joined["already_in_canonical_cross_product"] = joined.already_in_canonical_cross_product.eq(True)
    original = (
        phenotypes[["original_disease_id", "hpo_id"]].drop_duplicates().merge(
            genes[["original_disease_id", "gene_id"]].drop_duplicates(), on="original_disease_id",
        ).drop_duplicates(["original_disease_id", "hpo_id", "gene_id"])
    )
    joined = joined.merge(
        original.assign(already_in_original_disease_cross_product=True),
        on=["original_disease_id", "hpo_id", "gene_id"], how="left", validate="m:1",
    )
    joined["already_in_original_disease_cross_product"] = (
        joined.already_in_original_disease_cross_product.eq(True)
    )
    unique = joined.drop_duplicates(keys)
    summary = {
        "input_records": len(derived), "output_records": len(joined), "removed_records": 0,
        "unresolved_identifiers": 0, "canonical_unique_triples": len(unique),
        "already_derivable_canonical_triples": int(unique.already_in_canonical_cross_product.sum()),
        "new_canonical_triples": int((~unique.already_in_canonical_cross_product).sum()),
        "original_source_rows_already_derivable": int(joined.already_in_original_disease_cross_product.sum()),
        "policy": "same release, source overlap is not independent evidence",
    }
    return joined, summary


def qualify_parent_phenotypes(
    derived: pd.DataFrame, hpoa_path: Path, hpo_nodes: pd.DataFrame,
    obsolete_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Recover parent negation lost by the derived file; never infer a positive.

    Qualifiers are checked at original disease identity, not after MONDO merging:
    a positive annotation in an alias must not erase this source's negative.
    """
    parent, malformed = _read_source(
        hpoa_path, {"database_id", "hpo_id", "qualifier", "frequency", "reference", "evidence"},
    )
    parent = parent.rename(columns={"database_id": "original_disease_id", "hpo_id": "original_hpo_id"})
    parent["hpo_id"] = parent.original_hpo_id.map(dict(zip(
        obsolete_mapping.original_hpo_id, obsolete_mapping.replacement_hpo_id,
    ))).fillna(parent.original_hpo_id)
    parsed = parent.frequency.map(parse_frequency)
    parent["frequency_weight"] = parsed.map(lambda value: value[0])
    qualifier = parent.qualifier.str.strip().str.upper()
    parent["assertion_status"] = np.select(
        [~parent.hpo_id.isin(set(hpo_nodes.hpo_id)), qualifier.eq("NOT"),
         qualifier.ne(""), parsed.map(lambda value: value[2] is not None),
         parent.frequency_weight.le(0)],
        ["unresolved_hpo", "negative_phenotype", "unsupported_qualifier",
         "unresolved_frequency", "zero_frequency"], default="positive_phenotype",
    )
    pair_keys = ["original_disease_id", "hpo_id"]
    counts = parent.groupby(pair_keys).assertion_status.value_counts().unstack(fill_value=0)
    for name in ("positive_phenotype", "negative_phenotype", "zero_frequency"):
        if name not in counts:
            counts[name] = 0
    flags = pd.DataFrame(index=counts.index)
    flags["parent_positive"] = counts.positive_phenotype.gt(0)
    flags["parent_negative"] = (counts.negative_phenotype + counts.zero_frequency).gt(0)
    flags["parent_unresolved"] = counts.drop(columns=[
        "positive_phenotype", "negative_phenotype", "zero_frequency",
    ]).sum(axis=1).gt(0)
    flags["parent_records"] = counts.sum(axis=1)
    qualified = derived.merge(flags.reset_index(), on=pair_keys, how="left", validate="m:1")
    qualified["parent_found"] = qualified.parent_records.notna()
    for name in ("parent_positive", "parent_negative", "parent_unresolved"):
        qualified[name] = qualified[name].eq(True)
    qualified["parent_records"] = qualified.parent_records.fillna(0).astype(int)
    qualified["evidence_decision"] = np.select(
        [~qualified.parent_found, qualified.parent_negative & qualified.parent_positive,
         qualified.parent_negative, qualified.parent_unresolved, ~qualified.parent_positive],
        ["missing_parent_assertion", "conflicting_parent_assertions",
         "negative_or_zero_parent_assertion", "unresolved_parent_assertion",
         "no_positive_parent_assertion"], default="eligible_positive_parent",
    )
    qc = {
        "parent_input_records": len(parent) + len(malformed),
        "parent_output_records": len(parent), "parent_malformed_records": len(malformed),
        "parent_assertion_counts": {str(k): int(v) for k, v in parent.assertion_status.value_counts().items()},
        "derived_input_records": len(derived), "derived_output_audited_records": len(qualified),
        "eligible_records": int(qualified.evidence_decision.eq("eligible_positive_parent").sum()),
        "rejected_records": int(qualified.evidence_decision.ne("eligible_positive_parent").sum()),
        "decision_counts": {str(k): int(v) for k, v in qualified.evidence_decision.value_counts().items()},
        "unresolved_parent_records": int(parent.assertion_status.isin([
            "unresolved_hpo", "unsupported_qualifier", "unresolved_frequency",
        ]).sum()),
        "policy": "positive original-disease parent required; negative/conflict/unknown veto",
    }
    return qualified, parent, pd.DataFrame(malformed, columns=[
        "source_table", "source_row", "reason", "raw_record",
    ]), qc
