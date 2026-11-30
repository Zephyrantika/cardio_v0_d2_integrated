"""Provenance-gated audit of Exomiser's aggregated human disease knowledge.

The database is a retrieval model, not an independent positive evidence source.
Missing qualifier/reference/version fields are never reconstructed as facts.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

import numpy as np
import pandas as pd

PAIR = ["disease_id", "gene_id"]
PHENO = ["disease_id", "hpo_id"]
TRIPLE = ["disease_id", "gene_id", "hpo_id"]


def original_identity(value: str) -> str:
    """Normalize namespace spelling only; never transfer parent/subtype profiles."""
    return str(value).strip().upper().replace("ORPHANET:", "ORPHA:", 1)


def explode_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """Preserve every list token, including empty, malformed and repeated tokens."""
    required = {"DISEASE_ID", "HP_ID"}
    if not required <= set(profiles.columns):
        raise ValueError("Missing disease profile columns")
    records = []
    for index, (disease, terms) in enumerate(
        profiles[["DISEASE_ID", "HP_ID"]].itertuples(index=False, name=None), start=2,
    ):
        for ordinal, term in enumerate(str(terms).split(",")):
            records.append({
                "source_row": index, "phenotype_ordinal": ordinal,
                "source_table": "EXOMISER.DISEASE_HP",
                "database_original_disease_id": str(disease),
                "original_disease_id": original_identity(disease),
                "original_hpo_id": term.strip(),
                "qualifier_available": False, "frequency_available": False,
                "reference_available": False,
            })
    return pd.DataFrame(records, columns=[
        "source_row", "phenotype_ordinal", "source_table", "database_original_disease_id",
        "original_disease_id", "original_hpo_id", "qualifier_available",
        "frequency_available", "reference_available",
    ])


def parent_evidence(
    raw_hpoa: pd.DataFrame, orphadata: pd.DataFrame,
) -> pd.DataFrame:
    """Retain source assertions and their polarity; do not erase NOT by aggregation."""
    old = raw_hpoa.copy()
    old["source_kind"] = "frozen_hpoa"
    old["source_record_key"] = old.source_table + ":" + old.source_row.astype(str)
    old["parent_status"] = np.select([
        old.assertion_status.eq("positive_phenotype"),
        old.assertion_status.isin({"negative_phenotype", "zero_frequency"}),
    ], ["positive", "negative_or_zero"], default="unresolved")
    new = orphadata.copy()
    new["source_kind"] = "frozen_orphadata"
    new["source_record_key"] = new.assertion_key
    new["parent_status"] = np.select([
        new.decision.eq("eligible"),
        new.decision.isin({
            "negative_or_zero_frequency", "conflicting_original_parent",
            "conflicting_frozen_hpoa_parent",
        }),
    ], ["positive", "negative_or_zero"], default="unresolved")
    new["reference"] = new.get("source", "")
    new["qualifier"] = ""
    new["frequency"] = new.frequency_raw
    columns = [
        "original_disease_id", "original_hpo_id", "hpo_id", "parent_status",
        "source_kind", "source_record_key", "source_table", "source_row",
        "reference", "qualifier", "frequency",
    ]
    result = pd.concat([old[columns], new[columns]], ignore_index=True)
    result["original_disease_id"] = result.original_disease_id.map(original_identity)
    return result


def qualify_phenotypes(
    rows: pd.DataFrame, mapping: pd.DataFrame, nodes: pd.DataFrame,
    obsolete: pd.DataFrame, phenotype_ids: set[str], parents: pd.DataFrame,
) -> pd.DataFrame:
    """Accept only independently corroborated positive, exact-source-identity HPO."""
    if mapping.original_disease_id.duplicated().any():
        raise ValueError("Duplicate original disease mapping")
    if obsolete.original_hpo_id.duplicated().any():
        raise ValueError("Obsolete HPO replacements must be unique")
    frame = rows.merge(mapping, on="original_disease_id", how="left", validate="m:1")
    replacements = dict(zip(obsolete.original_hpo_id, obsolete.replacement_hpo_id))
    frame["hpo_id"] = frame.original_hpo_id.map(replacements).fillna(frame.original_hpo_id)
    frame["hpo_mapping"] = np.where(
        frame.hpo_id.eq(frame.original_hpo_id), "unchanged", "unique_obsolete_replacement",
    )
    frame["is_phenotypic_abnormality"] = frame.hpo_id.isin(phenotype_ids)
    states: dict[tuple[str, str], set[str]] = defaultdict(set)
    source_keys: dict[tuple[str, str], set[str]] = defaultdict(set)
    for identity, hpo, status, key in parents[[
        "original_disease_id", "hpo_id", "parent_status", "source_record_key",
    ]].itertuples(index=False, name=None):
        states[(identity, hpo)].add(status)
        source_keys[(identity, hpo)].add(key)
    keys = list(frame[["original_disease_id", "hpo_id"]].itertuples(index=False, name=None))
    for status, name in (
        ("positive", "parent_positive"), ("negative_or_zero", "parent_negative"),
        ("unresolved", "parent_unresolved"),
    ):
        frame[name] = [status in states.get(key, set()) for key in keys]
    frame["corroborating_parent_keys"] = [sorted(source_keys.get(key, set())) for key in keys]
    frame["parent_record_count"] = frame.corroborating_parent_keys.map(len)
    # Namespace aliases cannot erase another source's explicit negative assertion.
    parent_map = mapping.set_index("original_disease_id").disease_id.to_dict()
    canonical_veto = {
        (parent_map.get(identity), hpo)
        for identity, hpo, status in parents[[
            "original_disease_id", "hpo_id", "parent_status",
        ]].itertuples(index=False, name=None)
        if status == "negative_or_zero" and pd.notna(parent_map.get(identity))
    }
    frame["canonical_parent_veto"] = [
        key in canonical_veto for key in frame[PHENO].itertuples(index=False, name=None)
    ]
    frame["decision"] = np.select([
        ~frame.original_disease_id.str.fullmatch(r"(?:OMIM|ORPHA):[1-9]\d*"),
        frame.disease_id.isna(),
        frame.original_hpo_id.eq(""),
        ~frame.original_hpo_id.str.fullmatch(r"HP:\d{7}"),
        ~frame.hpo_id.isin(set(nodes.hpo_id)),
        ~frame.hpo_id.isin(phenotype_ids),
        frame.parent_negative & frame.parent_positive,
        frame.parent_negative, frame.canonical_parent_veto, frame.parent_unresolved,
        ~frame.parent_positive,
    ], [
        "malformed_original_disease", "unresolved_disease", "empty_phenotype_token",
        "malformed_hpo", "unresolved_hpo", "not_phenotypic_abnormality",
        "conflicting_original_parent", "negative_or_zero_original_parent",
        "conflicting_canonical_parent", "unresolved_original_parent",
        "missing_verifiable_positive_parent",
    ], default="eligible")
    eligible = frame.loc[frame.decision.eq("eligible")]
    duplicate = eligible.duplicated(["original_disease_id", "hpo_id"])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_original_phenotype"
    return frame


def qualify_genes(
    raw: pd.DataFrame, mapping: pd.DataFrame, approved_genes: set[str],
    prior_pairs: set[tuple[str, str]], adverse_pairs: set[tuple[str, str]],
) -> pd.DataFrame:
    """Preserve database types/MOI; quarantine uncorroborated DG assertions."""
    if not {"DISEASE_ID", "GENE_ID", "TYPE", "INHERITANCE"} <= set(raw.columns):
        raise ValueError("Missing disease gene columns")
    frame = raw.copy()
    frame["source_row"] = np.arange(2, len(frame) + 2)
    frame["source_table"] = "EXOMISER.DISEASE"
    frame["database_original_disease_id"] = frame.DISEASE_ID
    frame["original_disease_id"] = frame.DISEASE_ID.map(original_identity)
    frame["original_gene_id"] = frame.GENE_ID
    frame["gene_id"] = frame.GENE_ID.where(frame.GENE_ID.str.fullmatch(r"[1-9]\d*"))
    frame = frame.merge(mapping, on="original_disease_id", how="left", validate="m:1")
    keys = list(frame[PAIR].itertuples(index=False, name=None))
    frame["existing_prior_dg"] = [key in prior_pairs for key in keys]
    frame["adverse_pair"] = [key in adverse_pairs for key in keys]
    frame["decision"] = np.select([
        ~frame.original_disease_id.str.fullmatch(r"(?:OMIM|ORPHA):[1-9]\d*"),
        frame.disease_id.isna(), frame.gene_id.isna(),
        ~frame.gene_id.isin(approved_genes), frame.adverse_pair,
        frame.TYPE.ne("D"), ~frame.existing_prior_dg,
    ], [
        "malformed_original_disease", "unresolved_disease", "malformed_gene",
        "unresolved_approved_ncbi_gene", "conflicting_adverse_pair",
        "nonprespecified_disease_type", "missing_verifiable_positive_dg",
    ], default="eligible")
    usable = frame.loc[frame.decision.eq("eligible")]
    duplicate = usable.duplicated(["original_disease_id", "gene_id"])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_original_dg"
    return frame


def same_identity_triples(genes: pd.DataFrame, phenotypes: pd.DataFrame) -> pd.DataFrame:
    """Join by original disease before canonicalization, not by shared gene/name."""
    g = genes[[
        "original_disease_id", "disease_id", "gene_id", "source_row", "TYPE", "decision",
    ]].rename(columns={"source_row": "gene_source_row", "decision": "gene_decision"})
    p = phenotypes[[
        "original_disease_id", "hpo_id", "source_row", "phenotype_ordinal", "decision",
    ]].rename(columns={"source_row": "phenotype_source_row", "decision": "phenotype_decision"})
    frame = g.merge(p, on="original_disease_id", how="inner")
    frame["decision"] = np.select([
        frame.gene_decision.ne("eligible"), frame.phenotype_decision.ne("eligible"),
    ], ["ineligible_gene_parent", "ineligible_phenotype_parent"], default="eligible")
    usable = frame.loc[frame.decision.eq("eligible")]
    duplicate = usable.duplicated(["original_disease_id", *TRIPLE])
    frame.loc[duplicate.index[duplicate], "decision"] = "duplicate_source_triple"
    return frame


def support_diagnostics(
    triples: pd.DataFrame, ic: pd.DataFrame, candidates: set[str],
    comparisons: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Count strict positive support only; never evaluate rankings or read labels."""
    frame = triples.copy()
    frame["training_ic"] = frame.hpo_id.map(ic.set_index("hpo_id").ic)
    frame["projection_decision"] = np.select([
        frame.decision.ne("eligible"), frame.scope_decision.ne("permitted"),
        ~frame.gene_id.isin(candidates), ~frame.training_ic.gt(0),
    ], [
        "unqualified_source_assertion", "embargoed_or_not_training",
        "outside_fixed_candidates", "nonpositive_or_missing_training_ic",
    ], default="eligible")
    usable = frame.loc[frame.projection_decision.eq("eligible")]
    positive = set(usable[["hpo_id", "gene_id"]].itertuples(index=False, name=None))
    qc: dict[str, Any] = {
        "input_records": len(frame), "output_records": len(usable),
        "removed_records": len(frame) - len(usable),
        "unresolved_identifiers": int((frame.disease_id.isna() | frame.gene_id.isna()
                                       | frame.hpo_id.isna()).sum()),
        "unaccounted_records": 0,
        "decisions": {str(k): int(v) for k, v in frame.projection_decision.value_counts().items()},
        "unique_eligible_hpo_gene_support": len(positive),
        "unique_eligible_canonical_triples": len(usable[TRIPLE].drop_duplicates()),
    }
    for name, reference in comparisons.items():
        keys = set(reference[["hpo_id", "gene_id"]].itertuples(index=False, name=None))
        frame["existing_" + name + "_support"] = [
            key in keys for key in frame[["hpo_id", "gene_id"]].itertuples(index=False, name=None)
        ]
        novel = positive - keys
        qc["new_support_vs_" + name] = len(novel)
        qc["new_annotated_candidates_vs_" + name] = len(
            {gene for _, gene in positive} - {gene for _, gene in keys},
        )
    return frame, qc


def gap_diagnostics(
    gaps: pd.DataFrame, genes: pd.DataFrame, phenotypes: pd.DataFrame,
    triples: pd.DataFrame,
) -> pd.DataFrame:
    """Separate listed profiles, exact DG models and verified recovery."""
    if gaps.duplicated(PAIR).any():
        raise ValueError("Duplicate gap disease-gene pairs")
    frame = gaps.copy()
    listed = phenotypes.loc[phenotypes.disease_id.notna()
                            & phenotypes.hpo_id.str.fullmatch(r"HP:\d{7}")]
    counts = listed.groupby("disease_id").hpo_id.nunique().to_dict()
    abnormality_counts = listed.loc[
        listed.is_phenotypic_abnormality,
    ].groupby("disease_id").hpo_id.nunique().to_dict()
    valid = phenotypes.loc[phenotypes.decision.eq("eligible")]
    positive_counts = valid.groupby("disease_id").hpo_id.nunique().to_dict()
    model_pairs = set(genes.loc[genes.disease_id.notna() & genes.gene_id.notna(), PAIR]
                      .itertuples(index=False, name=None))
    raw_triples = triples.loc[
        triples.disease_id.notna() & triples.gene_id.notna()
        & triples.hpo_id.str.fullmatch(r"HP:\d{7}"),
    ]
    raw_pairs = set(raw_triples[PAIR].itertuples(index=False, name=None))
    recovered = set(triples.loc[triples.decision.eq("eligible"), PAIR]
                    .itertuples(index=False, name=None))
    keys = list(frame[PAIR].itertuples(index=False, name=None))
    frame["database_listed_hpo_count"] = frame.disease_id.map(counts).fillna(0).astype(int)
    frame["database_listed_abnormality_count"] = frame.disease_id.map(
        abnormality_counts,
    ).fillna(0).astype(int)
    frame["verified_same_disease_hpo_count"] = frame.disease_id.map(positive_counts).fillna(0).astype(int)
    frame["exact_database_dg_model"] = [key in model_pairs for key in keys]
    frame["exact_database_model_with_listed_hpo"] = [key in raw_pairs for key in keys]
    frame["recovered_verified_exact_model"] = [key in recovered for key in keys]
    frame["recovery_decision"] = np.select([
        frame.recovered_verified_exact_model,
        frame.exact_database_model_with_listed_hpo,
        frame.database_listed_hpo_count.gt(0),
        frame.exact_database_dg_model,
    ], [
        "verified_exact_model", "listed_exact_model_requires_source_validation",
        "same_disease_listing_without_usable_exact_model",
        "exact_dg_model_without_phenotype_profile",
    ], default="no_same_disease_profile_or_exact_model")
    return frame
