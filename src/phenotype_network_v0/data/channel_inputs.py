"""Auditable identity adapters for an expanded, frozen human candidate universe."""

from __future__ import annotations

from typing import Any

import pandas as pd


def identity_lookup(catalogue: pd.DataFrame, mapping: pd.DataFrame) -> dict[str, str]:
    """Use only current human IDs and precomputed unique human-history replacements."""
    retained = mapping.loc[mapping.retained]
    if retained.original_gene_id.duplicated().any() or catalogue.gene_id.duplicated().any():
        raise ValueError("Duplicate identity decisions")
    result = dict(zip(retained.original_gene_id, retained.gene_id, strict=True))
    result.update({gene: gene for gene in catalogue.gene_id})
    return result


def canonicalize_gene_sources(
    source: pd.DataFrame, lookup: dict[str, str], candidates: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Quarantine unresolved IDs; keep resolved out-of-scope rows in denominators."""
    rows = source.copy()
    rows.insert(0, "channel_source_row", range(len(rows)))
    rows["pre_scope_gene_id"] = rows.gene_id.astype(str)
    rows["gene_id"] = rows.pre_scope_gene_id.map(lookup)
    rows["identity_decision"] = "current_identifier"
    rows.loc[rows.gene_id.ne(rows.pre_scope_gene_id), "identity_decision"] = "unique_history_replacement"
    rows.loc[rows.gene_id.isna(), "identity_decision"] = "unresolved_quarantined"
    rows["in_candidate_scope"] = rows.gene_id.isin(candidates)
    audit = rows[["channel_source_row", "disease_id", "pre_scope_gene_id", "gene_id",
                  "identity_decision", "in_candidate_scope"]].copy()
    retained = rows.loc[rows.gene_id.notna()].reset_index(drop=True)
    return retained, audit, {
        "input_records": len(source), "output_records": len(retained),
        "removed_records": len(rows) - len(retained),
        "unresolved_identifiers": int(rows.gene_id.isna().sum()),
        "history_replacement_records": int(rows.identity_decision.eq("unique_history_replacement").sum()),
        "outside_candidate_records_retained_in_denominator": int(
            (retained.in_candidate_scope.eq(False)).sum()),
        "duplicate_canonical_disease_gene_records": int(
            retained.duplicated(["disease_id", "gene_id"]).sum()),
    }


def canonicalize_string(
    source: pd.DataFrame, lookup: dict[str, str], candidates: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Map endpoints, audit every source row, collapse undirected duplicates by max."""
    rows = source[["gene_a", "gene_b", "weight"]].rename(
        columns={"gene_a": "original_gene_a", "gene_b": "original_gene_b"},
    ).copy()
    rows.insert(0, "channel_source_row", range(len(rows)))
    rows["gene_a"] = rows.original_gene_a.map(lookup)
    rows["gene_b"] = rows.original_gene_b.map(lookup)
    rows["decision"] = "accepted"
    rows.loc[~rows.gene_a.isin(candidates) | ~rows.gene_b.isin(candidates), "decision"] = "outside_scope"
    rows.loc[rows.gene_a.isna() | rows.gene_b.isna(), "decision"] = "unresolved_identifier"
    rows.loc[rows.decision.eq("accepted") & rows.gene_a.eq(rows.gene_b), "decision"] = "canonical_self_edge"
    kept = rows.loc[rows.decision.eq("accepted")].copy()
    pairs = [sorted((a, b), key=int) for a, b in zip(kept.gene_a, kept.gene_b, strict=True)]
    kept["gene_a"] = [p[0] for p in pairs]
    kept["gene_b"] = [p[1] for p in pairs]
    duplicate_rows = kept.loc[kept.duplicated(["gene_a", "gene_b"]), "channel_source_row"]
    rows.loc[rows.channel_source_row.isin(duplicate_rows), "decision"] = "collapsed_duplicate_pair"
    edges = kept.groupby(["gene_a", "gene_b"], as_index=False, sort=True).agg(
        weight=("weight", "max"), source_rows=("channel_source_row", lambda x: sorted(x.tolist())),
    )
    return edges, rows, {
        "input_records": len(source), "output_records": len(edges),
        "removed_records": len(source) - len(edges),
        "unresolved_identifiers": int(rows.decision.eq("unresolved_identifier").sum()),
        "decision_counts": {str(k): int(v) for k, v in rows.decision.value_counts().items()},
        "duplicate_aggregation": "maximum_weight_not_sum",
    }
