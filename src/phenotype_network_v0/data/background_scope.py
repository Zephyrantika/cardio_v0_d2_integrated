"""Matched disease-scope experiments using already qualified frozen sources."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ARMS = ("cohort_only", "all_disease")
FIXED_RELATIONS = ("hpo_hpo", "gene_gene", "gene_pathway", "pathway_gene", "pathway_pathway")


def select_scope(
    phenotypes: pd.DataFrame, genes: pd.DataFrame, allowed: set[str],
    train: set[str], blocked: set[str], *, expanded: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Filter the same positive-parent sources; keep record-level exclusions."""
    if not train <= allowed or allowed & blocked or train & blocked:
        raise ValueError("Inconsistent allowed/training/embargo scopes")
    if not set(phenotypes.disease_id) <= allowed or not set(genes.disease_id) <= allowed:
        raise ValueError("Frozen source contains out-of-scope disease")
    if (phenotypes[["disease_id", "hpo_id"]].isna().any().any()
            or genes[["disease_id", "gene_id"]].isna().any().any()
            or not phenotypes.evidence_decision.eq("eligible_positive_parent").all()
            or not np.isfinite(phenotypes.frequency_weight).all()
            or not phenotypes.frequency_weight.gt(0).all()):
        raise ValueError("Unresolved or unqualified source assertion")
    scope = allowed if expanded else train
    retained, exclusions, counts = [], [], {}
    for name, frame in (("phenotypes", phenotypes), ("genes", genes)):
        keep = frame.disease_id.isin(scope)
        retained.append(frame.loc[keep].reset_index(drop=True))
        excluded = frame.loc[~keep].copy()
        excluded["input_table"] = name
        excluded["input_ordinal"] = np.flatnonzero(~keep)
        excluded["reason"] = "outside_cohort_training_scope"
        exclusions.append(excluded)
        counts[name] = {
            "input_records": len(frame), "output_records": int(keep.sum()),
            "removed_records": int((~keep).sum()), "unresolved_identifiers": 0,
        }
    return (*retained, pd.concat(exclusions, ignore_index=True, sort=False), counts)


def edge_coverage(edges: pd.DataFrame, hpo_ids: list[str]) -> dict[str, int]:
    """Count positive exact-query connections, not semantic or causal evidence."""
    positive = edges.loc[edges.weight.gt(0)]
    query = positive.loc[positive.hpo_id.isin(hpo_ids)]
    return {
        "positive_hpo_gene_edges": len(positive),
        "annotated_candidate_genes": int(positive.gene_id.nunique()),
        "direct_query_edges": len(query),
        "direct_query_genes": int(query.gene_id.nunique()),
        "query_terms_with_direct_edges": int(query.hpo_id.nunique()),
    }


def verify_edge_sources(
    edges: pd.DataFrame, allowed: set[str], blocked: set[str], candidates: set[str],
) -> None:
    """Reject duplicate pairs, invalid weights, forbidden and unknown contributors."""
    if (edges.duplicated(["hpo_id", "gene_id"]).any()
            or not set(edges.gene_id) <= candidates
            or not np.isfinite(edges.weight).all() or edges.weight.lt(0).any()):
        raise ValueError("Invalid aggregated edge identities/weights")
    for row in edges.itertuples(index=False):
        contributors = set(row.contributing_disease_ids)
        if not contributors or not contributors <= allowed or contributors & blocked:
            raise ValueError("Forbidden or missing edge contributor")


def reviewed_supports(
    review: pd.DataFrame, phenotypes: pd.DataFrame, genes: pd.DataFrame,
    edges: pd.DataFrame, blocked: set[str],
) -> pd.DataFrame:
    """Check original-source supports after construction, never select genes by score."""
    def identity(value: Any) -> str:
        text = str(value)
        return text.replace("ORPHANET:", "ORPHA:")

    p_keys = {
        (identity(d), str(h)) for d, h in
        phenotypes[["original_disease_id", "hpo_id"]].itertuples(index=False, name=None)
    }
    g_keys = {
        (identity(d), str(g)) for d, g in
        genes[["original_disease_id", "gene_id"]].itertuples(index=False, name=None)
    }
    edge_keys = {
        (str(r.hpo_id), str(r.gene_id), str(d))
        for r in edges.itertuples(index=False) if r.weight > 0
        for d in r.contributing_disease_ids
    }
    result = review.copy()
    result["source_phenotype_retained"] = [
        (identity(r.original_disease_id), str(r.match_hpo_id)) in p_keys
        for r in result.itertuples(index=False)
    ]
    result["source_gene_retained"] = [
        (identity(r.original_disease_id), str(r.gene_id)) in g_keys
        for r in result.itertuples(index=False)
    ]
    result["projected_source_support"] = [
        (str(r.match_hpo_id), str(r.gene_id), str(r.disease_id)) in edge_keys
        for r in result.itertuples(index=False)
    ]
    result["embargoed"] = result.disease_id.isin(blocked)
    result["recovered_exact_support"] = (
        result.source_phenotype_retained & result.source_gene_retained
        & result.projected_source_support & ~result.embargoed
    )
    return result
