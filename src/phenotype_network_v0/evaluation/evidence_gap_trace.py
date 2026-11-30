"""Post-hoc provenance of missing annotations, without changing evidence policy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def select_trace_targets(
    diseases: pd.DataFrame, positives: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select all positives of frozen, unannotated diseases missed at rank 500."""
    cohort = diseases.loc[diseases.arm.eq("all_disease")].copy()
    if cohort.duplicated(["fold", "disease_id"]).any():
        raise ValueError("Duplicate disease diagnostic")
    selected = (
        cohort.candidate_positives.gt(0) & cohort.annotated_positives.eq(0)
        & cohort.best_positive_rank.gt(500)
    )
    cohort["trace_selected"] = selected
    cohort["selection_reason"] = np.select(
        [cohort.candidate_positives.eq(0), cohort.annotated_positives.gt(0),
         cohort.best_positive_rank.le(500)],
        ["outside_candidates", "some_positive_annotated", "first_positive_in_top500"],
        default="unannotated_and_missed500",
    )
    keys = ["fold", "disease_id"]
    result = positives.loc[positives.arm.eq("all_disease")].drop(
        columns="disease_name", errors="ignore",
    ).merge(
        cohort.loc[selected, keys + ["disease_name"]], on=keys, validate="m:1",
    )
    if result.duplicated(keys + ["gene_id"]).any():
        raise ValueError("Duplicate positive diagnostic")
    if set(map(tuple, result[keys].to_numpy())) != set(map(tuple, cohort.loc[selected, keys].to_numpy())):
        raise ValueError("Selected disease has no reference positives")
    if result.background_hpo_annotations.gt(0).any():
        raise ValueError("Selected positive unexpectedly annotated")
    return result, cohort


def assemble_trace_sources(
    source_p: pd.DataFrame, base_p: pd.DataFrame,
    source_g: pd.DataFrame, base_g: pd.DataFrame, benchmark: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Reconstruct the pre-embargo policy, including rejected parent assertions."""
    kept: dict[str, list[pd.DataFrame]] = {"phenotypes": [], "genes": []}
    exclusions, counts = [], {}
    for name, table, role, mask in (
        ("source_phenotypes", source_p, "phenotypes", ~source_p.disease_id.isin(benchmark)),
        ("benchmark_phenotypes", base_p, "phenotypes", base_p.disease_id.isin(benchmark)),
        ("source_genes", source_g, "genes", ~source_g.disease_id.isin(benchmark)),
        ("benchmark_genes", base_g, "genes", base_g.disease_id.isin(benchmark)),
    ):
        selected = table.loc[mask].copy()
        selected["policy_input"] = name
        selected["input_ordinal"] = np.flatnonzero(mask)
        kept[role].append(selected)
        removed = table.loc[~mask].copy()
        removed["policy_input"] = name
        removed["input_ordinal"] = np.flatnonzero(~mask)
        removed["reason"] = (
            "benchmark_identity_uses_frozen_benchmark_source"
            if name.startswith("source") else "outside_benchmark_identity"
        )
        exclusions.append(removed)
        counts[name] = {
            "input_records": len(table), "output_records": len(selected),
            "removed_records": len(removed), "unresolved_identifiers": 0,
        }
    p = pd.concat(kept["phenotypes"], ignore_index=True)
    g = pd.concat(kept["genes"], ignore_index=True)
    eligible = p.evidence_decision.eq("eligible_positive_parent")
    if (p[["disease_id", "hpo_id"]].isna().any().any()
            or g[["disease_id", "gene_id"]].isna().any().any()
            or not np.isfinite(p.frequency_weight).all() or p.frequency_weight.lt(0).any()
            or not p.loc[eligible].frequency_weight.gt(0).all()):
        raise ValueError("Invalid canonical pre-embargo source")
    return p, g, pd.concat(exclusions, ignore_index=True, sort=False), counts


def classify_trace_gap(
    *, raw_records: int, mapped: set[str], positive: set[str],
    effective: set[str], allowed: set[str], blocked: set[str],
    heldout: set[str], query: str,
) -> str:
    """Use mutually exclusive precedence while retaining source-level mixed causes."""
    if not raw_records:
        return "gene_absent_from_raw_source"
    if not mapped:
        return "no_policy_retained_gene_disease"
    if not positive:
        return "no_eligible_positive_parent_hpo"
    if not effective:
        return "no_positive_training_ic_hpo"
    if effective & allowed:
        return "allowed_positive_source_but_missing_edge"
    if effective <= blocked:
        if effective <= {query}:
            return "only_query_disease_evidence_embargoed"
        if effective <= heldout:
            return "query_and_other_heldout_evidence_embargoed"
        return "also_family_or_ancestor_evidence_embargoed"
    return "unexplained_source_selection_exclusion"


def trace_fold(
    targets: pd.DataFrame, phenotypes: pd.DataFrame, genes: pd.DataFrame,
    raw_genes: pd.DataFrame, ic: pd.DataFrame, allowed: set[str],
    embargo: pd.DataFrame, heldout: set[str], edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trace every selected reference relation to canonical and literal raw sources."""
    blocked = set(embargo.disease_id)
    if allowed & blocked or not heldout <= blocked:
        raise ValueError("Invalid allowed/heldout embargo partition")
    if ic.hpo_id.duplicated().any() or not np.isfinite(ic.ic).all() or ic.ic.lt(0).any():
        raise ValueError("Invalid training information content")
    eligible = phenotypes.evidence_decision.eq("eligible_positive_parent")
    effective = eligible & phenotypes.hpo_id.isin(set(ic.loc[ic.ic.gt(0), "hpo_id"]))
    hpo_counts = phenotypes.groupby("disease_id").size().to_dict()
    positive_counts = phenotypes.loc[eligible].groupby("disease_id").size().to_dict()
    effective_counts = phenotypes.loc[effective].groupby("disease_id").size().to_dict()
    gene_groups = {str(k): f for k, f in genes.groupby("gene_id")}
    raw_groups = {str(k): f for k, f in raw_genes.groupby("gene_id")}
    blocked_reasons = embargo.set_index("disease_id").exclusion_reasons.to_dict()
    annotated = set(edges.loc[edges.weight.gt(0), "gene_id"])
    rows, sources, raw_rows = [], [], []
    for target in targets.itertuples(index=False):
        gene, query = str(target.gene_id), str(target.disease_id)
        if gene in annotated or int(target.background_hpo_annotations):
            raise ValueError("Target has a positive background annotation")
        g = gene_groups.get(gene, genes.iloc[:0])
        raw = raw_groups.get(gene, raw_genes.iloc[:0])
        mapped = set(g.disease_id)
        positive = mapped & set(positive_counts)
        usable = mapped & set(effective_counts)
        reason = classify_trace_gap(
            raw_records=len(raw), mapped=mapped, positive=positive, effective=usable,
            allowed=allowed, blocked=blocked, heldout=heldout, query=query,
        )
        if reason in {"allowed_positive_source_but_missing_edge", "unexplained_source_selection_exclusion"}:
            raise ValueError(f"Unexplained annotation gap: {query}/{gene}: {reason}")
        unresolved = raw.loc[raw.source_removal_reason.eq("unresolved_disease")]
        common = {"fold": int(target.fold), "query_disease_id": query, "gene_id": gene}
        rows.append({
            **common, "disease_name": target.disease_name, "gene_symbol": target.gene_symbol,
            "rank": float(target.rank), "primary_reason": reason,
            "raw_gene_records": len(raw), "policy_source_diseases": len(mapped),
            "eligible_parent_source_diseases": len(positive),
            "effective_source_diseases": sorted(usable),
            "effective_source_disease_count": len(usable),
            "allowed_effective_source_diseases": sorted(usable & allowed),
            "self_effective_sources": int(query in usable),
            "other_heldout_effective_sources": len((usable & heldout) - {query}),
            "family_or_ancestor_effective_sources": len(usable & (blocked - heldout)),
            "unresolved_alternative_records": len(unresolved),
            "unresolved_alternative_source_ids": sorted(set(unresolved.original_disease_id)),
            "analysis_only_not_training_input": True,
        })
        for disease in sorted(mapped):
            supporting = g.loc[g.disease_id.eq(disease)]
            sources.append({
                **common, "source_disease_id": disease, "gene_source_records": len(supporting),
                "original_gene_source_ids": sorted(set(supporting.original_disease_id)),
                "gene_source_policies": sorted(set(supporting.policy_input)),
                "hpo_records_before_parent_gate": int(hpo_counts.get(disease, 0)),
                "eligible_parent_hpo_records": int(positive_counts.get(disease, 0)),
                "positive_ic_hpo_records": int(effective_counts.get(disease, 0)),
                "effective_before_embargo": disease in usable, "is_allowed": disease in allowed,
                "is_embargoed": disease in blocked, "is_query": disease == query,
                "is_other_heldout": disease in heldout and disease != query,
                "is_family_or_ancestor_not_heldout": disease in blocked - heldout,
                "embargo_reasons": list(blocked_reasons.get(disease, [])),
            })
        for record in raw.to_dict("records"):
            canonical = record.get("canonical_source_disease_id")
            raw_rows.append({
                **record, **common, "is_query": canonical == query,
                "canonical_disease_in_policy_gene_sources": canonical in mapped,
                "effective_before_embargo": canonical in usable,
                "is_embargoed": canonical in blocked, "is_allowed": canonical in allowed,
                "embargo_reasons": list(blocked_reasons.get(canonical, [])),
            })
    source_columns = [
        "fold", "query_disease_id", "gene_id", "source_disease_id", "gene_source_records",
        "original_gene_source_ids", "gene_source_policies", "hpo_records_before_parent_gate",
        "eligible_parent_hpo_records", "positive_ic_hpo_records", "effective_before_embargo",
        "is_allowed", "is_embargoed", "is_query", "is_other_heldout",
        "is_family_or_ancestor_not_heldout", "embargo_reasons",
    ]
    raw_columns = list(dict.fromkeys([
        *raw_genes.columns, "fold", "query_disease_id", "gene_id", "is_query",
        "canonical_disease_in_policy_gene_sources", "effective_before_embargo",
        "is_embargoed", "is_allowed", "embargo_reasons",
    ]))
    return (
        pd.DataFrame(rows), pd.DataFrame(sources, columns=source_columns),
        pd.DataFrame(raw_rows, columns=raw_columns),
    )
