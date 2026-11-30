"""Read-only accounting for full-disease sources and their frozen graph scope."""
from __future__ import annotations

from typing import Any

import pandas as pd


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    if not columns <= set(frame):
        raise ValueError(f"Missing {name} columns: {sorted(columns-set(frame))}")


def _ids(frame: pd.DataFrame, column: str, name: str, pattern: str) -> set[str]:
    _require(frame, {column}, name)
    values = frame[column].astype("string")
    if values.isna().any() or values.duplicated().any() or not values.str.fullmatch(pattern).all():
        raise ValueError(f"Invalid or duplicate {name} identifiers")
    return set(values)


def audit_disease_scope(
    phenotypes: pd.DataFrame,
    genes: pd.DataFrame,
    allowed_diseases: pd.DataFrame,
    embargo: pd.DataFrame,
    lineage: pd.DataFrame,
    *,
    candidates: pd.DataFrame | None = None,
    benchmark_diseases: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Audit sources, without creating graph edges or relaxing the embargo.

    Source rows with malformed canonical IDs remain in ``malformed_sources``;
    duplicate source assertions remain in counts but do not multiply unique
    associations. ``lineage_audit`` exposes every contributing disease and any
    violation. A caller must gate on ``lineage_leak_rows == 0`` before using a
    graph; this function returns violations rather than silently dropping them.
    Allowed and embargo lists must be disjoint. Embargo may contain ontology
    ancestors outside MONDO, as in the existing frozen family exclusions.
    """
    _require(phenotypes, {"disease_id", "hpo_id"}, "phenotype source")
    _require(genes, {"disease_id", "gene_id"}, "gene source")
    _require(lineage, {"hpo_id", "gene_id", "contributing_disease_ids"}, "lineage")
    _require(embargo, {"disease_id"}, "embargo")
    allowed = _ids(allowed_diseases, "disease_id", "allowed disease", r"MONDO:\d{7}")
    blocked = set(embargo.disease_id.dropna().astype(str))
    if len(blocked) != len(embargo) or allowed & blocked:
        raise ValueError("Invalid embargo or allowed/embargo overlap")
    candidate_ids = (_ids(candidates, "gene_id", "candidate gene", r"[1-9]\d*")
                     if candidates is not None else None)
    benchmark = (_ids(benchmark_diseases, "disease_id", "benchmark disease", r"MONDO:\d{7}")
                 if benchmark_diseases is not None else set())
    audit_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    retained: list[pd.DataFrame] = []
    for name, table, field, pattern in [
        ("phenotypes", phenotypes, "hpo_id", r"HP:\d{7}"),
        ("genes", genes, "gene_id", r"[1-9]\d*"),
    ]:
        rows = table.copy().reset_index(drop=True)
        rows["disease_id"] = rows.disease_id.astype("string")
        rows[field] = rows[field].astype("string")
        bad_disease = ~rows.disease_id.str.fullmatch(r"MONDO:\d{7}").fillna(False)
        bad_entity = ~rows[field].str.fullmatch(pattern).fillna(False)
        bad = bad_disease | bad_entity
        for index in rows.index[bad]:
            row = rows.loc[index]
            reasons = []
            if bad_disease.loc[index]:
                reasons.append("invalid_canonical_disease_id")
            if bad_entity.loc[index]:
                reasons.append("invalid_canonical_"+field)
            audit_rows.append(dict(source_table=name, input_row=int(index),
                source_row=row.get("source_row", index), disease_id=row.disease_id,
                original_disease_id=row.get("original_disease_id", row.disease_id),
                original_entity_id=row.get("original_"+field, row[field]),
                canonical_entity_id=row[field], reason=";".join(reasons)))
        kept = rows.loc[~bad].copy()
        retained.append(kept)
        count_rows.append(dict(transformation=name+"_canonical_validation", input_records=len(rows),
            output_records=len(kept), removed_records=int(bad.sum()), unresolved_identifiers=int(bad.sum()),
            duplicate_assertion_rows=int(kept.duplicated(["disease_id", field]).sum())))
    p, g = retained
    # Preserve malformed edges or source contributions explicitly in the audit.
    edge = lineage[["hpo_id", "gene_id", "contributing_disease_ids"]].copy().reset_index(drop=True)
    edge.insert(0, "edge_row", range(len(edge)))
    edge["hpo_id"] = edge.hpo_id.astype("string")
    edge["gene_id"] = edge.gene_id.astype("string")
    edge["duplicate_edge"] = edge.duplicated(["hpo_id", "gene_id"], keep=False)
    edge["invalid_hpo"] = ~edge.hpo_id.str.fullmatch(r"HP:\d{7}").fillna(False)
    edge["invalid_gene"] = ~edge.gene_id.str.fullmatch(r"[1-9]\d*").fillna(False)
    expanded = edge.explode("contributing_disease_ids").rename(
        columns={"contributing_disease_ids": "contributing_disease_id"}).reset_index(drop=True)
    expanded["contributing_disease_id"] = expanded.contributing_disease_id.astype("string")
    expanded["contributor_in_allowed"] = expanded.contributing_disease_id.isin(allowed)
    expanded["contributor_in_embargo"] = expanded.contributing_disease_id.isin(blocked)
    expanded["duplicate_contribution"] = expanded.duplicated(["edge_row", "contributing_disease_id"], keep=False)
    reasons = pd.Series("", index=expanded.index, dtype="string")
    checks = [
        (expanded.invalid_hpo, "invalid_hpo_id"), (expanded.invalid_gene, "invalid_gene_id"),
        (expanded.duplicate_edge, "duplicate_edge"),
        (~expanded.contributor_in_allowed, "contributor_not_allowed"),
        (expanded.contributor_in_embargo, "contributor_embargoed"),
        (expanded.duplicate_contribution, "duplicate_contribution"),
    ]
    if candidate_ids is not None:
        expanded["gene_outside_candidates"] = ~expanded.gene_id.isin(candidate_ids)
        checks.append((expanded.gene_outside_candidates, "gene_outside_candidates"))
    for mask, reason in checks:
        reasons.loc[mask] = reasons.loc[mask]+reason+";"
    expanded["decision"] = reasons.str.rstrip(";").replace("", "accepted")
    expanded["leak_violation"] = ~expanded.contributor_in_allowed | expanded.contributor_in_embargo
    contributors = set(expanded.contributing_disease_id.dropna())
    diseases = sorted(set(p.disease_id) | set(g.disease_id) | allowed | contributors)
    decisions = pd.DataFrame({"disease_id": diseases})
    for source, field, label in [(p, "hpo_id", "phenotype"), (g, "gene_id", "gene")]:
        group = source.groupby("disease_id", sort=True)[field]
        decisions[label+"_source_rows"] = decisions.disease_id.map(group.size()).fillna(0).astype(int)
        decisions["unique_"+field] = decisions.disease_id.map(group.nunique()).fillna(0).astype(int)
    decisions["has_both_source_types"] = decisions.phenotype_source_rows.gt(0) & decisions.gene_source_rows.gt(0)
    decisions["allowed"] = decisions.disease_id.isin(allowed)
    decisions["in_embargo"] = decisions.disease_id.isin(blocked)
    decisions["current_graph_contributor"] = decisions.disease_id.isin(contributors)
    decisions["in_cardiovascular_benchmark"] = decisions.disease_id.isin(benchmark)
    decisions["decision"] = "not_in_frozen_allowed_scope"
    decisions.loc[decisions.allowed, "decision"] = "allowed_background"
    decisions.loc[decisions.in_embargo, "decision"] = "embargoed"
    canonical_edge_genes = set(edge.loc[~edge.invalid_gene, "gene_id"])
    gene_ids = candidate_ids if candidate_ids is not None else set(g.gene_id) | canonical_edge_genes
    coverage = pd.DataFrame({"gene_id": sorted(gene_ids, key=int)})
    for name, subset in [("all_source", g), ("allowed_source", g.loc[g.disease_id.isin(allowed)])]:
        counts = subset.groupby("gene_id").disease_id.nunique()
        coverage[name+"_diseases"] = coverage.gene_id.map(counts).fillna(0).astype(int)
    coverage["current_HPO_edges"] = coverage.gene_id.map(edge.groupby("gene_id").size()).fillna(0).astype(int)
    all_source = set(p.disease_id) | set(g.disease_id)
    summary = {
        "phenotype_source_input_rows": len(phenotypes), "gene_source_input_rows": len(genes),
        "phenotype_source_retained_rows": len(p), "gene_source_retained_rows": len(g),
        "phenotype_source_diseases": p.disease_id.nunique(), "gene_source_diseases": g.disease_id.nunique(),
        "all_source_diseases": len(all_source),
        "diseases_with_both_source_types": len(set(p.disease_id) & set(g.disease_id)),
        "source_HPO_terms": p.hpo_id.nunique(), "source_genes": g.gene_id.nunique(),
        "source_unique_disease_gene_pairs": len(g[["disease_id", "gene_id"]].drop_duplicates()),
        "allowed_background_diseases": len(allowed), "embargo_identifiers": len(blocked),
        "current_graph_contributing_diseases": len(contributors), "current_HPO_gene_edges": len(edge),
        "current_HPO_gene_genes": edge.gene_id.nunique(), "current_HPO_terms": edge.hpo_id.nunique(),
        "lineage_contribution_records": len(expanded),
        "lineage_leak_rows": int(expanded.leak_violation.sum()),
        "lineage_invalid_rows": int(expanded.decision.ne("accepted").sum()),
        "malformed_source_rows": len(audit_rows), "benchmark_diseases": len(benchmark),
    }
    if candidate_ids is not None:
        summary["candidate_genes"] = len(candidate_ids)
        summary["source_gene_rows_outside_candidates"] = int((~g.gene_id.isin(candidate_ids)).sum())
    count_rows.append(dict(transformation="lineage_expansion_audit", input_records=len(edge),
        output_records=len(expanded), removed_records=0, unresolved_identifiers=int(
            expanded.contributing_disease_id.isna().sum()), duplicate_assertion_rows=int(
            expanded.duplicate_contribution.sum())))
    return dict(
        summary=pd.DataFrame([dict(metric=k, value=int(v)) for k, v in summary.items()]),
        disease_decisions=decisions,
        gene_coverage=coverage,
        lineage_audit=expanded,
        malformed_sources=pd.DataFrame(audit_rows, columns=["source_table", "input_row", "source_row",
            "disease_id", "original_disease_id", "original_entity_id", "canonical_entity_id", "reason"]),
        transformation_counts=pd.DataFrame(count_rows),
    )


def build_shared_pretraining_tables(
    phenotypes: pd.DataFrame,
    genes: pd.DataFrame,
    fold_allowed: list[pd.DataFrame],
    fold_embargo: list[pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Prepare one shared five-fold-safe disease dataset; do not fit a model.

    Eligibility is the intersection of all five allowed scopes minus the union
    of all five embargoes, and requires valid sources of both types. This is
    stricter than combining per-fold training sets, which can leak another
    fold's held-out disease. Source assertions, original IDs and source row
    references are preserved; HPO and DG remain separate without a Cartesian
    product. Malformed source rows fail closed and remain in the audit table.
    """
    if len(fold_allowed) != 5 or len(fold_embargo) != 5:
        raise ValueError("Shared pretraining requires all five frozen fold scopes")
    allowed_sets: list[set[str]] = []
    blocked_sets: list[set[str]] = []
    fold_counts = []
    for number, (allowed, blocked) in enumerate(zip(fold_allowed, fold_embargo, strict=True)):
        a = _ids(allowed, "disease_id", f"fold {number} allowed disease", r"MONDO:\d{7}")
        _require(blocked, {"disease_id"}, f"fold {number} embargo")
        b = set(blocked.disease_id.dropna().astype(str))
        if len(b) != len(blocked) or any(not x for x in b) or a & b:
            raise ValueError(f"Invalid fold {number} embargo or allowed/embargo overlap")
        allowed_sets.append(a); blocked_sets.append(b)
        fold_counts.append(dict(fold=number, allowed_diseases=len(a), embargo_identifiers=len(b)))
    every_allowed = set.intersection(*allowed_sets)
    any_blocked = set.union(*blocked_sets)
    shared_allowed = every_allowed-any_blocked
    # Reuse the canonical validation and malformed-source audit. The empty
    # lineage explicitly means this helper constructs no background graph.
    check = audit_disease_scope(phenotypes, genes,
        pd.DataFrame({"disease_id": sorted(shared_allowed)}),
        pd.DataFrame({"disease_id": sorted(any_blocked)}),
        pd.DataFrame(columns=["hpo_id", "gene_id", "contributing_disease_ids"]))
    malformed = check["malformed_sources"].copy()
    valid: list[pd.DataFrame] = []
    for name, table in [("phenotypes", phenotypes), ("genes", genes)]:
        if "pretraining_input_row" in table:
            raise ValueError("Reserved pretraining_input_row column already exists")
        bad = set(malformed.loc[malformed.source_table.eq(name), "input_row"])
        rows = table.copy().reset_index(drop=True)
        rows.insert(0, "pretraining_input_row", range(len(rows)))
        valid.append(rows.loc[~rows.pretraining_input_row.isin(bad)].copy())
    p, g = valid
    both = set(p.disease_id.astype(str)) & set(g.disease_id.astype(str))
    eligible = shared_allowed & both
    out_p = p.loc[p.disease_id.astype(str).isin(eligible)].reset_index(drop=True)
    out_g = g.loc[g.disease_id.astype(str).isin(eligible)].reset_index(drop=True)
    source_ids = set(phenotypes.disease_id.astype("string").fillna("<unresolved>")) | set(
        genes.disease_id.astype("string").fillna("<unresolved>"))
    decisions = pd.DataFrame({"disease_id": sorted(source_ids)})
    decisions["allowed_fold_count"] = decisions.disease_id.map(
        {d: sum(d in s for s in allowed_sets) for d in source_ids}).astype(int)
    decisions["embargo_fold_count"] = decisions.disease_id.map(
        {d: sum(d in s for s in blocked_sets) for d in source_ids}).astype(int)
    for table, field, label in [(p, "hpo_id", "phenotype"), (g, "gene_id", "gene")]:
        group = table.groupby("disease_id")[field]
        decisions[label+"_source_rows"] = decisions.disease_id.map(group.size()).fillna(0).astype(int)
        decisions["unique_"+field] = decisions.disease_id.map(group.nunique()).fillna(0).astype(int)
    decisions["eligible"] = decisions.disease_id.isin(eligible)
    decisions["decision"] = "eligible_shared_pretraining"
    missing = decisions.phenotype_source_rows.eq(0) | decisions.gene_source_rows.eq(0)
    decisions.loc[missing, "decision"] = "missing_valid_source_type"
    decisions.loc[decisions.allowed_fold_count.lt(5), "decision"] = "not_allowed_in_every_fold"
    decisions.loc[decisions.embargo_fold_count.gt(0), "decision"] = "excluded_union_embargo"
    invalid_disease = ~decisions.disease_id.astype("string").str.fullmatch(r"MONDO:\d{7}").fillna(False)
    decisions.loc[invalid_disease, "decision"] = "invalid_canonical_disease_id"
    shared = decisions.loc[decisions.eligible].reset_index(drop=True)
    counts = dict(
        folds=5, input_source_diseases=len(source_ids), intersection_allowed_diseases=len(every_allowed),
        union_embargo_identifiers=len(any_blocked), shared_scope_before_source_completeness=len(shared_allowed),
        shared_diseases=len(shared), input_phenotype_records=len(phenotypes), output_phenotype_records=len(out_p),
        removed_phenotype_records=len(phenotypes)-len(out_p), input_gene_records=len(genes),
        output_gene_records=len(out_g), removed_gene_records=len(genes)-len(out_g),
        unresolved_source_rows=len(malformed),
        unique_shared_disease_HPO_pairs=len(out_p[["disease_id", "hpo_id"]].drop_duplicates()),
        unique_shared_disease_gene_pairs=len(out_g[["disease_id", "gene_id"]].drop_duplicates()),
        shared_genes=out_g.gene_id.nunique(), shared_HPO_terms=out_p.hpo_id.nunique(),
        duplicate_phenotype_assertion_rows=int(out_p.duplicated(["disease_id", "hpo_id"]).sum()),
        duplicate_gene_assertion_rows=int(out_g.duplicated(["disease_id", "gene_id"]).sum()),
    )
    return dict(shared_diseases=shared, shared_phenotypes=out_p, shared_genes=out_g,
        shared_exclusions=decisions, shared_source_audit=malformed,
        shared_counts=pd.DataFrame([dict(metric=k, value=int(v)) for k, v in counts.items()]),
        shared_fold_counts=pd.DataFrame(fold_counts))
