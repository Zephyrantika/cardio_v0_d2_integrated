"""Post-evaluation source tracing, never an input to training or model selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from phenotype_network_v0.models.cross_species import CrossSpeciesIndex


def assertion_decisions(
    assertions: pd.DataFrame, retained: pd.DataFrame, audit: pd.DataFrame,
) -> pd.DataFrame:
    """Reconcile every raw assertion with its frozen retained or rejected row."""
    rejected = audit.loc[audit.source.eq("assertions"), ["source_row", "reason"]]
    kept = retained[["source_row", "gene_id", "mp_id"]].copy()
    kept["reason"] = "retained"
    decisions = pd.concat([kept, rejected], ignore_index=True)
    if (assertions.source_row.duplicated().any() or decisions.source_row.duplicated().any()
            or set(assertions.source_row) != set(decisions.source_row)):
        raise ValueError("Raw assertion source rows do not reconcile with frozen decisions")
    result = assertions.merge(decisions, on="source_row", validate="1:1")
    supplied = result.statistical_method.eq("Supplied as data")
    checks = {
        "allele": result.allele_accession_id.str.fullmatch(r"MGI:\d+", na=False),
        "colony": result.colony_id.fillna("").str.strip().ne(""),
        "procedure": result.procedure_stable_id.str.fullmatch(r"[A-Z0-9]+_[A-Z]+_\d{3}", na=False),
        "parameter": result.parameter_stable_id.str.fullmatch(
            r"[A-Z0-9]+_[A-Z]+_\d{3}_\d{3}", na=False,
        ),
        "sex": result.sex.isin(["male", "female", "both"]),
        "zygosity": result.zygosity.isin(["homozygote", "heterozygote", "hemizygote"]),
    }
    failures = [[] for _ in range(len(result))]
    for name, passed in checks.items():
        for index in np.flatnonzero((supplied & ~passed).to_numpy()):
            failures[index].append(name)
    result["supplied_provenance_failures"] = failures
    result["sex_only_provenance_rejection"] = (
        result.reason.eq("incomplete_supplied_experimental_provenance")
        & pd.Series([value == ["sex"] for value in failures], index=result.index)
    )
    # An explicit namespace, not an invitation to treat MPATH as MP.
    result["original_term_namespace"] = result.mp_term_id.str.split(":").str[0]
    return result.sort_values("source_row").reset_index(drop=True)


def source_gene_coverage(
    catalogue: pd.DataFrame, raw_orthologs: pd.DataFrame, accepted_orthologs: pd.DataFrame,
    lookup: dict[str, str], assertions: pd.DataFrame, edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build label-free coverage for all human genes, with raw row provenance."""
    if catalogue.gene_id.duplicated().any():
        raise ValueError("Duplicate human catalogue identifiers")
    orth = raw_orthologs.copy()
    orth["original_gene_id"] = orth.gene_id
    orth["gene_id"] = orth.original_gene_id.map(lookup)
    orth["identity_decision"] = np.where(
        orth.gene_id.isna(), "unresolved_human_identifier",
        np.where(orth.gene_id.eq(orth.original_gene_id), "current_identifier", "unique_history_replacement"),
    )
    orth["accepted_one_to_one"] = orth.source_row.isin(accepted_orthologs.source_row)
    if not set(accepted_orthologs.source_row) <= set(orth.source_row):
        raise ValueError("Accepted ortholog row absent from raw source")
    accepted = orth.loc[orth.accepted_one_to_one, ["source_row", "mouse_id", "gene_id"]]
    expected = accepted_orthologs[["source_row", "mouse_id", "gene_id"]]
    if not accepted.sort_values("source_row").reset_index(drop=True).equals(
        expected.sort_values("source_row").reset_index(drop=True)
    ):
        raise ValueError("Accepted ortholog identity differs from frozen source")
    if not set(edges.gene_id) <= set(catalogue.gene_id):
        raise ValueError("Mouse edge gene outside the human catalogue")

    # Multi-mapping raw links are diagnostic associations, never accepted orthology.
    links = orth.loc[orth.gene_id.notna(), ["gene_id", "mouse_id"]].drop_duplicates()
    linked = links.merge(
        assertions.rename(columns={"gene_id": "frozen_assertion_gene_id"}),
        left_on="mouse_id", right_on="marker_accession_id", how="inner",
    )
    linked = linked.drop_duplicates(["gene_id", "source_row"])
    rows = catalogue[["gene_id", "gene_symbol", "type_of_gene"]].copy()
    for column, frame, key in (
        ("raw_ortholog_rows", orth, "gene_id"),
        ("accepted_ortholog_rows", accepted_orthologs, "gene_id"),
        ("exported_assertion_rows", linked, "gene_id"),
        ("native_mp_terms", edges, "gene_id"),
    ):
        rows[column] = rows.gene_id.map(frame.groupby(key).size()).fillna(0).astype(int)
    rows["retained_assertion_rows"] = rows.gene_id.map(
        assertions.loc[assertions.reason.eq("retained")].groupby("gene_id").size()
    ).fillna(0).astype(int)
    rows["sex_only_rejected_rows"] = rows.gene_id.map(
        linked.loc[linked.sex_only_provenance_rejection].groupby("gene_id").source_row.nunique()
    ).fillna(0).astype(int)
    for column, frame, value in (
        ("raw_mouse_ids", orth, "mouse_id"),
        ("raw_ortholog_source_rows", orth, "source_row"),
        ("assertion_source_rows", linked, "source_row"),
    ):
        values = frame.groupby("gene_id")[value].agg(lambda group: sorted(set(group))).to_dict()
        rows[column] = rows.gene_id.map(lambda gene: values.get(gene, []))
    reasons = linked.groupby("gene_id").reason.agg(lambda group: sorted(set(group))).to_dict()
    rows["assertion_decisions"] = rows.gene_id.map(lambda gene: reasons.get(gene, []))
    rows["coverage_stage"] = np.select(
        [
            rows.native_mp_terms.gt(0),
            rows.raw_ortholog_rows.eq(0),
            rows.accepted_ortholog_rows.eq(0),
            rows.exported_assertion_rows.eq(0),
        ],
        [
            "native_mp_evidence",
            "no_ortholog_in_frozen_protein_coding_snapshot",
            "ortholog_not_accepted_one_to_one",
            "no_assertion_in_frozen_positive_export",
        ],
        default="all_exported_assertions_rejected",
    )
    return rows.reset_index(drop=True), orth.reset_index(drop=True)


def semantic_pair_trace(
    index: CrossSpeciesIndex, query_weights: pd.DataFrame, mp_ids: list[str],
    neutral_ic: pd.DataFrame, *, minimum_diseases: int, maximum_prevalence: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trace all query/MP pairs and every shared UPHENO gate without relaxing it."""
    if (minimum_diseases < 1 or not 0 < maximum_prevalence <= 1
            or query_weights.hpo_id.duplicated().any()
            or not np.isfinite(query_weights.weight).all() or query_weights.weight.lt(0).any()
            or not np.isclose(query_weights.weight.sum(), 1.)
            or neutral_ic.component.duplicated().any()):
        raise ValueError("Invalid semantic trace policy, weights or IC")
    values = neutral_ic.set_index("component").to_dict("index")
    records: list[dict[str, Any]] = []
    for hpo in query_weights.itertuples(index=False):
        for mp in sorted(set(mp_ids)):
            common = index.ancestors(hpo.hpo_id) & index.ancestors(mp) & index.neutral
            trained = {c for c in common if c in values and values[c]["ic"] > 0}
            supported = {c for c in trained if values[c]["training_disease_count"] >= minimum_diseases}
            eligible = {
                c for c in supported
                if values[c]["training_disease_count"] / values[c]["training_diseases"] <= maximum_prevalence
            }
            if eligible != {c for c in common if c in values and values[c]["eligible"] and values[c]["ic"] > 0}:
                raise ValueError("Frozen IC eligibility differs from declared gates")
            best = min(eligible, key=lambda c: (-values[c]["ic"], index.representative[c])) if eligible else None
            best_any = min(trained, key=lambda c: (-values[c]["ic"], index.representative[c])) if trained else None
            if hpo.hpo_id not in index.component:
                reason = "query_hpo_absent_from_upheno"
            elif mp not in index.component:
                reason = "mouse_mp_absent_from_upheno"
            elif not common:
                reason = "no_shared_neutral_ancestor"
            elif not trained:
                reason = "no_shared_positive_training_ic"
            elif not supported:
                reason = "below_minimum_training_disease_support"
            elif not eligible:
                reason = "only_overly_prevalent_shared_ancestors"
            elif hpo.weight <= 0:
                reason = "eligible_match_but_zero_query_weight"
            else:
                reason = "positive_weight_eligible_match"
            records.append({
                "hpo_id": hpo.hpo_id, "mp_id": mp, "query_weight": float(hpo.weight),
                "reason": reason, "shared_neutral_count": len(common),
                "positive_ic_shared_count": len(trained), "supported_shared_count": len(supported),
                "eligible_shared_count": len(eligible),
                "eligible_ancestor_id": index.representative[best] if best is not None else None,
                "resnik_ic": float(values[best]["ic"]) if best is not None else 0.,
                "best_unfiltered_ancestor_id": index.representative[best_any] if best_any is not None else None,
                "best_unfiltered_ic": float(values[best_any]["ic"]) if best_any is not None else 0.,
                "shared_ancestor_ids": sorted(index.representative[c] for c in common),
            })
    pairs = pd.DataFrame(records)
    if pairs.empty:
        raise ValueError("Semantic trace requires at least one query and mouse MP")
    best_per_query = pairs.groupby("hpo_id").resnik_ic.max()
    score = sum(float(row.weight) * float(best_per_query[row.hpo_id]) for row in query_weights.itertuples())
    active = pairs.loc[pairs.query_weight.gt(0)]
    return pairs, {
        "recomputed_mouse_score": score,
        "query_hpo_count": len(query_weights), "positive_weight_hpo_count": int(query_weights.weight.gt(0).sum()),
        "gene_mp_terms": len(set(mp_ids)), "traced_hpo_mp_pairs": len(pairs),
        "positive_weight_eligible_pairs": int(
            (active.eligible_shared_count.gt(0)).sum()
        ),
        "active_pair_reasons": sorted(set(active.reason)),
        "best_unfiltered_ic": float(active.best_unfiltered_ic.max()) if len(active) else 0.,
        "semantic_stage": (
            "nonzero_mouse_score" if score > 0
            else "only_overly_prevalent_shared_ancestors"
            if len(active) and active.supported_shared_count.gt(0).any()
            else "no_eligible_active_pair"
        ),
    }
