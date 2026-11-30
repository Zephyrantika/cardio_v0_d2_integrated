"""Source-level lineage and independently expressed disease contribution algebra."""
from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

import numpy as np
import pandas as pd

from cardio_mechanism_system.new_source_evaluation import eligible_assay


def pmid_tokens(value: Any) -> list[str]:
    """Accept explicit PMID tokens only, preserving an empty unknown list."""
    return sorted(set(re.findall(r"\bPMID\s*:\s*(\d+)\b", str(value), re.I)), key=int)


def raw_line_links(frame: pd.DataFrame, raw: pd.DataFrame, kind: str) -> list[list[int]]:
    """Recover exact raw record matches, retaining all matches when ambiguous.

    Original IDs are used. Recovered rows are physical lines from _read_source;
    a processed table ordinal is never represented as an original line number.
    """
    def clean(value: Any) -> str:
        return "" if pd.isna(value) else str(value).strip()

    def gene(value: Any) -> str:
        return clean(value).removeprefix("NCBIGene:")

    lookup: dict[tuple[str, ...], list[int]] = defaultdict(list)
    if kind == "phenotype":
        for row in raw.to_dict("records"):
            key = tuple(clean(row[k]) for k in ["database_id", "hpo_id", "reference", "evidence", "frequency"])
            lookup[key].append(int(row["source_row"]))
        return [lookup.get(tuple(clean(row.get(k)) for k in ["original_disease_id", "original_hpo_id", "reference", "evidence"]) +
                           (clean(row.get("frequency_raw")) if pd.notna(row.get("frequency_raw")) else clean(row.get("frequency")),), [])
                for row in frame.to_dict("records")]
    if kind != "gene":
        raise ValueError("Unknown source relation")
    for row in raw.to_dict("records"):
        key = (clean(row["disease_id"]), gene(row["ncbi_gene_id"]), clean(row["association_type"]), clean(row["source"]))
        lookup[key].append(int(row["source_row"]))
    return [lookup.get((clean(row["original_disease_id"]), gene(row["original_gene_id"]),
                        clean(row["association_type"]), clean(row["source"])), []) for row in frame.to_dict("records")]


def source_ledger(
    frame: pd.DataFrame, *, kind: str, artifact: str, artifact_sha256: str,
    raw_artifact: str, raw_sha256: str, raw: pd.DataFrame,
) -> pd.DataFrame:
    """Record every source row and aggregation key without asserting independence."""
    result = frame.copy().reset_index(drop=True)
    result.insert(0, "processed_ordinal", np.arange(len(result)))
    result["record_id"] = kind + ":" + result.processed_ordinal.astype(str)
    result["relation_kind"] = kind
    result["processed_artifact"], result["processed_sha256"] = artifact, artifact_sha256
    result["raw_artifact"], result["raw_sha256"] = raw_artifact, raw_sha256
    result["recovered_raw_lines"] = raw_line_links(frame, raw, kind)
    result["raw_link_status"] = result.recovered_raw_lines.map(
        lambda lines: "unique_exact_raw_record" if len(lines) == 1 else "multiple_exact_raw_records" if lines else "unresolved_raw_record")
    result["ordinal_is_raw_line"] = False
    endpoint = "hpo_id" if kind == "phenotype" else "gene_id"
    result["aggregation_key"] = result.disease_id.astype(str) + "|" + result[endpoint].astype(str)
    result["aggregation_group_rows"] = result.groupby("aggregation_key").record_id.transform("size")
    if kind == "phenotype":
        result["original_frequency_text"] = [str(r.get("frequency_raw")).strip() if pd.notna(r.get("frequency_raw"))
            else str(r.get("frequency")).strip() if pd.notna(r.get("frequency")) else "" for r in frame.to_dict("records")]
        result["aggregation_function"] = "maximum_frequency_not_sum"
        result["selected_maximum_frequency"] = result.groupby("aggregation_key").frequency_weight.transform("max")
        result["attains_maximum_frequency"] = result.frequency_weight.eq(result.selected_maximum_frequency)
        result["explicit_phenotype_pmids"] = result.reference.map(pmid_tokens)
    else:
        result["aggregation_function"] = "unique_disease_gene_not_row_count"
        result["explicit_phenotype_pmids"] = [[] for _ in range(len(result))]
    result["gene_association_study_id"] = "unknown_not_provided"
    result["independent_study_support_proven"] = False
    result["analysis_role"] = "frozen_prediction_input_not_functional_labels"
    return result


def disease_contributions(
    phenotypes: pd.DataFrame, genes: pd.DataFrame, ic: pd.DataFrame,
    candidate_ids: set[str],
) -> pd.DataFrame:
    """Vectorize the original formula while retaining source-record joins.

    Counts include resolved genes outside the candidate set. No source row
    multiplicity enters the contribution. IC is the frozen training-only IC.
    """
    if phenotypes[["disease_id", "hpo_id", "frequency_weight"]].isna().any().any():
        raise ValueError("Missing phenotype input")
    if not np.isfinite(phenotypes.frequency_weight).all() or phenotypes.frequency_weight.lt(0).any():
        raise ValueError("Invalid frequency input")
    if genes[["disease_id", "gene_id"]].isna().any().any() or ic.hpo_id.duplicated().any():
        raise ValueError("Unresolved gene or duplicate IC input")
    p = phenotypes.reset_index(drop=True).copy()
    p["phenotype_record_id"] = "phenotype:" + p.index.astype(str)
    p = p.groupby(["disease_id", "hpo_id"], as_index=False).agg(
        frequency_weight=("frequency_weight", "max"), phenotype_record_ids=("phenotype_record_id", list))
    g = genes.reset_index(drop=True).copy()
    g["gene_record_id"] = "gene:" + g.index.astype(str)
    g = g.groupby(["disease_id", "gene_id"], as_index=False).agg(gene_record_ids=("gene_record_id", list))
    p["disease_hpo_count"] = p.groupby("disease_id").hpo_id.transform("size")
    g["disease_gene_count_including_outside"] = g.groupby("disease_id").gene_id.transform("size")
    result = p.merge(g, on="disease_id", validate="many_to_many").merge(ic[["hpo_id", "ic"]], on="hpo_id", how="left", validate="many_to_one")
    if result.ic.isna().any() or not np.isfinite(result.ic).all() or result.ic.lt(0).any():
        raise ValueError("Missing or invalid train IC")
    result["contribution"] = result.frequency_weight * result.ic / (result.disease_hpo_count * result.disease_gene_count_including_outside)
    result["in_candidate_scope"] = result.gene_id.isin(candidate_ids)
    result["edge_id"] = result.hpo_id.astype(str) + "|" + result.gene_id.astype(str)
    result["independent_study_contribution"] = False
    return result.sort_values(["hpo_id", "gene_id", "disease_id"], kind="stable").reset_index(drop=True)


def aggregate_contributions(
    contributions: pd.DataFrame, clip_quantile: float, *, fixed_cap: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clip before excluding outside candidates, as in the frozen original graph."""
    if not 0 < clip_quantile <= 1:
        raise ValueError("Invalid clipping quantile")
    if contributions.duplicated(["disease_id", "hpo_id", "gene_id"]).any():
        raise ValueError("Duplicate disease contribution")
    if not np.isfinite(contributions.contribution).all() or contributions.contribution.lt(0).any():
        raise ValueError("Invalid disease contribution")
    edges = contributions.groupby(["hpo_id", "gene_id"], as_index=False).agg(
        raw_weight=("contribution", "sum"), contributing_disease_count=("disease_id", "nunique"),
        contributing_disease_ids=("disease_id", lambda s: sorted(set(s))), in_candidate_scope=("in_candidate_scope", "all"))
    transformed = np.log1p(edges.raw_weight.to_numpy(float))
    cap = float(np.quantile(transformed, clip_quantile)) if fixed_cap is None and len(edges) else float(fixed_cap or 0.)
    if not np.isfinite(cap) or cap < 0:
        raise ValueError("Invalid fixed clipping cap")
    clipped = np.minimum(transformed, cap)
    divisor = cap if fixed_cap is not None else float(clipped.max(initial=0.))
    edges["weight"] = clipped / divisor if divisor > 0 else 0.
    outside = int((~edges.in_candidate_scope).sum())
    selected = edges.loc[edges.in_candidate_scope].drop(columns="in_candidate_scope").sort_values(["hpo_id", "gene_id"], kind="stable").reset_index(drop=True)
    return selected, {"contribution_rows": len(contributions), "all_edges_including_outside": len(edges),
                      "outside_candidate_edges": outside, "output_edges": len(selected), "clip_cap": cap,
                      "positive_edges": int(selected.weight.gt(0).sum()), "zero_weight_edges": int(selected.weight.eq(0).sum())}


def remap_assay(
    frame: pd.DataFrame, candidates: pd.DataFrame, symbol: str, *, ensembl_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply frozen symbols/unique synonyms and reject independently known ID conflicts."""
    full, _, qc = eligible_assay(frame, candidates, symbol, mapping_policy="unique_ncbi_synonym_sensitivity")
    full["identifier_conflict"] = False
    if ensembl_column is not None:
        lookup: dict[str, set[str]] = defaultdict(set)
        for row in candidates.itertuples(index=False):
            for identifier in str(row.dbXrefs).split("|"):
                if identifier.startswith("Ensembl:ENSG"):
                    lookup[identifier.split(":", 1)[1].split(".")[0]].add(str(row.gene_id))
        conflict = [bool(ids) and (len(ids) != 1 or (pd.notna(gene) and gene not in ids))
                    for value, gene in zip(full[ensembl_column].astype(str), full.gene_id)
                    for ids in [lookup.get(value.split(".")[0], set())]]
        full["identifier_conflict"] = conflict
        full.loc[full.identifier_conflict, "eligible_assay"] = False
        full.loc[full.identifier_conflict, "exclusion_reason"] = "ensembl_symbol_conflict_or_ambiguous_ensembl"
    selected = full.loc[full.eligible_assay].copy()
    selected["assay_hit"] = selected.assay_hit.astype(bool)
    qc.update(output_measured_genes=len(selected), excluded_rows=len(full)-len(selected),
              output_assay_hits=int(selected.assay_hit.sum()), identifier_conflicts=int(full.identifier_conflict.sum()),
              exclusion_reasons=full.loc[~full.eligible_assay, "exclusion_reason"].value_counts().to_dict(),
              row_accounting_passed=len(full) == len(selected) + int((~full.eligible_assay).sum()))
    return full, selected, qc
