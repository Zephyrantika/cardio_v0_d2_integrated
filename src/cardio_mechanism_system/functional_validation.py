"""Measured-scope functional recovery without modifying frozen predictions."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from phenotype_network_v0.evaluation.cardio_optimization import (
    gene_lookups, resolve_published_gene,
)


def map_assay_genes(
    frame: pd.DataFrame, candidates: pd.DataFrame, symbol_column: str,
    ensembl_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Preserve unresolved rows and exclude every conflicting canonical duplicate."""
    result = frame.copy()
    ensembl, symbols = gene_lookups(candidates)
    pairs = [resolve_published_gene(
        str(row.get(ensembl_column, "")) if ensembl_column else "",
        str(row[symbol_column]), ensembl, symbols) for row in result.to_dict("records")]
    result["gene_id"] = [p[0] for p in pairs]
    result["mapping_status"] = [p[1] for p in pairs]
    duplicate = result.gene_id.notna() & result.gene_id.duplicated(keep=False)
    result["eligible_unique_mapping"] = result.gene_id.notna() & ~duplicate
    result["exclusion_reason"] = np.where(duplicate, "multiple_source_rows_for_current_gene",
        np.where(result.gene_id.isna(), result.mapping_status, ""))
    selected = result.loc[result.eligible_unique_mapping].copy()
    audit = result.loc[~result.eligible_unique_mapping].copy()
    counts = {"input_rows": len(frame), "output_unique_mapped_rows": len(selected),
        "excluded_rows": len(audit), "unresolved_identifier_rows": int(result.gene_id.isna().sum()),
        "duplicate_canonical_rows_excluded": int(duplicate.sum()),
        "unresolved_source_identifiers": result.loc[result.gene_id.isna(), symbol_column].tolist(),
        "exclusion_reasons": result.loc[~result.eligible_unique_mapping,
                                        "exclusion_reason"].value_counts().to_dict(),
        "row_accounting_passed": len(frame) == len(selected) + len(audit)}
    return result, selected, counts


def benjamini_hochberg(values: np.ndarray) -> np.ndarray:
    """Adjust finite p values while preserving missing entries and input order."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if np.isinf(values).any() or ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("Invalid probability")
    result = np.full(len(values), np.nan)
    indices = np.flatnonzero(finite)
    ordered = indices[np.argsort(values[indices], kind="stable")]
    if len(ordered):
        adjusted = values[ordered] * len(ordered) / np.arange(1, len(ordered) + 1)
        result[ordered] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return result


def normalize_ranking(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate preexisting ranks and scores; never rerank by assay outcomes."""
    result = frame[["gene_id", "rank", "score"]].copy()
    result["gene_id"] = result.gene_id.astype(str)
    if result.gene_id.duplicated().any() or result["rank"].duplicated().any():
        raise ValueError("Duplicate frozen identifiers or ranks")
    if not np.isfinite(result[["rank", "score"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite frozen ranking")
    result = result.sort_values("rank").reset_index(drop=True)
    if not np.array_equal(result["rank"].to_numpy(), np.arange(1, len(result) + 1)):
        raise ValueError("Frozen ranks must cover the complete candidate universe")
    if (np.diff(result.score.to_numpy(dtype=float)) > 1e-14).any():
        raise ValueError("Frozen rank disagrees with score order")
    return result


def boundary_expected_hits(frame: pd.DataFrame, k: int) -> tuple[float, int, int]:
    """Average inclusion over exact-score ties at a fixed rank boundary."""
    if frame.empty or k <= 0:
        return 0.0, 0, 0
    n = min(k, len(frame))
    cutoff = float(frame.iloc[n - 1].score)
    above, tied = frame.score.gt(cutoff), frame.score.eq(cutoff)
    remaining = n - int(above.sum())
    expected = float(frame.loc[above, "assay_hit"].sum())
    expected += remaining / int(tied.sum()) * float(frame.loc[tied, "assay_hit"].sum())
    return expected, int(tied.sum()), remaining


def assay_recovery(
    ranking: pd.DataFrame, assay: pd.DataFrame, method: str,
    global_k: list[int], measured_k: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate only measured genes; a nonhit is not a confirmed disease negative."""
    ranked = normalize_ranking(ranking)
    if assay.gene_id.isna().any() or assay.gene_id.duplicated().any():
        raise ValueError("Assay requires uniquely mapped measured genes")
    if not assay.assay_hit.isin([True, False]).all():
        raise ValueError("Missing or invalid assay result")
    merged = ranked.merge(assay[["gene_id", "assay_hit"]], how="left",
                          on="gene_id", validate="one_to_one")
    measured = merged.loc[merged.assay_hit.notna()].copy()
    measured["assay_hit"] = measured.assay_hit.astype(bool)
    if len(measured) != len(assay):
        raise ValueError("Assayed identifiers outside frozen candidate universe")
    population, total_hits = len(measured), int(measured.assay_hit.sum())
    base = total_hits / population if population else 0.0
    records: list[dict[str, Any]] = []
    for scope, thresholds in [("global_top", global_k), ("measured_top", measured_k)]:
        for k in thresholds:
            selected = merged.head(k) if scope == "global_top" else measured.head(k)
            observed = selected.loc[selected.assay_hit.notna()]
            hits, count = int(observed.assay_hit.sum()), len(observed)
            # Global tie expectation must preserve missingness: report expected measured
            # count separately; do not manufacture negative outcomes for unmeasured genes.
            source = merged.copy() if scope == "global_top" else measured.copy()
            source["assay_hit"] = source.assay_hit.fillna(False).astype(bool)
            tied_hits, tie_size, tie_selected = boundary_expected_hits(source, k)
            if scope == "global_top":
                source["assay_hit"] = merged.assay_hit.notna()
                tied_measured, _, _ = boundary_expected_hits(source, k)
            else:
                tied_measured = float(count)
            nominal = float(hypergeom.sf(hits - 1, population, total_hits, count)) if count else 1.0
            records.append({"method": method, "scope": scope, "k": k,
                "candidate_count": len(ranked), "measured_universe": population,
                "assay_hits_in_universe": total_hits, "measured_selected": count,
                "unmeasured_selected": len(selected) - count,
                "assay_hits_selected": hits, "random_expected_hits": count * base,
                "assay_hit_fraction": hits / count if count else None,
                "assay_recall": hits / total_hits if total_hits else None,
                "random_assay_hit_fraction": base,
                "enrichment": hits / count / base if count and base else None,
                "enrichment_p_nominal": nominal,
                "boundary_tie_size": tie_size, "boundary_tie_selected": tie_selected,
                "boundary_crosses_tie": tie_selected < tie_size,
                "tie_expected_hits": tied_hits, "tie_expected_measured": tied_measured,
                "disease_accuracy": False})
    measured["method"] = method
    measured["assay_scope_rank"] = np.arange(1, len(measured) + 1)
    return pd.DataFrame(records), measured
