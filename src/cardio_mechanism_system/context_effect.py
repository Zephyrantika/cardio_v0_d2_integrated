"""Fixed expression controls and full-universe functional ranking diagnostics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cardio_mechanism_system.data_optimization import rank_correlation
from cardio_mechanism_system.joint_cycle import ranking_metrics

METHODS = ("C0_original", "degree_only", "expression_only", "expression_degree_conditioned_only",
    "C0_expression_fixed", "C0_degree_control", "C0_mismatched_cell_control", "C0_primary_hepatocyte_reference")


def centered_percentile(values: pd.Series) -> pd.Series:
    """Average tied ranks on [0,1]; constants/singletons have neutral value 0.5."""
    if not np.isfinite(values.dropna().to_numpy(float)).all():
        raise ValueError("Nonfinite expression reference")
    number = values.notna().sum()
    return (values.rank(method="average") - .5) / number if number else values.astype(float)


def degree_strata(degree: pd.Series, gene_type: pd.Series, *, bins: int) -> pd.Series:
    """Keep equal degrees together and zero-degree nodes in their own stratum."""
    if bins < 1 or degree.isna().any() or (degree < 0).any() or len(degree) != len(gene_type):
        raise ValueError("Invalid degree stratification")
    group = pd.Series("zero", index=degree.index)
    positive = degree > 0
    group.loc[positive] = np.floor(centered_percentile(degree.loc[positive]) * bins).clip(0, bins - 1).astype(int).astype(str)
    kind = np.where(gene_type.eq("protein-coding"), "protein_coding", "other_gene_type")
    return pd.Series(kind, index=degree.index) + ":" + group


def conditioned_percentile(values: pd.Series, strata: pd.Series) -> pd.Series:
    """Rank available values inside fixed graph-derived strata, retaining unknowns."""
    if len(values) != len(strata) or strata.isna().any():
        raise ValueError("Invalid conditional reference")
    return values.groupby(strata, sort=False).transform(centered_percentile)


def bounded_rerank(baseline: np.ndarray, percentiles: np.ndarray, *, weight: float) -> np.ndarray:
    """Apply a frozen score multiplier; unknowns are neutral and C0 zeros persist."""
    base, reference = np.asarray(baseline, float), np.asarray(percentiles, float)
    if base.ndim != 1 or base.shape != reference.shape or not np.isfinite(base).all() or (base < 0).any():
        raise ValueError("Invalid baseline/context dimensions")
    if not 0 <= weight < 1 or np.isinf(reference).any() or ((reference[np.isfinite(reference)] < 0) | (reference[np.isfinite(reference)] > 1)).any():
        raise ValueError("Invalid percentile or fixed weight")
    factor = 1 + weight * (2 * np.where(np.isnan(reference), .5, reference) - 1)
    return base * factor


def hepatocyte_reference(
    contexts: pd.DataFrame, registry: pd.DataFrame, *, minimum_cells: int, minimum_donors: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weight subtypes within donor, then weight donor expression percentiles equally."""
    meta = registry.loc[registry.source_id.eq("GSE115469") & registry.cell_context.str.startswith("Hepatocyte")].copy()
    if meta.context_id.duplicated().any() or minimum_cells < 1 or minimum_donors < 1:
        raise ValueError("Invalid hepatocyte context registry")
    if meta.empty or meta.cells.isna().any() or (meta.cells <= 0).any():
        raise ValueError("Missing or nonpositive hepatocyte sample sizes")
    totals = meta.groupby("sample_id").cells.sum()
    meta["donor_total_hepatocytes"] = meta.sample_id.map(totals)
    meta["included_donor"] = meta.donor_total_hepatocytes.ge(minimum_cells)
    meta["exclusion_reason"] = np.where(meta.included_donor, "", "below_minimum_hepatocytes")
    selected = contexts.loc[contexts.source_id.eq("GSE115469") & contexts.usable & contexts.gene_id.notna()]
    selected = selected.merge(meta.loc[meta.included_donor, ["context_id", "sample_id", "cells"]], on="context_id", validate="many_to_one")
    if selected.duplicated(["gene_id", "context_id"]).any():
        raise ValueError("Duplicate usable hepatocyte identity")
    if selected.mean_expression.isna().any() or not np.isfinite(selected.mean_expression).all():
        raise ValueError("Usable hepatocyte expression is not finite")
    selected["weighted_expression"] = selected.mean_expression * selected.cells
    summary = selected.groupby(["sample_id", "gene_id"], sort=True).agg(
        expression_sum=("weighted_expression", "sum"), cells=("cells", "sum")).reset_index()
    summary["mean_processed_expression"] = summary.expression_sum / summary.cells
    summary["donor_expression_percentile"] = summary.groupby("sample_id").mean_processed_expression.transform(centered_percentile)
    genes = summary.groupby("gene_id", sort=True).agg(
        primary_hepatocyte_percentile=("donor_expression_percentile", "mean"), donors=("sample_id", "nunique")).reset_index()
    genes["reference_eligible"] = genes.donors.ge(minimum_donors)
    genes.loc[~genes.reference_eligible, "primary_hepatocyte_percentile"] = np.nan
    return genes, meta


def frozen_scores(features: pd.DataFrame, *, cell: str, weight: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return all controls from predeclared cell identities without endpoint input."""
    if features.gene_id.duplicated().any() or cell not in {"HuH7", "HepG2", "endothelial"}:
        raise ValueError("Invalid prediction context")
    base = features.C0_score.to_numpy(float)
    missing = np.full(len(features), np.nan)
    matched = features["expression_percentile_" + cell].to_numpy(float) if cell != "endothelial" else missing
    conditional = features["conditioned_percentile_" + cell].to_numpy(float) if cell != "endothelial" else missing
    other = "HepG2" if cell == "HuH7" else "HuH7"
    mismatch = features["conditioned_percentile_" + other].to_numpy(float) if cell != "endothelial" else missing
    primary = features.conditioned_percentile_primary_hepatocyte.to_numpy(float) if cell != "endothelial" else missing
    values = dict(C0_original=base.copy(), degree_only=features.PPI_degree.to_numpy(float),
        expression_only=np.where(np.isnan(matched), .5, matched),
        expression_degree_conditioned_only=np.where(np.isnan(conditional), .5, conditional),
        C0_expression_fixed=bounded_rerank(base, conditional, weight=weight),
        C0_degree_control=bounded_rerank(base, features.degree_percentile.to_numpy(float), weight=weight),
        C0_mismatched_cell_control=bounded_rerank(base, mismatch, weight=weight),
        C0_primary_hepatocyte_reference=bounded_rerank(base, primary, weight=weight))
    return values, np.isfinite(conditional)


def complete_metrics(genes: np.ndarray, labels: np.ndarray, scores: np.ndarray, *, top_k: list[int]) -> dict[str, Any]:
    """Report deterministic ranks and tie-averaged Top-K alongside conventional AP."""
    genes, labels, scores = np.asarray(genes), np.asarray(labels), np.asarray(scores, float)
    if not len(genes) or len(set(genes)) != len(genes) or not top_k or min(top_k) < 1:
        raise ValueError("Empty/duplicate evaluation genes or invalid Top-K")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Outcome states must be binary author endpoint labels")
    labels = labels.astype(bool)
    result = ranking_metrics(genes, labels, scores, top_k)
    order = np.lexsort((genes.astype(np.int64), -scores))
    hit_ranks = np.flatnonzero(labels[order]) + 1
    result["positive_rank_median"] = float(np.median(hit_ranks)) if len(hit_ranks) else np.nan
    for k in top_k:
        actual = min(k, len(genes))
        cutoff = scores[order[actual - 1]]
        above, tied = scores > cutoff, scores == cutoff
        slots = actual - int(above.sum())
        expected = labels[above].sum() + slots * labels[tied].sum() / tied.sum()
        result[f"top{k}_tie_expected_hits"] = float(expected)
        result[f"top{k}_boundary_tie_size"] = int(tied.sum())
    return result


def matched_expression_null(
    labels: np.ndarray, baseline: np.ndarray, reference: np.ndarray, strata: np.ndarray,
    *, weight: float, draws: int, seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Permute only available context values within fixed degree/type strata."""
    if draws < 1 or len(labels) != len(reference) or len(strata) != len(labels):
        raise ValueError("Invalid matched null")
    if not 0 < labels.sum() < len(labels):
        raise ValueError("Matched null requires both measured outcome states")
    rng = np.random.default_rng(seed)
    base_ap = average_precision_score(labels, baseline)
    observed = average_precision_score(labels, bounded_rerank(baseline, reference, weight=weight)) - base_ap
    groups = [np.flatnonzero((strata == value) & np.isfinite(reference)) for value in sorted(set(strata))]
    rows = []
    for draw in range(draws):
        shuffled = reference.copy()
        for indices in groups:
            shuffled[indices] = reference[rng.permutation(indices)]
        ap = average_precision_score(labels, bounded_rerank(baseline, shuffled, weight=weight))
        rows.append(dict(draw=draw, AP=float(ap), AP_difference=float(ap - base_ap)))
    result = pd.DataFrame(rows)
    return result, dict(observed_AP_difference=float(observed), empirical_upper_p=float((1 + (result.AP_difference >= observed).sum()) / (draws + 1)),
        null_draws=draws, available_genes=int(np.isfinite(reference).sum()),
        exchangeability="degree_type_matched_available_genes_gene_dependencies_not_fully_modeled")


def context_diagnostic(features: pd.DataFrame, labels: np.ndarray, *, cell: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Describe endpoint frequency by context ranks without filtering evaluation."""
    values = features["expression_percentile_" + cell] if cell != "endothelial" else pd.Series(np.nan, index=features.index)
    groups = pd.Series("unknown", index=features.index)
    available = values.notna()
    groups.loc[available] = (np.floor(values.loc[available] * 5).clip(0, 4).astype(int) + 1).astype(str)
    frame = pd.DataFrame(dict(expression_bin=groups, author_hit=labels, PPI_degree=features.PPI_degree,
        degree_stratum=features.degree_stratum))
    summary = frame.groupby(["degree_stratum", "expression_bin"], sort=True).agg(
        measured_genes=("author_hit", "size"), author_hits=("author_hit", "sum"), median_degree=("PPI_degree", "median")).reset_index()
    summary["hit_fraction"] = summary.author_hits / summary.measured_genes
    correlation = rank_correlation(features.PPI_degree, values)
    return summary, dict(available_genes=int(available.sum()), unknown_genes=int((~available).sum()),
        expression_degree_spearman=correlation, matched_cell_reference=cell != "endothelial")
