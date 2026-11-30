"""Fixed, label-free human/mouse channel scoring and deterministic ranking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ARMS = ("human_legacy", "human_complete", "mouse_only", "dual_channel")
SCOPES = ("all_human", "matched_legacy", "protein_coding")
CUTOFFS = (1, 10, 20, 100, 500)


def mouse_query_max_scores(
    matches: pd.DataFrame,
    edges: pd.DataFrame,
    hpo_ids: tuple[str, ...],
    hpo_weights: np.ndarray,
    candidate_ids: tuple[str, ...],
) -> np.ndarray:
    """Average each query HPO's best MP match per gene; never sum MP counts."""
    weights = np.asarray(hpo_weights, dtype=float)
    if (len(hpo_ids) != len(set(hpo_ids)) or len(weights) != len(hpo_ids)
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.isclose(weights.sum(), 1.)):
        raise ValueError("Query HPOs must be unique with normalized nonnegative weights")
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Duplicate candidate identifiers")
    if not {"hpo_id", "mp_id", "resnik_ic"} <= set(matches):
        raise ValueError("Missing semantic match columns")
    if (matches.duplicated(["hpo_id", "mp_id"]).any()
            or not np.isfinite(matches.resnik_ic).all() or matches.resnik_ic.le(0).any()):
        raise ValueError("Semantic matches must be unique and strictly positive")
    if (edges.duplicated(["mp_id", "gene_id"]).any()
            or not set(edges.gene_id) <= set(candidate_ids)):
        raise ValueError("Mouse edges must be unique and inside the fixed candidates")
    gene_index = {gene: index for index, gene in enumerate(candidate_ids)}
    mp_genes = {
        mp: np.asarray([gene_index[gene] for gene in group.gene_id], dtype=np.int64)
        for mp, group in edges.groupby("mp_id", sort=True)
    }
    groups = {hpo: group for hpo, group in matches.groupby("hpo_id", sort=True)}
    result = np.zeros(len(candidate_ids), dtype=float)
    for hpo, weight in zip(hpo_ids, weights, strict=True):
        best = np.zeros(len(candidate_ids), dtype=float)
        group = groups.get(hpo)
        if group is not None and weight > 0:
            for row in group.itertuples(index=False):
                indices = mp_genes.get(row.mp_id)
                if indices is not None:
                    best[indices] = np.maximum(best[indices], float(row.resnik_ic))
        result += weight * best
    return result


def fuse_channels(human: np.ndarray, mouse: np.ndarray) -> np.ndarray:
    """Equal-weight L1-normalized active channels, with exact zero preservation."""
    arrays = [np.asarray(human, dtype=float), np.asarray(mouse, dtype=float)]
    if arrays[0].shape != arrays[1].shape or arrays[0].ndim != 1:
        raise ValueError("Channel dimensions differ")
    if any(not np.isfinite(a).all() or (a < 0).any() for a in arrays):
        raise ValueError("Channel scores must be finite and nonnegative")
    active = [a / a.sum() for a in arrays if a.sum() > 0]
    return np.mean(active, axis=0) if active else np.zeros_like(arrays[0])


def score_ranks(gene_ids: tuple[str, ...], scores: np.ndarray) -> np.ndarray:
    """Return one-based ranks aligned to the input, breaking ties by numeric ID."""
    values = np.asarray(scores, dtype=float)
    if (values.shape != (len(gene_ids),) or not np.isfinite(values).all()
            or (values < 0).any() or len(set(gene_ids)) != len(gene_ids)):
        raise ValueError("Invalid candidate scores")
    order = np.lexsort((np.asarray(gene_ids, dtype=np.int64), -values))
    ranks = np.empty(len(values), dtype=np.int32)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.int32)
    return ranks


def tie_diagnostics(scores: np.ndarray, positive_mask: np.ndarray) -> dict[str, Any]:
    """Expose tie uncertainty; numeric-ID tie breaking is not biological evidence."""
    values = np.asarray(scores, dtype=float)
    positives = np.asarray(positive_mask, dtype=bool)
    if values.shape != positives.shape or values.ndim != 1:
        raise ValueError("Tie diagnostic dimensions differ")
    _, counts = np.unique(values, return_counts=True)
    result: dict[str, Any] = {
        "positive_score_candidates": int((values > 0).sum()),
        "zero_score_candidates": int((values == 0).sum()),
        "distinct_scores": int(len(counts)),
        "largest_tie": int(counts.max()) if len(counts) else 0,
        "positive_genes_with_nonzero_score": int((positives & (values > 0)).sum()),
        "best_positive_tie_start": None, "best_positive_tie_end": None,
        "mrr_tie_optimistic": 0., "mrr_tie_pessimistic": 0.,
    }
    if positives.any():
        best = values[positives].max()
        start = int((values > best).sum()) + 1
        # Place all tied nonpositives ahead of the first tied positive.
        end = int((values > best).sum() + ((values == best) & ~positives).sum()) + 1
        result.update({
            "best_positive_tie_start": start, "best_positive_tie_end": end,
            "mrr_tie_optimistic": 1. / start, "mrr_tie_pessimistic": 1. / end,
        })
    return result
