"""Sparse compilation of the existing per-query maximum Resnik scorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class CompiledMouseScores:
    """Cache per-HPO gene maxima, without changing query accumulation order."""

    def __init__(
        self, matches: pd.DataFrame, edges: pd.DataFrame, candidate_ids: tuple[str, ...],
    ) -> None:
        if (len(set(candidate_ids)) != len(candidate_ids)
                or not {"hpo_id", "mp_id", "resnik_ic"} <= set(matches)
                or not {"mp_id", "gene_id"} <= set(edges)):
            raise ValueError("Invalid mouse scoring inputs")
        if (matches.duplicated(["hpo_id", "mp_id"]).any()
                or not np.isfinite(matches.resnik_ic).all() or matches.resnik_ic.le(0).any()
                or edges.duplicated(["mp_id", "gene_id"]).any()
                or not set(edges.gene_id) <= set(candidate_ids)):
            raise ValueError("Duplicate, nonfinite or out-of-scope mouse evidence")
        self.candidate_ids = candidate_ids
        gene_index = {gene: i for i, gene in enumerate(candidate_ids)}
        mp_genes = {
            mp: np.asarray([gene_index[g] for g in group.gene_id], dtype=np.int32)
            for mp, group in edges.groupby("mp_id", sort=True)
        }
        self.hpo_index: dict[str, int] = {}
        values, columns, offsets = [], [], [0]
        for hpo, group in matches.groupby("hpo_id", sort=True):
            best = np.zeros(len(candidate_ids), dtype=float)
            for row in group[["mp_id", "resnik_ic"]].itertuples(index=False):
                indices = mp_genes.get(row.mp_id)
                if indices is not None:
                    best[indices] = np.maximum(best[indices], float(row.resnik_ic))
            nonzero = np.flatnonzero(best).astype(np.int32)
            self.hpo_index[str(hpo)] = len(self.hpo_index)
            columns.append(nonzero)
            values.append(best[nonzero])
            offsets.append(offsets[-1] + len(nonzero))
        self.matrix = csr_matrix((
            np.concatenate(values) if values else np.empty(0, dtype=float),
            np.concatenate(columns) if columns else np.empty(0, dtype=np.int32),
            np.asarray(offsets, dtype=np.int64),
        ), shape=(len(self.hpo_index), len(candidate_ids)))

    def score(self, hpo_ids: tuple[str, ...], hpo_weights: np.ndarray) -> np.ndarray:
        """Exactly reproduce the original sequential weighted sum, including zeros."""
        weights = np.asarray(hpo_weights, dtype=float)
        if (weights.shape != (len(hpo_ids),) or len(set(hpo_ids)) != len(hpo_ids)
                or not np.isfinite(weights).all() or (weights < 0).any()
                or not np.isclose(weights.sum(), 1.)):
            raise ValueError("Expected unique HPOs with normalized nonnegative weights")
        result = np.zeros(len(self.candidate_ids), dtype=float)
        for hpo, weight in zip(hpo_ids, weights, strict=True):
            row = self.hpo_index.get(hpo)
            if row is not None and weight > 0:
                start, end = self.matrix.indptr[row:row + 2]
                indices = self.matrix.indices[start:end]
                result[indices] += weight * self.matrix.data[start:end]
        return result
