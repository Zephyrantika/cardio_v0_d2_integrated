"""Exact sparse gene-profile Resnik baselines and controlled relation ablations."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from phenotype_network_v0.graph.graph_builder import compose_transition_matrix
from phenotype_network_v0.models.semantic_baseline import SemanticSimilarity

ABLATIONS = {
    "rwr_hpo_gene": ("hpo_gene", "gene_hpo"),
    "rwr_hpo_gene_ontology": ("hpo_gene", "gene_hpo", "hpo_hpo"),
    "rwr_no_pathways": ("hpo_gene", "gene_hpo", "hpo_hpo", "gene_gene"),
    "rwr_no_ppi": (
        "hpo_gene", "gene_hpo", "hpo_hpo", "gene_pathway",
        "pathway_gene", "pathway_pathway",
    ),
}
SEMANTIC_METHODS = ("semantic_bma", "semantic_query_weighted")
CUTOFFS = (10, 20, 100, 500, 1000)


def ablated_transition(
    relations: dict[str, csr_matrix], budget: dict[str, dict[str, float]], method: str,
) -> csr_matrix:
    """Remove whole relation types, retaining nodes and renormalizing budgets."""
    if method not in ABLATIONS:
        raise ValueError(f"Unknown ablation: {method}")
    selected = {
        name: matrix if name in ABLATIONS[method] else csr_matrix(matrix.shape, dtype=float)
        for name, matrix in relations.items()
    }
    return compose_transition_matrix(selected, budget)


class GeneSemanticIndex:
    """Resnik BMA on positive-weight training gene annotations, without dense HPO²."""

    def __init__(
        self, hpo_edges: pd.DataFrame, ic: pd.DataFrame,
        gene_edges: pd.DataFrame, candidates: tuple[str, ...],
    ) -> None:
        self.model = SemanticSimilarity(hpo_edges, ic)
        self.candidates = candidates
        self.terms = tuple(ic.hpo_id.astype(str))
        self.term_index = {term: i for i, term in enumerate(self.terms)}
        self.ic = ic.ic.to_numpy(dtype=float)
        if len(set(candidates)) != len(candidates) or len(self.term_index) != len(self.terms):
            raise ValueError("Duplicate candidate or IC identifiers")
        if not np.isfinite(self.ic).all() or np.any(self.ic < 0):
            raise ValueError("IC must be finite and nonnegative")
        if not np.isfinite(gene_edges.weight).all() or gene_edges.weight.lt(0).any():
            raise ValueError("Annotation weights must be finite and nonnegative")
        gene_index = {gene: i for i, gene in enumerate(candidates)}
        if not set(gene_edges.gene_id) <= set(candidates):
            raise ValueError("Annotation gene outside candidate universe")
        if not set(gene_edges.hpo_id) <= set(self.terms):
            raise ValueError("Annotation HPO absent from IC")
        positive = gene_edges.loc[gene_edges.weight.gt(0), ["hpo_id", "gene_id"]].drop_duplicates()
        self.annotation_terms = tuple(sorted(set(positive.hpo_id)))
        annotation_index = {term: i for i, term in enumerate(self.annotation_terms)}
        direct_rows = [gene_index[gene] for gene in positive.gene_id]
        direct_cols = [annotation_index[term] for term in positive.hpo_id]
        self.direct = csr_matrix(
            (np.ones(len(positive)), (direct_rows, direct_cols)),
            shape=(len(candidates), len(self.annotation_terms)),
        )
        self.annotation_counts = np.asarray(self.direct.sum(axis=1)).ravel()
        closures = [
            {self.term_index[a] for a in self.model.ancestors(term)}
            for term in self.annotation_terms
        ]
        self.term_closure = self._closure_matrix(closures)
        gene_closures: list[set[int]] = [set() for _ in candidates]
        for gene, term in zip(direct_rows, direct_cols, strict=True):
            gene_closures[gene].update(closures[term])
        self.gene_closure = self._closure_matrix(gene_closures)
        self.qc: dict[str, Any] = {
            "input_records": len(gene_edges), "output_annotations": len(positive),
            "removed_zero_weight_records": int(gene_edges.weight.eq(0).sum()),
            "removed_duplicate_records": int(gene_edges.weight.gt(0).sum()) - len(positive),
            "unresolved_identifiers": 0, "annotated_candidates": int((self.annotation_counts > 0).sum()),
            "annotation_terms": len(self.annotation_terms),
            "gene_ancestor_nnz": int(self.gene_closure.nnz),
        }
        # Bound memory; a query term may be reused across diseases.
        self._best_for_term = lru_cache(maxsize=128)(self._best_for_term_uncached)

    def _closure_matrix(self, closures: list[set[int]]) -> csr_matrix:
        rows, columns = [], []
        for row, ancestors in enumerate(closures):
            rows.extend([row] * len(ancestors))
            columns.extend(sorted(ancestors))
        return csr_matrix(
            (np.ones(len(rows)), (rows, columns)), shape=(len(closures), len(self.terms)),
        )

    def _best_for_term_uncached(self, term: str) -> np.ndarray:
        ancestors = sorted(self.term_index[a] for a in self.model.ancestors(term))
        return self.gene_closure[:, ancestors].multiply(
            self.ic[ancestors],
        ).max(axis=1).toarray().ravel()

    def score(self, query: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return symmetric unweighted BMA and frequency×IC query-directed Resnik."""
        if not np.isfinite(query.frequency_weight).all() or query.frequency_weight.lt(0).any():
            raise ValueError("Query frequencies must be finite and nonnegative")
        if not set(query.hpo_id) <= set(self.terms):
            raise ValueError("Query HPO absent from IC")
        selected = query.loc[query.frequency_weight.gt(0)].groupby(
            "hpo_id", as_index=False,
        ).frequency_weight.max()
        if selected.empty:
            raise ValueError("Semantic query has no positive-frequency HPO")
        if not self.annotation_terms:
            return {name: np.zeros(len(self.candidates)) for name in SEMANTIC_METHODS}
        terms = tuple(selected.hpo_id)
        forward = np.stack([self._best_for_term(term) for term in terms])
        weights = selected.frequency_weight.to_numpy() * np.array([
            self.ic[self.term_index[term]] for term in terms
        ])
        if weights.sum() <= 0:
            weights = np.ones(len(terms))
        weights /= weights.sum()
        query_ancestors = {
            self.term_index[a] for term in terms for a in self.model.ancestors(term)
        }
        ancestor_weights = np.zeros(len(self.terms))
        selected_indices = sorted(query_ancestors)
        ancestor_weights[selected_indices] = self.ic[selected_indices]
        # max over query terms and annotation ancestors commutes.
        backward_terms = self.term_closure.multiply(ancestor_weights).max(axis=1).toarray().ravel()
        backward = np.divide(
            self.direct @ backward_terms, self.annotation_counts,
            out=np.zeros(len(self.candidates)), where=self.annotation_counts > 0,
        )
        return {
            "semantic_bma": 0.5 * (forward.mean(axis=0) + backward),
            # Elementwise reduction avoids platform-specific BLAS DLL loading
            # for this small-query / wide-gene operation.
            "semantic_query_weighted": np.sum(weights[:, None] * forward, axis=0),
        }


def rank_scores(disease: str, scores: np.ndarray, candidates: tuple[str, ...]) -> pd.DataFrame:
    """Rank every candidate; exact ties are broken by numeric NCBI Gene ID."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(candidates),) or not np.isfinite(scores).all():
        raise ValueError("Invalid candidate scores")
    order = np.lexsort((np.asarray(candidates, dtype=np.int64), -scores))
    return pd.DataFrame({
        "disease_id": disease, "gene_id": np.asarray(candidates)[order],
        "score": scores[order], "rank": np.arange(1, len(candidates) + 1, dtype=np.int32),
    })
